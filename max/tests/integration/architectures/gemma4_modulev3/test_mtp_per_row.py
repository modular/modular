# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""The Gemma 4 ModuleV3 MTP route's per-row verify wiring.

The proposer and adapter cases record the calls their drafts and targets
receive; the trace case pins which gather each forward reaches and the rows
it passes it. The registration cases pin which route the export's
architecture names verify per row through, and its layout rule.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from types import ModuleType
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    MHAKVCacheParams,
    MultiKVCacheParams,
)
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures import register_all_models
from max.pipelines.architectures.gemma4_modulev3 import (
    spec_adapters as gemma4_spec_adapters,
)
from max.pipelines.architectures.gemma4_modulev3.assistant_config import (
    Gemma4AssistantConfig,
)
from max.pipelines.architectures.gemma4_modulev3.gemma4 import Gemma4TextModel
from max.pipelines.architectures.gemma4_modulev3.gemma4_assistant import (
    Gemma4AssistantModuleV3,
)
from max.pipelines.architectures.gemma4_modulev3.model_config import (
    Gemma4ForConditionalGenerationConfig,
    Gemma4TextConfig,
)
from max.pipelines.architectures.gemma4_modulev3.spec_adapters import (
    verify as adapter_verify,
)
from max.pipelines.lib.output_tail import TailOutputs
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    route_per_row_verify_layout_error,
    route_verifies_per_row,
)
from max.pipelines.speculative import cross_attention, spec_adapters
from max.pipelines.speculative.cross_attention import (
    CrossAttentionModuleV3MTPProposer,
)
from max.pipelines.speculative.draft_prefix import (
    merged_offsets_on_mesh,
    verify_rows,
)
from max.pipelines.speculative.driver import (
    DistributedInputs,
    SequentialBatch,
)
from max.pipelines.speculative.spec_target import NORMALIZED_FINAL_TAP
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMapping, DeviceMesh

# Real head geometry, shrunk where the head does not care.
HIDDEN = 64
BACKBONE = 96
INTERMEDIATE = 128
VOCAB = 128
EPS = 1e-6
K = 3
B = 3
# One context-step row (k=0), one short row (k=1) and one full row (k=3).
LENGTHS = [0, 1, 3]

# The last normalized layer's rows, the tap the assistant reads.
_TAP = NORMALIZED_FINAL_TAP

_CPU = DeviceRef.CPU()
_MESH = DeviceMesh((CPU(),), (1,), ("tp",))

# The per-row arm's compacted window: row r spans offsets[r] to
# offsets[r + 1], holding its prompt token and its k_r drafts.
_PREFIX_OFFSETS = np.array([0, 1, 3, 7], dtype=np.uint32)
# The flag-off arm's full window: every row holds 1 + K rows, the layout
# the fixed merge builds without per-row lengths.
_TAIL_OFFSETS = np.array([0, 4, 8, 12], dtype=np.uint32)


def _assistant_config() -> Gemma4AssistantConfig:
    return Gemma4AssistantConfig(
        backbone_hidden_size=BACKBONE,
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=32,
        global_head_dim=32,
        intermediate_size=INTERMEDIATE,
        vocab_size=VOCAB,
        hidden_activation="gelu_tanh",
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=16,
        max_position_embeddings=256,
    )


def _kv_params(num_layers: int) -> MHAKVCacheParams:
    return MHAKVCacheParams(
        dtype=DType.bfloat16,
        n_kv_heads=2,
        head_dim=32,
        num_layers=num_layers,
        devices=[_CPU],
        page_size=16,
    )


def _text_config() -> Gemma4TextConfig:
    return Gemma4TextConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        hidden_activation="gelu_tanh",
        max_position_embeddings=256,
        max_seq_len=256,
        rms_norm_eps=EPS,
        attention_bias=False,
        sliding_window=16,
        final_logit_softcapping=None,
        rope_local_base_freq=10000.0,
        sliding_window_pattern=-1,
        dtype=DType.bfloat16,
        devices=[_CPU],
        interleaved_rope_weights=False,
        kv_params=_kv_params(2),
        num_global_key_value_heads=2,
        global_head_dim=32,
        layer_types=["sliding_attention", "full_attention"],
    )


def _load(module: Gemma4AssistantModuleV3 | Gemma4TextModel) -> None:
    """Seeds a module's weights through the ModuleV3 ``load_state_dict``.

    Loading before the graph is built is required, not incidental:
    ``load_state_dict`` assigns each weight its fully-qualified name, and
    without that every submodule contributes a ``Weight`` called ``weight``
    and the graph rejects the second one.
    """
    rng = np.random.default_rng(7)
    state: dict[str, torch.Tensor] = {}
    for name, weight in module.parameters:
        shape = tuple(int(d) for d in weight.shape)
        value = rng.normal(0.0, 0.02, shape).astype(np.float32)
        state[name] = torch.from_numpy(value).to(torch.bfloat16)
    module.load_state_dict(
        {name: Tensor.from_dlpack(value) for name, value in state.items()},
        auto_cast=True,
    )


class _IdentityAttention(Module[..., Tensor]):
    """Identity stand-in for attention; ignores the KV collection.

    The gathers under test read pre-head rows, so the attention kernels are
    not what they prove; stubbing them keeps the CPU run free of kernels
    no Gemma ModuleV3 test runs on CPU today.
    """

    def forward(
        self, x: Tensor, kv_collection: object, **kwargs: object
    ) -> Tensor:
        del kv_collection, kwargs
        return x


def _stub_attention(module: Gemma4AssistantModuleV3 | Gemma4TextModel) -> None:
    layers = (
        module.layers.values()
        if isinstance(module, Gemma4TextModel)
        else module.layers
    )
    for layer in layers:
        layer.self_attn = _IdentityAttention()


@pytest.fixture(scope="module")
def assistant() -> Gemma4AssistantModuleV3:
    config = _assistant_config()
    with F.lazy(), default_dtype(DType.bfloat16), default_device(_MESH):
        draft = Gemma4AssistantModuleV3(
            config,
            list(config.layer_types),
            _kv_params(1),
            _kv_params(1),
            _MESH,
        )
    _stub_attention(draft)
    _load(draft)
    return draft


@pytest.fixture(scope="module")
def target() -> Gemma4TextModel:
    text_config = _text_config()
    config = Gemma4ForConditionalGenerationConfig(
        devices=[_CPU],
        dtype=DType.bfloat16,
        kv_params=MultiKVCacheParams.from_params(
            {
                "sliding_attention": _kv_params(1),
                "full_attention": _kv_params(1),
            }
        ),
        text_config=text_config,
        vision_config=None,
        image_token_index=0,
        tie_word_embeddings=True,
        layer_ids=range(text_config.num_hidden_layers),
    )
    config.text_config.taps = (_TAP,)
    with F.lazy(), default_dtype(DType.bfloat16), default_device(_MESH):
        model = Gemma4TextModel(config, _MESH)
    _stub_attention(model)
    _load(model)
    return model


def _bf16(value: np.ndarray) -> Tensor:
    """A bf16 tensor from float32 data, at the data's own shape."""
    return Tensor.from_dlpack(
        torch.from_numpy(value.astype(np.float32)).to(torch.bfloat16)
    )


def _stub_leaf() -> KVCacheInputsPerDevice[Tensor, Tensor]:
    """A cache leaf the recording calls never read."""
    scalar = Tensor.from_dlpack(np.zeros(1, dtype=np.int64))
    return KVCacheInputsPerDevice(
        kv_blocks=Tensor.from_dlpack(np.zeros(1, dtype=np.int64)),
        cache_lengths=Tensor.from_dlpack(np.zeros(B, dtype=np.uint32)),
        lookup_table=scalar,
        max_prompt_length=scalar,
        max_cache_length=scalar,
        page_stride=scalar,
    )


def _batch(
    verify_lengths: Tensor | None,
) -> SequentialBatch[Tensor, Tensor, Tensor]:
    """A one-device sequential batch over the merged verify window."""
    offsets = Tensor.from_dlpack(_PREFIX_OFFSETS)
    leaf = _stub_leaf()
    return SequentialBatch(
        tokens=Tensor.from_dlpack(np.zeros(1, dtype=np.int64)),
        input_row_offsets=offsets,
        draft_tokens=Tensor.from_dlpack(np.zeros((B, K), dtype=np.int64)),
        signal_buffers=[],
        kv_collections=[leaf],
        draft_kv_collections=[leaf],
        passthrough_kv={"full_attention": [leaf]},
        draft_cache_lengths=[],
        distributed=DistributedInputs(
            host_input_row_offsets=offsets,
            host_merged_offsets=offsets,
            host_query_offsets=offsets,
            data_parallel_splits=Tensor.from_dlpack(
                np.array([0, B], dtype=np.int64)
            ),
        ),
        return_n_logits=Tensor.from_dlpack(np.array([K + 1], dtype=np.int64)),
        batch_context_lengths=[],
        ep_inputs=None,
        devices=[_CPU],
        data_parallel_degree=1,
        vision_embeddings=[],
        vision_scatter_indices=[],
        merged_tokens=Tensor.from_dlpack(np.zeros(1, dtype=np.int64)),
        merged_offsets=offsets,
        merged_offsets_per_dev=[offsets],
        query_offsets_per_dev=[offsets],
        extra={},
        num_accepted=None,
        verify_lengths=verify_lengths,
        prompt_chunk=None,
    )


# The adapters read the logits and the one declared tap's shards.
_OUTPUT = Tensor.from_dlpack(np.zeros(1, dtype=np.float32))
_DRAFT_OUTPUTS = TailOutputs(logits=_OUTPUT, hidden_states=(_OUTPUT,))


class _RecordingDraft:
    """Records the args and keyword args a call passes."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        self.mesh = _MESH

    def __call__(self, *args: object, **kwargs: object) -> TailOutputs:
        self.calls.append((args, kwargs))
        return _DRAFT_OUTPUTS


class _RecordingTarget(Gemma4TextModel):
    """Records the args the adapter's verify passes; runs nothing."""

    def __init__(self) -> None:
        Module.__init__(self)
        self.mesh = _MESH
        self.taps = (_TAP,)
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def __call__(self, *args: object, **kwargs: object) -> TailOutputs:
        self.calls.append((args, kwargs))
        return _DRAFT_OUTPUTS


# One shared-builder call: the offsets and the lengths it was given.
_RowsCall = tuple[Tensor, Tensor | None]


@contextmanager
def _spy_verify_rows(*modules: ModuleType) -> Iterator[list[_RowsCall]]:
    """Records each call a module makes to the shared verify-rows builder."""
    calls: list[_RowsCall] = []

    def spy(offsets: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        calls.append((offsets, kwargs.get("lengths")))
        return verify_rows(offsets, *args, **kwargs)

    with ExitStack() as stack:
        for module in modules:
            stack.enter_context(patch.object(module, "verify_rows", spy))
        yield calls


def _assert_rows_built_once_per_arm(
    calls: list[_RowsCall], lengths: Tensor
) -> None:
    """Pins the two builder calls: the batch's lengths, then ``None``."""
    assert len(calls) == 2
    for offsets, _ in calls:
        assert offsets.dtype == DType.uint32
        assert tuple(offsets.shape) == (B + 1,)
    assert calls[0][1] is lengths
    assert calls[1][1] is None


def _assert_plain_rows(
    calls: list[tuple[tuple[object, ...], dict[str, object]]], at: int
) -> None:
    """Pins that each call gets flat rows and no lengths input.

    Both the per-row call (with lengths) and the fixed-width call (without)
    get int64 rows, as the decoder's own gather did, with no cast.
    """
    assert len(calls) == 2
    for args, kwargs in calls:
        assert "verify_lengths" not in kwargs
        assert "return_n_logits" not in kwargs
        rows = args[at]
        assert isinstance(rows, Tensor)
        assert rows.dtype == DType.int64
        assert len(rows.shape) == 1


def test_proposer_passes_verify_rows() -> None:
    """The ModuleV3 proposer's prefill hands the draft plain verify rows.

    The rows come from the batch's lengths when it has them and from the
    fixed count otherwise; either way the draft takes no lengths.
    """
    draft = _RecordingDraft()
    proposer = CrossAttentionModuleV3MTPProposer(draft, HIDDEN)
    lengths = Tensor.from_dlpack(np.array(LENGTHS, dtype=np.int32))

    with F.lazy(), _spy_verify_rows(cross_attention) as built:
        proposer.prefill(_batch(lengths), Tensor.from_dlpack(np.zeros(1)), [])
        proposer.prefill(_batch(None), Tensor.from_dlpack(np.zeros(1)), [])

    _assert_plain_rows(draft.calls, 4)
    _assert_rows_built_once_per_arm(built, lengths)


def test_adapter_verify_passes_verify_rows() -> None:
    """The adapter's verify hands the target plain verify rows."""
    lengths = Tensor.from_dlpack(np.array(LENGTHS, dtype=np.int32))
    recording = _RecordingTarget()
    # Widened to a plain callable: the shared verify type names graph-value
    # batches, while a ModuleV3 verify takes eager tensors.
    verify: Callable[..., object] = adapter_verify(recording, None, _TAP, None)

    with F.lazy(), _spy_verify_rows(gemma4_spec_adapters) as built:
        verify(_batch(lengths))
        verify(_batch(None))

    _assert_plain_rows(recording.calls, 3)
    _assert_rows_built_once_per_arm(built, lengths)


def _trace_forwards(
    assistant: Gemma4AssistantModuleV3,
    target: Gemma4TextModel,
    lengths: Tensor,
    *,
    per_row: bool,
) -> tuple[TailOutputs, TailOutputs]:
    """Traces both forwards once over the verify rows of one arm.

    Tracing only, no compile or execute. The per-row arm builds its rows
    from the lengths, the other from the fixed count.
    """
    offsets = Tensor.from_dlpack(_PREFIX_OFFSETS if per_row else _TAIL_OFFSETS)
    rows = int((_PREFIX_OFFSETS if per_row else _TAIL_OFFSETS)[-1])
    n_logits = Tensor.from_dlpack(np.array([K + 1], dtype=np.int64))
    tokens = Tensor.from_dlpack(np.zeros(rows, dtype=np.int64))
    hidden = _bf16(np.zeros((rows, BACKBONE), dtype=np.float32))
    leaf = _stub_leaf()
    kv = PagedCacheValues.from_upstream([leaf], DeviceMapping.replicated(_MESH))

    with F.lazy():
        verify = verify_rows(
            offsets, n_logits, lengths=lengths if per_row else None
        )
        drafted = assistant(
            tokens,
            [hidden],
            kv,
            kv,
            verify,
            merged_offsets_on_mesh([offsets], _MESH),
            [offsets],
            Tensor.from_dlpack(np.array([rows], dtype=np.uint32)),
            logit_row_kind=LogitRows.VERIFY,
            taps=(TapSpec((-1,), rows=LogitRows.ALL, per_device=True),),
        )
        verified = target(tokens, kv, kv, verify, offsets, None, None)
    assert isinstance(verified, TailOutputs)
    return drafted, verified


@pytest.mark.parametrize("per_row", [True, False], ids=["per_row", "fixed"])
def test_forwards_return_device_zero_logits(
    assistant: Gemma4AssistantModuleV3,
    target: Gemma4TextModel,
    per_row: bool,
) -> None:
    """Both forwards take plain verify rows and return device 0's logits.

    The tail picks the first shard, so the logits are one tensor over the
    vocabulary, and the declared tap rides beside it. The assistant applies
    no softcap, so its logits keep the head's bfloat16; the target's
    softcap runs in float32.
    """
    lengths = Tensor.from_dlpack(np.array(LENGTHS, dtype=np.int32))
    drafted, verified = _trace_forwards(
        assistant, target, lengths, per_row=per_row
    )
    for outputs, dtype in (
        (drafted, DType.bfloat16),
        (verified, DType.float32),
    ):
        assert not outputs.logits.is_distributed
        assert outputs.logits.dtype == dtype
        assert int(outputs.logits.shape[-1]) == VOCAB
        assert len(outputs.hidden_states) == 1


@pytest.mark.parametrize("per_row", [True, False], ids=["per_row", "fixed"])
def test_forwards_gather_the_verify_rows_of_the_window(
    assistant: Gemma4AssistantModuleV3,
    target: Gemma4TextModel,
    per_row: bool,
) -> None:
    """Each forward gathers its bf16 hidden rows into one fixed-width frame.

    One verify-rows gather per model, whatever the arm; its row count is the
    builder's symbolic frame, so the gather keeps the hidden width and dtype.
    """
    lengths = Tensor.from_dlpack(np.array(LENGTHS, dtype=np.int32))
    gathered: list[Tensor] = []
    real_gather = F.gather

    def record(tensor: Tensor, indices: Tensor, *, axis: int) -> Tensor:
        result = real_gather(tensor, indices, axis=axis)
        if tensor.dtype == DType.bfloat16 and tensor.shape[-1] == HIDDEN:
            gathered.append(result)
        return result

    with patch.object(F, "gather", record):
        _trace_forwards(assistant, target, lengths, per_row=per_row)

    frame_gathers = [
        hidden
        for hidden in gathered
        if str(hidden.shape[0]) == "verify_rows_flat"
    ]
    assert len(frame_gathers) == 2
    for hidden in frame_gathers:
        assert hidden.dtype == DType.bfloat16
        assert hidden.shape[1] == HIDDEN


def test_assistant_refuses_a_final_norm_tap(
    assistant: Gemma4AssistantModuleV3,
) -> None:
    """The assistant's head applies no norm, so the tail refuses a norm tap."""
    rows = int(_TAIL_OFFSETS[-1])
    offsets = Tensor.from_dlpack(_TAIL_OFFSETS)
    leaf = _stub_leaf()
    kv = PagedCacheValues.from_upstream([leaf], DeviceMapping.replicated(_MESH))
    with F.lazy(), pytest.raises(ValueError, match="normalized tap"):
        assistant(
            Tensor.from_dlpack(np.zeros(rows, dtype=np.int64)),
            [_bf16(np.zeros((rows, BACKBONE), dtype=np.float32))],
            kv,
            kv,
            Tensor.from_dlpack(np.arange(rows, dtype=np.int32)),
            [offsets],
            [offsets],
            Tensor.from_dlpack(np.array([rows], dtype=np.uint32)),
            logit_row_kind=LogitRows.VERIFY,
            taps=(_TAP,),
        )


def test_untied_head_gathers_vocab_over_tp() -> None:
    """An untied head's logits cover the whole vocabulary on device 0.

    The ``lm_head`` splits the vocabulary over tp, so without the gather the
    first shard would hold half of it.
    """
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
    devices = [_CPU, _CPU]
    kv = MultiKVCacheParams.from_params(
        {
            "sliding_attention": _kv_params(1),
            "full_attention": _kv_params(1),
        }
    )
    text_config = _text_config()
    text_config.devices = devices
    text_config.taps = (_TAP,)
    config = Gemma4ForConditionalGenerationConfig(
        devices=devices,
        dtype=DType.bfloat16,
        kv_params=kv,
        text_config=text_config,
        vision_config=None,
        image_token_index=0,
        tie_word_embeddings=False,
        layer_ids=range(text_config.num_hidden_layers),
    )
    with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
        model = Gemma4TextModel(config, mesh)
    _stub_attention(model)
    _load(model)

    rows = int(_TAIL_OFFSETS[-1])
    leaf = _stub_leaf()
    paged = PagedCacheValues.from_upstream(
        [leaf, leaf], DeviceMapping.replicated(mesh)
    )
    with F.lazy():
        outputs = model(
            Tensor.from_dlpack(np.zeros(rows, dtype=np.int64)),
            paged,
            paged,
            Tensor.from_dlpack(np.arange(rows, dtype=np.int32)),
            Tensor.from_dlpack(_TAIL_OFFSETS),
            None,
            None,
        )
    assert isinstance(outputs, TailOutputs)
    assert not outputs.logits.is_distributed
    assert outputs.logits.dtype == DType.float32
    assert int(outputs.logits.shape[-1]) == VOCAB


# The names export passes; the route resolves each to its adapter.
_ARCHS = (
    "Gemma4ForConditionalGeneration",
    "Gemma4UnifiedForConditionalGeneration",
)


@pytest.mark.parametrize("arch", _ARCHS)
def test_route_verifies_per_row_on_module_v3_only(arch: str) -> None:
    """The ModuleV3 route verifies per row; the graph-API route does not.

    With ``prefer_module_v3`` the route resolves to the ModuleV3 adapter,
    which declares per-row MTP and admits a tensor-parallel layout. Without
    it the route resolves to the graph-API adapter, which declares none.
    """
    register_all_models()
    assert route_verifies_per_row(
        arch, "mtp", prefer_module_v3=True, n_devices=2
    )
    assert (
        route_per_row_verify_layout_error(
            arch,
            method="mtp",
            prefer_module_v3=True,
            data_parallel_degree=1,
            hisparse=False,
            decode_context_parallel_degree=1,
            n_devices=2,
        )
        is None
    )
    assert spec_adapters.has_adapter(arch)
    assert not route_verifies_per_row(arch, "mtp", prefer_module_v3=False)


def test_module_v3_proposer_reads_verify_lengths() -> None:
    """The driver refuses a per-row export whose proposer reads no lengths."""
    assert CrossAttentionModuleV3MTPProposer.reads_verify_lengths is True


@pytest.mark.parametrize(
    ("data_parallel_degree", "hisparse", "decode_context_parallel_degree"),
    [(2, False, 1), (1, True, 1), (1, False, 2)],
    ids=["DP2", "HiSparse", "DCP2"],
)
@pytest.mark.parametrize("arch", _ARCHS)
def test_module_v3_route_layout_rule_refuses(
    arch: str,
    data_parallel_degree: int,
    hisparse: bool,
    decode_context_parallel_degree: int,
) -> None:
    """The ModuleV3 route refuses every layout but tensor parallelism."""
    register_all_models()
    error = route_per_row_verify_layout_error(
        arch,
        method="mtp",
        prefer_module_v3=True,
        data_parallel_degree=data_parallel_degree,
        hisparse=hisparse,
        decode_context_parallel_degree=decode_context_parallel_degree,
        n_devices=2,
    )
    assert error is not None
    assert "TP-only" in error
