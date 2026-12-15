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

from collections.abc import Callable
from unittest.mock import patch, sentinel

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
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.pipelines.architectures import register_all_models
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
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    route_per_row_verify_layout_error,
    route_verifies_per_row,
)
from max.pipelines.speculative import driver as driver_module
from max.pipelines.speculative import spec_adapters
from max.pipelines.speculative.cross_attention import (
    CrossAttentionModuleV3MTPProposer,
)
from max.pipelines.speculative.driver import (
    DistributedInputs,
    SequentialBatch,
)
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
    for layer in module.layers:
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
    config = Gemma4ForConditionalGenerationConfig(
        devices=[_CPU],
        dtype=DType.bfloat16,
        kv_params=MultiKVCacheParams.from_params(
            {
                "sliding_attention": _kv_params(1),
                "full_attention": _kv_params(1),
            }
        ),
        text_config=_text_config(),
        vision_config=None,
        image_token_index=0,
        tie_word_embeddings=True,
    )
    config.text_config.return_hidden_states = ReturnHiddenStates.ALL_NORMALIZED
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


# The recording calls index outputs[1] and slice from outputs[3].
_DRAFT_OUTPUTS = tuple(
    Tensor.from_dlpack(np.zeros(1, dtype=np.float32)) for _ in range(4)
)


class _RecordingDraft:
    """Records the keyword args a call passes."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.mesh = _MESH

    def __call__(self, *args: object, **kwargs: object) -> tuple[Tensor, ...]:
        self.calls.append(kwargs)
        return _DRAFT_OUTPUTS


class _RecordingTarget(Gemma4TextModel):
    """Records the kwargs the adapter's verify passes; runs nothing."""

    def __init__(self) -> None:
        Module.__init__(self)
        self.mesh = _MESH
        self.calls: list[dict[str, object]] = []

    def __call__(self, *args: object, **kwargs: object) -> tuple[Tensor, ...]:
        self.calls.append(kwargs)
        return _DRAFT_OUTPUTS


def _assert_lengths_calls(
    calls: list[dict[str, object]], lengths: Tensor
) -> None:
    """Pins the two calls' lengths: the batch's, then ``None``."""
    assert len(calls) == 2
    set_call, none_call = calls
    assert set_call["verify_lengths"] is lengths
    assert none_call["verify_lengths"] is None


def test_proposer_passes_verify_lengths() -> None:
    """The ModuleV3 proposer's prefill hands the draft the batch's lengths.

    The recording draft receives them as a keyword arg, ``None`` when the
    batch carries none, so the flag-off call is unchanged.
    """
    draft = _RecordingDraft()
    proposer = CrossAttentionModuleV3MTPProposer(draft, HIDDEN)
    lengths = Tensor.from_dlpack(np.array(LENGTHS, dtype=np.int32))

    with F.lazy():
        proposer.prefill(_batch(lengths), Tensor.from_dlpack(np.zeros(1)), [])
        proposer.prefill(_batch(None), Tensor.from_dlpack(np.zeros(1)), [])

    _assert_lengths_calls(draft.calls, lengths)


def test_adapter_verify_passes_verify_lengths() -> None:
    """The adapter's verify hands the target the batch's lengths.

    The recording target receives them as a keyword arg, ``None`` when the
    batch carries none, so the flag-off call is unchanged.
    """
    lengths = Tensor.from_dlpack(np.array(LENGTHS, dtype=np.int32))
    recording = _RecordingTarget()
    # Widened to a plain callable: the shared verify type names graph-value
    # batches, while a ModuleV3 verify takes eager tensors.
    verify: Callable[..., object] = adapter_verify(
        recording, None, ReturnHiddenStates.ALL_NORMALIZED, None
    )

    with F.lazy():
        verify(_batch(lengths))
        verify(_batch(None))

    _assert_lengths_calls(recording.calls, lengths)


def test_gather_verify_or_tail_routes_by_lengths() -> None:
    """Picks the prefix gather with lengths and the tail gather without."""
    args = (sentinel.h, sentinel.offsets, sentinel.n_logits, sentinel.mesh)
    lengths = sentinel.lengths
    tail_out = sentinel.tail_out
    prefix_out = sentinel.prefix_out
    with (
        patch.object(
            driver_module, "gather_variable_rows", return_value=tail_out
        ) as tail,
        patch.object(
            driver_module, "gather_verify_prefix", return_value=prefix_out
        ) as prefix,
    ):
        assert driver_module.gather_verify_or_tail(*args) is tail_out
        assert (
            driver_module.gather_verify_or_tail(*args, verify_lengths=lengths)
            is prefix_out
        )
    tail.assert_called_once()
    prefix.assert_called_once()
    assert prefix.call_args.args[2] is lengths


def _pin_gather_rows(args: tuple[object, ...], rows: int) -> None:
    """Pins a recorded gather's hidden rows and input row offsets.

    Both forwards derive these tensors, so the pinned contract is the
    shape and dtype each hands the gather over the full window.
    """
    hidden, offsets = args[0], args[1]
    assert isinstance(hidden, Tensor)
    assert isinstance(offsets, Tensor)
    assert tuple(hidden.shape) == (rows, HIDDEN)
    assert hidden.dtype == DType.bfloat16
    assert tuple(offsets.shape) == (B + 1,)
    assert offsets.dtype == DType.uint32


# One recorded gather call: its positional and keyword args.
_Call = tuple[tuple[object, ...], dict[str, object]]


def _trace_forwards(
    assistant: Gemma4AssistantModuleV3,
    target: Gemma4TextModel,
    lengths: Tensor,
    *,
    per_row: bool,
) -> tuple[list[_Call], list[_Call]]:
    """Traces both forwards once, recording each gather module-level call.

    Tracing only, no compile or execute: the point is that the trace reaches
    each forward's gather call site on each arm and picks the gather that
    arm names. The recorders call through, so the trace builds the same ops
    the real call would.
    """
    verify_calls: list[_Call] = []
    variable_calls: list[_Call] = []

    def record(name: str, calls: list[_Call]) -> Callable[..., object]:
        original = getattr(driver_module, name)

        def recorder(*args: object, **kwargs: object) -> object:
            calls.append((args, kwargs))
            return original(*args, **kwargs)

        return recorder

    offsets = Tensor.from_dlpack(_PREFIX_OFFSETS if per_row else _TAIL_OFFSETS)
    rows = int((_PREFIX_OFFSETS if per_row else _TAIL_OFFSETS)[-1])
    n_logits = Tensor.from_dlpack(np.array([K + 1], dtype=np.int64))
    tokens = Tensor.from_dlpack(np.zeros(rows, dtype=np.int64))
    hidden = _bf16(np.zeros((rows, BACKBONE), dtype=np.float32))
    leaf = _stub_leaf()
    kv = PagedCacheValues.from_upstream([leaf], DeviceMapping.replicated(_MESH))

    with (
        patch.object(
            driver_module,
            "gather_verify_prefix",
            record("gather_verify_prefix", verify_calls),
        ),
        patch.object(
            driver_module,
            "gather_variable_rows",
            record("gather_variable_rows", variable_calls),
        ),
        F.lazy(),
    ):
        assistant(
            tokens,
            [hidden],
            kv,
            kv,
            n_logits,
            [offsets],
            [offsets],
            Tensor.from_dlpack(np.array([rows], dtype=np.uint32)),
            return_logits=ReturnLogits.VARIABLE,
            return_hidden_states=ReturnHiddenStates.ALL,
            verify_lengths=lengths if per_row else None,
        )
        target(
            tokens,
            kv,
            kv,
            n_logits,
            offsets,
            None,
            None,
            verify_lengths=lengths if per_row else None,
        )
    return verify_calls, variable_calls


def test_forwards_reach_their_gather_choice(
    assistant: Gemma4AssistantModuleV3,
    target: Gemma4TextModel,
) -> None:
    """Both forwards trace to their gather choice, on each arm.

    The trace reaches each forward's gather call site on each arm: the set
    arm records ``gather_verify_prefix`` with the passed lengths at both
    call sites, and the None arm records only
    ``gather_variable_rows``. Each arm also pins the hidden rows and the
    input row offsets the gather receives.
    """
    lengths = Tensor.from_dlpack(np.array(LENGTHS, dtype=np.int32))
    verify_calls, variable_calls = _trace_forwards(
        assistant, target, lengths, per_row=True
    )
    # One per model: the assistant's forward and the target's
    # _verify_outputs.
    assert len(verify_calls) == 2
    assert not variable_calls
    for args, _ in verify_calls:
        # Pins the leading slots, so a reorder at either call site fails.
        _pin_gather_rows(args, int(_PREFIX_OFFSETS[-1]))
        assert args[2] is lengths

    verify_calls, variable_calls = _trace_forwards(
        assistant, target, lengths, per_row=False
    )
    assert not verify_calls
    assert len(variable_calls) == 2
    for args, _ in variable_calls:
        # The flag-off arm keeps the full window, one 1 + K span per row.
        _pin_gather_rows(args, int(_TAIL_OFFSETS[-1]))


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
