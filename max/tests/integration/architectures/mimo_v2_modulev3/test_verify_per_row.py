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
"""The MiMo per-row verify's value pins, and the adapter's route pin."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Dim,
    TensorType,
    TensorValue,
)
from max.nn import Embedding, Module, ModuleList
from max.nn.common_layers.linear import ColumnParallelLinear
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    MHAKVCacheParams,
)
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures.mimo_v2_modulev3 import spec_adapters
from max.pipelines.architectures.mimo_v2_modulev3.dflash.model_config import (
    DFlashMiMoV2Config,
)
from max.pipelines.architectures.mimo_v2_modulev3.dflash.module import (
    DFlashMiMoV2,
)
from max.pipelines.architectures.mimo_v2_modulev3.dflash.proposer import (
    DFlashMiMoV2Proposer,
)
from max.pipelines.architectures.mimo_v2_modulev3.mimo_v2 import (
    MiMoV2Decoder,
    MiMoV2RMSNorm,
)
from max.pipelines.lib.output_tail import LogitsHead, no_norm
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    route_verifies_per_row,
)
from max.pipelines.speculative._tensor_compat import as_tensors
from max.pipelines.speculative.block_driver import (
    Accepted,
    ArgmaxDraftSampler,
    BlockBatch,
)
from max.pipelines.speculative.draft_prefix import merge_draft_prefixes
from max.pipelines.speculative.spec_target import Verified
from max.tensor import Tensor, default_device
from max.tensor.compilation import CompiledCallable
from max.tensor.realization_context import ensure_context
from max.tensor.sharding import DeviceMesh

_CPU = DeviceRef.CPU()
_MESH = DeviceMesh((CPU(),), (1,), ("tp",))
_WIDTH = 2
_ROWS = 9
_DP = 2
_BATCH = 2


def _kv(
    blocks: BufferValue, value: TensorValue
) -> KVCacheInputsPerDevice[TensorValue, BufferValue]:
    return KVCacheInputsPerDevice(
        kv_blocks=blocks,
        cache_lengths=value,
        lookup_table=value,
        max_prompt_length=value,
        max_cache_length=value,
        page_stride=value,
    )


class _MarkedEmbed(Embedding):
    """An embedding whose vectors mark each merged row with its token id.

    Skips the parent ``__init__``, which builds a random weight table.
    """

    def __init__(self) -> None:
        # Skips the weight-building parent __init__; the verify reads
        # only the forward, which marks each row with its token id.
        self.weight = Tensor.zeros([1, 1])

    def forward(self, indices: Tensor) -> Tensor:
        # The caller passes arange, so each row's token id is its index.
        return indices.cast(DType.float32).reshape([*indices.shape, 1])


class _MarkedTarget(MiMoV2Decoder):
    """A target whose hidden states mark each merged row with its index.

    Skips the parent ``__init__``, which builds full checkpoint weights.
    """

    def __init__(self, mesh: DeviceMesh = _MESH, *, dp: bool = False) -> None:
        # Skips the weight-building parent __init__; the attributes set
        # here are the whole surface the verify reads.
        self.dp_attention = dp
        self.ep_config = None
        self.layers = ModuleList()
        self.ropes = {}
        self._layer_groups = []
        self._spec_taps = ()
        self.embed_tokens = _MarkedEmbed()
        # The EP buffers take their mesh from the norm's weight, as the
        # real target's do.
        with default_device(mesh):
            self.norm = MiMoV2RMSNorm(1)

    def _head(self) -> LogitsHead:
        # The caller passes arange, so each row's token id is its index and
        # the head keeps the marks.
        def project(rows: Tensor) -> Tensor:
            return rows.cast(DType.float32)

        # Each replica's rows keep their marks, on the replica's device.
        def replica(rows: Tensor) -> list[Tensor]:
            return [shard.cast(DType.float32) for shard in rows.local_shards]

        return LogitsHead(norm=no_norm, project=project, replica=replica)


def _verified(
    target: _MarkedTarget,
    tokens_value: TensorValue,
    offsets_value: TensorValue,
    draft_tokens: TensorValue,
    blocks: BufferValue,
    return_n_logits: TensorValue,
    verify_lengths: TensorValue | None,
    data_parallel_splits: TensorValue | None = None,
    merged_live_ends: TensorValue | None = None,
    data_parallel_degree: int = 1,
    host_merged_offsets: TensorValue | None = None,
) -> Verified[list[Tensor], Tensor]:
    """Runs the adapter's verify over one batch of graph values."""
    kv = [_kv(blocks, tokens_value)]
    batch = BlockBatch(
        tokens=tokens_value,
        input_row_offsets=offsets_value,
        draft_tokens=draft_tokens,
        kv_collections=kv,
        draft_kv_collections=kv,
        passthrough_kv={"sliding_attention": kv},
        return_n_logits=return_n_logits,
        devices=[_CPU] * data_parallel_degree,
        signal_buffers=[],
        ep_inputs=None,
        merged_tokens=tokens_value,
        merged_offsets=offsets_value,
        merged_offsets_per_dev=[offsets_value] * data_parallel_degree,
        host_merged_offsets=host_merged_offsets,
        data_parallel_splits=data_parallel_splits,
        data_parallel_degree=data_parallel_degree,
        batch_context_lengths=[],
        vision_embeddings=[],
        vision_scatter_indices=[],
        extra={},
        num_accepted=None,
        verify_lengths=verify_lengths,
        block_size=_WIDTH,
        merged_live_ends=merged_live_ends,
    )
    block_target = spec_adapters.MiMoV2BlockTarget(
        target, vocab_size=1, sampleable_vocab_size=1
    )
    return block_target._verify(as_tensors(batch))


def _verify_logits(verified: Verified[list[Tensor], Tensor]) -> Tensor:
    """The verify's logits, joined by replica."""
    if verified.replica_logits is None:
        return verified.logits
    return F.concat(verified.replica_logits, axis=0)


class _Verify(Module[..., Tensor]):
    """Runs the adapter's verify over a batch the graph inputs fill."""

    def __init__(self, target: _MarkedTarget) -> None:
        self.target = target

    def forward(
        self,
        merged_tokens: Tensor,
        merged_offsets: Tensor,
        draft_tokens: Tensor,
        kv_blocks: Tensor,
        return_n_logits: Tensor,
        verify_lengths: Tensor,
    ) -> Tensor:
        return _verify_logits(
            _verified(
                self.target,
                merged_tokens.__tensorvalue__(),
                merged_offsets.__tensorvalue__(),
                draft_tokens.__tensorvalue__(),
                kv_blocks.__buffervalue__(),
                return_n_logits.__tensorvalue__(),
                verify_lengths.__tensorvalue__(),
            )
        )


@pytest.fixture(scope="module")
def verify() -> CompiledCallable[..., Tensor]:
    """The per-row verify graph, compiled once for the module."""
    return _Verify(_MarkedTarget()).compile(
        TensorType(DType.int64, ["merged_seq_len"], _CPU),
        TensorType(DType.uint32, ["input_row_offsets_len"], _CPU),
        TensorType(DType.int64, ["batch_size", "num_steps"], _CPU),
        BufferType(DType.int64, ["kv_blocks"], _CPU),
        TensorType(DType.int64, ["return_n_logits"], _CPU),
        TensorType(DType.int32, ["batch_size"], _CPU),
    )


class _FixedTailVerify(Module[..., Tensor]):
    """Runs the adapter's verify with no per-row carriers bound."""

    def __init__(self, target: _MarkedTarget) -> None:
        self.target = target

    def forward(
        self,
        merged_tokens: Tensor,
        merged_offsets: Tensor,
        draft_tokens: Tensor,
        kv_blocks: Tensor,
        return_n_logits: Tensor,
    ) -> Tensor:
        return _verify_logits(
            _verified(
                self.target,
                merged_tokens.__tensorvalue__(),
                merged_offsets.__tensorvalue__(),
                draft_tokens.__tensorvalue__(),
                kv_blocks.__buffervalue__(),
                return_n_logits.__tensorvalue__(),
                None,
            )
        )


class _AnchoredVerify(Module[..., Tensor]):
    """Runs the per-row driver's merge, then the adapter's verify.

    One replica's splits select the anchored merge, which pads rows with
    the unspent budget as filler behind their live ends.
    """

    def __init__(self, target: _MarkedTarget) -> None:
        self.target = target

    def forward(
        self,
        prompt_tokens: Tensor,
        prompt_offsets: Tensor,
        draft_tokens: Tensor,
        kv_blocks: Tensor,
        return_n_logits: Tensor,
        verify_lengths: Tensor,
        data_parallel_splits: Tensor,
    ) -> Tensor:
        drafts = draft_tokens.__tensorvalue__()
        lengths = verify_lengths.__tensorvalue__()
        splits = data_parallel_splits.__tensorvalue__()
        merged_tokens, merged_offsets, live_ends = merge_draft_prefixes(
            prompt_tokens.__tensorvalue__(),
            prompt_offsets.__tensorvalue__(),
            drafts,
            lengths,
            Dim(_BATCH * _WIDTH),
            splits,
        )
        return _verify_logits(
            _verified(
                self.target,
                merged_tokens.rebind(["merged_seq_len"]),
                merged_offsets.rebind(["input_row_offsets_len"]),
                drafts,
                kv_blocks.__buffervalue__(),
                return_n_logits.__tensorvalue__(),
                lengths,
                splits,
                live_ends,
            )
        )


def _run_verify(
    run: CompiledCallable[..., Tensor],
    verify_lengths: list[int],
    offsets: tuple[int, ...] = (0, 4, _ROWS),
) -> np.ndarray:
    rows = offsets[-1]
    tokens = np.arange(rows, dtype=np.int64)
    row_offsets = np.array(offsets, dtype=np.uint32)
    drafts = np.zeros((_BATCH, _WIDTH), dtype=np.int64)
    blocks = np.zeros(rows, dtype=np.int64)
    n_logits = np.array([_WIDTH + 1], dtype=np.int64)
    lengths = np.array(verify_lengths, dtype=np.int32)
    logits = run(
        Tensor.from_dlpack(tokens),
        Tensor.from_dlpack(row_offsets),
        Tensor.from_dlpack(drafts),
        Tensor.from_dlpack(blocks),
        Tensor.from_dlpack(n_logits),
        Tensor.from_dlpack(lengths),
    )
    return np.from_dlpack(logits)


def test_the_verify_at_full_width_gathers_the_uniform_rows(
    verify: CompiledCallable[..., Tensor],
) -> None:
    """Per-row verify at full width equals the uniform last-K+1 gather."""
    logits = _run_verify(verify, [_WIDTH, _WIDTH])
    rows = logits[:, 0].astype(np.int32)
    np.testing.assert_array_equal(rows, [1, 2, 3, 6, 7, 8])


def test_the_verify_at_a_narrowed_step_gathers_uneven_rows(
    verify: CompiledCallable[..., Tensor],
) -> None:
    """A narrowed step keeps each row's own prefix, one row at the cap.

    Request 0 verifies one draft, request 1 the step width: a row at
    ``k_r = w`` spans ``w + 1`` rows, the widest a narrowed step allows.
    """
    logits = _run_verify(verify, [1, _WIDTH])
    rows = logits[:, 0].astype(np.int32)
    # Request 0 verifies one draft: rows 2 and 3, where the slot past
    # k_r repeats the row's last real row. Request 1 at the cap spans
    # its whole 3-row window.
    np.testing.assert_array_equal(rows, [2, 3, 3, 6, 7, 8])


def test_the_verify_gathers_a_prompt_row_batched_with_decode_rows(
    verify: CompiledCallable[..., Tensor],
) -> None:
    """A prompt row batched with decode rows keeps its own anchor prefix.

    The prompt row carries three prompt tokens and no drafts, so its
    prefix is its anchor; the decode row keeps its two-draft prefix.
    """
    logits = _run_verify(verify, [0, 2], offsets=(0, 3, 6))
    rows = logits[:, 0].astype(np.int32)
    # The prompt row scores its anchor; the decode row scores its anchor
    # and two drafts.
    np.testing.assert_array_equal(rows, [2, 2, 2, 3, 4, 5])


@pytest.fixture(scope="module")
def anchored_verify() -> CompiledCallable[..., Tensor]:
    """The anchored merge plus verify, compiled once for the module."""
    return _AnchoredVerify(_MarkedTarget()).compile(
        TensorType(DType.int64, ["prompt_len"], _CPU),
        TensorType(DType.uint32, ["input_row_offsets_len"], _CPU),
        TensorType(DType.int64, ["batch_size", _WIDTH], _CPU),
        BufferType(DType.int64, ["kv_blocks"], _CPU),
        TensorType(DType.int64, ["return_n_logits"], _CPU),
        TensorType(DType.int32, ["batch_size"], _CPU),
        TensorType(DType.int64, [2], _CPU),
    )


def test_the_verify_reads_the_live_rows_past_a_no_proposal_row(
    anchored_verify: CompiledCallable[..., Tensor],
) -> None:
    """Each row's prefix ends at its live end, not at the filler.

    Request 0 has no proposal, so one replica's budget of four drafts
    keeps two and the anchored merge pads request 0 with the other two.
    """
    logits = anchored_verify(
        Tensor.from_dlpack(np.array([100, 101], dtype=np.int64)),
        Tensor.from_dlpack(np.array([0, 1, 2], dtype=np.uint32)),
        Tensor.from_dlpack(np.array([[200, 201], [210, 211]], dtype=np.int64)),
        Tensor.from_dlpack(np.zeros(_ROWS, dtype=np.int64)),
        Tensor.from_dlpack(np.array([_WIDTH + 1], dtype=np.int64)),
        Tensor.from_dlpack(np.array([0, _WIDTH], dtype=np.int32)),
        Tensor.from_dlpack(np.array([0, _BATCH], dtype=np.int64)),
    )
    rows = np.from_dlpack(logits)[:, 0].astype(np.int64)
    # Reading to the span end would give request 0 [200, 200, 200].
    np.testing.assert_array_equal(rows, [100, 100, 100, 101, 210, 211])


@pytest.fixture(scope="module")
def fixed_tail_verify() -> CompiledCallable[..., Tensor]:
    """The flag-off verify graph, compiled once for the module."""
    return _FixedTailVerify(_MarkedTarget()).compile(
        TensorType(DType.int64, ["merged_seq_len"], _CPU),
        TensorType(DType.uint32, ["input_row_offsets_len"], _CPU),
        TensorType(DType.int64, ["batch_size", "num_steps"], _CPU),
        BufferType(DType.int64, ["kv_blocks"], _CPU),
        TensorType(DType.int64, ["return_n_logits"], _CPU),
    )


def test_the_verify_without_lengths_gathers_the_fixed_tail(
    fixed_tail_verify: CompiledCallable[..., Tensor],
) -> None:
    """Without verify lengths the fixed K+1 tail runs unchanged."""
    tokens = np.arange(_ROWS, dtype=np.int64)
    offsets = np.array([0, 4, _ROWS], dtype=np.uint32)
    drafts = np.zeros((_BATCH, _WIDTH), dtype=np.int64)
    blocks = np.zeros(_ROWS, dtype=np.int64)
    n_logits = np.array([_WIDTH + 1], dtype=np.int64)
    logits = fixed_tail_verify(
        Tensor.from_dlpack(tokens),
        Tensor.from_dlpack(offsets),
        Tensor.from_dlpack(drafts),
        Tensor.from_dlpack(blocks),
        Tensor.from_dlpack(n_logits),
    )
    rows = np.from_dlpack(logits)[:, 0].astype(np.int32)
    np.testing.assert_array_equal(rows, [1, 2, 3, 6, 7, 8])


class _DPVerify(Module[..., Tensor]):
    """Runs the anchored merge and the adapter's verify over two replicas."""

    def __init__(self, target: _MarkedTarget) -> None:
        self.target = target

    def forward(
        self,
        prompt_tokens: Tensor,
        prompt_offsets: Tensor,
        draft_tokens: Tensor,
        kv_blocks: Tensor,
        return_n_logits: Tensor,
        verify_lengths: Tensor,
        data_parallel_splits: Tensor,
        host_merged_offsets: Tensor,
    ) -> Tensor:
        drafts = draft_tokens.__tensorvalue__()
        lengths = verify_lengths.__tensorvalue__()
        splits = data_parallel_splits.__tensorvalue__()
        merged_tokens, merged_offsets, live_ends = merge_draft_prefixes(
            prompt_tokens.__tensorvalue__(),
            prompt_offsets.__tensorvalue__(),
            drafts,
            lengths,
            Dim(_BATCH * _WIDTH),
            splits,
        )
        return _verify_logits(
            _verified(
                self.target,
                merged_tokens.rebind(["merged_seq_len"]),
                merged_offsets.rebind(["input_row_offsets_len"]),
                drafts,
                kv_blocks.__buffervalue__(),
                return_n_logits.__tensorvalue__(),
                lengths,
                splits,
                live_ends,
                data_parallel_degree=_DP,
                host_merged_offsets=host_merged_offsets.__tensorvalue__(),
            )
        )


@pytest.fixture(scope="module")
def dp_verify() -> CompiledCallable[..., Tensor]:
    """The two-replica anchored merge plus verify, compiled once."""
    mesh = DeviceMesh((CPU(), CPU()), (_DP,), ("dp",))
    return _DPVerify(_MarkedTarget(mesh, dp=True)).compile(
        TensorType(DType.int64, ["prompt_len"], _CPU),
        TensorType(DType.uint32, ["input_row_offsets_len"], _CPU),
        TensorType(DType.int64, ["batch_size", _WIDTH], _CPU),
        BufferType(DType.int64, ["kv_blocks"], _CPU),
        TensorType(DType.int64, ["return_n_logits"], _CPU),
        TensorType(DType.int32, ["batch_size"], _CPU),
        TensorType(DType.int64, [_DP + 1], _CPU),
        TensorType(DType.int64, ["input_row_offsets_len"], _CPU),
    )


def test_the_dp2_verify_gathers_each_replicas_rebased_prefix(
    dp_verify: CompiledCallable[..., Tensor],
) -> None:
    """At DP2 each replica gathers its own rows in its local frame.

    Request 0 (replica 0) verifies nothing, so its anchor repeats;
    request 1 (replica 1) verifies both drafts, so its prefix is its
    anchor and two drafts, rebased by its replica's first offset. A
    bare broadcast of the global ends would read past replica 1's own
    rows and fail the exact ids below.
    """
    # One prompt row per request, then the packed two-draft window each.
    prompt_tokens = np.array([100, 101], dtype=np.int64)
    prompt_offsets = np.array([0, 1, 2], dtype=np.uint32)
    drafts = np.array([[200, 201], [210, 211]], dtype=np.int64)
    blocks = np.zeros(_ROWS, dtype=np.int64)
    n_logits = np.array([_WIDTH + 1], dtype=np.int64)
    lengths = np.array([0, _WIDTH], dtype=np.int32)
    splits = np.array([0, 1, _BATCH], dtype=np.int64)
    # The host mirror the split reads: prompt offsets plus each row's
    # packed width, which the anchored merge's replica boundaries match.
    host_offsets = np.array([0, 3, 6], dtype=np.int64)
    logits = dp_verify(
        Tensor.from_dlpack(prompt_tokens),
        Tensor.from_dlpack(prompt_offsets),
        Tensor.from_dlpack(drafts),
        Tensor.from_dlpack(blocks),
        Tensor.from_dlpack(n_logits),
        Tensor.from_dlpack(lengths),
        Tensor.from_dlpack(splits),
        Tensor.from_dlpack(host_offsets),
    )
    rows = np.from_dlpack(logits)[:, 0].astype(np.int64)
    # Replica 0's row repeats its anchor; replica 1's rows are its own
    # anchor and drafts, gathered from its rebased local frame.
    np.testing.assert_array_equal(rows, [100, 100, 100, 101, 210, 211])


_HEAD_HIDDEN = 8
_HEAD_VOCAB = 16
_HEAD_SAMPLEABLE = 8
_HEAD_DRAFTS = 3
_HEAD_BLOCK = 4


class _StubDrafter(DFlashMiMoV2):
    """A drafter whose config is the whole surface the head reads.

    Skips the parent ``__init__``, which builds the layer stack.
    """

    def __init__(self) -> None:
        self.config = DFlashMiMoV2Config(
            hidden_size=_HEAD_HIDDEN,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=_HEAD_HIDDEN,
            intermediate_size=_HEAD_HIDDEN,
            num_hidden_layers=1,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            partial_rotary_factor=1.0,
            sliding_window=8,
            block_size=_HEAD_BLOCK,
            target_layer_ids=[0],
            mask_token_id=_HEAD_VOCAB - 1,
            attention_value_scale=1.0,
            max_seq_len=64,
            devices=[_CPU],
            kv_params=MHAKVCacheParams(
                dtype=DType.bfloat16,
                n_kv_heads=1,
                head_dim=_HEAD_HIDDEN,
                num_layers=1,
                page_size=128,
                devices=[_CPU],
            ),
        )


class _HeadedTarget(_MarkedTarget):
    """A marked target with the real head the drafter's head reads."""

    def __init__(self) -> None:
        super().__init__()
        with default_device(_MESH):
            self.lm_head = ColumnParallelLinear(
                _HEAD_HIDDEN,
                _HEAD_VOCAB,
                bias=False,
                tp_axis=None,
            )


def test_the_head_scores_the_masked_logits() -> None:
    """With confidence_outputs the head returns the drafts beside one
    float32 score per drafted slot, the top-token log-odds of the same
    masked logits the argmax read -- not of the raw head logits, whose
    padded tail the mask sends to ``-inf``. Without it the head returns
    the drafts alone.

    One realization context holds both calls, so the compile-only scoring
    kernel pays one graph compile.
    """
    target = _HeadedTarget()
    # Only the padded id's row is nonzero, so it wins the raw argmax and
    # masked (all zeros) falls back to token 0; its logit is 8 * 0.0625.
    with default_device(_MESH):
        row = Tensor.full([_HEAD_HIDDEN], 0.0625, dtype=DType.bfloat16)
        head = Tensor.zeros([_HEAD_VOCAB, _HEAD_HIDDEN], dtype=DType.bfloat16)
        head[_HEAD_SAMPLEABLE] = row
    target.lm_head.weight = head
    top_logit = _HEAD_HIDDEN * 0.0625
    proposer = DFlashMiMoV2Proposer(
        _StubDrafter(),
        target,
        num_speculative_tokens=_HEAD_DRAFTS,
        sampleable_vocab_size=_HEAD_SAMPLEABLE,
    )
    batch = Mock(spec=BlockBatch)
    batch.data_parallel_degree = 1
    accepted = Mock(spec=Accepted)
    sampler = ArgmaxDraftSampler()
    rows = 2
    with default_device(_MESH):
        hs = Tensor.full(
            [rows * _HEAD_BLOCK, _HEAD_HIDDEN], 1.0, dtype=DType.bfloat16
        )

    proposer.confidence_outputs = True
    with ensure_context():
        headed = proposer.head(batch, [hs], accepted, sampler)
        # The off arm rides the same context: the flag only drops the
        # scores from the head's return.
        proposer.confidence_outputs = False
        bare = proposer.head(batch, [hs], accepted, sampler)
    assert isinstance(headed, tuple)
    tokens, scores = headed
    assert scores.dtype == DType.float32
    assert tuple(scores.shape) == (rows, _HEAD_DRAFTS)
    # Masked, all sampleable ids tie at the top, so the kernel excludes
    # the top id and the other sampleable - 1 ids make up the rest of
    # the odds, giving -log(sampleable - 1).
    want_masked = -np.log(np.float32(_HEAD_SAMPLEABLE - 1))
    got = scores.to_numpy()
    np.testing.assert_allclose(got, want_masked, rtol=0, atol=1e-4)
    # The raw top logit would score l - log(V - 1) instead, which differs
    # by far more than the tolerance above.
    want_raw = top_logit - np.log(np.float32(_HEAD_VOCAB - 1))
    assert np.abs(got - want_raw).min() > 1e-3
    # Masked, the argmax falls back to token 0 on every slot.
    assert tokens.to_numpy().flatten().tolist() == [0] * (rows * _HEAD_DRAFTS)
    assert isinstance(bare, Tensor)


def test_the_dflash_route_stays_out_of_gen_mef() -> None:
    """The per-row verify ships from ``max export`` only, so the adapter
    declares no per-row method and ``gen_mef``'s route gate keeps
    refusing MiMo ``dflash``."""
    assert not route_verifies_per_row(
        "MiMoV2ForCausalLM", "dflash", prefer_module_v3=True
    )


def test_mimo_v2_refuses_a_verify_tap_under_dp_attention() -> None:
    """The replica frames are cut as last rows, so a DP build refuses a
    verify-rows tap before it builds any layer."""
    config = Mock(
        devices=[object(), object()],
        data_parallel_degree=2,
        ep_config=object(),
        fused_sliding_qkv=False,
        fused_full_qkv=False,
        logit_row_kind=LogitRows.LAST,
        taps=(TapSpec((0,), rows=LogitRows.VERIFY),),
        target_layer_ids=[0],
    )
    with pytest.raises(ValueError, match="verify-rows tap"):
        MiMoV2Decoder(config)
