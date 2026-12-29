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
"""The block spec-decode driver's phases that every block draft shares."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TypeVar, cast

import numpy as np
import numpy.typing as npt
import pytest
from block_step_helpers import (
    BLOCK,
    PER_ROW_B,
    PER_ROW_K,
    PER_ROW_W,
    VOCAB,
    build_block_step,
    logits_with_argmax,
    run_per_row,
    stub_kv_blocks,
)
from cpu_step_session import cpu_session as cpu_session
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import (
    BufferType,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.nn._graph_ops.sampling import AcceptanceSampler, SampledStep
from max.nn._request_pools import PoolRows, RequestPool, RequestRow
from max.nn.kv_cache import MHAKVCacheParams, PagedCacheValues
from max.nn.legacy.identity import Identity
from max.pipelines.lib.config import PipelineConfig
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    extra_output_count,
)
from max.pipelines.speculative import block_driver, spec_adapters
from max.pipelines.speculative.block_driver import (
    Accepted,
    BlockBatch,
    BlockDriver,
    DraftSampler,
    PooledDraftSampler,
    SampledDraftSampler,
    _block_kv_dispatch_metadata,
    block_dispatch_metadata,
    block_mla_dispatch_metadata,
)
from max.pipelines.speculative.config import (
    MAGIC_DRAFT_TOKEN_ID,
    SpeculativeConfig,
)
from max.pipelines.speculative.driver import DraftCache
from max.pipelines.speculative.ragged_token_merger import RaggedTokenMerger
from max.pipelines.speculative.spec_input_types import (
    DRAFT_PROBS,
    WATERMARK_STATE,
    SpecDecodeInputTypeSpec,
)
from max.pipelines.speculative.spec_target import Verified
from max.pipelines.speculative.unified_graph_ops import DraftRowParameters
from max.pipelines.speculative.verify_budget import SCORE_LIMIT
from spec_step_stubs import stub_kv_leaf

_T = TypeVar("_T")
NUM_DRAFTS = BLOCK - 1


def test_block_dispatch_metadata_is_rebuilt_at_block_width() -> None:
    """The rebuilt 4-int buffer keeps the batch size and cache bound, sets
    ``q_max_seq_len`` to the block width, and zeroes ``num_partitions`` so
    the kernel recomputes the split-K count for the draft's own heads.

    The leaf's own buffer carries the verify width, which on a prefill batch
    is the prompt length; an oversized query bound drove the draft's first
    attention layer to NaN.
    """
    with Graph(
        "block_dispatch_metadata",
        input_types=(TensorType(DType.int64, [4], DeviceRef.CPU()),),
    ) as graph:
        (meta,) = graph.inputs
        graph.output(block_dispatch_metadata(meta.tensor, 8))

    compiled = InferenceSession(devices=[CPU()]).load(graph)
    (out,) = compiled.execute(
        Buffer.from_numpy(np.array([3, 129, 5, 4321], dtype=np.int64))
    )
    assert isinstance(out, Buffer)
    np.testing.assert_array_equal(out.to_numpy(), [3, 8, 0, 4321])


def test_block_mla_dispatch_metadata_zeroes_the_decode_view() -> None:
    """A 6-int MLA record keeps its batch size and split-K count, takes the
    block width, and zeroes the decode view, since a draft block never
    splits; a 3-int record keeps its width.
    """
    for width, values, expected in (
        (3, [3, 129, 5], [3, 8, 5]),
        (6, [3, 129, 5, 2, 4, 7], [3, 8, 5, 0, 0, 0]),
    ):
        with Graph(
            f"block_mla_dispatch_metadata_{width}",
            input_types=(TensorType(DType.int64, [width], DeviceRef.CPU()),),
        ) as graph:
            (meta,) = graph.inputs
            graph.output(block_mla_dispatch_metadata(meta.tensor, 8))

        compiled = InferenceSession(devices=[CPU()]).load(graph)
        (out,) = compiled.execute(
            Buffer.from_numpy(np.array(values, dtype=np.int64))
        )
        assert isinstance(out, Buffer)
        np.testing.assert_array_equal(out.to_numpy(), expected)


def test_block_kv_dispatch_metadata_routes_records_by_width() -> None:
    """The router picks the builder from the record's width."""
    for width in (3, 6, 4):
        with Graph(
            f"block_kv_dispatch_metadata_{width}",
            input_types=(TensorType(DType.int64, [width], DeviceRef.CPU()),),
        ) as graph:
            (meta,) = graph.inputs
            out = _block_kv_dispatch_metadata(meta.tensor, 8)
            assert out.shape == [width]
            assert out.dtype == DType.int64
            graph.output(out)


class _AcceptOnlyProposer:
    """A block draft the accept phase never calls into."""

    block_size = BLOCK
    mask_token_id = VOCAB - 1
    samples_from_anchor = False
    supports_zero_draft_rows = False
    draft_cache = DraftCache.OWN

    def materialize(
        self,
        batch: BlockBatch,
        target_hidden: None,
        ctx_kv: list[PagedCacheValues],
    ) -> None:
        raise NotImplementedError

    def embed_block(
        self, batch: BlockBatch, block_ids: TensorValue
    ) -> list[TensorValue]:
        raise NotImplementedError

    def forward_block(
        self,
        batch: BlockBatch,
        embeds: list[TensorValue],
        offsets: list[TensorValue],
        block_kv: list[PagedCacheValues],
        state: object = None,
    ) -> None:
        raise NotImplementedError

    def head(
        self,
        batch: BlockBatch,
        block_hs: None,
        accepted: Accepted,
        sampler: DraftSampler,
        state: object = None,
    ) -> TensorValue:
        raise NotImplementedError


def _unused_verify(batch: object) -> Verified[None]:
    raise NotImplementedError


@pytest.fixture(scope="module", params=[False, True], ids=["default", "amd"])
def accept(request: pytest.FixtureRequest) -> Model:
    """Compiles the driver's greedy accept phase on its own, once per branch.

    Returns ``(num_accepted, next_tokens, commit_lengths)`` for a batch of
    tokens, row offsets, drafts ``[batch, num_steps]`` and target logits
    ``[batch * (num_steps + 1), vocab]``. ``num_steps`` stays symbolic, as
    in the fused graphs, so prefill (zero drafts) and decode run the same
    compiled graph.

    The ``amd`` case builds the AMD gather that drops the prefill select,
    which CI's CPU workers never reach on their own, so both branches have
    to produce the same results here.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(block_driver, "_is_amd_gpu", lambda: request.param)
        return _compile_accept()


def _accept_batch(
    tokens: TensorValue, offsets: TensorValue, drafts: TensorValue
) -> BlockBatch:
    return BlockBatch(
        tokens=tokens,
        input_row_offsets=offsets,
        draft_tokens=drafts,
        kv_collections=[],
        draft_kv_collections=[],
        passthrough_kv={},
        return_n_logits=ops.constant(
            NUM_DRAFTS + 1, DType.int64, device=tokens.device
        ),
        devices=[tokens.device],
        signal_buffers=[],
        ep_inputs=None,
        merged_tokens=tokens,
        merged_offsets=offsets,
        merged_offsets_per_dev=[offsets],
        host_merged_offsets=None,
        data_parallel_splits=None,
        data_parallel_degree=1,
        batch_context_lengths=[],
        vision_embeddings=[],
        vision_scatter_indices=[],
        extra={},
        num_accepted=None,
        block_size=BLOCK,
    )


def _compile_accept() -> Model:
    cpu = DeviceRef.CPU()
    driver: BlockDriver[None, None] = BlockDriver(
        _unused_verify,
        _AcceptOnlyProposer(),
        target_model=Identity(),
        draft_model=Identity(),
        input_spec=SpecDecodeInputTypeSpec(devices=[cpu], distributed=False),
        speculative_config=SpeculativeConfig(
            speculative_method="dflash", num_speculative_tokens=NUM_DRAFTS
        ),
        use_greedy_acceptance=True,
    )
    input_types = [
        TensorType(DType.int64, ["total_seq_len"], cpu),
        TensorType(DType.uint32, ["input_row_offsets_len"], cpu),
        TensorType(DType.int64, ["batch_size", "num_steps"], cpu),
        TensorType(DType.float32, ["total_output_len", VOCAB], cpu),
    ]
    with Graph("block_accept", input_types=input_types) as graph:
        tokens, offsets, drafts, logits = (v.tensor for v in graph.inputs)
        batch = _accept_batch(tokens, offsets, drafts)
        unused = ops.constant(0, DType.float32, device=cpu)
        accepted = driver._accept(
            batch,
            logits,
            seed=ops.constant(0, DType.uint64, device=cpu),
            temperature=unused,
            top_k=ops.constant(1, DType.int64, device=cpu),
            max_k=ops.constant(1, DType.int64, device=cpu),
            top_p=unused,
            min_top_p=unused,
            in_thinking_phase=None,
            token_bitmasks=None,
            draft_probs_full=None,
        )
        graph.output(
            accepted.num_accepted,
            accepted.next_tokens,
            accepted.commit_lengths,
        )
    return InferenceSession(devices=[CPU()]).load(graph)


def _run(
    accept: Model,
    prompt_lens: list[int],
    drafts: npt.NDArray[np.int64],
    target_argmax: list[int],
) -> list[np.ndarray]:
    offsets = np.concatenate([[0], np.cumsum(prompt_lens)]).astype(np.uint32)
    outputs = accept.execute(
        Buffer.from_numpy(np.zeros(int(offsets[-1]), dtype=np.int64)),
        Buffer.from_numpy(offsets),
        Buffer.from_numpy(drafts),
        Buffer.from_numpy(logits_with_argmax(target_argmax)),
    )
    results = []
    for out in outputs:
        assert isinstance(out, Buffer)
        results.append(out.to_numpy().reshape(-1))
    return results


# Lengths whose prefill committed token 0 in serving, two of them through a
# device assert in the draft that consumed it.
_PROMPT_LENS = [121, 200, 137, 282]


def test_prefill_commits_the_target_token_and_accepts_nothing(
    accept: Model,
) -> None:
    """A prefill row commits the target's own next token and reports zero
    accepted, with its whole prompt as the commit length.

    The draft axis is zero-wide at prefill, but the accepted count arriving
    at the committed-token gather could still read the compiled width, which
    indexed past the one-column token table and committed id 0 for every
    prompt. Mach advances each sequence by the reported count, so a nonzero
    count at prefill would also skip tokens.
    """
    target_argmax = [5, 17, 29, 61]
    num_accepted, next_tokens, commit_lengths = _run(
        accept,
        _PROMPT_LENS,
        np.zeros((len(_PROMPT_LENS), 0), dtype=np.int64),
        target_argmax,
    )
    np.testing.assert_array_equal(num_accepted, [0, 0, 0, 0])
    np.testing.assert_array_equal(next_tokens, target_argmax)
    np.testing.assert_array_equal(commit_lengths, _PROMPT_LENS)


def test_decode_counts_the_accepted_prefix(accept: Model) -> None:
    """A decode row commits the accepted drafts plus the target's token at
    the first rejection; an all-placeholder row accepts nothing.

    This keeps a fix for prefill honest: a count pinned to zero everywhere
    would pass the prefill test but fail here.
    """
    # Row 0 drafts only placeholders. Row 1 matches the target at its first
    # two slots and misses at the third.
    row0 = [3, 4, 6, 7]
    row1 = [9, 11, 13, 15]
    drafts = np.array(
        [[MAGIC_DRAFT_TOKEN_ID] * NUM_DRAFTS, [row1[0], row1[1], 2]],
        dtype=np.int64,
    )
    num_accepted, next_tokens, commit_lengths = _run(
        accept, [1, 1], drafts, row0 + row1
    )
    np.testing.assert_array_equal(num_accepted, [0, 2])
    np.testing.assert_array_equal(next_tokens, [row0[0], row1[2]])
    np.testing.assert_array_equal(commit_lengths, [1, 3])


@pytest.mark.parametrize("method", ["dspark", "dflash"])
def test_per_row_verify_needs_the_argmax_proposal(method: str) -> None:
    """A block draft's sampled arm draws its own proposals and keeps their
    distributions; no consumer reads scores there, so the config refuses
    the combination rather than letting the graph build crash on the
    tuple the declaring proposer's head returns."""
    with pytest.raises(ValueError, match="argmax"):
        SpeculativeConfig.model_validate(
            {
                "speculative_method": method,
                "num_speculative_tokens": NUM_DRAFTS,
                "draft_proposal": "sampled",
                "per_row_verify": True,
            }
        )
    argmax = SpeculativeConfig.model_validate(
        {
            "speculative_method": method,
            "num_speculative_tokens": NUM_DRAFTS,
            "per_row_verify": True,
        }
    )
    assert argmax.per_row_verify
    assert argmax.draft_proposal == "argmax"


def test_a_sequential_draft_scores_sampled_proposals() -> None:
    """A sequential drafter keeps each pass's logits, so it can score
    sampled proposals; only a block draft's sampled arm cannot."""
    config = SpeculativeConfig.model_validate(
        {
            "speculative_method": "mtp",
            "num_speculative_tokens": 5,
            "draft_proposal": "sampled",
            "per_row_verify": True,
        }
    )
    assert config.per_row_verify
    assert config.draft_proposal == "sampled"


class _ScoredProposer(_AcceptOnlyProposer):
    confidence_outputs = True


def test_block_driver_rechecks_per_row_acceptance() -> None:
    config = SpeculativeConfig(
        speculative_method="dspark",
        num_speculative_tokens=NUM_DRAFTS,
        synthetic_acceptance_rate=1.0,
    )
    config = config.model_copy(update={"per_row_verify": True})
    with pytest.raises(
        ValueError, match=r"per_row_verify.*synthetic_acceptance_rate"
    ):
        BlockDriver(
            _unused_verify,
            _ScoredProposer(),
            target_model=Identity(),
            draft_model=Identity(),
            input_spec=SpecDecodeInputTypeSpec(
                devices=[DeviceRef.CPU()], distributed=False
            ),
            speculative_config=config,
        )


@pytest.mark.parametrize("method", [None, "eagle", "mtp"])
def test_watermark_requires_a_block_draft(method: str | None) -> None:
    with pytest.raises(ValueError, match="watermark needs a block draft"):
        SpeculativeConfig.model_validate(
            dict(
                speculative_method=method,
                draft_proposal="sampled",
                watermark=True,
            )
        )


def test_watermark_requires_stochastic_acceptance() -> None:
    with pytest.raises(ValueError, match="watermark requires stochastic"):
        SpeculativeConfig(
            speculative_method="dspark",
            draft_proposal="sampled",
            use_greedy_acceptance=True,
            watermark=True,
        )


class _Replica:
    def __init__(self, slots: TensorValue) -> None:
        self.slots = slots
        self.draws: list[TensorValue] = []
        self.intos: list[PoolRows] = []
        self.step: SampledStep | None = None

    def limits(
        self, top_k: TensorValue, drafts: TensorValue
    ) -> tuple[TensorValue, TensorValue]:
        return top_k, ops.equal(drafts, ops.unsqueeze(self.slots, axis=1))

    def emit(self, step: SampledStep) -> TensorValue:
        self.step = step
        return step.next_tokens + self.slots

    def draw(
        self,
        position: int,
        dist: TensorValue,
        token: TensorValue,
        earlier: Sequence[TensorValue],
        seed: TensorValue,
        into: PoolRows,
    ) -> TensorValue:
        assert dist.device == token.device == seed.device == self.slots.device
        assert into.pool.device == self.slots.device
        assert position == len(earlier) == len(self.draws)
        assert all(a is b for a, b in zip(earlier, self.draws, strict=True))
        marked = token + self.slots
        self.draws.append(marked)
        self.intos.append(into)
        return marked


class _Watermark:
    profile = "test"
    custom_extensions = ()
    state = RequestRow(DType.int32, (7,))

    def artifact_dims(self) -> dict[str, int]:
        return {}

    def bind(self, state: Sequence[RequestPool]) -> list[_Replica]:
        assert [int(pool.buffer.shape[1]) for pool in state] == [7]
        return [
            _Replica(
                ops.gather(pool.buffer[:, 0], pool.rows, axis=0).cast(
                    DType.int64
                )
            )
            for pool in state
        ]


@pytest.mark.parametrize(
    "synthetic_rate", [None, 0.5], ids=["greedy", "synthetic"]
)
def test_verdict_cannot_drop_a_watermark(synthetic_rate: float | None) -> None:
    sampler = AcceptanceSampler(
        use_stochastic=synthetic_rate is not None,
        synthetic_acceptance_rate=synthetic_rate,
        draft_proposal="sampled",
        vocab_size=VOCAB,
    )
    with Graph("unsupported_watermark") as graph:
        unused = ops.constant(0, DType.int64, DeviceRef.CPU())
        with pytest.raises(ValueError, match="watermark requires stochastic"):
            sampler(unused, unused, watermark=_Replica(unused))
        graph.output()


def test_watermarked_block_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    """Builds the adapter's sampled verdict with symbolic GPU inputs."""
    profile = _Watermark()
    adapter = spec_adapters.TargetAdapter(
        verify=lambda *_: _unused_verify,
        by_method={
            "dspark": spec_adapters.TargetAdapter(
                verify=lambda *_: _unused_verify, watermark=profile
            )
        },
    )
    monkeypatch.setattr(spec_adapters, "_target_adapter", lambda _: adapter)
    arch = "LlamaForCausalLM_ModuleV3"
    assert spec_adapters.watermark(arch, "eagle") is None
    watermark = spec_adapters.watermark(arch, "dspark")
    assert watermark is profile
    device = DeviceRef.GPU(0)
    driver: BlockDriver[None, None] = BlockDriver(
        _unused_verify,
        _AcceptOnlyProposer(),
        target_model=Identity(),
        draft_model=Identity(),
        input_spec=SpecDecodeInputTypeSpec(
            devices=[device], distributed=False, request_pools={}
        ),
        speculative_config=SpeculativeConfig(
            speculative_method="dspark",
            num_speculative_tokens=NUM_DRAFTS,
            draft_proposal="sampled",
            watermark=True,
        ),
        vocab_size=VOCAB,
        watermark=watermark,
    )
    kv = MHAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=64,
        num_layers=2,
        devices=[device],
        n_kv_heads=8,
    )
    logits = TensorType(
        DType.float32, ["total_output_len", "vocab_size"], device
    )
    with Graph(
        "watermarked_block", input_types=(*driver.input_types(kv), logits)
    ) as graph:
        inputs = driver.decode_inputs(graph.inputs[:-1], kv)
        assert inputs.draft_probs_full is None
        state = driver._request_pools(WATERMARK_STATE)
        pools = driver._request_pools(DRAFT_PROBS)
        assert state is not None and pools is not None
        replicas = profile.bind(state)
        assert len(replicas) == 1
        accepted = driver._accept(
            _accept_batch(
                inputs.tokens, inputs.input_row_offsets, inputs.draft_tokens
            ),
            graph.inputs[-1].tensor,
            seed=inputs.seed,
            temperature=inputs.temperature,
            top_k=inputs.top_k,
            max_k=inputs.max_k,
            top_p=inputs.top_p,
            min_top_p=inputs.min_top_p,
            in_thinking_phase=None,
            token_bitmasks=None,
            draft_probs_full=pools[0],
            watermarks=replicas,
        )
        step = replicas[0].step
        assert step is not None
        assert step.verified.type == TensorType(
            DType.int32, ["batch_size"], device
        )
        assert step.target.type == TensorType(
            DType.float32, ["batch_size", "num_steps", VOCAB], device
        )
        # The verdict reads each proposal where the engine's pool keeps it.
        assert isinstance(step.proposal, PoolRows)
        assert step.proposal.pool is pools[0].buffer
        assert step.proposal.rows.type == TensorType(
            DType.int64, ["batch_size", "num_steps"], device
        )
        assert step.fallback.type == inputs.draft_tokens.type
        assert step.bonus.type == TensorType(
            DType.float32, ["batch_size", "vocab_size"], device
        )
        assert accepted.next_tokens.type == step.next_tokens.type
        graph.output(accepted.num_accepted, accepted.next_tokens)


def _draft_row(device: DeviceRef) -> tuple[DraftRowParameters, RequestPool]:
    """One row's sampling parameters, and the pool its proposals go to."""

    def one(value: float, dtype: DType) -> TensorValue:
        return ops.constant(value, dtype, device).broadcast_to([1])

    parameters = DraftRowParameters(
        seed=one(0, DType.uint64),
        temperature=one(1.0, DType.float32),
        top_k=one(1, DType.int64),
        top_p=one(1.0, DType.float32),
    )
    buffer = ops.buffer_create(
        BufferType(DType.float32, [2, NUM_DRAFTS, VOCAB], device)
    )
    return parameters, RequestPool(buffer, one(0, DType.int64))


def test_a_draw_at_a_position_fills_its_pool_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A head that draws position by position draws into each position's entry
    of the pool row. One that scores a shortlist stores its distribution there
    over the whole vocabulary."""
    device = DeviceRef.GPU(0)
    drawn_into: list[int] = []
    entry = RequestPool.entry

    def recorded(pool: RequestPool, index: int) -> PoolRows:
        drawn_into.append(index)
        return entry(pool, index)

    monkeypatch.setattr(RequestPool, "entry", recorded)
    with Graph("pooled_positions") as graph:
        parameters, pool = _draft_row(device)
        sampler = PooledDraftSampler(
            parameters, vocab_size=VOCAB, pools=[pool], rows=1
        )
        zero = ops.constant(0.0, DType.float32, device)
        shortlist = ops.constant(0, DType.int64, device).broadcast_to([1, 2])
        graph.output(
            sampler.sample_next(zero.broadcast_to([1, VOCAB]), 0),
            sampler.sample_next(
                zero.broadcast_to([1, 2]), 1, token_ids=shortlist
            ),
        )
        ir = str(graph)
    assert drawn_into == [0, 1]
    assert ir.count("sampler.fused_token_sampling_into_pool") == 1
    assert ir.count("state_space_copy_rows") == 1


@pytest.mark.parametrize("by_position", [False, True])
def test_watermarked_drafts_split_by_replica(by_position: bool) -> None:
    devices = [DeviceRef.GPU(0), DeviceRef.GPU(1)]
    with Graph("watermarked_drafts") as graph:
        rows = [_draft_row(device) for device in devices]
        subsets = [parameters for parameters, _ in rows]
        pools = [pool for _, pool in rows]
        replicas = [_Replica(params.top_k) for params in subsets]
        sampler = PooledDraftSampler(
            subsets[0],
            vocab_size=VOCAB,
            pools=pools,
            watermarks=replicas,
            rows=1,
        )
        logits = [
            ops.constant(0.0, DType.float32, device).broadcast_to(
                [1, NUM_DRAFTS, VOCAB]
            )
            for device in devices
        ]
        with pytest.raises(ValueError, match="split_placed"):
            sampler.sample_all(logits[0])
        local = sampler.split_placed(subsets, [1, 1])
        shortlist = ops.constant(0, DType.int64, devices[0])
        with pytest.raises(ValueError, match="score the whole vocabulary"):
            local[0].sample_next(
                logits[0][:, 0],
                0,
                token_ids=shortlist.broadcast_to([1, VOCAB]),
            )
        outputs: list[TensorValue] = []
        for head, values, replica, pool in zip(
            local, logits, replicas, pools, strict=True
        ):
            if by_position:
                outputs += [
                    head.sample_next(values[:, i], i) for i in range(NUM_DRAFTS)
                ]
            else:
                outputs.append(head.sample_all(values))
            assert len(replica.draws) == NUM_DRAFTS
            # Each draw's proposal goes to its replica's pool.
            assert all(into.pool is pool.buffer for into in replica.intos)
        graph.output(*outputs)


def test_block_driver_rechecks_watermark_acceptance() -> None:
    config = SpeculativeConfig(
        speculative_method="dspark",
        num_speculative_tokens=NUM_DRAFTS,
        draft_proposal="sampled",
        watermark=True,
    ).model_copy(update={"synthetic_acceptance_rate": 1.0})
    with pytest.raises(
        ValueError, match=r"watermark.*synthetic_acceptance_rate"
    ):
        BlockDriver(
            _unused_verify,
            _AcceptOnlyProposer(),
            target_model=Identity(),
            draft_model=Identity(),
            input_spec=SpecDecodeInputTypeSpec(
                devices=[DeviceRef.CPU()], distributed=False
            ),
            speculative_config=config,
            vocab_size=VOCAB,
        )


def test_block_driver_rechecks_the_block_draft_argmax_rule() -> None:
    """A copied config skips the construction validators, so the driver's
    recheck must refuse a block draft whose sampled arm cannot feed the
    per-row verify, rather than building a graph that emits neither
    scores nor verify lengths."""
    config = SpeculativeConfig(
        speculative_method="dspark",
        num_speculative_tokens=NUM_DRAFTS,
        draft_proposal="sampled",
    )
    config = config.model_copy(update={"per_row_verify": True})
    with pytest.raises(ValueError, match="argmax"):
        BlockDriver(
            _unused_verify,
            _ScoredProposer(),
            target_model=Identity(),
            draft_model=Identity(),
            input_spec=SpecDecodeInputTypeSpec(
                devices=[DeviceRef.CPU()], distributed=False
            ),
            speculative_config=config,
            vocab_size=VOCAB,
        )


def test_the_block_driver_declares_K_when_it_takes_the_default() -> None:
    """A driver built without the draft count resolves the default before
    it builds the spec, so the per-row verify inputs carry the block's
    own width."""

    driver: BlockDriver[None, None] = BlockDriver(
        _unused_verify,
        _ScoredProposer(),
        target_model=Identity(),
        draft_model=Identity(),
        input_spec=SpecDecodeInputTypeSpec(
            devices=[DeviceRef.CPU()], distributed=False
        ),
        speculative_config=SpeculativeConfig(
            speculative_method="dflash",
            per_row_verify=True,
        ),
        use_greedy_acceptance=True,
    )
    assert driver.input_spec.num_draft_positions == NUM_DRAFTS
    assert driver.input_spec.include_per_row_verify


def test_per_row_verify_needs_a_proposer_that_declares_scores() -> None:
    """A per-row graph emits scores beside the drafts, so a proposer that
    declares no ``confidence_outputs`` would mislabel the outputs; the
    constructor refuses it before the graph builds."""
    with pytest.raises(ValueError, match="confidence_outputs"):
        BlockDriver(
            _unused_verify,
            _AcceptOnlyProposer(),
            target_model=Identity(),
            draft_model=Identity(),
            input_spec=SpecDecodeInputTypeSpec(
                devices=[DeviceRef.CPU()], distributed=False
            ),
            speculative_config=SpeculativeConfig(
                speculative_method="dflash",
                per_row_verify=True,
            ),
            use_greedy_acceptance=True,
        )


def _draw_drafts(
    batch: object, sampler: object, fallback: _T
) -> TensorValue | _T:
    """Draws every draft position through a sampled sampler, else falls back.

    The sampled arm reads the sampler's distributions after the head returns,
    so a stub head must really draw from it.
    """
    if not isinstance(sampler, SampledDraftSampler):
        return fallback
    assert isinstance(batch, BlockBatch)
    logits = ops.broadcast_to(
        ops.constant(0.0, DType.float32, DeviceRef.CPU()),
        [batch.num_draft_seqs, VOCAB],
    )
    return ops.stack(
        [sampler.sample_next(logits, i) for i in range(NUM_DRAFTS)], axis=1
    )


class _HeadStubProposer:
    """A block draft whose head returns what the test hands it.

    The driver reads the ``confidence_outputs`` declaration with
    ``getattr`` (the protocol's documented option), so the default variant
    leaves the attribute absent, exactly like every proposer that emits
    drafts alone.
    """

    block_size = BLOCK
    mask_token_id = VOCAB - 1
    samples_from_anchor = False
    supports_zero_draft_rows = False

    def __init__(
        self,
        head_return: object,
        *,
        declared: bool = False,
        state: object = None,
        seen: list[object] | None = None,
    ) -> None:
        self._head_return = head_return
        self._state = state
        self.seen = [] if seen is None else seen
        if declared:
            self.confidence_outputs = True

    def materialize(self, *_args: object) -> object:
        return self._state

    def embed_block(self, *_args: object) -> list[TensorValue]:
        return []

    def forward_block(
        self,
        batch: object,
        embeds: object,
        offsets: object,
        block_kv: object,
        state: object = None,
    ) -> TensorValue:
        self.seen.append(state)
        # The head stub ignores its inputs, so any graph value serves as
        # the block's hidden states.
        return ops.constant(
            np.zeros((1, BLOCK), dtype=np.float32),
            DType.float32,
            DeviceRef.CPU(),
        )

    def head(
        self,
        batch: object,
        block_hs: object,
        accepted: object,
        sampler: object,
        state: object = None,
    ) -> object:
        self.seen.append(state)
        return _draw_drafts(batch, sampler, self._head_return)


class _StatelessProposer:
    """The old call shape: ``forward_block`` and ``head`` take no state.

    A driver that passed the state anyway would raise a ``TypeError``.
    """

    block_size = BLOCK
    mask_token_id = VOCAB - 1
    samples_from_anchor = False
    supports_zero_draft_rows = False

    def __init__(self, drafts: TensorValue, calls: list[object]) -> None:
        self._drafts = drafts
        self.calls = calls

    def materialize(self, *_args: object) -> None:
        return None

    def embed_block(self, *_args: object) -> list[TensorValue]:
        return []

    def forward_block(
        self,
        batch: object,
        embeds: object,
        offsets: object,
        block_kv: object,
    ) -> TensorValue:
        self.calls.append("forward_block")
        return ops.constant(
            np.zeros((1, BLOCK), dtype=np.float32),
            DType.float32,
            DeviceRef.CPU(),
        )

    def head(
        self,
        batch: object,
        block_hs: object,
        accepted: object,
        sampler: object,
    ) -> TensorValue:
        self.calls.append("head")
        return _draw_drafts(batch, sampler, self._drafts)


@dataclass(frozen=True)
class _Cache:
    """A stand-in per-device cache: its owner and its cache length."""

    owner: str
    cache_lengths: int


class _TargetCacheProposer:
    draft_cache = DraftCache.TARGET


class _UnmarkedProposer:
    """A proposer that declares no ``draft_cache``."""


@pytest.mark.parametrize(
    "proposer, owner",
    [(_TargetCacheProposer(), "target"), (_UnmarkedProposer(), "draft")],
)
def test_block_caches_follow_the_proposers_cache_owner(
    proposer: object, owner: str
) -> None:
    """A draft that reads the target's cache gets the target's collections;
    a proposer that declares nothing keeps the draft's own. The context
    cache sits at the pre-iteration length, the block cache past the commit."""
    driver: BlockDriver[None, None] = BlockDriver.__new__(BlockDriver)
    vars(driver).update(_proposer=proposer)
    batch = SimpleNamespace(
        kv_collections=[_Cache("target", 0)],
        draft_kv_collections=[_Cache("draft", 0)],
        signal_buffers=[],
        n_devs=1,
        data_parallel_degree=1,
    )
    caches = driver._block_caches(
        cast("BlockBatch", batch),
        cast("list[TensorValue]", [10]),
        cast("TensorValue", 3),
    )
    assert caches.ctx == [_Cache(owner, 10)]
    assert caches.block == [_Cache(owner, 13)]


def _scored_driver(
    proposer: _HeadStubProposer | _StatelessProposer,
    lengths: TensorValue,
    *,
    sampled: bool = False,
) -> BlockDriver[None, None]:
    """A driver whose phases before the greedy arm run for real.

    The accept's values must carry the batch's symbolic row count: a
    ``[1]``-row constant would break a concat the real graph never
    sees (its accept returns one row per request).
    """
    cpu = DeviceRef.CPU()
    zeros = lengths * 0
    driver: BlockDriver[None, None] = BlockDriver.__new__(BlockDriver)
    vars(driver).update(
        _proposer=proposer,
        _verify=lambda batch: Verified(
            logits=zeros.cast(DType.float32),
            hidden=None,
        ),
        _accept=lambda batch, logits, **_: Accepted(
            num_accepted=ops.cast(zeros, DType.int32),
            next_tokens=zeros,
            commit_lengths=ops.cast(zeros, DType.uint32),
            is_prefill=ops.cast(zeros, DType.bool),
        ),
        _bitmask_side_stream=False,
        _skips_draft_rows=False,
        _watermark=None,
        _sampled=sampled,
        _replica_verify=False,
        _replica_probs=False,
        _ctx_at_draft_cache_length=False,
        block_size=BLOCK,
        merger=RaggedTokenMerger(cpu),
        num_speculative_tokens=NUM_DRAFTS,
        _vocab_size=VOCAB if sampled else None,
        data_parallel_degree=1,
        devices=[cpu],
        _input_spec=SpecDecodeInputTypeSpec(devices=[cpu], distributed=False),
    )
    return driver


def _run_head(
    head_return: object,
    *,
    declared: bool,
    state: object = None,
    seen: list[object] | None = None,
    stateless: bool = False,
    sampled: bool = False,
) -> tuple[TensorValue, ...]:
    """Runs the driver's greedy arm over a stubbed step and returns its
    outputs, with the head's values built inside the same graph."""
    cpu = DeviceRef.CPU()
    with Graph(
        "block_head",
        input_types=[TensorType(DType.int64, ["batch_size"], cpu)],
    ) as graph:
        lengths = graph.inputs[0].tensor
        leaf = stub_kv_leaf(lengths, stub_kv_blocks(cpu), cpu)
        tokens = ops.constant(np.zeros((1,), dtype=np.int64), DType.int64, cpu)
        offsets = ops.constant(
            np.array([0, 1], dtype=np.uint32), DType.uint32, cpu
        )
        draft_tokens = ops.constant(0, DType.int64, cpu).broadcast_to(
            ["batch_size", 1]
        )
        proposer: _HeadStubProposer | _StatelessProposer
        if stateless:
            proposer = _StatelessProposer(
                ops.constant(
                    np.zeros((1, NUM_DRAFTS), dtype=np.int64), DType.int64, cpu
                ),
                [] if seen is None else seen,
            )
        elif isinstance(head_return, tuple):
            values = tuple(
                ops.constant(
                    np.zeros((1, NUM_DRAFTS), dtype=np.float32),
                    DType.float32,
                    cpu,
                )
                for _ in head_return
            )
            proposer = _HeadStubProposer(
                values, declared=declared, state=state, seen=seen
            )
        else:
            drafts = ops.constant(
                np.zeros((1, NUM_DRAFTS), dtype=np.int64), DType.int64, cpu
            )
            proposer = _HeadStubProposer(
                drafts, declared=declared, state=state, seen=seen
            )
        one = ops.constant(1, DType.int64, cpu)
        one_float = ops.constant(1.0, DType.float32, cpu)
        if sampled:
            # The sampled arm reads one parameter per request.
            rows = ["batch_size"]
            seed = ops.constant(0, DType.uint64, cpu).broadcast_to(rows)
            temperature = ops.constant(1.0, DType.float32, cpu).broadcast_to(
                rows
            )
            top_k = ops.constant(1, DType.int64, cpu).broadcast_to(rows)
            top_p = ops.constant(1.0, DType.float32, cpu).broadcast_to(rows)
        else:
            seed = ops.constant(0, DType.uint64, cpu)
            temperature = ops.constant(0.0, DType.float32, cpu)
            top_k, top_p = one, one_float
        return _scored_driver(proposer, lengths, sampled=sampled)._run(
            tokens,
            offsets,
            draft_tokens,
            kv_collections=[leaf],
            draft_kv_collections=[leaf],
            passthrough_kv={},
            return_n_logits=one,
            seed=seed,
            temperature=temperature,
            top_k=top_k,
            max_k=one,
            top_p=top_p,
            min_top_p=one_float,
            draft_probs_full=(
                ops.constant(0.0, DType.float32, cpu).broadcast_to(
                    ["batch_size", NUM_DRAFTS, VOCAB]
                )
                if sampled
                else None
            ),
        )


def test_the_greedy_arm_returns_three_outputs_when_no_proposer_declares_confidence_outputs() -> (
    None
):
    """A proposer that declares nothing returns three outputs: the head's
    drafts are the third output, and nothing else is appended."""
    outputs = _run_head("drafts", declared=False)
    assert len(outputs) == 3
    assert outputs[2].type == TensorType(
        DType.int32, [1, NUM_DRAFTS], device=DeviceRef.CPU()
    )


def test_the_greedy_arm_unpacks_the_declared_score_outputs() -> None:
    """A declaring proposer's head returns its drafts beside the scores;
    the driver unpacks each beside the drafts, so the graph's outputs
    line up with the score contract."""
    scored = _run_head(("drafts", "scores"), declared=True)
    assert len(scored) == 4
    # The driver returns the drafts as int32, whatever the stub head drafted.
    assert scored[2].type == TensorType(
        DType.int32, [1, NUM_DRAFTS], device=DeviceRef.CPU()
    )
    assert scored[3].type == TensorType(
        DType.float32, [1, NUM_DRAFTS], device=DeviceRef.CPU()
    )


def test_the_driver_threads_the_block_state_to_both_steps() -> None:
    """A proposer whose ``materialize`` returns a state gets that same
    object in ``forward_block`` and in ``head``; a proposer that returns
    ``None`` gets no state argument, as the old call shape did."""
    state = object()
    seen: list[object] = []
    _run_head("drafts", declared=False, state=state, seen=seen)
    assert seen == [state, state]
    old_seen: list[object] = []
    _run_head("drafts", declared=False, seen=old_seen)
    assert old_seen == [None, None]
    # An old-shape proposer's methods take no state parameter, so the
    # driver must not pass one: a passed state would raise a TypeError.
    stateless_calls: list[object] = []
    _run_head("drafts", declared=False, seen=stateless_calls, stateless=True)
    assert stateless_calls == ["forward_block", "head"]


def _cpu_draw(
    logits: TensorValue,
    *,
    seed: TensorValue,
    temperature: TensorValue,
    top_k: TensorValue,
    top_p: TensorValue,
    into: PoolRows | None = None,
) -> tuple[TensorValue, TensorValue]:
    """Stands in for the GPU-only fused draw, which cannot stage on CPU."""
    assert into is None, "the stand-in draws no proposals into a pool"
    dist = ops.softmax(logits.cast(DType.float32))
    return ops.squeeze(ops.argmax(dist, axis=-1), -1), dist


def test_the_sampled_arm_threads_the_block_state_to_the_head() -> None:
    """The sampled arm builds its own sampler and still hands the head the
    block state; an old-shape proposer gets none, so the call cannot raise a
    ``TypeError``."""
    state = object()
    seen: list[object] = []
    stateless_calls: list[object] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(SampledDraftSampler, "_draw", staticmethod(_cpu_draw))
        outputs = _run_head(
            "drafts", declared=False, state=state, seen=seen, sampled=True
        )
        _run_head(
            "drafts",
            declared=False,
            seen=stateless_calls,
            stateless=True,
            sampled=True,
        )
    assert seen == [state, state]
    # Drafts, then the distributions the draws came from.
    assert outputs[3].dtype == DType.float32
    assert [int(d) for d in outputs[3].shape[1:]] == [NUM_DRAFTS, VOCAB]
    assert stateless_calls == ["forward_block", "head"]


def test_pad_skipped_rows_fills_float_scores_with_zero(
    session: InferenceSession,
) -> None:
    """A row with no real proposal carries score 0, not the magic draft id
    that pads proposals: the fill is the score contract's pad value, and
    a float output must never see the int fill."""
    cpu = DeviceRef.CPU()
    input_types = [
        TensorType(DType.float32, ["draft_seqs", NUM_DRAFTS], cpu),
        TensorType(DType.int32, ["num_draft_slots"], cpu),
        TensorType(DType.float32, ["batch_size"], cpu),
    ]
    with Graph("pad_scores", input_types=input_types) as graph:
        drafted, slot_ids, _batch_bind = (v.tensor for v in graph.inputs)
        batch = BlockBatch(
            tokens=ops.constant(
                np.zeros((1,), dtype=np.int64), DType.int64, cpu
            ),
            input_row_offsets=ops.constant(
                np.array([0, 1], dtype=np.uint32), DType.uint32, cpu
            ),
            draft_tokens=ops.constant(0, DType.int64, cpu).broadcast_to(
                ["batch_size", 1]
            ),
            kv_collections=[],
            draft_kv_collections=[],
            passthrough_kv={},
            return_n_logits=ops.constant(1, DType.int64, cpu),
            devices=[cpu],
            signal_buffers=[],
            ep_inputs=None,
            merged_tokens=ops.constant(
                np.zeros((1,), dtype=np.int64), DType.int64, cpu
            ),
            merged_offsets=ops.constant(
                np.array([0, 1], dtype=np.uint32), DType.uint32, cpu
            ),
            merged_offsets_per_dev=[],
            host_merged_offsets=None,
            data_parallel_splits=None,
            data_parallel_degree=1,
            batch_context_lengths=[],
            vision_embeddings=[],
            vision_scatter_indices=[],
            extra={},
            num_accepted=None,
            draft_slot_ids=slot_ids,
            draft_block_offsets=None,
            block_size=BLOCK,
        )
        driver: BlockDriver[None, None] = BlockDriver.__new__(BlockDriver)
        graph.output(driver._pad_skipped_rows(batch, drafted, fill=0))

    compiled = session.load(graph)
    (out,) = compiled.execute(
        Buffer.from_numpy(np.array([[7.0, 8.0, 9.0]], dtype=np.float32)),
        Buffer.from_numpy(np.arange(BLOCK, dtype=np.int32)),
        Buffer.from_numpy(np.zeros(2, dtype=np.float32)),
    )
    assert isinstance(out, Buffer)
    np.testing.assert_array_equal(
        out.to_numpy(), [[7.0, 8.0, 9.0], [0.0, 0.0, 0.0]]
    )


@pytest.fixture(scope="module")
def per_row_step(session: InferenceSession) -> Model:
    return build_block_step(session, per_row=True)


def _reference_lengths(
    scores: npt.NDArray[np.float32],
    coeffs: npt.NDArray[np.float32],
    width: int,
) -> npt.NDArray[np.int32]:
    """The selection's reference: survival, then the top-T kept mask."""
    wide = scores.astype(np.float64)
    wide = np.clip(wide, -SCORE_LIMIT, SCORE_LIMIT)
    logits = wide * coeffs[0] + coeffs[1:].astype(np.float64)
    survival = np.cumprod(1.0 / (1.0 + np.exp(-logits)), axis=1)
    batch, positions = survival.shape
    flat = survival.reshape(-1)
    order = np.lexsort(
        (
            np.arange(batch * positions) // positions,
            np.arange(batch * positions) % positions,
            -flat,
        )
    )
    kept = np.zeros(batch * positions, dtype=bool)
    kept[order[: min(batch * width, batch * positions)]] = True
    return kept.reshape(batch, positions).sum(axis=1).astype(np.int32)


def test_per_row_selection_packs_each_rows_prefix(per_row_step: Model) -> None:
    """The output verify lengths match the reference selection and sum to
    the fixed total; the merged tokens hold exactly each row's prefix."""
    rng = np.random.default_rng(11)
    prompt_lens = [1, 1, 1]
    drafts = rng.integers(200, 300, size=(PER_ROW_B, PER_ROW_K)).astype(
        np.int64
    )
    # Row 0's scores outrank every other entry, so it keeps the first
    # slots of the budget.
    scores = np.full((PER_ROW_B, PER_ROW_K), -5.0, dtype=np.float32)
    scores[0] = 5.0
    coeffs = np.array([1.0] + [0.0] * PER_ROW_K, dtype=np.float32)
    merged_len = sum(prompt_lens) + PER_ROW_B * PER_ROW_W
    _accepted, _next, merged, lengths, _, _ = run_per_row(
        per_row_step,
        prompt_lens,
        drafts,
        scores,
        coeffs,
        np.zeros(PER_ROW_B, dtype=np.int64),
        merged_len,
    )
    expected = _reference_lengths(scores, coeffs, PER_ROW_W)
    np.testing.assert_array_equal(lengths, expected)
    assert lengths.sum() == PER_ROW_B * PER_ROW_W
    # The merged window holds each prompt followed by exactly its row's
    # kept prefix.
    tokens = np.arange(sum(prompt_lens), dtype=np.int64) + 100
    want = np.concatenate(
        [
            np.concatenate([tokens[i : i + 1], drafts[i, : expected[i]]])
            for i in range(PER_ROW_B)
        ]
    )
    np.testing.assert_array_equal(merged, want)


def test_per_row_selection_budgets_each_replica_by_its_splits(
    session: InferenceSession,
) -> None:
    """Checks that each replica spends its own verify budget."""
    model = build_block_step(session, per_row=True, splits=True)
    prompt_lens = [1, 1, 1]
    drafts = np.tile(np.array([[7, 11, 13, 15]], dtype=np.int64), (3, 1))
    # A whole-batch budget would give row 0 a slot owned by replica 1.
    scores = np.array(
        [
            [5.0, 5.0, 5.0, 5.0],
            [-5.0, -5.0, -5.0, -5.0],
            [0.0, -5.0, -5.0, -5.0],
        ],
        dtype=np.float32,
    )
    coeffs = np.array([1.0] + [0.0] * PER_ROW_K, dtype=np.float32)
    merged_len = sum(prompt_lens) + 3 * 1
    _accepted, _next, merged, lengths, _, _ = run_per_row(
        model,
        prompt_lens,
        drafts,
        scores,
        coeffs,
        np.zeros(3, dtype=np.int64),
        merged_len,
        splits=np.array([0, 2, 3], dtype=np.int64),
    )
    np.testing.assert_array_equal(lengths, [2, 0, 1])
    tokens = np.arange(sum(prompt_lens), dtype=np.int64) + 100
    want = np.concatenate(
        [
            np.concatenate([tokens[i : i + 1], drafts[i, :length]])
            for i, length in enumerate((2, 0, 1))
        ]
    )
    np.testing.assert_array_equal(merged, want)


def test_per_row_accept_stops_at_the_verified_prefix(
    per_row_step: Model,
) -> None:
    """A row whose drafts all match accepts exactly its k_r, not K; a k_r = 0
    row accepts nothing and still commits its bonus token."""
    prompt_lens = [1, 1]
    drafts = np.tile(np.array([[7, 11, 13, 15]], dtype=np.int64), (2, 1))
    # The budget is two slots (w = 1 over two rows): row 0's top two
    # survivals take both, row 1 keeps none.
    scores = np.array(
        [[5.0, 5.0, -5.0, -5.0], [-5.0, -5.0, -5.0, -5.0]],
        dtype=np.float32,
    )
    coeffs = np.array([1.0] + [0.0] * PER_ROW_K, dtype=np.float32)
    # Every draft position's target argmax matches the draft, so the
    # verdict alone would accept all four.
    argmax = np.tile(drafts[0], PER_ROW_K + 1).astype(np.int64)
    merged_len = sum(prompt_lens) + 2 * 1
    num_accepted, next_tokens, _drafts, lengths, commit_lengths, _ = (
        run_per_row(
            per_row_step,
            prompt_lens,
            drafts,
            scores,
            coeffs,
            argmax,
            merged_len,
        )
    )
    np.testing.assert_array_equal(lengths, [2, 0])
    np.testing.assert_array_equal(num_accepted, [2, 0])
    np.testing.assert_array_equal(commit_lengths, [3, 1])
    # Row 0 commits the recovery at its first unverified position; row 1
    # commits the target's own next token at position 0.
    np.testing.assert_array_equal(next_tokens, [13, 11])


def test_a_zero_width_per_row_step_verifies_nothing(
    per_row_step: Model,
) -> None:
    """A w = 0 step gives every row k_r = 0: the merged window is the
    prompt tokens alone and every row commits its bonus token."""
    prompt_lens = [1, 2]
    drafts = np.tile(np.array([[7, 11, 13, 15]], dtype=np.int64), (2, 1))
    scores = np.zeros((2, PER_ROW_K), dtype=np.float32)
    coeffs = np.array([1.0] + [0.0] * PER_ROW_K, dtype=np.float32)
    argmax = np.array([3, 5], dtype=np.int64)
    num_accepted, next_tokens, merged, lengths, commit_lengths, is_prefill = (
        run_per_row(
            per_row_step,
            prompt_lens,
            drafts,
            scores,
            coeffs,
            argmax,
            sum(prompt_lens),
        )
    )
    np.testing.assert_array_equal(lengths, [0, 0])
    np.testing.assert_array_equal(num_accepted, [0, 0])
    np.testing.assert_array_equal(next_tokens, [3, 5])
    np.testing.assert_array_equal(is_prefill, [True, True])
    np.testing.assert_array_equal(commit_lengths, prompt_lens)
    np.testing.assert_array_equal(merged, [100, 101, 102])


def test_a_row_with_no_proposal_takes_no_verify_slot(
    per_row_step: Model,
) -> None:
    """An all-MAGIC row's padded scores must not take real rows' slots.

    The engine pads a row that carried no proposal with zero scores, whose
    survival would outrank real rows' low-survival drafts and steal their
    verify slots; the selection must rank it last instead.
    """
    prompt_lens = [1, 1, 1]
    drafts = np.tile(np.array([[9, 11, 13, 15]], dtype=np.int64), (3, 1))
    drafts[0] = MAGIC_DRAFT_TOKEN_ID
    # Row 0's zero padding is what the engine feeds a proposal-less row;
    # the real rows' drafts score low enough that the padding would win.
    scores = np.full((3, PER_ROW_K), -5.0, dtype=np.float32)
    scores[0] = 0.0
    coeffs = np.array([1.0] + [0.0] * PER_ROW_K, dtype=np.float32)
    num_accepted, _next, _commit, lengths, _, _ = run_per_row(
        per_row_step,
        prompt_lens,
        drafts,
        scores,
        coeffs,
        np.zeros(3, dtype=np.int64),
        sum(prompt_lens) + 3 * 2,
    )
    # The MAGIC row verifies nothing and holds no share, so the real
    # rows split the live budget.
    np.testing.assert_array_equal(lengths, [0, 2, 2])
    np.testing.assert_array_equal(num_accepted, [0, 0, 0])


def test_a_no_proposal_row_adds_no_budget_share(
    per_row_step: Model,
) -> None:
    """The budget is live rows x width, so a no-proposal row's share is
    gone and a live row may exceed the width."""
    prompt_lens = [1, 1, 1, 1]
    drafts = np.tile(np.array([[7, 11, 13, 15]], dtype=np.int64), (4, 1))
    drafts[1] = MAGIC_DRAFT_TOKEN_ID
    # Row 0 outranks the other live rows, so it takes four slots.
    scores = np.array(
        [
            [5.0, 5.0, 5.0, 5.0],
            [0.0, 0.0, 0.0, 0.0],
            [-5.0, -5.0, -5.0, -5.0],
            [-5.0, -5.0, -5.0, -5.0],
        ],
        dtype=np.float32,
    )
    coeffs = np.array([1.0] + [0.0] * PER_ROW_K, dtype=np.float32)
    merged_len = sum(prompt_lens) + 4 * 2
    _accepted, _next, _merged, lengths, _commit, _prefill = run_per_row(
        per_row_step,
        prompt_lens,
        drafts,
        scores,
        coeffs,
        np.zeros(4, dtype=np.int64),
        merged_len,
    )
    # Three live rows x width 2: the no-proposal row holds no share.
    assert lengths.sum() == 6
    np.testing.assert_array_equal(lengths, [4, 0, 1, 1])


def test_an_all_magic_row_never_ties_a_real_row(per_row_step: Model) -> None:
    """An all-MAGIC row must not take a real row's slot even when the
    real row's survival underflows to exactly zero.

    The floor sits strictly below every real survival, so the earlier
    MAGIC row loses the (position, row) tie break to the later real row.
    """
    prompt_lens = [1, 1]
    drafts = np.tile(np.array([[9, 11, 13, 15]], dtype=np.int64), (2, 1))
    drafts[0] = MAGIC_DRAFT_TOKEN_ID
    # Slope 1 with intercepts far below the sigmoid's float32 range and
    # scores at the lower bound: every real survival underflows to 0.0.
    scores = np.full((2, PER_ROW_K), -SCORE_LIMIT, dtype=np.float32)
    coeffs = np.array([1.0] + [-200.0] * PER_ROW_K, dtype=np.float32)
    num_accepted, _next, _commit, lengths, _, _ = run_per_row(
        per_row_step,
        prompt_lens,
        drafts,
        scores,
        coeffs,
        np.zeros(2, dtype=np.int64),
        sum(prompt_lens) + 2 * 1,
    )
    # The live row's zero survival still beats the MAGIC row's floor, so
    # it takes the whole live budget of one slot.
    np.testing.assert_array_equal(lengths, [0, 1])
    np.testing.assert_array_equal(num_accepted, [0, 0])


@pytest.fixture(scope="module")
def exposed_steps(session: InferenceSession) -> tuple[Model, Model]:
    """The per-row and fixed-width steps, returning what the verify reads."""
    return (
        build_block_step(session, per_row=True, expose_verify=True),
        build_block_step(session, per_row=False, expose_verify=True),
    )


@pytest.mark.parametrize(
    ("prompt_lens", "width", "merged_counts", "verify_width"),
    [
        # A full-width mixed step: the prompt row merges all K filler
        # slots, as the fixed-width merge does, beside full decode rows.
        ([5, 1, 1], PER_ROW_K, [PER_ROW_K, PER_ROW_K, PER_ROW_K], PER_ROW_K),
        # A narrowed step has no room, so the stale row merges none.
        ([1, 1, 1], PER_ROW_W, [0, PER_ROW_W, PER_ROW_W], PER_ROW_K),
        # A context step packs nothing, so the verify reads a zero width.
        ([5, 1, 1], 0, [0, 0, 0], 0),
    ],
)
def test_a_no_proposal_row_merges_k_slots_only_on_a_full_width_step(
    exposed_steps: tuple[Model, Model],
    prompt_lens: list[int],
    width: int,
    merged_counts: list[int],
    verify_width: int,
) -> None:
    """A verify that commits long rows reads a row's last K tokens as
    drafts, so a no-proposal row must merge K slots whenever the step has
    room, and the verify must read zero on a step that packs nothing."""
    per_row, fixed = exposed_steps
    drafts = np.tile(np.array([[7, 11, 13, 15]], dtype=np.int64), (3, 1))
    drafts[0] = MAGIC_DRAFT_TOKEN_ID
    scores = np.full((3, PER_ROW_K), -5.0, dtype=np.float32)
    coeffs = np.array([1.0] + [0.0] * PER_ROW_K, dtype=np.float32)
    merged_len = sum(prompt_lens) + 3 * width
    (
        num_accepted,
        _next,
        merged,
        lengths,
        commit_lengths,
        _prefill,
        got_width,
        got_counts,
    ) = run_per_row(
        per_row,
        prompt_lens,
        drafts,
        scores,
        coeffs,
        np.zeros(3, dtype=np.int64),
        merged_len,
    )
    np.testing.assert_array_equal(got_counts, merged_counts)
    np.testing.assert_array_equal(got_width, [verify_width])
    # The engine still reads the selection, which gives the row no slot.
    np.testing.assert_array_equal(lengths, [0, *merged_counts[1:]])
    np.testing.assert_array_equal(num_accepted, [0, 0, 0])
    assert commit_lengths[0] == prompt_lens[0]
    tokens = np.arange(sum(prompt_lens), dtype=np.int64) + 100
    starts = np.cumsum([0, *prompt_lens])
    want = np.concatenate(
        [
            np.concatenate(
                [tokens[starts[i] : starts[i + 1]], drafts[i, :count]]
            )
            for i, count in enumerate(merged_counts)
        ]
    )
    # A narrowed step's unspent live budget is a tail past the last row.
    np.testing.assert_array_equal(merged[: want.size], want)

    # The fixed-width form reads the bound draft width and selects nothing.
    outputs = run_per_row(
        fixed,
        prompt_lens,
        drafts[:, :width],
        scores,
        coeffs,
        np.zeros(3, dtype=np.int64),
        merged_len,
    )
    assert len(outputs) == 6
    np.testing.assert_array_equal(outputs[-1], [width])


def test_a_per_row_step_gathers_k_plus_1_slots_whatever_the_staged_width(
    session: InferenceSession,
) -> None:
    """A per-row adapter reads a static K + 1 logit slots per row, so a
    step staged at width 1 or W + 1 matches the full-width K + 1 step."""
    model = build_block_step(session, per_row=True, gather_logits=True)
    prompt_lens = [1, 1]
    drafts = np.tile(np.array([[7, 11, 13, 15]], dtype=np.int64), (2, 1))
    # The budget is two slots (w = 1 over two rows): row 0's top two
    # survivals take both, row 1 keeps none.
    scores = np.array(
        [[5.0, 5.0, -5.0, -5.0], [-5.0, -5.0, -5.0, -5.0]],
        dtype=np.float32,
    )
    coeffs = np.array([1.0] + [0.0] * PER_ROW_K, dtype=np.float32)
    # Row 0's gathered slots match its drafts through k_r, so the
    # verdict alone would accept past the two-slot budget.
    argmax = np.tile(drafts[0], PER_ROW_K + 1).astype(np.int64)
    merged_len = sum(prompt_lens) + 2 * 1
    full = run_per_row(
        model,
        prompt_lens,
        drafts,
        scores,
        coeffs,
        argmax,
        merged_len,
        return_n_logits=PER_ROW_K + 1,
    )
    for staged in (1, PER_ROW_W + 1):
        narrowed = run_per_row(
            model,
            prompt_lens,
            drafts,
            scores,
            coeffs,
            argmax,
            merged_len,
            return_n_logits=staged,
        )
        for got, want in zip(narrowed, full, strict=True):
            np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(full[3], [2, 0])
    np.testing.assert_array_equal(full[0], [2, 0])


@pytest.mark.parametrize(
    ("prompt_lens", "width", "want"),
    [
        # A prompt row's tokens push the extent past the row count.
        ([5, 1, 1], PER_ROW_K, 1),
        # One token per row, narrowed widths: a pure decode step.
        ([1, 1, 1], PER_ROW_W, 0),
    ],
)
def test_a_per_row_step_flags_prompt_tokens_past_its_decode_token(
    session: InferenceSession,
    prompt_lens: list[int],
    width: int,
    want: int,
) -> None:
    """The per-row export's prompt-chunk flag answers whether a row
    brings prompt tokens, which the merged token count cannot say."""
    model = build_block_step(session, per_row=True, expose_prompt_chunk=True)
    drafts = np.tile(np.array([[7, 11, 13, 15]], dtype=np.int64), (3, 1))
    scores = np.full((3, PER_ROW_K), -5.0, dtype=np.float32)
    coeffs = np.array([1.0] + [0.0] * PER_ROW_K, dtype=np.float32)
    outputs = run_per_row(
        model,
        prompt_lens,
        drafts,
        scores,
        coeffs,
        np.zeros(3, dtype=np.int64),
        sum(prompt_lens) + 3 * width,
    )
    np.testing.assert_array_equal(outputs[-1], [want])


def test_a_fixed_width_export_leaves_the_prompt_chunk_flag_unset(
    session: InferenceSession,
) -> None:
    """Only the per-row export answers the flag, so the fixed-width
    merge reads the unset sentinel."""
    model = build_block_step(session, per_row=False, expose_prompt_chunk=True)
    prompt_lens = [1, 1, 1]
    drafts = np.tile(np.array([[7, 11, 13, 15]], dtype=np.int64), (3, 1))
    scores = np.full((3, PER_ROW_K), -5.0, dtype=np.float32)
    coeffs = np.array([1.0] + [0.0] * PER_ROW_K, dtype=np.float32)
    outputs = run_per_row(
        model,
        prompt_lens,
        drafts,
        scores,
        coeffs,
        np.zeros(3, dtype=np.int64),
        sum(prompt_lens) + 3 * PER_ROW_K,
    )
    np.testing.assert_array_equal(outputs[-1], [-1])


def test_the_extra_output_count_covers_every_flag() -> None:
    """The count is two under a per-row verify, which adds the scores and
    the lengths, and zero otherwise."""

    def config(speculative: SpeculativeConfig) -> PipelineConfig:
        return PipelineConfig.model_construct(speculative=speculative)

    plain = SpeculativeConfig(
        speculative_method="dspark",
        num_speculative_tokens=NUM_DRAFTS,
    )
    assert extra_output_count(config(plain)) == 0
    per_row = SpeculativeConfig(
        speculative_method="dspark",
        num_speculative_tokens=NUM_DRAFTS,
        per_row_verify=True,
    )
    assert extra_output_count(config(per_row)) == 2


def test_a_draft_score_source_needs_per_row_verify() -> None:
    """Scores reach the outputs only under a per-row verify, so a source
    without it is refused."""
    with pytest.raises(ValueError, match="draft_score_source needs"):
        SpeculativeConfig(
            speculative_method="dspark",
            num_speculative_tokens=NUM_DRAFTS,
            draft_score_source="head",
        )
