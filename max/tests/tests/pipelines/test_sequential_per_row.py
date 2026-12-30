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
"""The sequential driver's per-row verify and head-free scores, on CPU."""

from __future__ import annotations

import re

import numpy as np
import pytest
from cpu_step_session import cpu_session as cpu_session
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import (
    BufferType,
    DeviceRef,
    Dim,
    DimLike,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.nn._request_pools import PoolRows, RequestPool
from max.nn.kv_cache import MHAKVCacheParams
from max.nn.legacy.identity import Identity
from max.pipelines.speculative.config import (
    MAGIC_DRAFT_TOKEN_ID,
    SpeculativeConfig,
    VerifyWidthRange,
)
from max.pipelines.speculative.driver import (
    CarryDimNames,
    DraftStepInput,
    Proposed,
    SequentialBatch,
    SequentialDriver,
)
from max.pipelines.speculative.spec_input_types import (
    SpecDecodeInputTypeSpec,
    draft_probs_rows_name,
)
from max.pipelines.speculative.spec_target import Verified
from max.pipelines.speculative.verify_budget import SCORE_LIMIT
from sequential_step_helpers import (
    CPU_DEVICE,
    HIDDEN,
    PROMPT_LENS,
    VOCAB,
    B,
    K,
    RecordingProposer,
    W,
    execute,
    per_row_inputs,
    position_logits,
    run_per_row,
    sequential_step_graph,
)


@pytest.fixture(scope="module")
def graph_and_ir() -> tuple[Graph, str]:
    graph = sequential_step_graph(
        RecordingProposer(), per_row=True, observe_prefill=True
    )
    return graph, str(graph)


@pytest.fixture(scope="module")
def per_row_step(
    session: InferenceSession, graph_and_ir: tuple[Graph, str]
) -> Model:
    return session.load(graph_and_ir[0])


def test_each_row_verifies_its_own_prefix(per_row_step: Model) -> None:
    """The verify stub sees each row's prompt plus its kept drafts, and the
    batch's slot count is the static K + 1."""
    outputs = run_per_row(per_row_step)
    np.testing.assert_array_equal(outputs[3], [1, 3])
    tokens = np.arange(sum(PROMPT_LENS), dtype=np.int64) + 100
    drafts = np.arange(B * K, dtype=np.int64).reshape(B, K) + 200
    want = np.concatenate(
        [
            np.concatenate([tokens[0:1], drafts[0, :1]]),
            np.concatenate([tokens[1:3], drafts[1, :3]]),
        ]
    )
    np.testing.assert_array_equal(outputs[4], want)
    # The batch's slot count the adapter reads is the static K + 1.
    np.testing.assert_array_equal(outputs[6], [K + 1])
    np.testing.assert_array_equal(
        outputs[5], [100, 101, 102, 110, 111, 112, 113]
    )


@pytest.mark.parametrize("per_row", [False, True], ids=["uniform", "per_row"])
def test_the_host_mirror_strides_by_the_step_width(
    session: InferenceSession, per_row: bool
) -> None:
    """Checks that the uniform step width preserves the host mirror's
    replica boundaries."""
    model = session.load(
        sequential_step_graph(
            RecordingProposer(), per_row=per_row, host_mirrors=True
        )
    )
    width = W if per_row else K
    scores, coeffs = per_row_inputs((1, 3)) if per_row else (None, None)
    outputs = execute(
        model,
        per_row=per_row,
        drafts=np.arange(B * K, dtype=np.int64).reshape(B, K) + 200,
        logits=position_logits(),
        return_n_logits=np.array([width + 1], dtype=np.int64),
        scores=scores,
        coeffs=coeffs,
        host_offsets=np.array([0, 1, 3], dtype=np.uint32),
        splits=np.array([0, 2], dtype=np.int64),
    )
    if per_row:
        np.testing.assert_array_equal(outputs[3], [1, 3])
    expected_offsets = [0, 3, 7] if per_row else [0, 4, 9]
    np.testing.assert_array_equal(outputs[-1], expected_offsets)


def test_a_data_parallel_step_anchors_each_replica_at_its_mirror_slot(
    session: InferenceSession,
) -> None:
    """Replica 0 underspends its budget. The driver still starts replica 1
    at the host mirror's slot, and the shift writes each row's next token
    at its live end, ahead of the filler behind it."""
    prompt_lens = [1, 2, 1, 1]
    rows = len(prompt_lens)
    lengths = (1, 1, 2, 2)
    model = session.load(
        sequential_step_graph(
            RecordingProposer(),
            per_row=True,
            host_mirrors=True,
            data_parallel_degree=2,
            batch_size=rows,
        )
    )
    # Every slot rejects, so row r's next token is its slot-0 recovery.
    logits = np.zeros((rows * (K + 1), VOCAB), dtype=np.float32)
    for r in range(rows):
        logits[r * (K + 1) : (r + 1) * (K + 1), 60 + r] = 10.0
    scores, coeffs = per_row_inputs(lengths)
    offsets, shifted, mirror = execute(
        model,
        per_row=True,
        drafts=np.arange(rows * K, dtype=np.int64).reshape(rows, K) + 200,
        logits=logits,
        return_n_logits=np.array([W + 1], dtype=np.int64),
        scores=scores,
        coeffs=coeffs,
        host_offsets=np.cumsum([0, *prompt_lens]).astype(np.uint32),
        splits=np.array([0, 2, 4], dtype=np.int64),
        prompt_lens=prompt_lens,
    )
    np.testing.assert_array_equal(mirror, [0, 3, 7, 10, 13])
    assert offsets[2] == mirror[2]
    assert offsets[-1] == mirror[-1]
    live_ends = offsets[:-1] + np.array(prompt_lens) + np.array(lengths)
    np.testing.assert_array_equal(shifted[live_ends - 1], 60 + np.arange(rows))


def test_a_per_row_context_step_matches_the_flag_off_context_step(
    session: InferenceSession, per_row_step: Model
) -> None:
    """At ``return_n_logits = 1`` the per-row graph packs no draft and
    commits what the flag-off context step commits.

    The per-row target still reads K + 1 slots, each repeating the row's
    slot 0, because every slot reads the row's prefix slot min(t, 0).
    """
    slot0 = position_logits()[:: K + 1]
    plain_proposer = RecordingProposer()
    plain_proposer.prefill_slots = 1
    plain = execute(
        session.load(
            sequential_step_graph(
                plain_proposer, per_row=False, observe_prefill=True
            )
        ),
        per_row=False,
        drafts=np.zeros((B, 0), dtype=np.int64),
        logits=slot0,
        return_n_logits=np.array([1], dtype=np.int64),
    )
    drafts = np.arange(B * K, dtype=np.int64).reshape(B, K) + 200
    scores, coeffs = per_row_inputs([K, K])
    per_row = execute(
        per_row_step,
        per_row=True,
        drafts=drafts,
        logits=np.repeat(slot0, K + 1, axis=0),
        return_n_logits=np.array([1], dtype=np.int64),
        scores=scores,
        coeffs=coeffs,
    )
    np.testing.assert_array_equal(per_row[3], [0, 0])
    # Accepted, next tokens, next drafts, then the merged and shifted rows.
    for plain_out, row_out in zip(
        [*plain[:3], *plain[3:5]], [*per_row[:3], *per_row[4:6]], strict=True
    ):
        np.testing.assert_array_equal(row_out, plain_out)


def test_sequential_per_row_width_is_k_once_drafts_pack(
    session: InferenceSession,
) -> None:
    """A row may merge K drafts on a narrowed step, so the width is K there,
    and a context step that packs none reads zero."""
    model = session.load(
        sequential_step_graph(
            RecordingProposer(), per_row=True, observe_batch_fields=True
        )
    )
    # The per-row graph reads K + 1 slots per row on every step.
    slot0 = position_logits()[:: K + 1]
    drafts = np.arange(B * K, dtype=np.int64).reshape(B, K) + 200
    scores, coeffs = per_row_inputs([K, K])
    for staged, width in ((1, 0), (K + 1, K), (W + 1, K)):
        outputs = execute(
            model,
            per_row=True,
            drafts=drafts,
            logits=np.repeat(slot0, K + 1, axis=0),
            return_n_logits=np.array([staged], dtype=np.int64),
            scores=scores,
            coeffs=coeffs,
        )
        # The driver's stored builder, read on the device.
        assert int(outputs[-1]) == width
        assert outputs[-1].dtype == np.int64


def test_an_all_magic_row_discards_its_proposals(per_row_step: Model) -> None:
    """Checks that a row with no proposal yields its slots even when the target agrees."""
    drafts = np.arange(B * K, dtype=np.int64).reshape(B, K) + 200
    drafts[0] = MAGIC_DRAFT_TOKEN_ID
    scores, coeffs = per_row_inputs((1, 1))
    logits = position_logits()
    # Row 0's every slot peaks at the magic id, so the sampler would
    # accept its whole all-magic draft row; only the discard and the
    # selection floor keep it out of the commit and the budget.
    logits[0 : K + 1, MAGIC_DRAFT_TOKEN_ID] = 20.0
    num_accepted, next_tokens, _, lengths, _, _, _ = execute(
        per_row_step,
        per_row=True,
        drafts=drafts,
        logits=logits,
        return_n_logits=np.array([2], dtype=np.int64),
        scores=scores,
        coeffs=coeffs,
    )
    # The budget is the live rows' 1 x 1: the live row takes it and the
    # magic row's floored entries win none, so it verifies nothing.
    np.testing.assert_array_equal(lengths, [0, 1])
    np.testing.assert_array_equal(num_accepted, [0, 0])
    # The committed token is re-picked at index 0: the magic row's own
    # slot-0 argmax (the magic id), not the sampler's first-reject pick.
    np.testing.assert_array_equal(next_tokens, [MAGIC_DRAFT_TOKEN_ID, 110])


def test_a_no_proposal_row_discards_at_full_width(per_row_step: Model) -> None:
    """At w = K a no-proposal row keeps no slot and commits nothing.

    Its drafts reach the sampler as unverified placeholders, so no slot
    is accepted and the row's commit token is its slot-0 argmax.
    """
    drafts = np.arange(B * K, dtype=np.int64).reshape(B, K) + 200
    drafts[0] = MAGIC_DRAFT_TOKEN_ID
    scores, coeffs = per_row_inputs((K, K))
    logits = position_logits()
    logits[:K, MAGIC_DRAFT_TOKEN_ID] = 20.0
    num_accepted, next_tokens, _, lengths, _, _, _ = execute(
        per_row_step,
        per_row=True,
        drafts=drafts,
        logits=logits,
        return_n_logits=np.array([K + 1], dtype=np.int64),
        scores=scores,
        coeffs=coeffs,
    )
    # The selection drops the no-proposal row, so only the live row keeps
    # its K entries.
    np.testing.assert_array_equal(lengths, [0, K])
    np.testing.assert_array_equal(num_accepted, [0, 0])
    np.testing.assert_array_equal(next_tokens, [MAGIC_DRAFT_TOKEN_ID, 110])


def test_a_no_proposal_row_spends_no_slots_at_a_wider_budget(
    per_row_step: Model,
) -> None:
    """The floor ranks a no-proposal row's entries last, on either row.

    Every real survival sits at the clamp floor, so only the -1 floor
    separates the magic row; the live row takes the whole live budget
    whatever the row order, and the magic row keeps none. The staged
    2 * W budget exceeds the live 1 * W, so slots stay unspent; the
    host's spendable width rule keeps that shape off a real boot.
    """
    for magic_row in (0, 1):
        drafts = np.arange(B * K, dtype=np.int64).reshape(B, K) + 200
        drafts[magic_row] = MAGIC_DRAFT_TOKEN_ID
        scores = np.full((B, K), -SCORE_LIMIT, dtype=np.float32)
        coeffs = np.array([1.0] + [0.0] * K, dtype=np.float32)
        num_accepted, next_tokens, _, lengths, _, _, _ = execute(
            per_row_step,
            per_row=True,
            drafts=drafts,
            logits=position_logits(),
            return_n_logits=np.array([W + 1], dtype=np.int64),
            scores=scores,
            coeffs=coeffs,
        )
        expected = [0, W] if magic_row == 0 else [W, 0]
        np.testing.assert_array_equal(lengths, expected)
        np.testing.assert_array_equal(num_accepted, [0, 0])
        np.testing.assert_array_equal(next_tokens, [100, 110])


def test_the_discard_fires_with_adaptive_verify_off(
    session: InferenceSession,
) -> None:
    """The plain path has no selection, so the discard recounts itself."""
    proposer = RecordingProposer()
    model = session.load(sequential_step_graph(proposer, per_row=False))
    drafts = np.arange(B * K, dtype=np.int64).reshape(B, K) + 200
    drafts[0] = MAGIC_DRAFT_TOKEN_ID
    logits = position_logits()
    # The target echoes the magic id at row 0's slot 0, so only the
    # discard keeps the sampler's acceptance out of the commit.
    logits[0, MAGIC_DRAFT_TOKEN_ID] = 20.0
    num_accepted, next_tokens, *_ = execute(
        model,
        per_row=False,
        drafts=drafts,
        logits=logits,
        return_n_logits=np.array([K + 1], dtype=np.int64),
    )
    np.testing.assert_array_equal(num_accepted, [0, 0])
    np.testing.assert_array_equal(next_tokens, [MAGIC_DRAFT_TOKEN_ID, 110])


def test_a_magic_draft_the_sampler_accepts_is_still_discarded(
    per_row_step: Model,
) -> None:
    """A no-proposal row commits nothing even when the target echoes it.

    The target's slot-0 argmax is the magic id itself, so without the
    discard the sampler would report the row accepted and commit past
    tokens the iteration never produced.
    """
    drafts = np.arange(B * K, dtype=np.int64).reshape(B, K) + 200
    drafts[0] = MAGIC_DRAFT_TOKEN_ID
    scores, coeffs = per_row_inputs((1, 1))
    logits = position_logits()
    # Row 0's slot 0 peaks at the magic id, so the sampler accepts it.
    logits[0, MAGIC_DRAFT_TOKEN_ID] = 20.0
    num_accepted, next_tokens, *_ = execute(
        per_row_step,
        per_row=True,
        drafts=drafts,
        logits=logits,
        return_n_logits=np.array([W + 1], dtype=np.int64),
        scores=scores,
        coeffs=coeffs,
    )
    np.testing.assert_array_equal(num_accepted, [0, 0])
    # Row 0 commits the target's slot-0 token, the magic id itself.
    np.testing.assert_array_equal(next_tokens, [MAGIC_DRAFT_TOKEN_ID, 110])


def test_the_discard_shares_the_selections_magic_count(
    graph_and_ir: tuple[Graph, str],
) -> None:
    """One magic compare serves the selection floor and the discard."""
    _, ops_text = graph_and_ir
    # A static row lets vectorized loads assume alignment the draft buffer lacks.
    assert not re.search(
        r"mo\.equal[^\n]*\[batch_size, 3\][^\n]*si64", ops_text
    ), "the magic compare must read a symbolic row, not a static K row"
    # The magic compare runs once, over the padded drafts row; the
    # discard reads its result rather than recounting.
    magic_compares = re.findall(
        r"mo\.equal[^\n]*\[batch_size, add\(num_steps, 1\)\][^\n]*si64[^\n]*\n",
        ops_text,
    )
    assert len(magic_compares) == 1, "the discard must not recount"


def _unused_verify(batch: SequentialBatch) -> Verified[object]:
    raise NotImplementedError


@pytest.mark.parametrize(
    ("update", "error"),
    [
        (
            {"per_row_verify": True, "synthetic_acceptance_rate": 1.0},
            r"per_row_verify.*synthetic_acceptance_rate",
        ),
        (
            {"watermark": True, "draft_proposal": "sampled"},
            "watermark needs a block draft",
        ),
    ],
)
def test_sequential_driver_rechecks_acceptance(
    update: dict[str, object], error: str
) -> None:
    config = SpeculativeConfig(
        speculative_method="mtp",
        num_speculative_tokens=K,
    ).model_copy(update=update)
    with pytest.raises(ValueError, match=error):
        SequentialDriver(
            _unused_verify,
            RecordingProposer(),
            target_model=Identity(),
            draft_model=Identity(),
            input_spec=SpecDecodeInputTypeSpec(
                devices=[CPU_DEVICE], distributed=False
            ),
            speculative_config=config,
        )


class _ReplicaProposer(RecordingProposer):
    """Returns each data-parallel replica's own rows, on its device."""

    carry_dim_names = CarryDimNames(prefix="stub_", per_device=True)

    def _proposed(self, batch: SequentialBatch, slots: DimLike) -> Proposed:
        return Proposed(
            logits=None,
            hidden=_replica_rows(batch, slots, HIDDEN),
            replica_logits=_replica_rows(batch, slots, VOCAB),
        )

    def prefill(
        self,
        batch: SequentialBatch,
        tokens: TensorValue,
        target_hidden: object,
    ) -> Proposed:
        return self._proposed(batch, batch.num_draft_tokens + 1)

    def step(
        self, batch: SequentialBatch, draft_input: DraftStepInput, index: int
    ) -> Proposed:
        return self._proposed(batch, 1)


def _replica_rows(
    batch: SequentialBatch, slots: DimLike, width: int
) -> list[TensorValue]:
    """Zeros for ``slots`` positions of each replica's rows, on its device."""
    return [
        ops.constant(0, DType.float32, kv.cache_lengths.device).broadcast_to(
            [Dim(draft_probs_rows_name(replica)) * Dim(slots), width]
        )
        for replica, kv in enumerate(batch.draft_kv_collections)
    ]


@pytest.mark.parametrize("replicas", [1, 2])
def test_an_export_draws_each_pass_into_its_pool_entry(
    monkeypatch: pytest.MonkeyPatch, replicas: int
) -> None:
    """An export's sampled draft leaves its distributions in the engine's
    pool, where the verdict reads them, so the step returns none. Each
    data-parallel replica has a pool of its own."""
    devices = [DeviceRef.GPU(i) for i in range(replicas)]
    proposer = RecordingProposer() if replicas == 1 else _ReplicaProposer()
    proposer.device = devices[0]

    def verify(batch: SequentialBatch) -> Verified[object]:
        logits = batch.extra["logits"]
        if replicas == 1:
            return Verified(logits=logits, hidden=[logits])
        rows = _replica_rows(batch, batch.num_draft_tokens + 1, VOCAB)
        return Verified(logits=logits, hidden=[logits], replica_logits=rows)

    driver = SequentialDriver(
        verify,
        proposer,
        target_model=Identity(),
        draft_model=Identity(),
        input_spec=SpecDecodeInputTypeSpec(
            devices=devices,
            distributed=replicas > 1,
            data_parallel_degree=replicas,
            request_pools={},
        ),
        speculative_config=SpeculativeConfig(
            speculative_method="mtp",
            num_speculative_tokens=K,
            draft_proposal="sampled",
        ),
        vocab_size=VOCAB,
    )
    kv = MHAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=64,
        num_layers=1,
        devices=devices,
        n_kv_heads=8,
        data_parallel_degree=replicas,
    )
    logits = TensorType(DType.float32, ["logits_rows", VOCAB], devices[0])
    drawn_into: list[tuple[DeviceRef, int]] = []
    entry = RequestPool.entry

    def recorded(pool: RequestPool, index: int) -> PoolRows:
        drawn_into.append((pool.buffer.device, index))
        return entry(pool, index)

    monkeypatch.setattr(RequestPool, "entry", recorded)
    with Graph(
        "pooled_step", input_types=[*driver.input_types(kv), logits]
    ) as graph:
        inputs = driver.decode_inputs(graph.inputs[:-1], kv)
        outputs = driver._run(
            inputs.tokens,
            inputs.input_row_offsets,
            inputs.draft_tokens,
            kv_collections=inputs.kv(),
            draft_kv_collections=inputs.kv(),
            passthrough_kv={},
            return_n_logits=inputs.return_n_logits,
            seed=inputs.seed,
            temperature=inputs.temperature,
            top_k=inputs.top_k,
            max_k=inputs.max_k,
            top_p=inputs.top_p,
            min_top_p=inputs.min_top_p,
            signal_buffers=inputs.signal_buffers,
            host_input_row_offsets=inputs.host_input_row_offsets,
            data_parallel_splits=inputs.data_parallel_splits,
            batch_context_lengths=inputs.batch_context_lengths,
            extra={"logits": graph.inputs[-1].tensor},
        )
        graph.output(*outputs)
        ir = str(graph)
    assert len(outputs) == 3, "the counts, the tokens and the drafts"
    assert drawn_into == [(device, i) for i in range(K) for device in devices]
    assert ir.count("sampler.fused_token_sampling_into_pool") == K * replicas
    assert ir.count("sampler.accept_pair_rows") == replicas


def test_sequential_driver_rechecks_the_score_source_rule() -> None:
    """A copied config that drops the per-row verify keeps its score
    source, whose scores nothing reads; the driver's recheck must
    refuse it."""
    config = SpeculativeConfig(
        speculative_method="mtp",
        num_speculative_tokens=K,
        per_row_verify=True,
        draft_score_source="head_free",
    )
    config = config.model_copy(update={"per_row_verify": False})
    with pytest.raises(
        ValueError, match="draft_score_source needs per_row_verify"
    ):
        SequentialDriver(
            _unused_verify,
            RecordingProposer(),
            target_model=Identity(),
            draft_model=Identity(),
            input_spec=SpecDecodeInputTypeSpec(
                devices=[CPU_DEVICE], distributed=False
            ),
            speculative_config=config,
        )


def test_input_spec_cannot_enable_per_row_verify() -> None:
    with pytest.raises(
        ValueError, match="include_per_row_verify requires per_row_verify"
    ):
        SequentialDriver(
            _unused_verify,
            RecordingProposer(),
            target_model=Identity(),
            draft_model=Identity(),
            input_spec=SpecDecodeInputTypeSpec(
                devices=[CPU_DEVICE],
                distributed=False,
                include_per_row_verify=True,
                num_draft_positions=K,
            ),
            speculative_config=SpeculativeConfig(
                speculative_method="mtp",
                num_speculative_tokens=K,
                synthetic_acceptance_rate=1.0,
            ),
        )


def test_per_row_refuses_a_skippable_draft_graph() -> None:
    """A schedule that reaches width 0 builds the skippable loop, whose
    runtime row count the per-row merge's static rebind cannot follow."""

    driver = SequentialDriver.__new__(SequentialDriver)
    with pytest.raises(ValueError, match="skippable-draft"):
        SequentialDriver.__init__(
            driver,
            _unused_verify,
            RecordingProposer(),
            target_model=Identity(),
            draft_model=Identity(),
            input_spec=SpecDecodeInputTypeSpec(
                devices=[CPU_DEVICE], distributed=False
            ),
            speculative_config=SpeculativeConfig(
                speculative_method="mtp",
                num_speculative_tokens=K,
                num_speculative_tokens_per_batch_size=[
                    VerifyWidthRange(batch_start=1, batch_end=4, num_tokens=0)
                ],
                per_row_verify=True,
            ),
        )


def test_per_row_needs_a_proposer_that_reads_the_lengths() -> None:
    """A proposer without the declaration is refused at construction."""

    class _BlindProposer(RecordingProposer):
        reads_verify_lengths = False

    driver = SequentialDriver.__new__(SequentialDriver)
    with pytest.raises(ValueError, match="reads_verify_lengths"):
        SequentialDriver.__init__(
            driver,
            _unused_verify,
            _BlindProposer(),
            target_model=Identity(),
            draft_model=Identity(),
            input_spec=SpecDecodeInputTypeSpec(
                devices=[CPU_DEVICE], distributed=False
            ),
            speculative_config=SpeculativeConfig(
                speculative_method="mtp",
                num_speculative_tokens=K,
                per_row_verify=True,
            ),
        )


def test_the_sequential_driver_refuses_head_scores() -> None:
    """A head score source is refused at construction: the sequential
    driver mounts no head, and a silent head-free fallback would mislabel
    the export's scores."""

    driver = SequentialDriver.__new__(SequentialDriver)
    with pytest.raises(ValueError, match="draft_score_source='head'"):
        SequentialDriver.__init__(
            driver,
            _unused_verify,
            RecordingProposer(),
            target_model=Identity(),
            draft_model=Identity(),
            input_spec=SpecDecodeInputTypeSpec(
                devices=[CPU_DEVICE], distributed=False
            ),
            speculative_config=SpeculativeConfig(
                speculative_method="mtp",
                num_speculative_tokens=K,
                per_row_verify=True,
                draft_score_source="head",
            ),
        )


def test_per_row_refuses_a_proposer_that_gathers_its_own_token() -> None:
    """A prefill that returns its step-0 token hides the logits the
    per-row verify scores that step from, so the build is refused."""

    class _GatheringProposer(RecordingProposer):
        def prefill(
            self,
            batch: SequentialBatch,
            tokens: TensorValue,
            target_hidden: object,
        ) -> Proposed:
            carry = ops.constant(
                np.zeros((B, HIDDEN), dtype=np.float32),
                DType.float32,
                CPU_DEVICE,
            )
            return Proposed(
                logits=None,
                hidden=[carry],
                carry=[carry],
                token=ops.constant(
                    np.zeros(B, np.int64), DType.int64, CPU_DEVICE
                ),
            )

    with pytest.raises(ValueError, match="the per-row verify needs"):
        sequential_step_graph(
            _GatheringProposer(), per_row=True, head_free=True
        )


def test_sequential_per_row_merged_draft_counts_clamp_at_zero(
    session: InferenceSession,
) -> None:
    """A per-row step with a prompt row sets the host flag; a decode
    step, one token per row, leaves it false. A zero-draft row and a row
    that merged fewer slots than K read 0 and k, never a wrapped value;
    a no-proposal row on a full-width step merges all K slots, and none
    on a narrower one."""
    proposer = RecordingProposer()
    model = session.load(
        sequential_step_graph(
            proposer,
            per_row=True,
            observe_prefill=True,
            observe_batch_fields=True,
        )
    )
    # The batch fields follow the prefill observations in `outputs`; a
    # prompt row makes the host flag true.
    outputs = run_per_row(model)
    np.testing.assert_array_equal(outputs[7], [True])
    num_accepted, _, _, lengths, _, _, _, _, batch_lengths, _ = outputs
    np.testing.assert_array_equal(lengths, [1, 3])
    np.testing.assert_array_equal(batch_lengths, [1, 3])
    np.testing.assert_array_equal(num_accepted, [0, 0])

    # A no-proposal row on a full-width step merges all K filler slots,
    # so its prompt token commits; the batch field reads K for it.
    drafts = np.arange(B * K, dtype=np.int64).reshape(B, K) + 200
    drafts[0] = MAGIC_DRAFT_TOKEN_ID
    scores, coeffs = per_row_inputs((K, K))
    outputs = execute(
        model,
        per_row=True,
        drafts=drafts,
        logits=position_logits(),
        return_n_logits=np.array([K + 1], dtype=np.int64),
        scores=scores,
        coeffs=coeffs,
    )
    np.testing.assert_array_equal(outputs[3], [0, K])
    np.testing.assert_array_equal(outputs[8], [K, K])

    # On a narrower step the same row merges none: the width rule in
    # merged_draft_counts leaves its selection at zero.
    scores, coeffs = per_row_inputs((W, W))
    outputs = execute(
        model,
        per_row=True,
        drafts=drafts,
        logits=position_logits(),
        return_n_logits=np.array([W + 1], dtype=np.int64),
        scores=scores,
        coeffs=coeffs,
    )
    np.testing.assert_array_equal(outputs[3], [0, W])
    np.testing.assert_array_equal(outputs[8], [0, W])

    # One token per row: no row brings a prompt chunk.
    scores, coeffs = per_row_inputs((K, K))
    outputs = execute(
        model,
        per_row=True,
        drafts=drafts,
        logits=position_logits(),
        return_n_logits=np.array([K + 1], dtype=np.int64),
        scores=scores,
        coeffs=coeffs,
        prompt_lens=[1] * B,
    )
    np.testing.assert_array_equal(outputs[7], [False])


def test_sequential_flag_off_binds_no_new_inputs(
    session: InferenceSession,
) -> None:
    """The flag-off graph's inputs equal the DSpine tip's: the field is
    unbound and the graph is unchanged."""
    graph = sequential_step_graph(RecordingProposer(), per_row=False)
    assert [value.type for value in graph.inputs] == [
        TensorType(DType.int64, ["total_seq_len"], CPU_DEVICE),
        TensorType(DType.uint32, ["input_row_offsets_len"], CPU_DEVICE),
        TensorType(DType.int64, ["batch_size", "num_steps"], CPU_DEVICE),
        TensorType(DType.float32, ["logits_rows", VOCAB], CPU_DEVICE),
        TensorType(DType.int64, [1], CPU_DEVICE),
        BufferType(DType.int64, [1], CPU_DEVICE),
    ]
