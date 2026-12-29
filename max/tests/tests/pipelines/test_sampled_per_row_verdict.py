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
"""Per-row verify lengths inside the sampled-draft verdict.

The sampled verdict gathers ``p`` and ``q`` at the draft id, so a masked id
cannot exclude a position the way it does for the argmax family. A row with
``k_r < K`` must stop at ``k_r``: the position rejects and its token is drawn
from the target's own distribution, with no draft mass subtracted.
"""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, TensorValue
from max.nn._graph_ops.sampling import (
    AcceptanceSampler,
    SampledStep,
    TargetSelection,
)
from max.pipelines.speculative.unified_graph_ops import (
    accept_and_pick_next_tokens,
    acceptance_verdict,
    pick_next_tokens,
)
from spec_step_stubs import outputs_to_numpy, unrestricted_sampling_buffers

B = 2
K = 3
VOCAB = 8
PEAK_TOKEN = 3
PEAK_LOGIT = 20.0


def _target_logits() -> np.ndarray:
    """Every position's logits peak hard at ``PEAK_TOKEN``."""
    logits = np.zeros((B * (K + 1), VOCAB), dtype=np.float32)
    logits[:, PEAK_TOKEN] = PEAK_LOGIT
    return logits


def _draft_dists() -> np.ndarray:
    """One-hot at the drafted token, so ``q = p`` up to the peak's mass."""
    dists = np.zeros((B, K, VOCAB), dtype=np.float32)
    dists[:, :, PEAK_TOKEN] = 1.0
    return dists


class _SelectedTargets:
    """A negative ID leaves a position to ordinary rejection sampling."""

    step: SampledStep | None = None

    def __init__(self, choices: TensorValue) -> None:
        self.choices = choices

    def limits(
        self, top_k: TensorValue, drafts: TensorValue
    ) -> tuple[TensorValue, TensorValue]:
        return top_k, drafts < 0

    def select_targets(
        self,
        logits: TensorValue,
        drafts: TensorValue,
        verify_lengths: TensorValue,
        *,
        temperature: TensorValue,
        top_k: TensorValue,
        top_p: TensorValue,
    ) -> TargetSelection:
        ids = self.choices.rebind(logits.shape[:2])
        return TargetSelection(ids, ids >= 0)

    def emit(self, step: SampledStep) -> TensorValue:
        self.step = step
        return step.next_tokens


def _build(
    verify_lengths: bool, fixed_width: bool = False, *, select: bool = False
) -> Model:
    """One accept step over the sampled knobs, with or without lengths.

    ``fixed_width`` declares the drafts ``[batch, K]``, as the per-row driver
    rebinds them, while the logits and distributions stay symbolic.
    """
    device = DeviceRef.GPU(0)
    draft_steps: int | str = K if fixed_width else "num_steps"
    input_types = [
        TensorType(DType.int64, ["batch_size", draft_steps], device),
        TensorType(DType.float32, ["total_output_len", "vocab_size"], device),
        TensorType(DType.uint64, ["batch_size"], device),
        TensorType(DType.float32, ["batch_size"], device),
        TensorType(DType.int64, ["batch_size"], device),
        TensorType(DType.int64, [], DeviceRef.CPU()),
        TensorType(DType.float32, ["batch_size"], device),
        TensorType(DType.float32, [], DeviceRef.CPU()),
        TensorType(DType.float32, ["batch_size", "num_steps", VOCAB], device),
        TensorType(DType.int32, ["batch_size"], device),
    ]
    if select:
        input_types.append(
            TensorType(DType.int64, ["batch_size", "positions"], device)
        )
    with Graph("sampled_per_row", input_types=input_types) as graph:
        (
            drafts_in,
            logits_in,
            seed_in,
            temperature_in,
            top_k_in,
            max_k_in,
            top_p_in,
            min_top_p_in,
            dists_in,
            lengths_in,
        ) = (v.tensor for v in graph.inputs[:10])
        sampler = AcceptanceSampler(
            num_draft_steps=K,
            use_stochastic=True,
            draft_proposal="sampled",
            vocab_size=VOCAB,
        )
        watermark = (
            _SelectedTargets(graph.inputs[-1].tensor) if select else None
        )
        num_accepted, recovered, bonus = acceptance_verdict(
            sampler,
            drafts_in,
            logits_in,
            seed=seed_in,
            temperature=temperature_in,
            top_k=top_k_in,
            max_k=max_k_in,
            top_p=top_p_in,
            min_top_p=min_top_p_in,
            draft_probs_full=dists_in,
            verify_lengths=lengths_in if verify_lengths else None,
            watermark=watermark,
        )
        next_tokens = pick_next_tokens(recovered, bonus, num_accepted)
        if watermark is not None:
            step = watermark.step
            assert step is not None and step.selected is not None
            assert isinstance(step.proposal, TensorValue)
            graph.output(
                num_accepted,
                next_tokens,
                step.selected,
                step.proposal,
                step.fallback,
            )
        else:
            graph.output(num_accepted, next_tokens)
    session = InferenceSession(devices=[Accelerator()])
    return session.load(graph)


@pytest.mark.skipif(
    accelerator_count() == 0, reason="sampled verdict is GPU-only"
)
def test_selected_targets_commit_only_the_verified_path() -> None:
    """A correction, a bonus and a first token use different graph positions."""
    model = _build(True, select=True)
    gpu = Accelerator()
    knobs = unrestricted_sampling_buffers(B, VOCAB, gpu)
    drafts = np.full((B, K), PEAK_TOKEN, dtype=np.int64)
    # The ordinary verifier would reject row zero's first draft.
    logits = _target_logits()
    logits[0, PEAK_TOKEN] = -PEAK_LOGIT
    logits[0, 2] = PEAK_LOGIT
    buffers = [
        Buffer.from_numpy(drafts).to(gpu),
        Buffer.from_numpy(logits).to(gpu),
        *knobs,
        Buffer.from_numpy(_draft_dists()).to(gpu),
    ]

    def run(lengths: list[int], choices: list[list[int]]) -> list[np.ndarray]:
        *verdict, proposal, fallback = outputs_to_numpy(
            model.execute(
                *buffers,
                Buffer.from_numpy(np.array(lengths, dtype=np.int32)).to(gpu),
                Buffer.from_numpy(np.array(choices, dtype=np.int64)).to(gpu),
            )
        )
        # Past a row's verified count the proposal is zero and no fallback
        # applies, so a residual rebuilt in emit() is the full target there.
        verified = np.arange(K) < np.array(lengths)[:, None]
        np.testing.assert_array_equal(
            proposal, _draft_dists() * verified[:, :, None]
        )
        np.testing.assert_array_equal(fallback, -1)
        return verdict

    # All drafts are 3. The first row diverges at 1, the second accepts
    # every proposal, including an unselected one, and selects its bonus.
    accepted, final, selected = run([3, 3], [[3, 5, 6, 7], [-1, 3, 3, 6]])
    np.testing.assert_array_equal(accepted.reshape(-1), [1, 3])
    np.testing.assert_array_equal(final.reshape(-1), [5, 6])
    np.testing.assert_array_equal(selected, [[1, 1, 0, 0], [0, 1, 1, 1]])

    accepted, final, selected = run([0, 1], [[6, 4, 4, 4], [3, 5, 7, 7]])
    np.testing.assert_array_equal(accepted.reshape(-1), [0, 1])
    np.testing.assert_array_equal(final.reshape(-1), [6, 5])
    np.testing.assert_array_equal(selected, [[1, 0, 0, 0], [1, 1, 0, 0]])

    # A matching placeholder cannot extend the verified prefix. A greedy
    # row ignores choices, even from a watermark that tries to select it.
    buffers[3] = Buffer.from_numpy(np.array([1, 0], dtype=np.float32)).to(gpu)
    accepted, final, selected = run([0, 3], [[3, 4, 4, 4], [7, 7, 7, 7]])
    np.testing.assert_array_equal(accepted.reshape(-1), [0, 3])
    np.testing.assert_array_equal(final.reshape(-1), [3, 3])
    np.testing.assert_array_equal(selected, [[1, 0, 0, 0], [0, 0, 0, 0]])


def _execute(
    model: Model, lengths: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    gpu = Accelerator()
    drafts = np.full((B, K), PEAK_TOKEN, dtype=np.int64)
    buffers = [
        Buffer.from_numpy(drafts).to(gpu),
        Buffer.from_numpy(_target_logits()).to(gpu),
        *unrestricted_sampling_buffers(B, VOCAB, gpu),
        Buffer.from_numpy(_draft_dists()).to(gpu),
    ]
    if lengths is not None:
        buffers.append(
            Buffer.from_numpy(np.asarray(lengths, dtype=np.int32)).to(gpu)
        )
    num_accepted, next_tokens = outputs_to_numpy(model.execute(*buffers))
    return num_accepted.reshape(-1), next_tokens.reshape(-1)


@pytest.mark.skipif(
    accelerator_count() == 0, reason="sampled verdict is GPU-only"
)
def test_a_sampled_per_row_verify_stops_at_each_rows_length() -> None:
    """Lengths ``[1, 3]`` accept exactly one and all three drafts."""
    num_accepted, _ = _execute(_build(True), np.array([1, 3]))
    np.testing.assert_array_equal(num_accepted, [1, 3])


@pytest.mark.skipif(
    accelerator_count() == 0, reason="sampled verdict is GPU-only"
)
def test_the_draw_past_a_rows_length_comes_from_the_target() -> None:
    """Row 0's next token is the peak, drawn from ``p`` with no ``q``
    subtracted; with ``q`` subtracted the residual has no mass there."""
    _accepted, next_tokens = _execute(_build(True), np.array([1, 3]))
    assert next_tokens[0] == PEAK_TOKEN


@pytest.mark.skipif(
    accelerator_count() == 0, reason="sampled verdict is GPU-only"
)
def test_a_fixed_width_per_row_verify_builds_and_keeps_lengths() -> None:
    """Drafts declared at a fixed ``K`` build against symbolic logits and
    still stop each row at its own length."""
    num_accepted, next_tokens = _execute(
        _build(True, fixed_width=True), np.array([1, 3])
    )
    np.testing.assert_array_equal(num_accepted, [1, 3])
    assert next_tokens[0] == PEAK_TOKEN


@pytest.mark.skipif(
    accelerator_count() == 0, reason="sampled verdict is GPU-only"
)
def test_without_lengths_the_sampled_verdict_is_unchanged() -> None:
    """The same inputs with no lengths accept every draft."""
    num_accepted, _ = _execute(_build(False), np.array([1, 3]))
    np.testing.assert_array_equal(num_accepted, [K, K])


@pytest.mark.skipif(
    accelerator_count() == 0, reason="sampled verdict is GPU-only"
)
def test_argmax_lengths_mask_the_drafts_past_each_row() -> None:
    """An argmax sampler through the shared accept masks ids past k_r."""
    device = DeviceRef.GPU(0)
    input_types = [
        TensorType(DType.int64, ["batch_size", "num_steps"], device),
        TensorType(DType.float32, ["total_output_len", "vocab_size"], device),
        TensorType(DType.uint64, ["batch_size"], device),
        TensorType(DType.float32, ["batch_size"], device),
        TensorType(DType.int64, ["batch_size"], device),
        TensorType(DType.int64, [], DeviceRef.CPU()),
        TensorType(DType.float32, ["batch_size"], device),
        TensorType(DType.float32, [], DeviceRef.CPU()),
        TensorType(DType.int32, ["batch_size"], device),
    ]
    with Graph("argmax_lengths", input_types=input_types) as graph:
        (
            drafts_in,
            logits_in,
            seed_in,
            temperature_in,
            top_k_in,
            max_k_in,
            top_p_in,
            min_top_p_in,
            lengths_in,
        ) = (v.tensor for v in graph.inputs)
        sampler = AcceptanceSampler(
            num_draft_steps=K,
            use_stochastic=True,
            draft_proposal="argmax",
        )
        num_accepted, _recovered, _bonus, _next = accept_and_pick_next_tokens(
            sampler,
            drafts_in,
            logits_in,
            seed=seed_in,
            temperature=temperature_in,
            top_k=top_k_in,
            max_k=max_k_in,
            top_p=top_p_in,
            min_top_p=min_top_p_in,
            verify_lengths=lengths_in,
        )
        graph.output(num_accepted)
    session = InferenceSession(devices=[Accelerator()])
    model = session.load(graph)
    buffers = [
        Buffer.from_numpy(np.full((B, K), PEAK_TOKEN, dtype=np.int64)).to(
            Accelerator()
        ),
        Buffer.from_numpy(_target_logits()).to(Accelerator()),
        Buffer.from_numpy(np.arange(B, dtype=np.uint64)).to(Accelerator()),
        Buffer.from_numpy(np.ones(B, dtype=np.float32)).to(Accelerator()),
        Buffer.from_numpy(np.full(B, VOCAB, dtype=np.int64)).to(Accelerator()),
        Buffer.from_numpy(np.array(VOCAB, dtype=np.int64)),
        Buffer.from_numpy(np.ones(B, dtype=np.float32)).to(Accelerator()),
        Buffer.from_numpy(np.array(1.0, dtype=np.float32)),
        Buffer.from_numpy(np.array([1, 3], dtype=np.int32)).to(Accelerator()),
    ]
    (out,) = model.execute(*buffers)
    assert isinstance(out, Buffer)
    np.testing.assert_array_equal(out.to_numpy().reshape(-1), [1, 3])
