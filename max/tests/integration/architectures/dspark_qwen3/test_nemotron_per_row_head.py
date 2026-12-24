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
"""The DSpark Nemotron drafter's per-row scores, on the CPU.

The head, asked for confidence outputs, returns the drafts beside one
float32 score per position: the top token's log-odds of the same biased
logits the drafts were picked from.
"""

from __future__ import annotations

import functools
from unittest.mock import Mock

import numpy as np
from _tiny_config import TINY, TINY_LAYERS, model_config
from _tiny_draft import (
    draft_config,
    random_weights,
    tiny_draft,
)
from max import functional as F
from max.driver import CPU, Buffer, float32_array_to_buffer
from max.dtype import DType
from max.graph import DeviceRef, Dim, TensorType, TensorValue
from max.nn import Module
from max.pipelines.architectures.dspark_qwen3.dspark_qwen3 import DSparkQwen3
from max.pipelines.architectures.nemotron_h_modulev3.nemotron_h import (
    NemotronH,
)
from max.pipelines.architectures.nemotron_h_modulev3.spec_adapters import (
    DSparkNemotronHProposer,
    NemotronHBlockTarget,
    block_proposer,
)
from max.pipelines.speculative import SpeculativeConfig
from max.pipelines.speculative._tensor_compat import as_graph_values
from max.pipelines.speculative.block_driver import (
    Accepted,
    ArgmaxDraftSampler,
    BlockBatch,
    DraftSampler,
)
from max.pipelines.speculative.spec_adapters import (
    merged_rows_marker,
    verifies_per_row,
)
from max.tensor import Tensor, default_device, default_dtype

BLOCK = 3
"""The tiny draft's block size: one anchor plus K = 2 drafts.

The head loop only has two distinct step shapes — step 0 biased by the anchor
token and step >= 1 biased by the previous sampled draft token — so two drafts
exercise anchor input, token carry-over, non-zero position offsets, and
multi-step concatenation.
"""
HIDDEN = TINY["hidden_size"]
VOCAB = 64
"""The tiny target's vocabulary, ``_tiny_config.hf_config``'s default."""


@functools.cache
def _models_and_weights() -> tuple[NemotronH, DSparkQwen3, dict[str, Buffer]]:
    """The tiny random target, draft, and host weights, built once."""
    with (
        F.lazy(),
        default_device(CPU()),
        default_dtype(DType.bfloat16),
    ):
        target = NemotronH(model_config(TINY_LAYERS, TINY))
        draft = tiny_draft(draft_config(HIDDEN, VOCAB, BLOCK))
    weights = random_weights(target, seed=21, prefix="target.") | (
        random_weights(draft, seed=22, prefix="draft.")
    )
    return target, draft, weights


def _top_token_logit_ref(logits: np.ndarray) -> np.ndarray:
    """Reference ``-log(sum_{j != top} exp(l_j - l_max))`` per row."""
    x = logits.astype(np.float64)
    top = np.argmax(x, axis=-1, keepdims=True)
    l_max = np.take_along_axis(x, top, axis=-1)
    shifted = x - l_max
    np.put_along_axis(shifted, top, -np.inf, axis=-1)
    return (-np.log(np.exp(shifted).sum(axis=-1))).astype(np.float32)


class _RecordingSampler(ArgmaxDraftSampler):
    """Argmaxes each position and records its corrected logits."""

    def __init__(self) -> None:
        self.logits: list[TensorValue] = []

    def sample_next(
        self,
        logits: TensorValue,
        position: int,
        token_ids: TensorValue | None = None,
    ) -> TensorValue:
        self.logits.append(logits)
        return super().sample_next(logits, position, token_ids)


class _HeadRun(Module[..., tuple[Tensor, ...]]):
    """Calls the proposer's head and returns its outputs beside the
    per-position logits the sampler drew from."""

    def __init__(
        self,
        target: NemotronH,
        draft: DSparkQwen3,
        sampler: DraftSampler,
        *,
        confidence_outputs: bool,
    ) -> None:
        self.target = target
        self.draft = draft
        self.sampler = sampler
        self.confidence_outputs = confidence_outputs

    def forward(self, block: Tensor, anchors: Tensor) -> tuple[Tensor, ...]:
        proposer = DSparkNemotronHProposer(
            self.draft,
            NemotronHBlockTarget(self.target),
            block_size=BLOCK,
            mask_token_id=self.draft.config.mask_token_id,
            hidden_size=HIDDEN,
        )
        proposer.confidence_outputs = self.confidence_outputs
        # A graph input cannot carry a dim expression, so the block arrives
        # as [batch, block, hidden] and flattens inside the graph.
        block_hs = block.reshape([-1, HIDDEN])
        batch = Mock(spec=BlockBatch)
        accepted = Mock(spec=Accepted, next_tokens=as_graph_values(anchors))
        headed = proposer.head(
            batch,
            as_graph_values([block_hs]),
            accepted,
            self.sampler,
        )
        # Widened for NumPy, which reads no bfloat16; widening is exact.
        recorded = [
            Tensor.from_graph_value(each).cast(DType.float32)
            for each in getattr(self.sampler, "logits", [])
        ]
        if isinstance(headed, tuple):
            drafts, scores = headed
            return (
                Tensor.from_graph_value(drafts),
                Tensor.from_graph_value(scores),
                *recorded,
            )
        return (Tensor.from_graph_value(headed), *recorded)


_HEAD_TYPES = (
    TensorType(
        DType.bfloat16, [Dim("batch_size"), BLOCK, HIDDEN], DeviceRef.CPU()
    ),
    TensorType(DType.int64, [Dim("batch_size")], DeviceRef.CPU()),
)


def _run_head(
    sampler: DraftSampler,
    hs: Tensor,
    anchors: Tensor,
    *,
    confidence_outputs: bool,
) -> tuple[Tensor, ...]:
    target, draft, weights = _models_and_weights()
    run = _HeadRun(
        target, draft, sampler, confidence_outputs=confidence_outputs
    ).compile(*_HEAD_TYPES, weights=weights)
    return run(hs, anchors)


def _head_inputs(rows: int) -> tuple[Tensor, Tensor]:
    rng = np.random.default_rng(7)
    hs = Tensor.from_dlpack(
        float32_array_to_buffer(
            rng.standard_normal((rows, BLOCK, HIDDEN), dtype=np.float32),
            dtype=DType.bfloat16,
            device=CPU(),
        )
    )
    anchors = Tensor.from_dlpack(
        rng.integers(0, VOCAB, (rows,)).astype(np.int64)
    )
    return hs, anchors


def test_per_row_head_returns_scores() -> None:
    """The scored head returns one float32 score per position, matching an
    independent float64 NumPy reference (``_top_token_logit_ref``) of the
    ``top_token_logit`` formula over the same corrected logits the sampler
    drew the drafts from.

    Guards the head scoring a tensor other than those corrected logits:
    the op and shape checks pass while it is present.
    """
    rows = 2
    hs, anchors = _head_inputs(rows)
    sampler = _RecordingSampler()
    _, scores, *logits = _run_head(
        sampler, hs, anchors, confidence_outputs=True
    )

    assert scores.dtype == DType.float32
    assert tuple(scores.shape) == (rows, BLOCK - 1)
    expected = np.stack(
        [_top_token_logit_ref(np.from_dlpack(each)) for each in logits],
        axis=1,
    )
    scores_host = np.from_dlpack(scores)
    assert np.isfinite(scores_host).all()
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(scores_host, expected, rtol=1e-5, atol=1e-5)


def test_flag_off_head_returns_the_drafts_alone() -> None:
    """With confidence outputs off, the head returns the drafts alone, one
    tensor and not a pair, so a flag-off caller reads what it did before.
    Staged, not compiled."""
    target, draft, weights = _models_and_weights()
    staged, _ = _HeadRun(
        target, draft, ArgmaxDraftSampler(), confidence_outputs=False
    ).stage(*_HEAD_TYPES, weights=weights)
    (drafts,) = staged.graph.output_types
    assert isinstance(drafts, TensorType)
    assert drafts.rank == 2


def test_block_proposer_sets_confidence_outputs() -> None:
    """The factory passes ``per_row_verify`` through to the proposer's
    ``confidence_outputs``, which the driver's per-row gate reads."""
    # The target reads only the backbone's layers, kinds and norm mesh.
    backbone = Mock(layers=[], layer_kinds=[])
    target = NemotronHBlockTarget(Mock(backbone=backbone))
    draft = Mock()
    draft_config = Mock(block_size=BLOCK, mask_token_id=0, hidden_size=HIDDEN)
    for per_row in (False, True):
        speculative = SpeculativeConfig(
            speculative_method="dspark",
            num_speculative_tokens=BLOCK - 1,
            per_row_verify=per_row,
        )
        proposer = block_proposer(target, draft, draft_config, speculative)
        assert getattr(proposer, "confidence_outputs", False) == per_row


def test_the_adapter_declares_the_per_row_route() -> None:
    """The adapter opts DSpark into per-row verify and the merged-rows
    marker as data, not by model name."""
    arch = "NemotronHForCausalLM_ModuleV3"
    assert verifies_per_row(arch, "dspark")
    assert merged_rows_marker(arch, "dspark")
    assert not verifies_per_row(arch, "mtp")
