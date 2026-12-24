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
"""The DSpark Nemotron drafter's fused-arm scores, on the GPU.

The fused arm's ``argmax_with_bias(..., with_score=True)`` scores the
float32 sum of the bf16 logits and the Markov bias, which it forms in
registers. The sampler arm's ``top_token_logit`` scores the same sum stored
in bf16, the dtype the sampler draws from. Their ids match, and their
scores match within that sum's bf16 rounding.
"""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import Mock

import numpy as np
import pytest
from _tiny_config import TINY, TINY_LAYERS, model_config
from _tiny_draft import (
    draft_config,
    random_weights,
    tiny_draft,
)
from max import functional as F
from max.driver import (
    CPU,
    Accelerator,
    Buffer,
    accelerator_count,
    float32_array_to_buffer,
)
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
)
from max.pipelines.speculative._tensor_compat import as_graph_values
from max.pipelines.speculative.block_driver import (
    Accepted,
    ArgmaxDraftSampler,
    BlockBatch,
    DraftSampler,
)
from max.tensor import Tensor, default_device, default_dtype

BLOCK = 3
"""One anchor plus K = 2 drafts: covers step 0 (anchor bias), step >= 1
(sampled-token carry-over and non-zero position offset), and concat."""
HIDDEN = TINY["hidden_size"]
VOCAB = 64


def _models_and_weights() -> tuple[NemotronH, DSparkQwen3, dict[str, Buffer]]:
    """Lazy GPU modules and host weights so precompile_mefs records."""
    device = Accelerator()
    with (
        F.lazy(),
        default_device(device),
        default_dtype(DType.bfloat16),
    ):
        target = NemotronH(model_config(TINY_LAYERS, TINY))
        draft = tiny_draft(draft_config(HIDDEN, VOCAB, BLOCK), device)
    weights = random_weights(target, seed=31, prefix="target.") | (
        random_weights(draft, seed=32, prefix="draft.")
    )
    return target, draft, weights


class _GreedySampler(DraftSampler):
    """Argmaxes through ``sample_next``, outside the fused arm's class, and
    records the corrected logits it reads.

    The fused arm keys on the sampler's exact class, so this sampler runs
    the sampler arm on the GPU.
    """

    def __init__(self) -> None:
        self.logits: list[TensorValue] = []

    def sample_all(self, logits: TensorValue) -> TensorValue:
        # DraftSampler is a Protocol, so its abstract methods stay; the
        # head samples one position at a time and never calls this.
        return ArgmaxDraftSampler().sample_all(logits)

    def sample_next(
        self,
        logits: TensorValue,
        position: int,
        token_ids: TensorValue | None = None,
    ) -> TensorValue:
        del position, token_ids
        self.logits.append(logits)
        return ArgmaxDraftSampler().sample_next(logits, 0)


class _HeadRun(Module[..., tuple[Tensor, ...]]):
    """Calls the proposer's head and returns its drafts and scores."""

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
        if not isinstance(headed, tuple):
            return (Tensor.from_graph_value(headed),)
        drafts, scores = headed
        # Widened for NumPy, which reads no bfloat16; widening is exact.
        recorded = [
            Tensor.from_graph_value(each).cast(DType.float32)
            for each in getattr(self.sampler, "logits", [])
        ]
        return (
            Tensor.from_graph_value(drafts),
            Tensor.from_graph_value(scores),
            *recorded,
        )


def _head_types(device: DeviceRef) -> tuple[TensorType, TensorType]:
    return (
        TensorType(DType.bfloat16, [Dim("batch_size"), BLOCK, HIDDEN], device),
        TensorType(DType.int64, [Dim("batch_size")], device),
    )


def _compile_head(
    target: NemotronH,
    draft: DSparkQwen3,
    weights: dict[str, Buffer],
    sampler: DraftSampler,
    device: DeviceRef,
    name: str,
) -> Callable[[Tensor, Tensor], tuple[Tensor, ...]]:
    return _HeadRun(target, draft, sampler, confidence_outputs=True).compile(
        *_head_types(device),
        weights=weights,
        name=name,
    )


@pytest.mark.skipif(accelerator_count() == 0, reason="needs a GPU")
def test_dspark_head_scores_gpu() -> None:
    """The fused arm and the sampler arm, over the same block logits,
    give equal ids and scores.

    Guards the GPU-only fused arm diverging from the sampler arm in ids
    or scores: a dropped cast or a miswired ``with_score`` call passes the
    kernel test and every shape check, and the CPU cannot reach that arm.
    """
    device_ref = DeviceRef.GPU()
    # One set of host weights for both arms, compiled before touching the GPU
    # so precompile_mefs records both graphs on CPU.
    target, draft, weights = _models_and_weights()
    fused = _compile_head(
        target, draft, weights, ArgmaxDraftSampler(), device_ref, "head_fused"
    )
    sampled = _compile_head(
        target, draft, weights, _GreedySampler(), device_ref, "head_sampled"
    )

    device = Accelerator()
    rows = 2
    rng = np.random.default_rng(9)
    hs = Tensor.from_dlpack(
        float32_array_to_buffer(
            rng.standard_normal((rows, BLOCK, HIDDEN), dtype=np.float32),
            dtype=DType.bfloat16,
            device=device,
        )
    )
    anchors = Tensor.from_dlpack(
        rng.integers(0, VOCAB, (rows,)).astype(np.int64)
    ).to(device)

    fused_drafts, fused_scores = fused(hs, anchors)
    sampled_drafts, sampled_scores, *sampled_logits = sampled(hs, anchors)
    to_host = lambda t: np.from_dlpack(t.to(CPU()))
    fused_host = to_host(fused_scores)
    sampled_host = to_host(sampled_scores)
    assert np.isfinite(fused_host).all()
    assert np.isfinite(sampled_host).all()
    np.testing.assert_array_equal(
        to_host(fused_drafts), to_host(sampled_drafts)
    )
    # The sampler arm scores the corrected logits rounded to bf16, the fused
    # arm their float32 sum. Rounding moves each logit by at most 2**-8 of
    # the largest; the top logit and the log-sum-exp of the rest each move by
    # at most that much, so the scores agree within 2**-7 of it.
    assert sampled_logits
    largest = max(float(np.abs(to_host(each)).max()) for each in sampled_logits)
    np.testing.assert_allclose(
        fused_host, sampled_host, rtol=0, atol=2**-7 * largest
    )

    # The flag-off fused arm returns the drafts alone. Staged, not
    # compiled: the kernel test pins its ids against the scored launch.
    staged, _ = _HeadRun(
        target, draft, ArgmaxDraftSampler(), confidence_outputs=False
    ).stage(*_head_types(device_ref), weights=weights)
    (drafts_type,) = staged.graph.output_types
    assert isinstance(drafts_type, TensorType)
    assert drafts_type.rank == 2
