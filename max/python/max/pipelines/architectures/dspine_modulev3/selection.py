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
"""Candidate selection and last-layer refinement for block drafting."""

import math

from max import functional as F
from max.dtype import DType
from max.pipelines.speculative.unified_graph_ops import topk_candidates
from max.tensor import Tensor

from .dspine import DSpineBridge


def candidate_ids(logits: Tensor, k: int) -> Tensor:
    """Returns top candidates in ascending token ID order.

    Args:
        logits: Scores with vocabulary on the final axis.
        k: Number of candidates per row.

    Returns:
        Int64 token IDs of shape ``[..., k]``.
    """
    _, ids = F.functional(topk_candidates)(logits, k)
    sorted_ids, _ = F.bottom_k(ids, k, axis=-1)
    return sorted_ids


def refined_scores(
    bridge: DSpineBridge,
    raw: Tensor,
    rms: Tensor,
    packed: Tensor,
    anchors: Tensor,
    ids: Tensor,
    norm_weight: Tensor,
    eps: float,
    head_rows: Tensor,
) -> Tensor:
    """Scores candidate successors after replaying the final bridge write.

    Args:
        bridge: Bridge that produced the stash.
        raw: Pre-write hidden states for the drafted slots.
        rms: Stashed FP32 read RMS for each slot.
        packed: Stashed code projections for each slot.
        anchors: Anchor token ID of each block.
        ids: Candidate IDs of shape ``[blocks, slots, k]``.
        norm_weight: Final RMSNorm scale.
        eps: Final RMSNorm epsilon.
        head_rows: BF16 head rows for the candidate IDs.

    Returns:
        FP32 scores of shape ``[blocks, slots, k, k]``, sender lane first.
    """
    blocks, _, hidden = raw.shape
    k = ids.shape[-1]
    state = raw.cast(DType.float32)
    scale = norm_weight.cast(DType.float32)
    rows = head_rows.cast(DType.float32)
    base = (state * scale).unsqueeze(2) @ rows.T
    write = bridge.feature_write_weights[bridge.num_layers - 1].cast(
        DType.float32
    )
    projected_rows = (scale * rows) @ write

    anchors = F.rebind(anchors, [blocks])
    senders = F.concat(
        (
            F.broadcast_to(anchors.reshape([blocks, 1, 1]), [blocks, 1, k]),
            ids[:, :-1],
        ),
        axis=1,
    )
    codes = math.sqrt(bridge.code_size) * F.gather(
        bridge.codebook, senders, axis=0
    ).cast(DType.float32)
    assert isinstance(bridge.gate.bias, Tensor)
    bias = bridge.gate.bias.cast(DType.float32).reshape([1, 1, 1, bridge.rank])
    query = packed[:, :, : bridge.rank]
    gate = F.sigmoid(
        query.unsqueeze(2)
        + (codes @ bridge.predecessor_gate.weight.cast(DType.float32).T)
        + bias
    )
    value = codes @ bridge.prev.weight.cast(DType.float32).T
    message = gate * value
    rms_row = rms.unsqueeze(2)
    numerator = base + rms_row * (message @ projected_rows.T)

    # Working in rank space avoids materializing a hidden state per sender.
    projected_state = state @ write
    gram = write.T @ write
    raw_sq = F.sum(state * state, axis=-1).unsqueeze(2)
    cross = F.sum(projected_state.unsqueeze(2) * message, axis=-1)
    quad = F.sum((message @ gram) * message, axis=-1)
    msq = (raw_sq + 2.0 * rms_row * cross + rms_row * rms_row * quad) / int(
        hidden
    )
    return numerator / F.sqrt(msq + eps)


def head_rows(weight: Tensor, ids: Tensor) -> Tensor:
    """Gathers the shared output head rows for the candidate IDs.

    Args:
        weight: Single-device BF16 output head weight.
        ids: Candidate token IDs.

    Returns:
        BF16 rows with the hidden dimension appended to the ID shape.

    Raises:
        ValueError: If the head weight has a different dtype.
    """
    if weight.dtype != DType.bfloat16:
        raise ValueError(
            f"Candidate head rows require bfloat16, got {weight.dtype}"
        )
    (local_weight,) = weight.local_shards
    return F.gather(local_weight, ids, axis=0)
