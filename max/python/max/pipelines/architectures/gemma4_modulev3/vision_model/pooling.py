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

"""Gemma4 vision pooling for the ModuleV3 API."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.tensor import Tensor


def compute_pool_gather_index(
    all_pixel_position_ids: list[npt.NDArray[np.integer]],
    output_lengths: list[int],
    k: int,
) -> npt.NDArray[np.int32]:
    """Build the per-output-bin gather index for average pooling.

    Returns a ``[total_output, max_per_bin]`` int32 table where row ``o`` lists
    the patch indices that pool into output token ``o``.  ``max_per_bin`` is the
    largest patch count of any bin (``k**2`` for image grids).  Unused slots are
    filled with the sentinel ``total_patches``, which the pooler maps to an
    appended zero row so they contribute nothing.

    Args:
        all_pixel_position_ids: Per-image list of integer ``(x, y)`` grid
            coordinates, each shaped ``[num_patches_i, 2]``.
        output_lengths: Number of output pooled tokens per image.
        k: Pooling kernel size (``pooling_kernel_size`` from config).

    Returns:
        Gather index, shape ``[sum(output_lengths), max_per_bin]``, int32.
    """
    patch_counts = [pos.shape[0] for pos in all_pixel_position_ids]
    total_patches = sum(patch_counts)
    total_output = sum(output_lengths)

    # For each patch, the global index of the output token it pools into.
    # The pooled cell within an image is (x//k, y//k); flatten it row-major to
    # a 1-D id (row stride max_x//k = pooled columns), then add row_offset to
    # make it global across the concatenated images.
    bins = np.empty(total_patches, dtype=np.int64)
    patch_offset = 0
    row_offset = 0
    for pos_ids, n_patches, n_output in zip(
        all_pixel_position_ids, patch_counts, output_lengths, strict=True
    ):
        max_x = int(pos_ids[:, 0].max()) + 1
        x_bin = pos_ids[:, 0] // k
        y_bin = pos_ids[:, 1] // k
        bins[patch_offset : patch_offset + n_patches] = row_offset + (
            x_bin + (max_x // k) * y_bin
        )
        patch_offset += n_patches
        row_offset += n_output

    # Count patches per bin. The table is rectangular, so its width must fit
    # the bin with the most patches (k**2 for images, variable for video).
    occupancy = np.bincount(bins, minlength=total_output)
    max_per_bin = int(occupancy.max()) if total_output else 1

    # Table pre-filled with the sentinel (the pooler's appended zero row) so
    # bins with fewer than max_per_bin patches stay padded.
    gather_index = np.full(
        (total_output, max_per_bin), total_patches, dtype=np.int32
    )
    # Stable-sort patches by bin so each bin's patches are contiguous and keep
    # input order, then place each at slot 0..count-1 within its bin's row.
    order = np.argsort(bins, kind="stable")  # patch indices, grouped by bin
    sorted_bins = bins[order]
    is_new = np.ones(total_patches, dtype=bool)
    is_new[1:] = sorted_bins[1:] != sorted_bins[:-1]  # first patch of each bin
    group_start = np.where(is_new)[0]  # sorted position where each bin starts
    group_id = np.cumsum(is_new) - 1  # which bin (0-based) each position is in
    slot = np.arange(total_patches) - group_start[group_id]  # within-bin slot
    gather_index[sorted_bins, slot] = order.astype(np.int32)

    return gather_index


class Gemma4VisionPooler(Module[..., Tensor]):
    """Gather-based sparse average pooling; no learnable parameters.

    Port of the graph arch's Gemma4VisionPooler.__call__. The float16
    early-return branch is dropped: this arch is bf16-only.
    """

    def __init__(self, hidden_size: int, pooling_kernel_size: int) -> None:
        super().__init__()
        k2 = pooling_kernel_size * pooling_kernel_size
        self._post_scale: float = math.sqrt(hidden_size) / k2

    def forward(
        self, hidden_states: Tensor, pool_gather_index: Tensor
    ) -> Tensor:
        """Pools each image's patch features into one vector."""
        original_dtype = hidden_states.dtype
        h = hidden_states.cast(DType.float32)

        # Sentinel index (== total_patches) selects an appended zero row so
        # under-filled bins contribute nothing.
        zero_row = Tensor.zeros(
            [1, h.shape[1]], dtype=DType.float32, device=h.device
        )
        padded = F.concat([h, zero_row], axis=0)

        gathered = F.gather(padded, pool_gather_index, axis=0)
        pooled = gathered.sum(axis=1).squeeze(1)
        return (pooled * self._post_scale).cast(original_dtype)
