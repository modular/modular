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
"""Splits vocab-axis matmuls to avoid CUDA's 65535 ``grid.y`` limit.

Each slice stays below 65536 columns. Concatenating the slices reconstructs
the full matmul before the caller casts the logits to float32.
"""

from __future__ import annotations

from max import functional as F
from max.tensor import Tensor

# Strictly under the failing band for every vocab size.
GEMV_SLICE = 32768
GEMV_FAIL_N = 65536  # fp32 GEMV fails for 65536 <= N <= GEMV_FAIL_N_MAX
GEMV_FAIL_N_MAX = 131070


def vocab_split_logits(
    h: Tensor,
    w: Tensor,
    vocab_size: int,
    bias: Tensor | None = None,
    slice_size: int = GEMV_SLICE,
) -> Tensor:
    """``h @ w.T (+ bias)`` with the vocab axis computed in slices.

    ``w`` is the [vocab, hidden] head weight (tied: the embedding table).
    Returns the logits in the matmul dtype; cast to float32 after.
    """
    if not 0 < slice_size < GEMV_FAIL_N:
        raise ValueError(
            f"slice_size {slice_size} must be in (0, {GEMV_FAIL_N})"
        )
    if vocab_size >= slice_size:
        logits = F.concat(
            [
                h @ w[start : min(start + slice_size, vocab_size)].T
                for start in range(0, vocab_size, slice_size)
            ],
            axis=-1,
        )
    else:
        logits = h @ w.T
    if bias is not None:
        logits = logits + bias
    return logits
