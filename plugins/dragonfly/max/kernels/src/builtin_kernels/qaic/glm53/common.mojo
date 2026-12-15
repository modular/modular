# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Helpers shared by the GLM-5.3-Flash kernels.

Every kernel here moves its operands between DDR and VTCM by UDMA on the DMA
thread and computes only on VTCM: a direct fp32 vector store to DDR hangs the
NSP, and so does reading back a DDR buffer the kernel wrote.
"""

from std.math import sqrt

from qaic_std.target import dma_thread_id, num_hvx_threads

comptime DMA_THREAD: UInt32 = UInt32(dma_thread_id())
"""The thread that issues every transfer."""

comptime NUM_COMPUTE_THREADS: Int = num_hvx_threads()
"""Threads that compute: 4 on aic100, 8 on aic200. The DMA thread does not."""


def largest_power_of_two_within(budget_bytes: Int, item_bytes: Int) -> Int:
    """Returns the largest power of two `n` with `n * item_bytes` at most
    `budget_bytes`, or 1 when fewer than two fit.

    Sizes VTCM-resident tiles from the target's VTCM (`DRAGONFLY_VTCM_BYTES`).
    """
    var count = 1
    while 2 * count * item_bytes <= budget_bytes:
        count *= 2
    return count


@inline(.always)
def split_range(index: Int, total: Int, parts: Int) -> Tuple[Int, Int]:
    """Returns `[begin, end)` of part `index` when `total` items are split
    into `parts` contiguous parts, the first `total % parts` one item larger.
    """
    var base = total // parts
    var remainder = total % parts
    var begin = index * base + min(index, remainder)
    var size = base + (1 if index < remainder else 0)
    return (begin, begin + size)


@inline(.always)
def rsqrt_f32(x: Float32) -> Float32:
    """`1 / sqrt(x)`, correctly rounded steps rather than an approximation."""
    return Float32(1.0) / sqrt(x)
