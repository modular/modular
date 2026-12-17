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
"""KDA's output norm over a batch of tokens: the prefill layer's `o_norm`.

Target: AI100 (aic100) and AI200; the thread counts and the VTCM budget come
from `qaic_max.target`.

Per token and head, `((x / rms(x)) * weight) * sigmoid(gate)` into fp16, where
`x` is the chunk kernel's fp32 output and `gate` the fp16 `g_b_proj` output:
the rms_norm, cast, sigmoid and mul ops of `kda.py`'s prefill branch in one
pass, with one DDR read of each operand and one write of the fp16 result that
`o_proj` reads. The math is `kda_decode_core.mojo`'s `_gated_rms_norm`, the
code that stage runs per decode token.

Each NSP takes a contiguous run of tokens, whose rows are contiguous in DDR,
and walks it in tiles: while the compute threads norm tile `i`, the DMA thread
loads tile `i + 1` and stores tile `i - 1`.
"""

from std.math import ceildiv

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import hexagon_dm_wait
from qaic_max.sync import sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..utils import DRAGONFLY_NUM_CORES
from .common import DMA_THREAD, NUM_COMPUTE_THREADS, split_range
from .kda_conv import _submit_bytes
from .kda_decode_core import _gated_rms_norm

comptime _TILE_TOKENS: Int = 16
"""Tokens per tile, capped by the VTCM budget."""

comptime _F32_BYTES: Int = 4
comptime _F16_BYTES: Int = 2


@inline(.always)
def _submit_tile_loads(
    tid: UInt32,
    values: Pointer[Float32, MutUnsafeAnyOrigin],
    gate: Pointer[Float16, MutUnsafeAnyOrigin],
    values_v: Pointer[Float32, MutUnsafeAnyOrigin],
    gate_v: Pointer[Float16, MutUnsafeAnyOrigin],
    first_token: Int,
    rows: Int,
    width: Int,
):
    """Loads `rows` tokens from `first_token` into the buffers."""
    _submit_bytes(
        tid,
        values.unsafe_offset(first_token * width).unsafe_bitcast[UInt8](),
        rows * width * _F32_BYTES,
        values_v.unsafe_bitcast[UInt8](),
    )
    _submit_bytes(
        tid,
        gate.unsafe_offset(first_token * width).unsafe_bitcast[UInt8](),
        rows * width * _F16_BYTES,
        gate_v.unsafe_bitcast[UInt8](),
    )


@inline(.always)
def _submit_tile_store(
    tid: UInt32,
    normed_v: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    first_token: Int,
    rows: Int,
    width: Int,
):
    """Stores `rows` tokens from the buffer to `first_token` on."""
    _submit_bytes(
        tid,
        normed_v.unsafe_bitcast[UInt8](),
        rows * width * _F16_BYTES,
        output.unsafe_offset(first_token * width).unsafe_bitcast[UInt8](),
    )


@inline(.never)
def kda_gated_norm_body[
    num_cores: Int, tile_tokens: Int = _TILE_TOKENS
](
    values: Pointer[Float32, MutUnsafeAnyOrigin],
    gate: Pointer[Float16, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    tokens: Int,
    num_heads: Int,
    head_dim: Int,
    epsilon: Float32,
):
    """One NSP's tokens of `output[t, h] = gated_rms_norm(values[t, h])`.

    `values` and `gate` and `output` are `[tokens, num_heads * head_dim]`,
    `weight` is `[head_dim]`; `head_dim` must be a multiple of 64. A device
    body: it runs on the threads of the launch it is called from, so a layer
    kernel can call it as a stage after the chunk stage and before `o_proj`.
    The stage allocates its VTCM from the base, so a caller must not hold VTCM
    across it. A core without tokens returns; ordering across cores is the
    layer's global barrier.
    """
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var run = split_range(core, tokens, num_cores)
    var count = run[1] - run[0]
    if count <= 0:
        return

    var width = num_heads * head_dim
    var vtcm = VTCMAllocator()
    var weight_v = vtcm.alloc[Float32](head_dim)
    var budget = vtcm.remaining() - 2 * HVX_VECTOR_SIZE
    var tile = max(
        1,
        min(
            tile_tokens,
            budget // (2 * width * (_F32_BYTES + 2 * _F16_BYTES)),
        ),
    )
    var values_v = vtcm.alloc[Float32](2 * tile * width)
    var gate_v = vtcm.alloc[Float16](2 * tile * width)
    var normed_v = vtcm.alloc[Float16](2 * tile * width)
    var num_tiles = ceildiv(count, tile)

    if tid == DMA_THREAD:
        _submit_bytes(
            tid,
            weight.unsafe_bitcast[UInt8](),
            head_dim * _F32_BYTES,
            weight_v.unsafe_bitcast[UInt8](),
        )
        _submit_tile_loads(
            tid, values, gate, values_v, gate_v, run[0], min(tile, count), width
        )
        _ = hexagon_dm_wait()
    sync_threads(tid)

    for i in range(num_tiles):
        var parity = i % 2
        var rows = min(tile, count - i * tile)
        if is_compute:
            var mine = split_range(
                Int(tid), rows * num_heads, NUM_COMPUTE_THREADS
            )
            var base = parity * tile * width
            for unit in range(mine[0], mine[1]):
                var row = base + unit * head_dim
                _gated_rms_norm(
                    values_v.unsafe_offset(row),
                    gate_v.unsafe_offset(row),
                    weight_v,
                    normed_v.unsafe_offset(row),
                    head_dim,
                    epsilon,
                )
        elif tid == DMA_THREAD:
            if i + 1 < num_tiles:
                var next = (i + 1) * tile
                _submit_tile_loads(
                    tid,
                    values,
                    gate,
                    values_v.unsafe_offset((1 - parity) * tile * width),
                    gate_v.unsafe_offset((1 - parity) * tile * width),
                    run[0] + next,
                    min(tile, count - next),
                    width,
                )
            if i > 0:
                _submit_tile_store(
                    tid,
                    normed_v.unsafe_offset((1 - parity) * tile * width),
                    output,
                    run[0] + (i - 1) * tile,
                    tile,
                    width,
                )
            _ = hexagon_dm_wait()
        sync_threads(tid)

    if tid == DMA_THREAD:
        var last = num_tiles - 1
        _submit_tile_store(
            tid,
            normed_v.unsafe_offset((last % 2) * tile * width),
            output,
            run[0] + last * tile,
            count - last * tile,
            width,
        )
        _ = hexagon_dm_wait()


def kda_gated_norm_kernel[
    num_cores: Int, tile_tokens: Int = _TILE_TOKENS
](
    values: Pointer[Float32, MutUnsafeAnyOrigin],
    gate: Pointer[Float16, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    tokens: Int,
    num_heads: Int,
    head_dim: Int,
    epsilon: Float32,
):
    """Launches `kda_gated_norm_body`."""
    kda_gated_norm_body[num_cores, tile_tokens](
        values, gate, weight, output, tokens, num_heads, head_dim, epsilon
    )


def kda_gated_norm[
    num_cores: Int = DRAGONFLY_NUM_CORES
](
    values: Pointer[Float32, MutUnsafeAnyOrigin],
    gate: Pointer[Float16, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    tokens: Int,
    num_heads: Int,
    head_dim: Int,
    epsilon: Float32,
    ctx: DeviceContext,
) raises:
    """Launches `kda_gated_norm_kernel` over `num_cores` NSPs."""
    if head_dim % 64 != 0:
        raise Error(
            "kda_gated_norm: head_dim must be a multiple of 64, got ", head_dim
        )
    comptime func = kda_gated_norm_kernel[num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        values,
        gate,
        weight,
        output,
        tokens,
        num_heads,
        head_dim,
        epsilon,
    )
