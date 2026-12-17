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
"""GLM-5.3-Flash's `lm_head` for a decode step of several sequences, every
row's logits the one-row launch's.

Target: AI100 (aic100); compiles for AI200 (aic200). Cores and HVX threads
come from the target.

The graph's head (`mo.matmul`, an all-gather, then a cast to fp32) gives a
sequence other logits in a step of several sequences than alone, twice:
`mo.matmul` takes the HMX path for several rows of a vocab shard this wide
(19360 columns), whose sums differ from the one-row GEMV's in the last fp16
bit, and the cast's HVX path widens through the qf32 format, which leaves
stray low mantissa bits on the values it takes. Two ops replace them:

- `matmul.glm53.gemv_rows`: `x @ w.T` through `gemv_rows`, the GEMV that
  `mo.matmul` runs for one row, and for more the batched GEMV per group of
  up to eight rows (every output the one-row GEMV's fp32 dot product in the
  same order).
- `elementwise.glm53.widen_f16`: fp16 to fp32 by the exact `vcvt`
  conversion (`mhc._widen_f16`).
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import (
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps
from .common import NUM_COMPUTE_THREADS, split_range
from .layer_common import F16Ptr, F32Ptr, gemv_rows
from .mhc import _widen_f16

comptime _LANES: Int = 64
"""fp16 lanes of one HVX vector, the widen's unit."""

comptime _WIDEN_CHUNK: Int = 8192
"""Elements one thread moves through VTCM at a time in the widen."""


@inline(.never)
def glm53_gemv_rows_kernel[
    num_cores: Int
](C: F16Ptr, A: F16Ptr, B: F16Ptr, K: Int, N: Int, rows: Int):
    """`C[rows, N] = A[rows, K] @ B[N, K].T` through `gemv_rows`."""
    gemv_rows[num_cores](C, A, B, K, N, rows)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _widen_chunk(dst: F32Ptr, src: F16Ptr, count: Int):
    """`dst[i] = fp32(src[i])` exactly over `count` elements in VTCM, whole
    vectors."""
    for i in range(0, count, _LANES):
        dst.unsafe_store[width=_LANES](
            i, _widen_f16(src.unsafe_load[width=_LANES](i))
        )


@inline(.never)
def glm53_widen_f16_kernel[
    num_cores: Int
](dst: F32Ptr, src: F16Ptr, count: Int):
    """`dst[i] = fp32(src[i])`, exactly, for `count` (a multiple of 64)
    elements: each HVX thread takes a run of whole vectors and moves it
    through VTCM a chunk at a time."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var worker = Int(npu_core_idx()) * NUM_COMPUTE_THREADS + tid
    var vecs = split_range(worker, count // _LANES, cores * NUM_COMPUTE_THREADS)
    var vtcm = VTCMAllocator()
    var src_v = vtcm.alloc[Float16](NUM_COMPUTE_THREADS * _WIDEN_CHUNK)
    var dst_v = vtcm.alloc[Float32](NUM_COMPUTE_THREADS * _WIDEN_CHUNK)
    src_v = src_v.unsafe_offset(tid * _WIDEN_CHUNK)
    dst_v = dst_v.unsafe_offset(tid * _WIDEN_CHUNK)
    var begin = vecs[0] * _LANES
    var end = vecs[1] * _LANES
    while begin < end:
        var n = min(_WIDEN_CHUNK, end - begin)
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(tid),
                src.unsafe_offset(begin).unsafe_bitcast[UInt8](),
                n * 2,
                src_v.unsafe_bitcast[UInt8](),
                0,
            )
        )
        _widen_chunk(dst_v, src_v, n)
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(tid),
                dst_v.unsafe_bitcast[UInt8](),
                n * 4,
                dst.unsafe_offset(begin).unsafe_bitcast[UInt8](),
                0,
            )
        )
        begin += n


@extensibility.register("matmul.glm53.gemv_rows", DRAGONFLY)
struct Glm53GemvRows:
    """`output [T, N] = x [T, K] @ w [N, K].T`, all fp16, `w` in its stored
    layout; see the module docstring. `K` must be a multiple of 64."""

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        w: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "matmul.glm53.gemv_rows"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(w), TileTensorable)
        comptime assert type_of(output).dtype == .float16
        comptime assert type_of(x).dtype == .float16
        comptime assert type_of(w).dtype == .float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(x).rank == 2
        comptime assert type_of(w).rank == 2
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var rows = Int(x.shape()[0].value())
        var K = Int(x.shape()[1].value())
        var N = Int(w.shape()[0].value())
        if Int(w.shape()[1].value()) != K or K % 64 != 0:
            raise Error(name, ": w must be [N, K] with K a multiple of 64")
        if (
            Int(output.shape()[0].value()) != rows
            or Int(output.shape()[1].value()) != N
        ):
            raise Error(name, ": output must be [T, N]")
        if rows == 0:
            return
        comptime kernel = glm53_gemv_rows_kernel[DRAGONFLY_NUM_CORES]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            compiled,
            output.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            x.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            w.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            K,
            N,
            rows,
        )


@extensibility.register("elementwise.glm53.widen_f16", DRAGONFLY)
struct Glm53WidenF16:
    """`output = fp32(x)` for a rank-2 fp16 `x`, exactly; see the module
    docstring. The element count must be a multiple of 64."""

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "elementwise.glm53.widen_f16"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert type_of(output).dtype == .float32
        comptime assert type_of(x).dtype == .float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(x).rank == 2
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var count = Int(x.shape()[0].value()) * Int(x.shape()[1].value())
        if count % _LANES != 0:
            raise Error(name, ": ", count, " elements, not whole vectors")
        if count == 0:
            return
        comptime kernel = glm53_widen_f16_kernel[DRAGONFLY_NUM_CORES]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            compiled,
            output.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            x.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            count,
        )
