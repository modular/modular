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
"""`matmul.mxfp8.grouped`: a block-diagonal (grouped) projection on the fixed
MXFP8 grid, `C[:, g*r:(g+1)*r] = A[:, g*k:(g+1)*k] @ B[g*r:(g+1)*r, :]^T` for
each of `groups` groups.

Target: dragonfly (AI100 aic100 and AI200 aic200).

This is the GPU's grouped low-rank output projection (`wo_a`,
`deepseekV41/layers/attention.py` `_GroupedWoA`). Each group is
one `matmul.mxfp8` call on its slice: the HVX GEMV for decode rows, the tiled
fixed-grid decompress for prefill. A group's `r` rows are whole 32-row tiles
of the grid, so its weights are one contiguous byte range.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from std.math import ceildiv

from max.gpu.host import DeviceContext

from .._device import DRAGONFLY
from ..mxfp8 import (
    MXFP8_BLOCK_SIZE,
    MXFP8_NUM_BYTES_PER_CHUNK,
    MXFP8_NUM_ELEMENTS_PER_CHUNK,
)
from ..utils import DRAGONFLY_NUM_CORES
from .adapter import matmul


def matmul_mxfp8_grouped[
    num_cores: Int = DRAGONFLY_NUM_CORES
](
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    a: Pointer[Float16, MutUnsafeAnyOrigin],
    b: Pointer[UInt8, MutUnsafeAnyOrigin],
    m: Int,
    k: Int,
    r: Int,
    groups: Int,
    ctx: DeviceContext,
) raises:
    """`c [m, groups * r] fp16 = blockdiag(a [m, groups * k]) @ b^T`, `b` the
    fixed MXFP8 grid of all `groups * r` rows of `k` values.

    A group's activations and outputs are strided column blocks when `m > 1`
    and the matmul takes no leading dimension, so `m > 1` needs `groups` 1.
    """
    comptime k_chunk = MXFP8_NUM_ELEMENTS_PER_CHUNK // MXFP8_BLOCK_SIZE
    if r % MXFP8_BLOCK_SIZE != 0:
        raise Error(
            "matmul.mxfp8.grouped: rows per group must be a multiple of ",
            MXFP8_BLOCK_SIZE,
        )
    # TODO(dsv41): `m > 1` with several groups needs a strided A and C in the
    # matmul; the TP8 layout has one group per SoC, so it never takes it.
    if m > 1 and groups > 1:
        raise Error(
            "matmul.mxfp8.grouped: several groups need one activation row"
        )
    var group_bytes = (
        (r // MXFP8_BLOCK_SIZE)
        * ceildiv(k, k_chunk)
        * MXFP8_NUM_BYTES_PER_CHUNK
    )
    for g in range(groups):
        matmul[
            num_cores=num_cores,
            tile_mode=1,
            b_transposed=True,
            b_mxfp8=True,
        ](
            c.unsafe_offset(g * r),
            a.unsafe_offset(g * k),
            b.unsafe_offset(g * group_bytes).unsafe_bitcast[Float16](),
            Int32(m),
            Int32(k),
            Int32(r),
            ctx,
        )


@extensibility.register("matmul.mxfp8.grouped", DRAGONFLY)
struct MatmulMxfp8Grouped:
    """Block-diagonal MXFP8 projection (see the module docstring).

    Output `c [M, groups * r]` fp16. Values: `a [M, groups * k]` fp16, `b`
    uint8 (the fixed MXFP8 grid of all `groups * r` rows, `matmul.mxfp8`'s
    layout), `b_scale` uint8 (unread: the grid carries its scales).
    Parameter `groups`."""

    @staticmethod
    def execute[
        groups: Int,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_scale: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(c).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(b).rank == 2
        comptime assert type_of(b).dtype == DType.uint8
        comptime assert groups > 0, "groups must be positive"
        comptime k_chunk = MXFP8_NUM_ELEMENTS_PER_CHUNK // MXFP8_BLOCK_SIZE
        _ = b_scale
        var m = Int(a.shape()[0].value())
        var a_cols = Int(a.shape()[1].value())
        var c_cols = Int(c.shape()[1].value())
        if a_cols % groups != 0 or c_cols % groups != 0:
            raise Error(
                "matmul.mxfp8.grouped: a and c columns must split into groups"
            )
        var k = a_cols // groups
        var r = c_cols // groups
        var expected = (
            ceildiv(c_cols, MXFP8_BLOCK_SIZE)
            * ceildiv(k, k_chunk)
            * MXFP8_NUM_BYTES_PER_CHUNK
        )
        var b_bytes = Int(b.shape()[0].value()) * Int(b.shape()[1].value())
        if b_bytes != expected:
            raise Error(
                (
                    "matmul.mxfp8.grouped: b must be the fixed MXFP8 grid of"
                    " groups * r rows of k values, got "
                ),
                b_bytes,
                " bytes, expected ",
                expected,
            )
        matmul_mxfp8_grouped(
            c.to_tile_tensor[.float16]().as_unsafe_any_origin().unsafe_ptr(),
            a.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            b.to_tile_tensor[.uint8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            m,
            k,
            r,
            groups,
            ctx,
        )
