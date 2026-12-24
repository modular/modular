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

"""QAIC implementation of cache-free RoPE with explicit position IDs."""

import extensibility

from max.algorithm import elementwise
from max.gpu.host import DeviceContext

from extensibility import Input, Output, Tensor, TileTensorable
from layout import Coord, coord_to_index_list
from std.utils.index import IndexList

from ._device import DRAGONFLY
from .rope_split_store import VW, _rope_one_head


def rope_with_position_ids_npu[
    dtype: DType,
    freq_dtype: DType,
    //,
    interleaved: Bool,
](
    input: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs_cis: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    position_ids: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    total_tokens: Int,
    num_heads: Int,
    head_dim: Int,
    rotary_dim: Int,
    ctx: DeviceContext,
) raises:
    """Rotates one `(token, head)` pair per QAIC work item.

    Explicit IDs select the coefficient row. Ragged metadata is deliberately
    absent from this launcher: it is ABI metadata, not position arithmetic.

    Each `freqs_cis` row holds `rotary_dim / 2` interleaved (cos, sin)
    pairs. The leading `rotary_dim` channels of each head rotate and
    `[rotary_dim, head_dim)` copies through unchanged; `rotary_dim ==
    head_dim` is full-width RoPE.
    """
    if rotary_dim <= 0 or rotary_dim % 2 != 0 or rotary_dim > head_dim:
        raise Error(
            "rope_with_position_ids_npu: rotary_dim must be even, positive,"
            " and at most head_dim"
        )
    var p_input = input
    var p_freqs = freqs_cis
    var p_ids = position_ids
    var p_output = output
    var v_heads = num_heads
    var v_dim = head_dim
    var v_rd = rotary_dim

    @__allow_legacy_any_origin_fields
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {
        var p_input,
        var p_freqs,
        var p_ids,
        var p_output,
        var v_heads,
        var v_dim,
        var v_rd,
    }:
        var index = rebind[IndexList[2]](coord_to_index_list(coord))
        var token = index[0]
        var head = index[1]
        var pos = Int(p_ids.unsafe_offset(token)[])
        var input_off = token * (v_heads * v_dim) + head * v_dim
        _rope_one_head[interleaved=interleaved, W=VW](
            p_input,
            input_off,
            p_output,
            input_off,
            p_freqs,
            pos * v_rd,
            v_rd,
            v_dim,
        )

    elementwise[simd_width=1](body, Coord(total_tokens, num_heads), ctx)


@extensibility.register("rope.ragged.with_position_id", DRAGONFLY)
struct RopeRaggedWithPositionId:
    @staticmethod
    def execute[
        interleaved: Bool
    ](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        start_pos: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        position_ids: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(start_pos), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(position_ids), TileTensorable)
        comptime out_dtype = type_of(output).dtype
        comptime in_dtype = type_of(input).dtype
        comptime freq_dtype = type_of(freqs_cis).dtype
        comptime assert type_of(output).rank == 3
        comptime assert type_of(input).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(start_pos).rank == 1
        comptime assert type_of(start_pos).dtype == DType.uint32
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(position_ids).rank == 2
        comptime if ctx.target.is_cpu():
            raise Error(
                "rope.ragged.with_position_id: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            in_dtype == .float16 and out_dtype == .float16
        ), "rope.ragged.with_position_id on QAIC: fp16 input and output only"
        comptime assert (
            freq_dtype == .float16 or freq_dtype == .float32
        ), "rope.ragged.with_position_id on QAIC: fp16 or fp32 frequencies only"

        # These are required by the shared ABI. Explicit IDs alone select rows.
        _ = input_row_offsets
        _ = start_pos

        var total_tokens = Int(Int(input.shape()[0].value()))
        var num_heads = Int(Int(input.shape()[1].value()))
        var head_dim = Int(Int(input.shape()[2].value()))
        var freq_dim = Int(Int(freqs_cis.shape()[1].value()))
        if head_dim % 2 != 0:
            raise Error(
                "rope.ragged.with_position_id on QAIC: even head dimension "
                "required"
            )
        # A narrower table is partial RoPE: the leading `freq_dim` channels
        # of each head rotate and the rest pass through.
        if freq_dim <= 0 or freq_dim % 2 != 0 or freq_dim > head_dim:
            raise Error(
                "rope.ragged.with_position_id on QAIC: freqs_cis width must be"
                " even, positive, and at most head_dim"
            )
        if total_tokens == 0 or num_heads == 0:
            return

        rope_with_position_ids_npu[interleaved=interleaved](
            input.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            freqs_cis.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            position_ids.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            output.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[in_dtype]]()
            .as_unsafe_any_origin(),
            total_tokens,
            num_heads,
            head_dim,
            freq_dim,
            ctx,
        )
