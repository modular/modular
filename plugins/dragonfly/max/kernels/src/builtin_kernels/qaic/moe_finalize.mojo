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
"""`moe.finalize` for dragonfly: the restore gather and the weighted combine of an
MoE layer's expert outputs, in one launch.

    output[t, h] = sum_k router_weight[t, k] * down[restore_order[t * K + k], h]

`down` holds the expert outputs in expert-sorted order, so a token's rows are
scattered. The DMA thread gathers them a row per descriptor into the VTCM tile
that `moe.combine` stages a dense slab into, and the rest is that kernel's
pipeline.
"""

from qaic_max._qaic_target_info import default_qaic_accelerator
from std.sys import size_of

import extensibility
from extensibility import Input, Output, TileTensorable

from ._device import DRAGONFLY
from .declarative import LaunchConfig, _num_cores
from .moe_combine import ExpertRows, combine_pipeline
from .utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps


@fieldwise_init
struct GatheredExpertRows(ExpertRows, TrivialRegisterPassable):
    """Expert outputs in expert-sorted order, `[num_rows, hidden]`, with the
    row of each (token, k) slot in `restore_order`."""

    var base: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var restore_order: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin]
    var top_k: Int
    var row_bytes: Int
    var num_rows: Int

    @inline(.always)
    def submit(
        self,
        thread_id: UInt32,
        first_token: Int,
        num_tokens: Int,
        dst: MutPointer[UInt8, _],
    ) -> UInt32:
        var first_slot = first_token * self.top_k
        var num_slots = num_tokens * self.top_k
        var handle: UInt32 = 0
        for slot in range(num_slots):
            var row = self.restore_order.unsafe_offset(first_slot + slot)[]
            # "safe" keeps the check in a default build: past the bounds, the
            # copy would read outside `down` with no error. Compared as Int64:
            # `Int` is 32 bits on the device, so a uint32 narrowed first could
            # wrap into range.
            debug_assert[assert_mode="safe"](
                Int64(row) < Int64(self.num_rows),
                "moe.finalize: restore_token_order out of bounds",
            )
            # Only the final descriptor is an ordering point, so its handle
            # covers the whole tile.
            handle = DMAOps.submit_2d_region(
                thread_id,
                self.base.unsafe_offset(Int(row) * self.row_bytes),
                dst.unsafe_offset(slot * self.row_bytes),
                1,
                UInt32(self.row_bytes),
                UInt32(self.row_bytes),
                UInt32(self.row_bytes),
                slot == num_slots - 1,
                slot > 0,
                0,
            )
        return handle


def finalize_kernel[
    dtype: DType,
    weight_dtype: DType,
    out_dtype: DType,
    //,
    acc_dtype: DType,
    num_cores: Int,
](
    down_ddr: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
    restore_order_ddr: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    router_weight_ddr: ImmPointer[
        Scalar[weight_dtype], ImmUnsafeUntrackedOrigin
    ],
    output_ddr: MutPointer[Scalar[out_dtype], MutUnsafeUntrackedOrigin],
    num_tokens: Int,
    top_k: Int,
    hidden: Int,
):
    """Runs `moe.finalize` on the device.

    Parameters:
        dtype: DType of the expert outputs.
        weight_dtype: DType of the router weights.
        out_dtype: DType of the combined output.
        acc_dtype: DType the sum accumulates in.
        num_cores: The number of cores the tokens are split over.

    Args:
        down_ddr: Expert outputs in expert-sorted order,
            `[num_tokens * top_k, hidden]`.
        restore_order_ddr: The row of `down_ddr` for slot `token * top_k + k`,
            `[num_tokens * top_k]`.
        router_weight_ddr: Routing weights, `[num_tokens, top_k]`.
        output_ddr: The combined output, `[num_tokens, hidden]`.
        num_tokens: The number of tokens.
        top_k: The number of experts per token.
        hidden: The width of a row.
    """
    comptime elem_size = size_of[dtype, target=default_qaic_accelerator()]()
    combine_pipeline[dtype=dtype, acc_dtype=acc_dtype, num_cores=num_cores](
        GatheredExpertRows(
            down_ddr.unsafe_bitcast[UInt8](),
            restore_order_ddr,
            top_k,
            hidden * elem_size,
            num_tokens * top_k,
        ),
        router_weight_ddr,
        output_ddr,
        num_tokens,
        top_k,
        hidden,
    )


def finalize_check_shapes(
    *,
    num_tokens: Int,
    hidden: Int,
    down_rows: Int,
    down_hidden: Int,
    restore_rows: Int,
    weight_tokens: Int,
    top_k: Int,
) raises:
    """Checks the operand shapes of `moe.finalize` against its output's.

    Args:
        num_tokens: The rows of the output.
        hidden: The width of the output.
        down_rows: The rows of `down`.
        down_hidden: The width of `down`.
        restore_rows: The length of `restore_token_order`.
        weight_tokens: The rows of `router_weight`.
        top_k: The width of `router_weight`.

    Raises:
        If `down` isn't `[tokens * top_k, hidden]`, `restore_token_order`
        `[tokens * top_k]` and `router_weight` `[tokens, top_k]` for a
        `[tokens, hidden]` output.
    """
    if weight_tokens != num_tokens:
        raise Error(
            "moe.finalize: router_weight must be [tokens, top_k] for a"
            " [tokens, hidden] output"
        )
    if down_rows != num_tokens * top_k or down_hidden != hidden:
        raise Error(
            "moe.finalize: down must be [tokens * top_k, hidden] for a"
            " [tokens, hidden] output"
        )
    if restore_rows != num_tokens * top_k:
        raise Error(
            "moe.finalize: restore_token_order must be [tokens * top_k]"
        )


def finalize_check_dense(
    *,
    hidden: Int,
    top_k: Int,
    output_row_stride: Int,
    output_stride: Int,
    down_row_stride: Int,
    down_stride: Int,
    restore_stride: Int,
    weight_row_stride: Int,
    weight_stride: Int,
) raises:
    """Checks that every operand of `moe.finalize` is dense.

    The kernel addresses row `r` of an operand at `r * width`, which is only
    the caller's addressing when no operand is a strided view.

    Args:
        hidden: The width of the output and of `down`.
        top_k: The width of `router_weight`.
        output_row_stride: The stride between rows of the output.
        output_stride: The stride between elements of an output row.
        down_row_stride: The stride between rows of `down`.
        down_stride: The stride between elements of a `down` row.
        restore_stride: The stride between elements of `restore_token_order`.
        weight_row_stride: The stride between rows of `router_weight`.
        weight_stride: The stride between elements of a `router_weight` row.

    Raises:
        If an operand's strides are not those of a dense row-major tensor.
    """
    if output_row_stride != hidden or output_stride != 1:
        raise Error("moe.finalize: the output must be dense, not a view")
    if down_row_stride != hidden or down_stride != 1:
        raise Error("moe.finalize: down must be dense, not a view")
    if restore_stride != 1:
        raise Error(
            "moe.finalize: restore_token_order must be dense, not a view"
        )
    if weight_row_stride != top_k or weight_stride != 1:
        raise Error("moe.finalize: router_weight must be dense, not a view")


# The output shape comes from the explicit `out_types` at the `ops.custom` call
# site, as it does for the builtin, so no shape function is registered.
@extensibility.register("moe.finalize", DRAGONFLY)
struct MoeFinalizeOp:
    """Sums each token's expert outputs, read through `restore_token_order` and
    weighted by its router weights, with a float32 accumulator: `moe.finalize`.

    Its registration is scoped to the Dragonfly device, so a finalize on another
    device in the same graph keeps the builtin. Unlike the builtin, a term
    whose weight is exactly 0 is skipped, so a non-finite row with a zero
    weight does not reach the sum.
    """

    @staticmethod
    def execute_configuration(
        output: Some[TileTensorable],
        down: Some[TileTensorable],
        restore_token_order: Some[TileTensorable],
        router_weight: Some[TileTensorable],
    ) raises -> LaunchConfig:
        """Returns a launch on one core per token, up to every core, with every
        thread of each core; the device body splits the tokens among them.

        Raises:
            If `finalize_check_shapes` refuses the shapes, or
            `finalize_check_dense` the strides.
        """
        var num_tokens = Int(output.shape()[0].value())
        var output_view = output.to_tile_tensor()
        var down_view = down.to_tile_tensor()
        var weight_view = router_weight.to_tile_tensor()
        finalize_check_dense(
            hidden=Int(output.shape()[1].value()),
            top_k=Int(router_weight.shape()[1].value()),
            output_row_stride=Int(output_view.dynamic_stride(0)),
            output_stride=Int(output_view.dynamic_stride(1)),
            down_row_stride=Int(down_view.dynamic_stride(0)),
            down_stride=Int(down_view.dynamic_stride(1)),
            restore_stride=Int(
                restore_token_order.to_tile_tensor().dynamic_stride(0)
            ),
            weight_row_stride=Int(weight_view.dynamic_stride(0)),
            weight_stride=Int(weight_view.dynamic_stride(1)),
        )
        finalize_check_shapes(
            num_tokens=num_tokens,
            hidden=Int(output.shape()[1].value()),
            down_rows=Int(down.shape()[0].value()),
            down_hidden=Int(down.shape()[1].value()),
            restore_rows=Int(restore_token_order.shape()[0].value()),
            weight_tokens=Int(router_weight.shape()[0].value()),
            top_k=Int(router_weight.shape()[1].value()),
        )
        return LaunchConfig(num_cores=_num_cores(num_tokens))

    @staticmethod
    def execute_device(
        output: Some[Output & TileTensorable],
        down: Some[Input & TileTensorable],
        restore_token_order: Some[Input & TileTensorable],
        router_weight: Some[Input & TileTensorable],
    ):
        comptime assert (
            type_of(output).rank == 2
            and type_of(down).rank == 2
            and type_of(restore_token_order).rank == 1
            and type_of(router_weight).rank == 2
        ), (
            "moe.finalize: output, down, restore_token_order and router_weight"
            " are 2D, 2D, 1D, 2D"
        )
        comptime dtype = type_of(down).dtype
        comptime weight_dtype = type_of(router_weight).dtype
        comptime out_dtype = type_of(output).dtype
        comptime assert (
            dtype in (DType.float16, DType.float32)
            and weight_dtype in (DType.float16, DType.float32)
            and out_dtype in (DType.float16, DType.float32)
        ), "moe.finalize: float16 and float32 only"
        comptime assert (
            type_of(restore_token_order).dtype == DType.uint32
        ), "moe.finalize: restore_token_order is uint32"
        var num_tokens = Int(output.shape()[0].value())
        var hidden = Int(output.shape()[1].value())
        var top_k = Int(router_weight.shape()[1].value())
        # Splitting the tokens over every core leaves cores past `num_tokens`
        # idle, so the kernel runs only on the cores `execute_configuration`
        # asks for.
        finalize_kernel[acc_dtype=DType.float32, num_cores=DRAGONFLY_NUM_CORES](
            down.to_tile_tensor().as_imm().unsafe_ptr(),
            restore_token_order.to_tile_tensor[DType.uint32]()
            .as_imm()
            .unsafe_ptr(),
            router_weight.to_tile_tensor().as_imm().unsafe_ptr(),
            output.to_tile_tensor().unsafe_ptr(),
            num_tokens,
            top_k,
            hidden,
        )
