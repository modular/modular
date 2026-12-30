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
"""`mo.ple.gather.mxfp4` registration. See `.gather`'s module docstring for
the pack format and kernel shape this dispatches into."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext

from .._device import DRAGONFLY
from .gather import ple_gather_mxfp4, ple_mxfp4_bytes_per_row


@extensibility.register("mo.ple.gather.mxfp4", DRAGONFLY)
struct PLEGatherMxfp4:
    """Gathers `row_ids.dim_size(0)` rows of width `K` from a Dragonfly-native
    MXFP4-packed PLE n-gram table and dequantizes them to FP16 on-device
    before returning -- there is no separate scale tensor, the same
    embedded-scale convention `mo.matmul.mxfp6` already uses (scale bytes
    live inside each row, not in a sibling tensor).

    `K` is a comptime parameter (the real PLE table's row width is 160 --
    `ple_embed_dim=2560 / ngram_heads=16`, exactly 5 blocks of 32), mirroring
    `mo.matmul.mxfp6`'s own comptime `format`/`fold_gelu_gate_up` convention.
    """

    @staticmethod
    def execute[
        K: Int,
    ](
        output: Some[Output & Tensor],
        table: Some[Input & Tensor],
        row_ids: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(table), TileTensorable)
        comptime assert conforms_to(type_of(row_ids), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(table).dtype == DType.uint8
        comptime assert type_of(table).rank == 2
        comptime assert type_of(row_ids).dtype == DType.int32
        comptime assert type_of(row_ids).rank == 1
        comptime assert (
            K > 0 and K % 32 == 0
        ), "mo.ple.gather.mxfp4: K must be a positive multiple of 32"

        var expected_row_bytes = ple_mxfp4_bytes_per_row(K)
        var table_row_bytes = Int(table.shape()[1].value())
        if table_row_bytes != expected_row_bytes:
            raise Error(
                "mo.ple.gather.mxfp4: table row width must be K // 32 + K //"
                " 2 = "
                + String(expected_row_bytes)
                + " bytes, got "
                + String(table_row_bytes)
            )

        var num_indices = Int(row_ids.shape()[0].value())
        if (
            Int(output.shape()[0].value()) != num_indices
            or Int(output.shape()[1].value()) != K
        ):
            raise Error(
                "mo.ple.gather.mxfp4: output shape must be [num_indices, K] = ["
                + String(num_indices)
                + ", "
                + String(K)
                + "], got ["
                + String(Int(output.shape()[0].value()))
                + ", "
                + String(Int(output.shape()[1].value()))
                + "]"
            )

        ple_gather_mxfp4[K=K](
            output.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            table.to_tile_tensor[.uint8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            row_ids.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_indices,
            Int(table.shape()[0].value()),
            ctx,
        )
