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
"""Dragonfly fp16 batched matmul, derived from the per-slice v3 matmul.

Registered as the `mo.batch_matmul` overlay (no-fusion variant of
`MOGGKernelAPI.mojo`'s `mo.batch_matmul` register block).

GPT-2 emits two `mo.batch_matmul` shapes per attention layer, both with
`transpose_b=false`:
  - Q · Kᵀ : [B, H, seq, D] · [B, H, D, seq] → [B, H, seq, seq]
  - attn·V : [B, H, seq, seq] · [B, H, seq, D] → [B, H, seq, D]

This kernel handles them by looping over the leading [B, H] dims and
dispatching the v3 2-D `matmul` for each slice.
"""

import extensibility
from max.gpu.host import DeviceContext
from extensibility import Input, Output, Tensor, TileTensorable

# Re-use the v3 matmul host wrapper from the sibling matmul kernel.
from ._device import DRAGONFLY
from .matmul import matmul as _matmul_2d
from .utils import DRAGONFLY_NUM_CORES


@extensibility.register("mo.batch_matmul", DRAGONFLY)
struct BatchMatmul:
    @staticmethod
    def execute[
        transpose_b: Bool,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime rank = type_of(c).rank
        comptime assert type_of(a).rank == rank
        comptime assert type_of(b).rank == rank
        comptime assert (
            type_of(c).dtype == .float16
        ), "mo.batch_matmul on QAIC: fp16 only"

        var m = Int32(Int(a.shape()[rank - 2].value()))
        var k = Int32(Int(a.shape()[rank - 1].value()))
        var n: Int32
        comptime if transpose_b:
            n = Int32(Int(b.shape()[rank - 2].value()))
        else:
            n = Int32(Int(b.shape()[rank - 1].value()))

        var num_batches = 1
        comptime for i in range(rank - 2):
            num_batches *= Int(a.shape()[i].value())

        var a_slice = Int(m) * Int(k)
        var b_slice = Int(n) * Int(k)
        var c_slice = Int(m) * Int(n)

        var a_ptr = (
            a.to_tile_tensor[type_of(c).dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var b_ptr = (
            b.to_tile_tensor[type_of(c).dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var c_ptr = c.to_tile_tensor().as_unsafe_any_origin().unsafe_ptr()

        for i in range(num_batches):
            _matmul_2d[
                num_cores=DRAGONFLY_NUM_CORES,
                tile_mode=1,
                b_transposed=transpose_b,
            ](
                c_ptr.unsafe_offset(i * c_slice),
                a_ptr.unsafe_offset(i * a_slice),
                b_ptr.unsafe_offset(i * b_slice),
                m,
                k,
                n,
                ctx,
            )
