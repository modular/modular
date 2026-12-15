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
"""QAIC overlay for `attention.masked_flash_attention_gpu`.

Routes the standard MAX MaskedFlashAttention op to our `flash_attention`
kernel via `flash_attention_dispatch`. BSHD `[B, S_q, H, D]` Q/O,
`[B, S_kv, Hkv, D]` K/V (GQA supported). The MAX-side `mask` is consumed by
the GC pattern but ignored here — `flash_attention` synthesizes the causal
mask internally.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from layout import TileTensor
from max.gpu.host import DeviceContext

from ._device import DRAGONFLY
from .attention._mha_per_tile import FA_NUM_CORES
from .attention.mha import flash_attention_dispatch


@extensibility.register("attention.masked_flash_attention_gpu", DRAGONFLY)
struct MaskedFlashAttentionGPU:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        mask: Some[Input & Tensor],
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(mask), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime rank = type_of(output).rank
        comptime assert type_of(q).rank == rank
        comptime assert type_of(k).rank == rank
        comptime assert type_of(v).rank == rank
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "masked_flash_attention_gpu: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            dtype == .float16
        ), "masked_flash_attention_gpu on QAIC: fp16 only"
        comptime assert (
            rank == 4
        ), "masked_flash_attention_gpu on QAIC: only rank-4 BSHD supported"

        _ = mask  # mask unused; causal mask synthesized inside flash_attention

        # Stage scale as a 32-wide fp16 vec on device. flash_attention loads
        # it with one HVX load[width=32] inside the softmax pass.
        # Pass scale inline as a scalar (broadcast on-device); a small device
        # buffer descriptor here triggers a QAIC completion-path hazard under
        # async submission ("Response hdr size is zero" / QS_ERROR).
        flash_attention_dispatch[num_cores=FA_NUM_CORES](
            _pointer_tile(output.to_tile_tensor()),
            _pointer_tile(q.to_tile_tensor[dtype]()),
            _pointer_tile(k.to_tile_tensor[dtype]()),
            _pointer_tile(v.to_tile_tensor[dtype]()),
            scale.cast[.float16](),
            ctx,
        )


@inline(.always)
def _pointer_tile(
    tile: TileTensor[address_space=.generic, ...],
) -> TileTensor[tile.dtype, tile.LayoutType, MutUnsafeAnyOrigin]:
    """Rebuilds `tile` as a mutable view over its pointer.

    `flash_attention_dispatch` takes pointer-backed tiles, so a projected
    argument with another storage policy aborts here at run time.
    """
    return TileTensor[tile.dtype, tile.LayoutType, MutUnsafeAnyOrigin](
        ptr=tile.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeAnyOrigin](),
        layout=tile.layout,
    )
