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
"""`moka.mega_ffn_nvfp4[recipe, ...]`, the op the graph compiler's
`MokaMegaFFNPattern` emits for the NVFP4 MoE FFN chain
(`grouped_matmul_swiglu_nvfp4` into `grouped_matmul_block_scaled`) once its
dispatch names a recipe. The op generates the fused kernel from that recipe
(`megaffn_recipe.mojo`) when the graph compiler elaborates it, and runs it
for launches within the recipe's rows per expert; a larger launch runs the
parent's `mega_ffn_nvfp4_dispatch`. Each keeps its arrival counters in its
own half of the persistent buffer, so a launch only ever inherits counter
state from an earlier launch of the same kernel."""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from std.math import ceildiv

from max.gpu.host import DeviceContext
from layout import Idx, TileTensor, row_major

from linalg.fp4_utils import (
    NVFP4_SF_DTYPE,
    NVFP4_SF_VECTOR_SIZE,
    SF_ATOM_K,
    SF_ATOM_M,
)
from linalg.swiglu_activation import get_swiglu_activation

from mega_ffn.mega_ffn_matmul import mega_ffn_nvfp4_dispatch
from mega_ffn.mega_ffn_scheduler import ATOMIC_PAD, POST_SELF_CLEAN_UP

from moka_recipe_megaffn.block_ops_ffn import TOKEN_BLOCK
from moka_recipe_megaffn.megaffn_plan import GRID, SLOTS, megaffn_plan_nvfp4
from moka_recipe_megaffn.megaffn_recipe import (
    RecipePlan,
    find_megaffn_recipe,
    megaffn_recipe,
)


@always_inline
def _mut_tile(
    tile: TileTensor[mut=True, address_space=.generic, ...],
) -> TileTensor[tile.dtype, tile.LayoutType, MutAnyOrigin]:
    return TileTensor[tile.dtype, tile.LayoutType, MutAnyOrigin](
        ptr=tile.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        layout=tile.layout,
    )


@always_inline
def _imm_tile(
    tile: TileTensor[address_space=.generic, ...],
) -> TileTensor[tile.dtype, tile.LayoutType, ImmAnyOrigin]:
    return TileTensor[tile.dtype, tile.LayoutType, ImmAnyOrigin](
        ptr=tile.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmAnyOrigin](),
        layout=tile.layout,
    )


@extensibility.register(
    "moka.mega_ffn_nvfp4", extensibility.CUDA & extensibility.arch("sm_100a")
)
struct MokaMegaFfnNvfp4:
    """Registers `moka.mega_ffn_nvfp4` with the graph compiler."""

    @staticmethod
    def execute[
        recipe: StaticString,
        activation: StaticString,
        swiglu_alpha: Float32,
        swiglu_limit: Float32,
        prefill_dynamic_claim: Bool,
    ](
        output: Some[Output & Tensor],
        hidden_states: Some[Input & Tensor],
        gate_up_weight: Some[Input & Tensor],
        gate_up_a_scales: Some[Input & Tensor],
        gate_up_b_scales: Some[Input & Tensor],
        down_weight: Some[Input & Tensor],
        down_b_scales: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        a_scale_offsets: Some[Input & Tensor],
        gate_up_expert_scales: Some[Input & Tensor],
        down_expert_scales: Some[Input & Tensor],
        c_input_scales: Some[Input & Tensor],
        estimated_total_m: UInt32,
        num_active_experts: UInt32,
        arrival_count: Some[MutableInput & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Runs `out = down(swiglu(gate_up(hidden_states)))` for the routed
        experts in one launch.

        Parameters:
            recipe: The recipe's name in `megaffn_recipes()`; another name
                fails the compile.
            activation: The gate_up leg's activation name.
            swiglu_alpha: The activation's alpha constant.
            swiglu_limit: The activation's clamp limit.
            prefill_dynamic_claim: Whether the parent's 2-CTA prefill walk
                claims its tiles from a shared counter.

        Args:
            output: `(M, N2)` bf16.
            hidden_states: NVFP4 tokens `(M, K1 / 2)` uint8.
            gate_up_weight: Permuted W13 `(E, N1, K1 / 2)` uint8.
            gate_up_a_scales: The tokens' 5-D E4M3 scale tile.
            gate_up_b_scales: W13's 6-D E4M3 scale tile.
            down_weight: W2 `(E, N2, N1 / 4)` uint8.
            down_b_scales: W2's 6-D E4M3 scale tile.
            expert_start_indices: Each expert's first row, `(E + 1,)` uint32.
            expert_ids: The active experts' ids, `(E,)` int32.
            a_scale_offsets: Each expert's first 128-row scale block, `(E,)`.
            gate_up_expert_scales: The gate_up leg's scale per expert, f32.
            down_expert_scales: The down leg's scale per expert, f32.
            c_input_scales: The intermediate's NVFP4 input scale per expert.
            estimated_total_m: The routed rows, on the host.
            num_active_experts: The active experts, on the host.
            arrival_count: The persistent arrival counters, zeroed once: the
                dispatch's half, then the recipe kernel's.
            ctx: The device context.
        """
        comptime assert (
            find_megaffn_recipe(recipe) >= 0
        ), "moka.mega_ffn_nvfp4: no recipe of this name"
        comptime r = megaffn_recipe(recipe)
        comptime assert ctx.target.is_gpu(), "moka.mega_ffn_nvfp4 runs on GPUs"
        comptime assert (
            type_of(hidden_states).dtype == .uint8
            and type_of(gate_up_weight).dtype == .uint8
            and type_of(down_weight).dtype == .uint8
            and type_of(gate_up_a_scales).dtype == NVFP4_SF_DTYPE
        ), "the recipe takes NVFP4 tokens and weights"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden_states), TileTensorable)
        comptime assert conforms_to(type_of(gate_up_weight), TileTensorable)
        comptime assert conforms_to(type_of(gate_up_a_scales), TileTensorable)
        comptime assert conforms_to(type_of(gate_up_b_scales), TileTensorable)
        comptime assert conforms_to(type_of(down_weight), TileTensorable)
        comptime assert conforms_to(type_of(down_b_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(a_scale_offsets), TileTensorable)
        comptime assert conforms_to(
            type_of(gate_up_expert_scales), TileTensorable
        )
        comptime assert conforms_to(type_of(down_expert_scales), TileTensorable)
        comptime assert conforms_to(type_of(c_input_scales), TileTensorable)
        comptime assert conforms_to(type_of(arrival_count), TileTensorable)
        comptime assert type_of(output).dtype == .bfloat16
        comptime assert type_of(c_input_scales).dtype == .float32

        comptime num_experts = type_of(gate_up_weight)._shape_types[
            0
        ].static_value
        comptime moe_dim = (
            type_of(gate_up_weight)._shape_types[1].static_value // 2
        )
        comptime packed_k2 = type_of(down_weight)._shape_types[2].static_value
        comptime assert packed_k2 == moe_dim // 2
        comptime k_groups = ceildiv(moe_dim, NVFP4_SF_VECTOR_SIZE * SF_ATOM_K)

        var num_active = Int(num_active_experts)
        if num_active == 0:
            return
        var m_total = Int(hidden_states.shape()[0].value())
        var half_words = Int(arrival_count.shape()[0].value()) // 2
        if (ceildiv(m_total, 8) + num_experts + 1) * ATOMIC_PAD > half_words:
            raise Error(
                "moka.mega_ffn_nvfp4: ",
                m_total,
                " routed rows overflow a kernel's ",
                half_words,
                " arrival counter words; raise the graph's max_total_m",
            )

        var a_scale_rows = Int(gate_up_a_scales.shape()[0].value())
        var c_packed_buf = ctx.enqueue_create_buffer[DType.uint8](
            m_total * packed_k2
        )
        var c_packed = TileTensor(
            c_packed_buf.unsafe_ptr(),
            row_major(Int64(m_total), Idx[packed_k2]),
        )
        var c_scales_buf = ctx.enqueue_create_buffer[NVFP4_SF_DTYPE](
            a_scale_rows * k_groups * SF_ATOM_M[0] * SF_ATOM_M[1] * SF_ATOM_K
        )
        var c_scales = TileTensor(
            c_scales_buf.unsafe_ptr(),
            row_major(
                Int64(a_scale_rows),
                Idx[k_groups],
                Idx[SF_ATOM_M[0]],
                Idx[SF_ATOM_M[1]],
                Idx[SF_ATOM_K],
            ),
        )
        var dispatch_counters = (
            arrival_count.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        var recipe_counters = dispatch_counters.unsafe_offset(half_words)
        comptime act = get_swiglu_activation[
            activation, swiglu_alpha, swiglu_limit
        ]

        var c = _mut_tile(output.to_tile_tensor[.bfloat16]())
        var a = _imm_tile(hidden_states.to_tile_tensor[.uint8]().as_imm())
        var w13 = _imm_tile(gate_up_weight.to_tile_tensor[.uint8]().as_imm())
        var w2 = _imm_tile(down_weight.to_tile_tensor[.uint8]().as_imm())
        var a_sf = _imm_tile(
            gate_up_a_scales.to_tile_tensor[NVFP4_SF_DTYPE]().as_imm()
        )
        var w13_sf = _imm_tile(
            gate_up_b_scales.to_tile_tensor[NVFP4_SF_DTYPE]().as_imm()
        )
        var w2_sf = _imm_tile(
            down_b_scales.to_tile_tensor[NVFP4_SF_DTYPE]().as_imm()
        )
        var offs = _imm_tile(
            expert_start_indices.to_tile_tensor[.uint32]().as_imm()
        )
        var aso = _imm_tile(a_scale_offsets.to_tile_tensor[.uint32]().as_imm())
        var ids = _imm_tile(expert_ids.to_tile_tensor[.int32]().as_imm())
        var es1 = _imm_tile(
            gate_up_expert_scales.to_tile_tensor[.float32]().as_imm()
        )
        var es2 = _imm_tile(
            down_expert_scales.to_tile_tensor[.float32]().as_imm()
        )
        var c_in = _imm_tile(c_input_scales.to_tile_tensor[.float32]().as_imm())

        if (
            Int(estimated_total_m) <= num_active * r.max_tokens_per_expert
            and ceildiv(m_total, TOKEN_BLOCK) + num_experts <= SLOTS
            and ctx.device().multiprocessor_count() >= GRID
        ):
            megaffn_plan_nvfp4[
                num_experts=num_experts,
                clean_up=POST_SELF_CLEAN_UP,
                activation=act,
                Source=RecipePlan,
            ](
                c,
                c_packed,
                c_scales,
                a,
                w13,
                w2,
                a_sf,
                w13_sf,
                w2_sf,
                offs,
                aso,
                ids,
                es1,
                es2,
                c_in,
                num_active,
                ctx,
                recipe_counters,
            )
        else:
            mega_ffn_nvfp4_dispatch[
                num_experts=num_experts,
                transpose_b=True,
                activation=act,
                prefill_dynamic_claim=prefill_dynamic_claim,
            ](
                c,
                c_packed,
                c_scales,
                a,
                w13,
                w2,
                a_sf,
                w13_sf,
                w2_sf,
                offs,
                aso,
                ids,
                es1,
                es2,
                c_in,
                num_active,
                Int(estimated_total_m),
                ctx,
                dispatch_counters,
            )
        _ = c_packed_buf^
        _ = c_scales_buf^
