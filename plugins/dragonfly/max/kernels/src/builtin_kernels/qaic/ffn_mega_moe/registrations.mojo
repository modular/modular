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
"""`moe.ffn.mega` and `moe.ffn.mega.combine` registrations: the fused
MoE FFN on dragonfly. The builtin `moe.expert.ffn` runs the same body, as a
declarative op (`MoEExpertFFNOp`).

`moe.ffn.mega` replaces `gmm(gate_up) -> gated activation -> gmm(down)`
of the routed expert branch with one dispatch; `moe.ffn.mega.combine`
additionally absorbs the un-permute gather and `moe.combine` after it,
taking `restore_token_order` and the router weights and returning the
combined `[num_tokens, hidden]` (plus the partials scratch it needs as a
second output, so the graph owns the allocation: at least `[total_tokens,
hidden]`, and every further whole `[total_tokens, hidden]` plane lets the
kernel split one expert's `moe_dim` into one more slice when the routed rows
leave cores idle).
Its `a_load` parameter (`FFN_A_LOAD_*`, `ffn_io.mojo`) can also absorb the
input-permute gather before it: `a` is then `x`, `[num_tokens, hidden]`,
read through `token_expert_order`.
Operand conventions follow `matmul.grouped.ragged`
(`grouped_matmul_ragged.mojo`):

  a:                    [total_tokens, hidden]   expert-contiguous activations
  w_gate_up:            [E_w, 2*moe_dim, hidden] gate rows then up rows
  w_down:               [E_w, hidden, moe_dim]
  c:                    [total_tokens, hidden]
  expert_start_indices: [E + 1]                  row boundaries in a / c
  expert_ids:           [E]                      slot -> weight index, -1 idle

`E` is the slot count and `E_w <= E` the number of experts in the weight
stacks; an expert-parallel shard passes only its own experts.

The output shape comes from the `ops.custom` call site's `out_types`, so no
shape function is registered. `loss_scale_recip` is the integer reciprocal
of the activation's loss scale (1 for the routed branch), as in
`matmul.gelu_gate_up_down_gemv`. `activation` (default `gelu_tanh`; also `silu`)
names the gated activation, with `swiglu_alpha` and `swiglu_limit` as its
constants.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from std.math import ceildiv
from std.os import abort
from max.gpu.host import DeviceContext
from qaic_max.qshim import LOG_MASK_FATAL, qshim_log

from .._device import DRAGONFLY
from ..declarative import LaunchConfig
from .ffn_activation import ffn_act_type, get_ffn_activation
from .ffn_gemv_arm import ffn_gemv_arm_applies, ffn_gemv_combine_dispatch
from .ffn_io import FFN_A_LOAD_GATHER_BATCH, FFN_A_LOAD_PERMUTED
from .ffn_mega import (
    FFN_NUM_CORES,
    _round_up,
    ffn_mega_check,
    ffn_mega_combine_dispatch,
    ffn_mega_device,
    ffn_mega_dispatch,
)
from .ffn_tile_config import ffn_find_tile, ffn_select_tile
from ..mxfp4 import MXFP4_NUM_BYTES_PER_CHUNK
from ..mxfp6 import (
    MXFP6_BLOCK_SIZE,
    MXFP6_NUM_BYTES_PER_CHUNK,
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
)

# `matmul.mxfp6`/`matmul.grouped.ragged.mxfp6`'s own derivation
# (`matmul/registrations.mojo`, `grouped_matmul_ragged.mojo`): K-elements per
# chunk, reimplemented here rather than imported per this file's existing
# independence from those modules.
comptime _MXFP6_CHUNK_K: Int = MXFP6_NUM_ELEMENTS_PER_CHUNK // MXFP6_BLOCK_SIZE


@extensibility.register("moe.ffn.mega", DRAGONFLY)
struct FFNMegaMoE:
    @staticmethod
    def execute[
        loss_scale_recip: Int = 1,
        activation: StaticString = "gelu_tanh",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(expert_usage_stats).dtype == DType.uint32
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "moe.ffn.mega: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            type_of(c).dtype == .float16
        ), "moe.ffn.mega on QAIC: fp16 only"
        _ = expert_usage_stats

        var hidden = Int(Int(w_down.shape()[1].value()))
        var moe_dim = Int(Int(w_down.shape()[2].value()))
        var num_total_experts = Int(Int(expert_ids.shape()[0].value()))
        var total_tokens = Int(Int(a.shape()[0].value()))

        if (
            Int(Int(w_gate_up.shape()[1].value())) != 2 * moe_dim
            or Int(Int(w_gate_up.shape()[2].value())) != hidden
        ):
            raise Error(
                "moe.ffn.mega: w_gate_up must be [E, 2*moe_dim, hidden]"
            )
        if Int(Int(w_gate_up.shape()[0].value())) != Int(
            Int(w_down.shape()[0].value())
        ):
            raise Error(
                "moe.ffn.mega: w_gate_up and w_down expert counts differ"
            )
        if (
            Int(Int(expert_start_indices.shape()[0].value()))
            != num_total_experts + 1
        ):
            raise Error(
                "moe.ffn.mega: expert_start_indices must have E + 1 entries"
            )
        if Int(Int(c.shape()[0].value())) != total_tokens:
            raise Error("moe.ffn.mega: c and a token counts differ")
        if Int(Int(a.shape()[1].value())) != hidden:
            raise Error("moe.ffn.mega: a must be [T, hidden]")
        if Int(Int(c.shape()[1].value())) != hidden:
            raise Error("moe.ffn.mega: c must be [T, hidden]")

        var cfg = ffn_select_tile(hidden, moe_dim, total_tokens, False)
        comptime act = get_ffn_activation[
            activation, swiglu_alpha, swiglu_limit
        ]
        ffn_mega_dispatch[loss_scale_recip=loss_scale_recip, act=act](
            ctx,
            a.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            w_gate_up.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            w_down.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            c.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_start_indices.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            expert_ids.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_total_experts,
            hidden,
            moe_dim,
            total_tokens,
            cfg.mc,
            cfg.kc1,
            cfg.nc2,
            cfg.ncg,
            cfg.ncgu,
            cfg.hmx_strips,
            cfg.nc1,
            cfg.arb,
            cfg.a_stages,
            cfg.bd_slots,
        )


@extensibility.register("moe.ffn.mega.combine", DRAGONFLY)
struct FFNMegaMoECombine:
    @staticmethod
    def execute[
        top_k: Int,
        loss_scale_recip: Int = 1,
        a_load: Int = FFN_A_LOAD_PERMUTED,
        activation: StaticString = "gelu_tanh",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
    ](
        c: Some[Output & Tensor],
        partials: Some[Output & Tensor],
        a: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        restore_token_order: Some[Input & Tensor],
        router_weight: Some[Input & Tensor],
        token_expert_order: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(partials), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(router_weight), TileTensorable)
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(partials).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(expert_usage_stats).dtype == DType.uint32
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(router_weight).rank == 2
        comptime assert type_of(token_expert_order).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "moe.ffn.mega.combine: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert top_k >= 1, "moe.ffn.mega.combine: top_k >= 1"
        comptime assert (
            a_load >= FFN_A_LOAD_PERMUTED and a_load <= FFN_A_LOAD_GATHER_BATCH
        ), "moe.ffn.mega.combine: unknown a_load"
        _ = expert_usage_stats

        var hidden = Int(Int(w_down.shape()[1].value()))
        var moe_dim = Int(Int(w_down.shape()[2].value()))
        var num_total_experts = Int(Int(expert_ids.shape()[0].value()))
        var num_tokens = Int(Int(router_weight.shape()[0].value()))
        var total_tokens = num_tokens * top_k

        if (
            Int(Int(w_gate_up.shape()[1].value())) != 2 * moe_dim
            or Int(Int(w_gate_up.shape()[2].value())) != hidden
        ):
            raise Error(
                "moe.ffn.mega.combine: w_gate_up must be [E, 2*moe_dim, hidden]"
            )
        if Int(Int(w_gate_up.shape()[0].value())) != Int(
            Int(w_down.shape()[0].value())
        ):
            raise Error(
                "moe.ffn.mega.combine: w_gate_up and w_down expert counts"
                " differ"
            )
        if (
            Int(Int(expert_start_indices.shape()[0].value()))
            != num_total_experts + 1
        ):
            raise Error(
                "moe.ffn.mega.combine: expert_start_indices must have E + 1"
                " entries"
            )
        if Int(Int(a.shape()[1].value())) != hidden:
            raise Error("moe.ffn.mega.combine: a must be [T, hidden]")
        if Int(Int(router_weight.shape()[1].value())) != top_k:
            raise Error(
                "moe.ffn.mega.combine: router_weight must be [num_tokens,"
                " top_k]"
            )
        comptime if a_load == FFN_A_LOAD_PERMUTED:
            if Int(Int(a.shape()[0].value())) != total_tokens:
                raise Error(
                    "moe.ffn.mega.combine: a must hold num_tokens * top_k rows"
                )
        else:
            if Int(Int(a.shape()[0].value())) != num_tokens:
                raise Error(
                    "moe.ffn.mega.combine: a must be [num_tokens, hidden]"
                    " when a_load gathers"
                )
            if Int(Int(token_expert_order.shape()[0].value())) != total_tokens:
                raise Error(
                    "moe.ffn.mega.combine: token_expert_order must have T"
                    " entries"
                )
        if Int(Int(restore_token_order.shape()[0].value())) != total_tokens:
            raise Error(
                "moe.ffn.mega.combine: restore_token_order must have T entries"
            )
        if (
            Int(Int(c.shape()[0].value())) != num_tokens
            or Int(Int(c.shape()[1].value())) != hidden
        ):
            raise Error("moe.ffn.mega.combine: c must be [num_tokens, hidden]")
        if Int(Int(partials.shape()[1].value())) != hidden:
            raise Error("moe.ffn.mega.combine: partials must be [*, hidden]")
        if Int(Int(partials.shape()[0].value())) < total_tokens:
            raise Error("moe.ffn.mega.combine: partials must be [>= T, hidden]")
        var cfg = ffn_select_tile(hidden, moe_dim, total_tokens, False)
        comptime act = get_ffn_activation[
            activation, swiglu_alpha, swiglu_limit
        ]
        ffn_mega_combine_dispatch[
            TOP_K=top_k,
            loss_scale_recip=loss_scale_recip,
            A_LOAD=a_load,
            act=act,
        ](
            ctx,
            a.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            w_gate_up.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            w_down.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            c.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            partials.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_start_indices.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            expert_ids.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            restore_token_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            router_weight.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            token_expert_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_total_experts,
            hidden,
            moe_dim,
            cfg.mc,
            cfg.kc1,
            cfg.nc2,
            cfg.ncg,
            cfg.ncgu,
            num_tokens,
            Int(Int(partials.shape()[0].value())),
            cfg.hmx_strips,
            cfg.nc1,
            cfg.arb,
            cfg.a_stages,
            cfg.bd_slots,
        )


@extensibility.register("moe.ffn.mega.mxfp6", DRAGONFLY)
struct FFNMegaMoEMxfp6Op:
    """MXFP6-packed counterpart of `moe.ffn.mega`, as a declarative op, so it
    can be a call inside a graph blob. See `declarative.mojo` for the
    entry-point contract. A separate struct, not a relaxation of
    `FFNMegaMoE`'s fp16-only assert -- the operand dtypes themselves differ,
    so the two ops can never share one overload set.

    `w_gate_up`/`w_down` are the real Gemma4 checkpoint's MXFP6
    packed-crouton grid, byte-for-byte `matmul.mxfp6`/`matmul.grouped.
    ragged.mxfp6`'s own contract (`matmul/registrations.mojo`,
    `grouped_matmul_ragged.mojo`): `[E_w, ceildiv(N, 32), ceildiv(K, 128) *
    1600]` `uint16`, one grid per expert --

      w_gate_up: `N = 2 * round32(moe_dim, 32)` (gate rows, independently
          padded to a 32-row tile boundary, THEN up rows, same padding --
          `Mxfp6Linear`/`padded_tile_dim`'s real checkpoint convention,
          `gemma4/layers/mxfp6_linear.py`, NOT the tight `2 * moe_dim` the
          fp16 op's `w_gate_up` uses), `K = hidden`.
      w_down:    `N = hidden`, `K = moe_dim` (real, unpadded -- `down_proj`
          has no leg split, so its own packed K never gets gate/up's leg
          padding).

    The stacks hold `E_w <= E` experts, `E` being `expert_ids`' slot count:
    each slot's `expert_ids` value is its expert's row in the stacks, or -1
    for a slot with no work, so an expert-parallel shard passes only its own
    experts.

    `b_scale_gu`/`b_scale_dn` are accepted for op-signature symmetry with
    `matmul.mxfp6`/`matmul.grouped.ragged.mxfp6` but never read (each
    chunk carries its own scale inline). `moe_dim` arrives as a plain
    runtime scalar operand (`moe_dim_scalar`), the same convention
    `flash_attention_ragged`'s own `layer_idx: TensorValue` uses
    (`max/python/max/nn/_graph_ops/__init__.py`, received here as a bare `UInt32`
    parameter rather than a tensor argument) -- not a comptime parameter, and
    not derived from a tensor shape: unlike the fp16 op (`w_down`'s dimension 2
    directly gives the real, unpacked `moe_dim`), the MXFP6 grid's own tensor
    dims are tile/chunk COUNTS, not the real dimension, so any real `moe_dim`
    in `(640, 768]` packs to the same chunk count and the value cannot be
    recovered from `w_gate_up`/`w_down`'s shape. This is unlike `top_k`
    (`FFNMegaMoECombineMxfp6.execute`'s own comptime parameter), which
    genuinely IS load-bearing at compile time downstream
    (`ffn_combine.mojo`'s `ffn_combine_tile_align[TOP_K]` does real
    compile-time alignment arithmetic with it) -- `moe_dim` has no such
    downstream comptime consumer.

    The host op it replaced chose the tile point on the host with
    `ffn_select_tile`. The device entry point runs the same search
    (`ffn_find_tile`) on every thread, so both pick the same point, and
    `execute_configuration` runs it on the host first so that a shape with no
    legal point fails before the launch. Unlike most declarative ops, the host
    op's struct is deleted, not kept unregistered (see `declarative.mojo`), so
    a rollback reverts this struct; `ffn_mega_dispatch` still launches the
    same body.
    """

    @staticmethod
    def execute_configuration(
        c: Some[Tensor],
        a: Some[Tensor],
        w_gate_up: Some[Tensor],
        w_down: Some[Tensor],
        moe_dim_scalar: UInt32,
        b_scale_gu: Some[Tensor],
        b_scale_dn: Some[Tensor],
        expert_start_indices: Some[Tensor],
        expert_ids: Some[Tensor],
        expert_usage_stats: Some[Tensor],
    ) raises -> LaunchConfig:
        """Returns a launch on every thread of every core; the device body
        deals the `(expert, row tile)` work units over the cores.

        Raises:
            If the operand shapes disagree, a weight stack doesn't hold the
            MXFP6 grid of `moe_dim` and `hidden`, or no tile point fits the
            VTCM budget at this shape.
        """
        var moe_dim = Int(moe_dim_scalar)
        if moe_dim <= 0:
            raise Error("moe.ffn.mega.mxfp6: moe_dim must be positive")

        var hidden = Int(a.shape()[1].value())
        var num_total_experts = Int(expert_ids.shape()[0].value())
        var total_tokens = Int(a.shape()[0].value())
        var leg = _round_up(moe_dim, 32)

        if (
            Int(expert_start_indices.shape()[0].value())
            != num_total_experts + 1
        ):
            raise Error(
                "moe.ffn.mega.mxfp6: expert_start_indices must have E + 1"
                " entries"
            )
        if Int(c.shape()[0].value()) != total_tokens:
            raise Error("moe.ffn.mega.mxfp6: c and a token counts differ")
        if Int(c.shape()[1].value()) != hidden:
            raise Error("moe.ffn.mega.mxfp6: c must be [T, hidden]")
        var num_weight_experts = Int(w_gate_up.shape()[0].value())
        if num_weight_experts != Int(w_down.shape()[0].value()):
            raise Error(
                "moe.ffn.mega.mxfp6: w_gate_up and w_down expert counts differ"
            )

        # `b`'s fixed-grid contract, per expert (mirrors `matmul.grouped.
        # ragged.mxfp6`'s own check exactly, `grouped_matmul_ragged.mojo`) --
        # `w_gate_up` at `(N=2*leg, K=hidden)`, `w_down` at `(N=hidden,
        # K=moe_dim)`.
        var expected_bytes_gu = (
            num_weight_experts
            * ceildiv(2 * leg, MXFP6_BLOCK_SIZE)
            * ceildiv(hidden, _MXFP6_CHUNK_K)
            * MXFP6_NUM_BYTES_PER_CHUNK
        )
        var gu_bytes = (
            num_weight_experts
            * Int(w_gate_up.shape()[1].value())
            * Int(w_gate_up.shape()[2].value())
            * 2
        )
        if gu_bytes != expected_bytes_gu:
            raise Error(
                (
                    "moe.ffn.mega.mxfp6: w_gate_up byte size must equal"
                    " num_weight_experts * ceildiv(2 * round32(moe_dim, 32),"
                    " 32) * ceildiv(hidden, 128) * 3200, got "
                ),
                gu_bytes,
                " expected ",
                expected_bytes_gu,
            )
        var expected_bytes_dn = (
            num_weight_experts
            * ceildiv(hidden, MXFP6_BLOCK_SIZE)
            * ceildiv(moe_dim, _MXFP6_CHUNK_K)
            * MXFP6_NUM_BYTES_PER_CHUNK
        )
        var dn_bytes = (
            num_weight_experts
            * Int(w_down.shape()[1].value())
            * Int(w_down.shape()[2].value())
            * 2
        )
        if dn_bytes != expected_bytes_dn:
            raise Error(
                (
                    "moe.ffn.mega.mxfp6: w_down byte size must equal"
                    " num_weight_experts * ceildiv(hidden, 32) *"
                    " ceildiv(moe_dim, 128) * 3200, got "
                ),
                dn_bytes,
                " expected ",
                expected_bytes_dn,
            )

        var cfg = ffn_select_tile(hidden, moe_dim, total_tokens, True)
        ffn_mega_check[B_MXFP6=True](
            hidden,
            moe_dim,
            cfg.kc1,
            cfg.ncg,
            cfg.ncgu,
            num_total_experts,
            total_tokens,
        )
        return LaunchConfig(num_cores=FFN_NUM_CORES)

    @staticmethod
    def execute_device[
        format: Int,
        loss_scale_recip: Int = 1,
        activation: StaticString = "gelu_tanh",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
    ](
        c: Some[Output & TileTensorable],
        a: Some[Input & TileTensorable],
        w_gate_up: Some[Input & TileTensorable],
        w_down: Some[Input & TileTensorable],
        moe_dim_scalar: UInt32,
        b_scale_gu: Some[Input & TileTensorable],
        b_scale_dn: Some[Input & TileTensorable],
        expert_start_indices: Some[Input & TileTensorable],
        expert_ids: Some[Input & TileTensorable],
        expert_usage_stats: Some[Input & TileTensorable],
    ):
        comptime assert (
            format == 0
        ), "moe.ffn.mega.mxfp6: only format=0 (E2M3) is supported"
        comptime assert (
            type_of(c).rank == 2
            and type_of(a).rank == 2
            and type_of(w_gate_up).rank == 3
            and type_of(w_down).rank == 3
            and type_of(b_scale_gu).rank == 2
            and type_of(b_scale_dn).rank == 2
            and type_of(expert_start_indices).rank == 1
            and type_of(expert_ids).rank == 1
            and type_of(expert_usage_stats).rank == 1
        ), "moe.ffn.mega.mxfp6: operand rank mismatch"
        comptime assert (
            type_of(c).dtype == .float16 and type_of(a).dtype == .float16
        ), "moe.ffn.mega.mxfp6: a and c must be fp16"
        comptime assert (
            type_of(w_gate_up).dtype == .uint16
            and type_of(w_down).dtype == .uint16
        ), "moe.ffn.mega.mxfp6: the weights must be grids viewed as uint16"
        comptime assert (
            type_of(b_scale_gu).dtype == .uint8
            and type_of(b_scale_dn).dtype == .uint8
        ), "moe.ffn.mega.mxfp6: b_scale_gu and b_scale_dn must be uint8"
        comptime assert (
            type_of(expert_start_indices).dtype == .uint32
            and type_of(expert_ids).dtype == .int32
            and type_of(expert_usage_stats).dtype == .uint32
        ), "moe.ffn.mega.mxfp6: index dtype mismatch"
        _ = b_scale_gu
        _ = b_scale_dn
        _ = expert_usage_stats

        var moe_dim = Int(moe_dim_scalar)
        var hidden = Int(a.shape()[1].value())
        var total_tokens = Int(a.shape()[0].value())
        # `execute_configuration` found a tile point at this shape with the
        # same search.
        # TODO(HWB-1301): Every thread runs the whole search, 30 to 50 us per
        # launch more than the host op it replaced. Replace it with a cheaper
        # device-side tile choice.
        var found = ffn_find_tile(hidden, moe_dim, total_tokens, True)
        if not found:
            # Unreachable while the host and the device run the same search;
            # fail the launch rather than leave `c` unwritten.
            comptime msg: StaticString = "moe.ffn.mega.mxfp6: no tile point"
            qshim_log(LOG_MASK_FATAL, msg.unsafe_ptr())
            abort()
        if case .some(cfg) = found:
            comptime F16 = Pointer[Float16, MutUnsafeAnyOrigin]
            comptime act = get_ffn_activation[
                activation, swiglu_alpha, swiglu_limit
            ]
            # The output is mutable already; `rebind` only names its
            # concrete pointer type.
            # TODO(HWB-505): Drop the mutable casts of the inputs and the
            # unsafe origins once `ffn_mega_device` takes untracked-origin
            # pointers, immutable for its inputs.
            #
            # `remap_roles` puts the vector lanes on threads 0-3, where the
            # other kernels run vector code. A core has four HVX contexts. In
            # a graph blob, the default layout (lanes on threads 1-4) and a
            # neighbor call on threads 0-3 need five, and the blob hangs.
            ffn_mega_device[
                loss_scale_recip=loss_scale_recip, B_MXFP6=True, act=act
            ](
                rebind[F16](
                    a.to_tile_tensor()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .as_unsafe_any_origin()
                ),
                w_gate_up.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
                .unsafe_bitcast[Float16](),
                w_down.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
                .unsafe_bitcast[Float16](),
                rebind[F16](
                    c.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
                ),
                rebind[Pointer[UInt32, MutUnsafeAnyOrigin]](
                    expert_start_indices.to_tile_tensor()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .as_unsafe_any_origin()
                ),
                rebind[Pointer[Int32, MutUnsafeAnyOrigin]](
                    expert_ids.to_tile_tensor()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .as_unsafe_any_origin()
                ),
                Int(expert_ids.shape()[0].value()),
                hidden,
                moe_dim,
                cfg.mc,
                cfg.kc1,
                cfg.nc2,
                cfg.ncg,
                cfg.ncgu,
                cfg.nc1,
                cfg.arb,
                cfg.a_stages,
                cfg.bd_slots,
                cfg.hmx_strips,
                FFN_NUM_CORES,
                remap_roles=True,
            )


def _expert_ffn_configuration(
    output: Some[Tensor],
    a: Some[Tensor],
    w_gate_up: Some[Tensor],
    w_down: Some[Tensor],
    expert_start_indices: Some[Tensor],
    expert_ids: Some[Tensor],
) raises -> LaunchConfig:
    """Checks the `moe.expert.ffn` operand shapes and that a tile point fits,
    and returns a launch on every thread of every core.

    Raises:
        If the operand shapes disagree, or no tile point fits the VTCM
        budget at this shape.
    """
    var hidden = Int(w_down.shape()[1].value())
    var moe_dim = Int(w_down.shape()[2].value())
    var num_total_experts = Int(expert_ids.shape()[0].value())
    var total_tokens = Int(a.shape()[0].value())

    if (
        Int(w_gate_up.shape()[1].value()) != 2 * moe_dim
        or Int(w_gate_up.shape()[2].value()) != hidden
    ):
        raise Error("moe.expert.ffn: w_gate_up must be [E, 2*moe_dim, hidden]")
    if Int(w_gate_up.shape()[0].value()) != Int(w_down.shape()[0].value()):
        raise Error("moe.expert.ffn: w_gate_up and w_down expert counts differ")
    if Int(expert_start_indices.shape()[0].value()) != num_total_experts + 1:
        raise Error(
            "moe.expert.ffn: expert_start_indices must have E + 1 entries"
        )
    if Int(a.shape()[1].value()) != hidden:
        raise Error("moe.expert.ffn: a must be [T, hidden]")
    if (
        Int(output.shape()[0].value()) != total_tokens
        or Int(output.shape()[1].value()) != hidden
    ):
        raise Error("moe.expert.ffn: output must be [T, hidden]")

    if total_tokens > 0:
        var cfg = ffn_select_tile(hidden, moe_dim, total_tokens, False)
        ffn_mega_check[B_MXFP6=False](
            hidden,
            moe_dim,
            cfg.kc1,
            cfg.ncg,
            cfg.ncgu,
            num_total_experts,
            total_tokens,
        )
    return LaunchConfig(num_cores=FFN_NUM_CORES)


def _run_expert_ffn[
    act: ffn_act_type,
    INTERLEAVED: Bool,
    GATE_UP_BIAS: Bool,
](
    output: Some[Output & TileTensorable],
    a: Some[Input & TileTensorable],
    w_gate_up: Some[Input & TileTensorable],
    w_down: Some[Input & TileTensorable],
    expert_start_indices: Some[Input & TileTensorable],
    expert_ids: Some[Input & TileTensorable],
    gu_bias: Optional[Pointer[Float16, MutUnsafeAnyOrigin]],
):
    """Runs `moe.ffn.mega`'s fp16 body for one `moe.expert.ffn` variant."""
    var hidden = Int(w_down.shape()[1].value())
    var moe_dim = Int(w_down.shape()[2].value())
    var total_tokens = Int(a.shape()[0].value())
    if total_tokens == 0:
        return
    # `execute_configuration` found a tile point at this shape with the
    # same search.
    # TODO(HWB-1301): Every thread runs the whole search. Replace it with
    # a cheaper device-side tile choice.
    var found = ffn_find_tile(hidden, moe_dim, total_tokens, False)
    if not found:
        # Unreachable while the host and the device run the same search;
        # fail the launch rather than leave `output` unwritten.
        comptime msg: StaticString = "moe.expert.ffn: no tile point"
        qshim_log(LOG_MASK_FATAL, msg.unsafe_ptr())
        abort()
    if case .some(cfg) = found:
        comptime F16 = Pointer[Float16, MutUnsafeAnyOrigin]
        # TODO(HWB-505): Drop the mutable casts of the inputs and the
        # unsafe origins once `ffn_mega_device` takes untracked-origin
        # pointers, immutable for its inputs.
        #
        # `remap_roles` keeps the vector lanes on threads 0-3, where a
        # neighbor call in a graph blob runs its vector code; see
        # `FFNMegaMoEMxfp6Op`.
        ffn_mega_device[
            loss_scale_recip=1,
            B_MXFP6=False,
            act=act,
            INTERLEAVED=INTERLEAVED,
            GATE_UP_BIAS=GATE_UP_BIAS,
        ](
            rebind[F16](
                a.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[F16](
                w_gate_up.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[F16](
                w_down.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[F16](
                output.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[Pointer[UInt32, MutUnsafeAnyOrigin]](
                expert_start_indices.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[Pointer[Int32, MutUnsafeAnyOrigin]](
                expert_ids.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            Int(expert_ids.shape()[0].value()),
            hidden,
            moe_dim,
            cfg.mc,
            cfg.kc1,
            cfg.nc2,
            cfg.ncg,
            cfg.ncgu,
            cfg.nc1,
            cfg.arb,
            cfg.a_stages,
            cfg.bd_slots,
            cfg.hmx_strips,
            FFN_NUM_CORES,
            remap_roles=True,
            gu_bias=gu_bias,
        )


@extensibility.register("moe.expert.ffn", DRAGONFLY)
struct MoEExpertFFNOp:
    """The builtin `moe.expert.ffn` on dragonfly, as a declarative op, so it
    can be a call inside a graph blob. See `declarative.mojo` for the
    entry-point contract.

    It runs `moe.ffn.mega`'s fp16 body over the same operands: `w_gate_up` is
    `[E_w, 2 * moe_dim, hidden]` with each expert's gate rows before its up
    rows, and `w_down` is `[E_w, hidden, moe_dim]`. The rows come from
    `expert_start_indices`, so rows past its last entry are not written.

    It accepts only what the kernel is tested with here: fp16, `[gate | up]`
    rows, and the unclamped `gelu_tanh` or `silu`. Other parameters fail to
    compile.

    As in `FFNMegaMoEMxfp6Op`, `execute_configuration` runs the tile search on
    the host, so a shape with no legal point fails before the launch, and the
    device runs the same search.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        a: Some[Tensor],
        w_gate_up: Some[Tensor],
        w_down: Some[Tensor],
        expert_start_indices: Some[Tensor],
        expert_ids: Some[Tensor],
        expert_usage_stats: Some[Tensor],
    ) raises -> LaunchConfig:
        """Returns a launch on every thread of every core; the device body
        deals the `(expert, row tile)` work units over the cores.

        Raises:
            If the operand shapes disagree, or no tile point fits the VTCM
            budget at this shape.
        """
        _ = expert_usage_stats
        return _expert_ffn_configuration(
            output, a, w_gate_up, w_down, expert_start_indices, expert_ids
        )

    @staticmethod
    def execute_device[
        activation: StaticString = "silu",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
        interleaved: Bool = False,
    ](
        output: Some[Output & TileTensorable],
        a: Some[Input & TileTensorable],
        w_gate_up: Some[Input & TileTensorable],
        w_down: Some[Input & TileTensorable],
        expert_start_indices: Some[Input & TileTensorable],
        expert_ids: Some[Input & TileTensorable],
        expert_usage_stats: Some[Input & TileTensorable],
    ):
        comptime assert (
            activation == "gelu_tanh" or activation == "silu"
        ), "moe.expert.ffn: gelu_tanh and silu only"
        comptime assert (
            swiglu_alpha == 0 and swiglu_limit == 0
        ), "moe.expert.ffn: no activation constants"
        comptime assert (
            not interleaved
        ), "moe.expert.ffn: each w_gate_up expert must be [gate | up]"
        comptime assert (
            type_of(output).rank == 2
            and type_of(a).rank == 2
            and type_of(w_gate_up).rank == 3
            and type_of(w_down).rank == 3
            and type_of(expert_start_indices).rank == 1
            and type_of(expert_ids).rank == 1
            and type_of(expert_usage_stats).rank == 1
        ), "moe.expert.ffn: operand rank mismatch"
        comptime assert (
            type_of(output).dtype == .float16
            and type_of(a).dtype == .float16
            and type_of(w_gate_up).dtype == .float16
            and type_of(w_down).dtype == .float16
        ), "moe.expert.ffn: fp16 only"
        comptime assert (
            type_of(expert_start_indices).dtype == .uint32
            and type_of(expert_ids).dtype == .int32
            and type_of(expert_usage_stats).dtype == .uint32
        ), "moe.expert.ffn: index dtype mismatch"
        _ = expert_usage_stats
        _run_expert_ffn[
            get_ffn_activation[activation],
            INTERLEAVED=False,
            GATE_UP_BIAS=False,
        ](output, a, w_gate_up, w_down, expert_start_indices, expert_ids, None)


@extensibility.register("moe.expert.ffn.bias", DRAGONFLY)
struct MoEExpertFFNBiasOp:
    """The builtin `moe.expert.ffn.bias` on dragonfly, as a declarative op.

    It runs `MoEExpertFFNOp`'s body with the gate/up bias added to gate and
    up before the activation. `w_gate_up` and `gate_up_bias` are `[gate |
    up]`, or with `interleaved` each expert's gate and up rows in pairs, as
    gpt-oss stores them. The down bias is not supported: the op must be
    staged without it (`has_down_bias = false`), and `down_bias` is a
    stand-in that is not read.

    It accepts fp16, and `gelu_tanh`, `silu` or `swigluoai` with the constants
    `moe.ffn.mega` supports. Other parameters fail to compile.
    """

    @staticmethod
    def execute_configuration(
        output: Some[Tensor],
        a: Some[Tensor],
        w_gate_up: Some[Tensor],
        w_down: Some[Tensor],
        gate_up_bias: Some[Tensor],
        down_bias: Some[Tensor],
        expert_start_indices: Some[Tensor],
        expert_ids: Some[Tensor],
        expert_usage_stats: Some[Tensor],
    ) raises -> LaunchConfig:
        """Returns a launch on every thread of every core.

        Raises:
            If the operand shapes disagree, or no tile point fits the VTCM
            budget at this shape.
        """
        _ = down_bias
        _ = expert_usage_stats
        if Int(gate_up_bias.shape()[0].value()) != Int(
            w_gate_up.shape()[0].value()
        ) or Int(gate_up_bias.shape()[1].value()) != Int(
            w_gate_up.shape()[1].value()
        ):
            raise Error(
                "moe.expert.ffn.bias: gate_up_bias must be [E, 2*moe_dim]"
            )
        return _expert_ffn_configuration(
            output, a, w_gate_up, w_down, expert_start_indices, expert_ids
        )

    @staticmethod
    def execute_device[
        activation: StaticString = "silu",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
        interleaved: Bool = False,
        has_down_bias: Bool = True,
    ](
        output: Some[Output & TileTensorable],
        a: Some[Input & TileTensorable],
        w_gate_up: Some[Input & TileTensorable],
        w_down: Some[Input & TileTensorable],
        gate_up_bias: Some[Input & TileTensorable],
        down_bias: Some[Input & TileTensorable],
        expert_start_indices: Some[Input & TileTensorable],
        expert_ids: Some[Input & TileTensorable],
        expert_usage_stats: Some[Input & TileTensorable],
    ):
        comptime assert (
            not has_down_bias
        ), "moe.expert.ffn.bias: no down bias on dragonfly"
        comptime assert (
            activation == "gelu_tanh"
            or activation == "silu"
            or activation == "swigluoai"
        ), "moe.expert.ffn.bias: gelu_tanh, silu and swigluoai only"
        comptime assert (
            type_of(output).rank == 2
            and type_of(a).rank == 2
            and type_of(w_gate_up).rank == 3
            and type_of(w_down).rank == 3
            and type_of(gate_up_bias).rank == 2
            and type_of(expert_start_indices).rank == 1
            and type_of(expert_ids).rank == 1
            and type_of(expert_usage_stats).rank == 1
        ), "moe.expert.ffn.bias: operand rank mismatch"
        comptime assert (
            type_of(output).dtype == .float16
            and type_of(a).dtype == .float16
            and type_of(w_gate_up).dtype == .float16
            and type_of(w_down).dtype == .float16
            and type_of(gate_up_bias).dtype == .float16
        ), "moe.expert.ffn.bias: fp16 only"
        comptime assert (
            type_of(expert_start_indices).dtype == .uint32
            and type_of(expert_ids).dtype == .int32
            and type_of(expert_usage_stats).dtype == .uint32
        ), "moe.expert.ffn.bias: index dtype mismatch"
        _ = down_bias
        _ = expert_usage_stats
        # TODO(HWB-505): Drop the mutable cast and the unsafe origin once
        # `ffn_mega_device` takes untracked-origin pointers.
        var bias = rebind[Pointer[Float16, MutUnsafeAnyOrigin]](
            gate_up_bias.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        )
        _run_expert_ffn[
            get_ffn_activation[activation, swiglu_alpha, swiglu_limit],
            INTERLEAVED=interleaved,
            GATE_UP_BIAS=True,
        ](
            output,
            a,
            w_gate_up,
            w_down,
            expert_start_indices,
            expert_ids,
            Optional(bias),
        )


@extensibility.register("moe.ffn.mega.combine.mxfp6", DRAGONFLY)
struct FFNMegaMoECombineMxfp6:
    """MXFP6-packed counterpart of `moe.ffn.mega.combine` -- see
    `FFNMegaMoEMxfp6Op`'s docstring for the shared weight/`b_scale`/`moe_dim`
    conventions; this struct additionally absorbs the un-permute gather and
    `moe.combine`, exactly as `FFNMegaMoECombine` does for fp16.

    A few-row launch on the expert-sorted copy (`a_load` permuted, decode:
    `num_tokens * top_k` within `FFN_GEMV_ARM_MAX_ROWS`) runs the HVX GEMV
    arm (`ffn_gemv_arm.mojo`), which reads the grid without the HMX arm's
    32-row padding and fp16 expansion; `partials` is then its `gate|up`
    scratch rather than the HMX arm's expert-sorted down outputs. The arm
    reads sorted rows, so a gathered load and prefill keep the HMX arm.
    """

    @staticmethod
    def execute[
        format: Int,
        top_k: Int,
        loss_scale_recip: Int = 1,
        a_load: Int = FFN_A_LOAD_PERMUTED,
        activation: StaticString = "gelu_tanh",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
    ](
        c: Some[Output & Tensor],
        partials: Some[Output & Tensor],
        a: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        moe_dim_scalar: UInt32,
        b_scale_gu: Some[Input & Tensor],
        b_scale_dn: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        restore_token_order: Some[Input & Tensor],
        router_weight: Some[Input & Tensor],
        token_expert_order: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(partials), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(type_of(b_scale_gu), TileTensorable)
        comptime assert conforms_to(type_of(b_scale_dn), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(router_weight), TileTensorable)
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(partials).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(b_scale_gu).rank == 2
        comptime assert type_of(b_scale_gu).dtype == DType.uint8
        comptime assert type_of(b_scale_dn).rank == 2
        comptime assert type_of(b_scale_dn).dtype == DType.uint8
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(expert_usage_stats).dtype == DType.uint32
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(router_weight).rank == 2
        comptime assert type_of(token_expert_order).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "moe.ffn.mega.combine.mxfp6: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            format == 0
        ), "moe.ffn.mega.combine.mxfp6: only format=0 (E2M3) is supported"
        comptime assert top_k >= 1, "moe.ffn.mega.combine.mxfp6: top_k >= 1"
        comptime assert (
            a_load >= FFN_A_LOAD_PERMUTED and a_load <= FFN_A_LOAD_GATHER_BATCH
        ), "moe.ffn.mega.combine.mxfp6: unknown a_load"
        var moe_dim = Int(moe_dim_scalar)
        if moe_dim <= 0:
            raise Error("moe.ffn.mega.combine.mxfp6: moe_dim must be positive")
        _ = expert_usage_stats
        _ = b_scale_gu
        _ = b_scale_dn

        var hidden = Int(Int(a.shape()[1].value()))
        var num_total_experts = Int(Int(expert_ids.shape()[0].value()))
        var num_tokens = Int(Int(router_weight.shape()[0].value()))
        var total_tokens = num_tokens * top_k
        var leg = _round_up(moe_dim, 32)

        if Int(Int(w_gate_up.shape()[0].value())) != Int(
            Int(w_down.shape()[0].value())
        ):
            raise Error(
                "moe.ffn.mega.combine.mxfp6: w_gate_up and w_down expert"
                " counts differ"
            )
        if (
            Int(Int(expert_start_indices.shape()[0].value()))
            != num_total_experts + 1
        ):
            raise Error(
                "moe.ffn.mega.combine.mxfp6: expert_start_indices must"
                " have E + 1 entries"
            )
        if Int(Int(router_weight.shape()[1].value())) != top_k:
            raise Error(
                "moe.ffn.mega.combine.mxfp6: router_weight must be"
                " [num_tokens, top_k]"
            )
        comptime if a_load == FFN_A_LOAD_PERMUTED:
            if Int(Int(a.shape()[0].value())) != total_tokens:
                raise Error(
                    "moe.ffn.mega.combine.mxfp6: a must hold num_tokens *"
                    " top_k rows"
                )
        else:
            if Int(Int(a.shape()[0].value())) != num_tokens:
                raise Error(
                    "moe.ffn.mega.combine.mxfp6: a must be [num_tokens,"
                    " hidden] when a_load gathers"
                )
            if Int(Int(token_expert_order.shape()[0].value())) != total_tokens:
                raise Error(
                    "moe.ffn.mega.combine.mxfp6: token_expert_order must"
                    " have T entries"
                )
        if Int(Int(restore_token_order.shape()[0].value())) != total_tokens:
            raise Error(
                "moe.ffn.mega.combine.mxfp6: restore_token_order must"
                " have T entries"
            )
        if (
            Int(Int(c.shape()[0].value())) != num_tokens
            or Int(Int(c.shape()[1].value())) != hidden
        ):
            raise Error(
                "moe.ffn.mega.combine.mxfp6: c must be [num_tokens, hidden]"
            )
        if Int(Int(partials.shape()[1].value())) != hidden:
            raise Error(
                "moe.ffn.mega.combine.mxfp6: partials must be [*, hidden]"
            )
        if Int(Int(partials.shape()[0].value())) < total_tokens:
            raise Error(
                "moe.ffn.mega.combine.mxfp6: partials must be [>= T, hidden]"
            )

        var num_weight_experts = Int(Int(w_gate_up.shape()[0].value()))
        var num_tile_rows_gu = ceildiv(2 * leg, MXFP6_BLOCK_SIZE)
        var num_chunks_gu = ceildiv(hidden, _MXFP6_CHUNK_K)
        var expected_bytes_gu = (
            num_weight_experts
            * num_tile_rows_gu
            * num_chunks_gu
            * MXFP6_NUM_BYTES_PER_CHUNK
        )
        var gu_bytes = (
            Int(Int(w_gate_up.shape()[0].value()))
            * Int(Int(w_gate_up.shape()[1].value()))
            * Int(Int(w_gate_up.shape()[2].value()))
            * 2
        )
        if gu_bytes != expected_bytes_gu:
            raise Error(
                "moe.ffn.mega.combine.mxfp6: w_gate_up byte size must"
                " equal num_weight_experts * ceildiv(2 * round32(moe_dim,"
                " 32), 32) * ceildiv(hidden, 128) * 3200, got "
                + String(gu_bytes)
                + " expected "
                + String(expected_bytes_gu)
            )
        var num_tile_rows_dn = ceildiv(hidden, MXFP6_BLOCK_SIZE)
        var num_chunks_dn = ceildiv(moe_dim, _MXFP6_CHUNK_K)
        var expected_bytes_dn = (
            num_weight_experts
            * num_tile_rows_dn
            * num_chunks_dn
            * MXFP6_NUM_BYTES_PER_CHUNK
        )
        var dn_bytes = (
            Int(Int(w_down.shape()[0].value()))
            * Int(Int(w_down.shape()[1].value()))
            * Int(Int(w_down.shape()[2].value()))
            * 2
        )
        if dn_bytes != expected_bytes_dn:
            raise Error(
                "moe.ffn.mega.combine.mxfp6: w_down byte size must equal"
                " num_weight_experts * ceildiv(hidden, 32) * ceildiv(moe_dim,"
                " 128) * 3200, got "
                + String(dn_bytes)
                + " expected "
                + String(expected_bytes_dn)
            )
        comptime act = get_ffn_activation[
            activation, swiglu_alpha, swiglu_limit
        ]
        comptime if a_load == FFN_A_LOAD_PERMUTED:
            if ffn_gemv_arm_applies(
                FFN_NUM_CORES, num_total_experts, total_tokens, hidden, moe_dim
            ):
                ffn_gemv_combine_dispatch[
                    TOP_K=top_k, loss_scale_recip=loss_scale_recip, act=act
                ](
                    ctx,
                    a.to_tile_tensor[DType.float16]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    w_gate_up.to_tile_tensor[DType.uint16]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_bitcast[Scalar[.uint8]](),
                    w_down.to_tile_tensor[DType.uint16]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_bitcast[Scalar[.uint8]](),
                    c.to_tile_tensor[DType.float16]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr(),
                    partials.to_tile_tensor[DType.float16]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr(),
                    expert_start_indices.to_tile_tensor[DType.uint32]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    expert_ids.to_tile_tensor[DType.int32]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    restore_token_order.to_tile_tensor[DType.uint32]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    router_weight.to_tile_tensor[DType.float16]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    num_total_experts,
                    hidden,
                    moe_dim,
                    num_tokens,
                )
                return
        var cfg = ffn_select_tile(hidden, moe_dim, total_tokens, True)
        ffn_mega_combine_dispatch[
            TOP_K=top_k,
            loss_scale_recip=loss_scale_recip,
            B_MXFP6=True,
            A_LOAD=a_load,
            act=act,
        ](
            ctx,
            a.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            w_gate_up.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.float16]](),
            w_down.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.float16]](),
            c.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            partials.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_start_indices.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            expert_ids.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            restore_token_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            router_weight.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            token_expert_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_total_experts,
            hidden,
            moe_dim,
            cfg.mc,
            cfg.kc1,
            cfg.nc2,
            cfg.ncg,
            cfg.ncgu,
            num_tokens,
            Int(Int(partials.shape()[0].value())),
            cfg.hmx_strips,
            cfg.nc1,
            cfg.arb,
            cfg.a_stages,
            cfg.bd_slots,
        )


@extensibility.register("moe.ffn.mega.combine.mxfp4", DRAGONFLY)
struct FFNMegaMoECombineMxfp4:
    """MXFP4 counterpart of `moe.ffn.mega.combine.mxfp6`: the same operands,
    the same `partials` scratch and the same router-weighted combine, over
    `matmul.grouped.ragged.mxfp4`'s fixed grid (`qaic/mxfp4.mojo`: 2176 bytes
    per 32-row x 128-K chunk). The weights are `uint8` as in that op, so a
    weight's byte count is its element count.

    Only the HVX GEMV arm (`ffn_gemv_arm.mojo`) exists for MXFP4: a launch of
    at most `FFN_GEMV_ARM_MAX_ROWS` expert-sorted rows, which is the decode
    band. The HMX arm's tile search (`ffn_select_tile`) is MXFP6-only, and no
    legal tile point exists at a ragged K like GPT-OSS's hidden 2880, so a
    launch outside the GEMV arm raises instead of running a wrong tiling.
    Prefill callers must use the unfused `matmul.grouped.ragged.mxfp4` path.

    `a_load` is `FFN_A_LOAD_PERMUTED` (`a` holds the expert-sorted rows) or
    `FFN_A_LOAD_GATHER_BATCH` (`a` is `[num_tokens, hidden]` and the first
    grouped GEMV reads each sorted row as `a[token_expert_order[r] //
    top_k]`, so no permuted copy is materialized).

    `has_gu_bias` / `has_down_bias` read the trailing `gu_bias`
    (`[E, 2 * round32(moe_dim)]`, in the `gate|up` row order of the grid) and
    `down_bias` (`[E, hidden]`) operands: the first is added to each routed
    row before the activation, the second to each routed slot's partial
    before the router-weighted combine. A bias whose flag is 0 is never read,
    but the operand must still be a rank-2 fp16 tensor so the launch has a
    buffer behind the argument.
    """

    @staticmethod
    def execute[
        format: Int,
        top_k: Int,
        loss_scale_recip: Int = 1,
        a_load: Int = FFN_A_LOAD_PERMUTED,
        activation: StaticString = "gelu_tanh",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
        has_gu_bias: Int = 0,
        has_down_bias: Int = 0,
    ](
        c: Some[Output & Tensor],
        partials: Some[Output & Tensor],
        a: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        moe_dim_scalar: UInt32,
        b_scale_gu: Some[Input & Tensor],
        b_scale_dn: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        restore_token_order: Some[Input & Tensor],
        router_weight: Some[Input & Tensor],
        token_expert_order: Some[Input & Tensor],
        gu_bias: Some[Input & Tensor],
        down_bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(partials), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(type_of(b_scale_gu), TileTensorable)
        comptime assert conforms_to(type_of(b_scale_dn), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(router_weight), TileTensorable)
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert conforms_to(type_of(gu_bias), TileTensorable)
        comptime assert conforms_to(type_of(down_bias), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(partials).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_gate_up).dtype == DType.uint8
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(w_down).dtype == DType.uint8
        comptime assert type_of(b_scale_gu).rank == 2
        comptime assert type_of(b_scale_gu).dtype == DType.uint8
        comptime assert type_of(b_scale_dn).rank == 2
        comptime assert type_of(b_scale_dn).dtype == DType.uint8
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(expert_usage_stats).dtype == DType.uint32
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(router_weight).rank == 2
        comptime assert type_of(token_expert_order).rank == 1
        comptime assert type_of(gu_bias).rank == 2
        comptime assert type_of(gu_bias).dtype == DType.float16
        comptime assert type_of(down_bias).rank == 2
        comptime assert type_of(down_bias).dtype == DType.float16
        comptime assert (
            has_gu_bias == 0 or has_gu_bias == 1
        ), "moe.ffn.mega.combine.mxfp4: has_gu_bias must be 0 or 1"
        comptime assert (
            has_down_bias == 0 or has_down_bias == 1
        ), "moe.ffn.mega.combine.mxfp4: has_down_bias must be 0 or 1"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "moe.ffn.mega.combine.mxfp4: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            format == 0
        ), "moe.ffn.mega.combine.mxfp4: only format=0 (E2M1) is supported"
        comptime assert top_k >= 1, "moe.ffn.mega.combine.mxfp4: top_k >= 1"
        comptime assert (
            a_load == FFN_A_LOAD_PERMUTED or a_load == FFN_A_LOAD_GATHER_BATCH
        ), "moe.ffn.mega.combine.mxfp4: a_load must be permuted or gather_batch"
        comptime a_gather = a_load == FFN_A_LOAD_GATHER_BATCH
        comptime gu_bias_on = has_gu_bias == 1
        comptime down_bias_on = has_down_bias == 1
        var moe_dim = Int(moe_dim_scalar)
        if moe_dim <= 0:
            raise Error("moe.ffn.mega.combine.mxfp4: moe_dim must be positive")
        _ = expert_usage_stats
        _ = b_scale_gu
        _ = b_scale_dn

        var hidden = Int(Int(a.shape()[1].value()))
        var num_total_experts = Int(Int(expert_ids.shape()[0].value()))
        var num_tokens = Int(Int(router_weight.shape()[0].value()))
        var total_tokens = num_tokens * top_k
        var leg = _round_up(moe_dim, 32)

        if Int(Int(w_gate_up.shape()[0].value())) != Int(
            Int(w_down.shape()[0].value())
        ):
            raise Error(
                "moe.ffn.mega.combine.mxfp4: w_gate_up and w_down expert"
                " counts differ"
            )
        if (
            Int(Int(expert_start_indices.shape()[0].value()))
            != num_total_experts + 1
        ):
            raise Error(
                "moe.ffn.mega.combine.mxfp4: expert_start_indices must"
                " have E + 1 entries"
            )
        if Int(Int(router_weight.shape()[1].value())) != top_k:
            raise Error(
                "moe.ffn.mega.combine.mxfp4: router_weight must be"
                " [num_tokens, top_k]"
            )
        comptime if a_gather:
            if Int(Int(a.shape()[0].value())) != num_tokens:
                raise Error(
                    "moe.ffn.mega.combine.mxfp4: a must be [num_tokens,"
                    " hidden] when a_load gathers"
                )
            if Int(Int(token_expert_order.shape()[0].value())) != total_tokens:
                raise Error(
                    "moe.ffn.mega.combine.mxfp4: token_expert_order must"
                    " have T entries"
                )
        else:
            if Int(Int(a.shape()[0].value())) != total_tokens:
                raise Error(
                    "moe.ffn.mega.combine.mxfp4: a must hold num_tokens *"
                    " top_k rows"
                )
        if Int(Int(restore_token_order.shape()[0].value())) != total_tokens:
            raise Error(
                "moe.ffn.mega.combine.mxfp4: restore_token_order must"
                " have T entries"
            )
        if (
            Int(Int(c.shape()[0].value())) != num_tokens
            or Int(Int(c.shape()[1].value())) != hidden
        ):
            raise Error(
                "moe.ffn.mega.combine.mxfp4: c must be [num_tokens, hidden]"
            )
        if Int(Int(partials.shape()[1].value())) != hidden:
            raise Error(
                "moe.ffn.mega.combine.mxfp4: partials must be [*, hidden]"
            )
        if Int(Int(partials.shape()[0].value())) < total_tokens:
            raise Error(
                "moe.ffn.mega.combine.mxfp4: partials must be [>= T, hidden]"
            )

        var num_weight_experts = Int(Int(w_gate_up.shape()[0].value()))
        var expected_bytes_gu = (
            num_weight_experts
            * ceildiv(2 * leg, MXFP6_BLOCK_SIZE)
            * ceildiv(hidden, _MXFP6_CHUNK_K)
            * MXFP4_NUM_BYTES_PER_CHUNK
        )
        var gu_bytes = (
            Int(Int(w_gate_up.shape()[0].value()))
            * Int(Int(w_gate_up.shape()[1].value()))
            * Int(Int(w_gate_up.shape()[2].value()))
        )
        if gu_bytes != expected_bytes_gu:
            raise Error(
                "moe.ffn.mega.combine.mxfp4: w_gate_up byte size must"
                " equal num_weight_experts * ceildiv(2 * round32(moe_dim,"
                " 32), 32) * ceildiv(hidden, 128) * 2176, got "
                + String(gu_bytes)
                + " expected "
                + String(expected_bytes_gu)
            )
        var expected_bytes_dn = (
            num_weight_experts
            * ceildiv(hidden, MXFP6_BLOCK_SIZE)
            * ceildiv(moe_dim, _MXFP6_CHUNK_K)
            * MXFP4_NUM_BYTES_PER_CHUNK
        )
        var dn_bytes = (
            Int(Int(w_down.shape()[0].value()))
            * Int(Int(w_down.shape()[1].value()))
            * Int(Int(w_down.shape()[2].value()))
        )
        if dn_bytes != expected_bytes_dn:
            raise Error(
                "moe.ffn.mega.combine.mxfp4: w_down byte size must equal"
                " num_weight_experts * ceildiv(hidden, 32) * ceildiv(moe_dim,"
                " 128) * 2176, got "
                + String(dn_bytes)
                + " expected "
                + String(expected_bytes_dn)
            )
        comptime if gu_bias_on:
            if moe_dim % 32 != 0:
                raise Error(
                    (
                        "moe.ffn.mega.combine.mxfp4: has_gu_bias needs moe_dim"
                        " to be a multiple of 32, got "
                    ),
                    moe_dim,
                )
            if (
                Int(Int(gu_bias.shape()[0].value())) != num_weight_experts
                or Int(Int(gu_bias.shape()[1].value())) != 2 * leg
            ):
                raise Error(
                    "moe.ffn.mega.combine.mxfp4: gu_bias must be [E, 2 *"
                    " round32(moe_dim)]"
                )
        comptime if down_bias_on:
            if hidden % 32 != 0:
                raise Error(
                    (
                        "moe.ffn.mega.combine.mxfp4: has_down_bias needs hidden"
                        " to be a multiple of 32, got "
                    ),
                    hidden,
                )
            if (
                Int(Int(down_bias.shape()[0].value())) != num_weight_experts
                or Int(Int(down_bias.shape()[1].value())) != hidden
            ):
                raise Error(
                    "moe.ffn.mega.combine.mxfp4: down_bias must be [E, hidden]"
                )
        if not ffn_gemv_arm_applies[
            B_MXFP4=True,
            A_GATHER=a_gather,
            HAS_GU_BIAS=gu_bias_on,
            HAS_DOWN_BIAS=down_bias_on,
        ](FFN_NUM_CORES, num_total_experts, total_tokens, hidden, moe_dim):
            raise Error(
                "moe.ffn.mega.combine.mxfp4: only the decode GEMV arm exists"
                " for MXFP4 (num_tokens * top_k <= 64 rows and the weight"
                " window and VTCM budgets); use the unfused"
                " matmul.grouped.ragged.mxfp4 path for this launch"
            )
        comptime act = get_ffn_activation[
            activation, swiglu_alpha, swiglu_limit
        ]
        ffn_gemv_combine_dispatch[
            TOP_K=top_k,
            loss_scale_recip=loss_scale_recip,
            act=act,
            B_MXFP4=True,
            A_GATHER=a_gather,
            HAS_GU_BIAS=gu_bias_on,
            HAS_DOWN_BIAS=down_bias_on,
        ](
            ctx,
            a.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            w_gate_up.to_tile_tensor[DType.uint8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            w_down.to_tile_tensor[DType.uint8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            c.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            partials.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            expert_start_indices.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            expert_ids.to_tile_tensor[DType.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            restore_token_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            router_weight.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_total_experts,
            hidden,
            moe_dim,
            num_tokens,
            token_expert_order.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gu_bias.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            down_bias.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
        )
