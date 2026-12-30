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

"""Checks for CPU-testable helpers in ``kernels.py``.

``_fp6_format_code`` is the boundary between the Python ``"e2m3"``/``"e3m2"``
encoding names and the integer ``FP6_FORMAT`` op parameter; a silent
off-by-one or swapped mapping there would route a matmul to the wrong OCP
encoding without any shape or dtype check catching it.
"""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops
from max.nn._graph_ops import (
    _fp6_format_code,
    _moe_sigmoid_gemv_group_limited_router_unsupported,
    block_scaled_preshuffle_grouped_scale_4d,
    grouped_dynamic_block_scaled_matmul_amd,
    learnable_2d_interp_pos_emb,
    moe_expert_ffn,
    moe_topk_router,
)
from max.nn.activation import GatedActivation


@pytest.mark.parametrize(
    "fp6_format, expected_code",
    [
        ("e2m3", 0),
        ("e3m2", 1),
    ],
)
def test_fp6_format_code_matches_op_parameter(
    fp6_format: str, expected_code: int
) -> None:
    assert _fp6_format_code(fp6_format) == expected_code


def test_fp6_format_code_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="fp6_format must be one of"):
        _fp6_format_code("e1m4")


# The AMD preb path's per-step A-scale buffer holds one fixed-stride slot per
# expert. Sizing it by the batch's POST-expansion row count instead of one
# expert's is correct but roughly `top_k`-fold too large per slot, which is
# invisible at decode and fatal at a 6610-token Kimi K3 prefill: 896 x 105,760
# x 112 B is 10.6 GB on a model already at 305 of 309 GB. These pin that the
# bound is opt-in and that the region the kernel addresses fits inside what
# either sizing allocates. Every slot strides by a multiple of 32 rows, so an
# unpadded default overruns any step of fewer than 32 rows.
_K3_EXPERTS, _K3_TOP_K, _K3_ROW_BOUND, _K3_K_SCALES = 896, 16, 8192, 112
_M3_EXPERTS, _M3_TOP_K, _M3_ROW_BOUND, _M3_K_SCALES = 128, 4, 8192, 192


def _preshuffled_scale_rows(
    tokens: int,
    top_k: int,
    num_experts: int,
    k_scales: int,
    max_rows_per_expert: int | None,
) -> int:
    """Rows `block_scaled_preshuffle_grouped_scale_4d` allocates for a step."""
    with Graph(
        "preshuffle_scale_rows",
        input_types=[
            TensorType(
                DType.float8_e8m0fnu,
                (tokens * top_k, k_scales),
                device=DeviceRef.GPU(0),
            ),
            TensorType(
                DType.uint32, (num_experts + 1,), device=DeviceRef.GPU(0)
            ),
            TensorType(DType.uint32, (2,), device=DeviceRef.CPU()),
        ],
    ) as graph:
        a_scales, expert_start_indices, stats = graph.inputs
        out = block_scaled_preshuffle_grouped_scale_4d(
            a_scales.tensor,
            expert_start_indices.tensor,
            stats.tensor[0],
            stats.tensor[1],
            num_experts=num_experts,
            max_rows_per_expert=max_rows_per_expert,
        )
        return int(out.shape[0])


@pytest.mark.parametrize(
    "tokens, top_k, num_experts, k_scales",
    [
        (6610, _K3_TOP_K, _K3_EXPERTS, _K3_K_SCALES),
        (6610, _M3_TOP_K, _M3_EXPERTS, _M3_K_SCALES),
        # Decode: one token's 4 rows, while each slot strides by 32.
        (1, _M3_TOP_K, _M3_EXPERTS, _M3_K_SCALES),
    ],
    ids=["kimi_k3", "minimax_m3", "minimax_m3_decode"],
)
def test_preshuffled_scale_buffer_defaults_to_the_padded_post_expansion_count(
    tokens: int, top_k: int, num_experts: int, k_scales: int
) -> None:
    """Without a bound, each slot holds the step's rows padded to 32."""
    rows = _preshuffled_scale_rows(tokens, top_k, num_experts, k_scales, None)
    assert rows == num_experts * ((tokens * top_k + 31) // 32) * 32
    max_padded_m = ((tokens + 31) // 32) * 32
    assert rows >= num_experts * max_padded_m


@pytest.mark.parametrize(
    "tokens, top_k, num_experts, k_scales, row_bound",
    [
        (6610, _K3_TOP_K, _K3_EXPERTS, _K3_K_SCALES, _K3_ROW_BOUND),
        (6610, _M3_TOP_K, _M3_EXPERTS, _M3_K_SCALES, _M3_ROW_BOUND),
        # Decode: the static budget over-bounds a 32-token step by design, and
        # must still allocate rather than round to nothing.
        (32, _K3_TOP_K, _K3_EXPERTS, _K3_K_SCALES, _K3_ROW_BOUND),
        # A bound that is exactly the token count but not a multiple of 32:
        # without the padding, the buffer is 14 rows short per slot.
        (6610, _K3_TOP_K, _K3_EXPERTS, _K3_K_SCALES, 6610),
    ],
    ids=[
        "kimi_k3_prefill",
        "minimax_m3_prefill",
        "kimi_k3_decode",
        "kimi_k3_unaligned_bound",
    ],
)
def test_preshuffled_scale_buffer_contains_the_addressed_region(
    tokens: int, top_k: int, num_experts: int, k_scales: int, row_bound: int
) -> None:
    """The allocation is one padded bound per expert and covers every read.

    The matmul reads slot `e` at `e * align_up(max_num_tokens_per_expert, 32)`,
    and `max_num_tokens_per_expert` is `min(tokens, row_bound)` -- one expert
    cannot hold more rows than the batch has tokens, since a token's `top_k`
    picks are distinct. The allocation has to cover the last slot's last row.
    """
    rows = _preshuffled_scale_rows(
        tokens, top_k, num_experts, k_scales, row_bound
    )
    assert rows == num_experts * ((row_bound + 31) // 32) * 32
    max_padded_m = ((min(tokens, row_bound) + 31) // 32) * 32
    assert rows >= num_experts * max_padded_m


@pytest.mark.parametrize("row_bound", [0, -64])
def test_preshuffled_scale_buffer_rejects_a_non_positive_bound(
    row_bound: int,
) -> None:
    """A bound that sizes slots to nothing must not reach the kernel."""
    with pytest.raises(ValueError, match="max_rows_per_expert must be > 0"):
        _preshuffled_scale_rows(
            32, _K3_TOP_K, _K3_EXPERTS, _K3_K_SCALES, row_bound
        )


# The AMD grouped matmul takes MXFP8 activations against packed MXFP4 weights
# (W4A8), whose byte widths differ for the same logical K. The kernel runs only
# on MI355, so these pin what the graph builder decides on a CPU: which operand
# pairs reach the custom op, and which it rejects before compilation.
_W4A8_EXPERTS, _W4A8_N, _W4A8_K = 3, 128, 384


def _grouped_amd_matmul_custom_call(
    hidden: tuple[DType, int],
    weight: tuple[DType, int],
    **kwargs: Any,
) -> mock.MagicMock:
    """Builds the grouped AMD matmul and returns its ``ops.custom`` call."""
    hidden_dtype, hidden_k_bytes = hidden
    weight_dtype, weight_k_bytes = weight
    k_scales = _W4A8_K // 32
    gpu = DeviceRef.GPU(0)
    with (
        mock.patch.object(ops, "custom", wraps=ops.custom) as custom,
        Graph(
            "grouped_amd_matmul",
            input_types=[
                TensorType(
                    hidden_dtype, ("tokens", hidden_k_bytes), device=gpu
                ),
                TensorType(
                    weight_dtype,
                    (_W4A8_EXPERTS, _W4A8_N, weight_k_bytes),
                    device=gpu,
                ),
                TensorType(
                    DType.float8_e8m0fnu, ("tokens", k_scales), device=gpu
                ),
                TensorType(
                    DType.float8_e8m0fnu,
                    (_W4A8_EXPERTS, _W4A8_N, k_scales),
                    device=gpu,
                ),
                TensorType(DType.uint32, (_W4A8_EXPERTS + 1,), device=gpu),
                TensorType(DType.int32, (_W4A8_EXPERTS,), device=gpu),
                TensorType(DType.uint32, (2,), device=DeviceRef.CPU()),
            ],
        ) as graph,
    ):
        hidden_states, weights, a_scales, b_scales, starts, ids, stats = (
            value.tensor for value in graph.inputs
        )
        out = grouped_dynamic_block_scaled_matmul_amd(
            hidden_states,
            weights,
            a_scales,
            b_scales,
            starts,
            ids,
            stats,
            **kwargs,
        )
        graph.output(out)
    return custom


def test_grouped_amd_matmul_dispatches_mixed_w4a8() -> None:
    """E4M3 activations and packed E2M1 weights reach the dense custom op."""
    custom = _grouped_amd_matmul_custom_call(
        (DType.float8_e4m3fn, _W4A8_K), (DType.uint8, _W4A8_K // 2)
    )
    custom.assert_called_once()
    (name,) = custom.call_args.args
    values = custom.call_args.kwargs["values"]
    (out_type,) = custom.call_args.kwargs["out_types"]
    assert name == "matmul.grouped.block.scaled.amd"
    assert values[0].dtype == DType.float8_e4m3fn
    assert values[1].dtype == DType.uint8
    assert custom.call_args.kwargs["parameters"]["preshuffled_b"] is False
    assert out_type.dtype == DType.bfloat16
    assert out_type.shape == ["tokens", _W4A8_N]


@pytest.mark.parametrize(
    "hidden, weight, kwargs, error, match",
    [
        (
            (DType.uint8, _W4A8_K // 2),
            (DType.float8_e4m3fn, _W4A8_K),
            {},
            TypeError,
            "operands must share an MX dtype",
        ),
        (
            (DType.float8_e4m3fn, _W4A8_K),
            (DType.uint8, _W4A8_K // 2),
            {"preshuffled_b": True},
            ValueError,
            "requires row-major operands",
        ),
        (
            (DType.float8_e4m3fn, _W4A8_K),
            (DType.uint8, _W4A8_K),
            {},
            ValueError,
            "logical K mismatch",
        ),
    ],
    ids=["fp4_activations_fp8_weights", "preshuffled_b", "unpacked_weights"],
)
def test_grouped_amd_matmul_rejects_unsupported_w4a8(
    hidden: tuple[DType, int],
    weight: tuple[DType, int],
    kwargs: dict[str, Any],
    error: type[Exception],
    match: str,
) -> None:
    """Operand pairs the dense W4A8 kernel cannot read never reach it."""
    with pytest.raises(error, match=match):
        _grouped_amd_matmul_custom_call(hidden, weight, **kwargs)


_MXFP4_OPERANDS = (DType.uint8, _W4A8_K // 2)


def test_grouped_amd_matmul_preshuffles_with_a_scale_row_bound() -> None:
    """The bound reaches the preshuffle on the one path that sizes slots."""
    custom = _grouped_amd_matmul_custom_call(
        _MXFP4_OPERANDS,
        _MXFP4_OPERANDS,
        preshuffled_b=True,
        a_scales_max_rows_per_expert=64,
    )
    names = [call.args[0] for call in custom.call_args_list]
    assert names[-1] == "matmul.grouped.block.scaled.amd"
    assert len(names) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {
            "preshuffled_b": True,
            "a_scales_max_padded_m": 64,
        },
    ],
    ids=["row_major_b", "fused_preshuffled_a_scales"],
)
def test_grouped_amd_matmul_rejects_an_ignored_a_scale_row_bound(
    kwargs: dict[str, Any],
) -> None:
    """A row bound that would size nothing fails at build, not at allocation."""
    with pytest.raises(ValueError, match="a_scales_max_rows_per_expert"):
        _grouped_amd_matmul_custom_call(
            _MXFP4_OPERANDS,
            _MXFP4_OPERANDS,
            a_scales_max_rows_per_expert=64,
            **kwargs,
        )


# Beam-1.0's router.
_GROUP_LIMITED_ROUTER: dict[str, Any] = {
    "n_routed_experts": 256,
    "n_experts_per_tok": 8,
    "n_groups": 8,
    "topk_group": 4,
    "hidden_size": 5120,
    "warp_size": 32,
    "weight_dtype": DType.float32,
}


def test_group_limited_router_takes_beam_routing() -> None:
    assert (
        _moe_sigmoid_gemv_group_limited_router_unsupported(
            **_GROUP_LIMITED_ROUTER
        )
        is None
    )


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"weight_dtype": DType.bfloat16}, "float32"),
        ({"n_groups": 0}, "split evenly"),
        ({"n_groups": 1}, "divide the warp"),
        ({"n_groups": 128}, "n_experts_per_tok must be in"),
        ({"topk_group": 9}, "topk_group must be in"),
        (
            {"n_routed_experts": 96, "n_groups": 3, "topk_group": 2},
            "n_groups must be a power of two",
        ),
        ({"topk_group": 3}, "candidates must be a power of two"),
        # Two scores per group overrun the candidates' shared memory.
        (
            {"n_groups": 16, "topk_group": 4, "n_experts_per_tok": 4},
            "shared memory",
        ),
        ({"topk_group": 1}, "shared memory"),
    ],
    ids=[
        "bf16_ids",
        "no_groups",
        "group_wider_than_warp",
        "top_k_wider_than_group",
        "more_kept_than_groups",
        "groups_not_power_of_two",
        "candidates_not_power_of_two",
        "group_scores_overrun_16",
        "group_scores_overrun_8",
    ],
)
def test_group_limited_router_rejects_unsupported_routing(
    overrides: dict[str, Any], reason: str
) -> None:
    """Configs the kernel can't run fail at build, not as bad routing."""
    result = _moe_sigmoid_gemv_group_limited_router_unsupported(
        **{**_GROUP_LIMITED_ROUTER, **overrides}
    )
    assert result is not None and reason in result


def _pos_emb_custom_call(**kwargs: Any) -> tuple[mock.MagicMock, TensorType]:
    """Builds the position-embedding op and returns its ``ops.custom`` call."""
    gpu = DeviceRef.GPU(0)
    with (
        mock.patch.object(ops, "custom", wraps=ops.custom) as custom,
        Graph(
            "learnable_2d_interp_pos_emb",
            input_types=[
                TensorType(DType.bfloat16, ("tokens", 16), device=gpu),
                TensorType(DType.bfloat16, (4, 6, 16), device=gpu),
                TensorType(DType.int64, ("videos", 3), device=gpu),
                TensorType(DType.float32, (2, 16), device=gpu),
            ],
        ) as graph,
    ):
        x, weight, grid_thws, time_weight = (v.tensor for v in graph.inputs)
        out = learnable_2d_interp_pos_emb(
            x, weight, grid_thws, time_weight, **kwargs
        )
        return custom, out.type


@pytest.mark.parametrize(
    "kwargs, bilinear",
    [
        ({}, False),
        ({"interpolation_mode": "bicubic"}, False),
        ({"interpolation_mode": "bilinear"}, True),
    ],
    ids=["default", "bicubic", "bilinear"],
)
def test_pos_emb_maps_the_mode_to_the_bilinear_parameter(
    kwargs: dict[str, str], bilinear: bool
) -> None:
    custom, out_type = _pos_emb_custom_call(**kwargs)
    assert custom.call_args.kwargs["parameters"] == {"bilinear": bilinear}
    assert out_type.dtype == DType.bfloat16
    assert [str(dim) for dim in out_type.shape] == ["tokens", "16"]


def test_pos_emb_rejects_an_unknown_mode() -> None:
    with pytest.raises(ValueError, match="'bicubic' or 'bilinear'"):
        _pos_emb_custom_call(interpolation_mode="nearest")


def _topk_router_custom_call(
    logits_type: TensorType,
    per_expert_types: dict[str, TensorType] | None = None,
    **kwargs: Any,
) -> tuple[mock.MagicMock, TensorType, TensorType]:
    """Builds the top-k router and returns its ``ops.custom`` call.

    ``per_expert_types`` maps ``expert_bias`` or ``expert_scale`` to the type
    of the graph input passed for it.
    """
    per_expert_types = per_expert_types or {}
    with (
        mock.patch.object(ops, "custom", wraps=ops.custom) as custom,
        Graph(
            "moe_topk_router",
            input_types=[logits_type, *per_expert_types.values()],
        ) as graph,
    ):
        logits, *per_expert = (v.tensor for v in graph.inputs)
        kwargs.update(zip(per_expert_types, per_expert, strict=True))
        expert_ids, expert_weights = moe_topk_router(logits, **kwargs)
        return custom, expert_ids.type, expert_weights.type


_GPU = DeviceRef.GPU(0)
_ROUTER_LOGITS = TensorType(DType.bfloat16, ("tokens", 128), device=_GPU)


def test_topk_router_emits_the_stock_op() -> None:
    """Gemma 4 26B-A4B's routing reaches one ``moe.topk.router``."""
    custom, ids_type, weights_type = _topk_router_custom_call(
        _ROUTER_LOGITS,
        {"expert_scale": TensorType(DType.bfloat16, (128,), device=_GPU)},
        n_experts_per_tok=8,
    )
    custom.assert_called_once()
    assert custom.call_args.args == ("moe.topk.router",)
    assert custom.call_args.kwargs["parameters"] == {
        "n_routed_experts": 128,
        "n_experts_per_tok": 8,
        "scoring": "softmax",
        "norm_weights": True,
    }
    _, bias, scale, factor = custom.call_args.kwargs["values"]
    assert bias.dtype == DType.float32 and bias.shape == [128]
    assert scale.dtype == DType.bfloat16
    assert factor.device == DeviceRef.CPU()
    assert ids_type.dtype == DType.int32
    assert weights_type.dtype == DType.bfloat16
    assert [str(dim) for dim in ids_type.shape] == ["tokens", "8"]
    assert [str(dim) for dim in weights_type.shape] == ["tokens", "8"]


def test_topk_router_passes_sigmoid_routing() -> None:
    custom, _, _ = _topk_router_custom_call(
        _ROUTER_LOGITS,
        {"expert_bias": TensorType(DType.float32, (128,), device=_GPU)},
        n_experts_per_tok=6,
        scoring="sigmoid",
        norm_weights=False,
        routed_scaling_factor=2.5,
    )
    parameters = custom.call_args.kwargs["parameters"]
    assert parameters["scoring"] == "sigmoid"
    assert parameters["norm_weights"] is False
    _, bias, scale, _ = custom.call_args.kwargs["values"]
    assert bias.dtype == DType.float32 and scale.dtype == DType.float32


@pytest.mark.parametrize(
    "logits_type, per_expert_types, kwargs, reason",
    [
        (_ROUTER_LOGITS, None, {"n_experts_per_tok": 0}, "must be in"),
        (_ROUTER_LOGITS, None, {"n_experts_per_tok": 129}, "must be in"),
        (
            _ROUTER_LOGITS,
            None,
            {"n_experts_per_tok": 8, "scoring": "relu"},
            "'softmax' or 'sigmoid'",
        ),
        (
            _ROUTER_LOGITS,
            {"expert_bias": TensorType(DType.float32, (64,), device=_GPU)},
            {"n_experts_per_tok": 8},
            "expert_bias of shape",
        ),
        (
            TensorType(DType.bfloat16, ("tokens", "experts"), device=_GPU),
            None,
            {"n_experts_per_tok": 8},
            "static expert count",
        ),
        (
            TensorType(DType.int32, ("tokens", 128), device=_GPU),
            None,
            {"n_experts_per_tok": 8},
            "floating point logits",
        ),
    ],
    ids=[
        "no_experts_selected",
        "more_selected_than_experts",
        "unknown_scoring",
        "bias_of_another_width",
        "dynamic_expert_count",
        "integer_logits",
    ],
)
def test_topk_router_rejects_unsupported_routing(
    logits_type: TensorType,
    per_expert_types: dict[str, TensorType] | None,
    kwargs: dict[str, Any],
    reason: str,
) -> None:
    """Routing the op can't run fails at build, not as bad routing."""
    with pytest.raises(ValueError, match=reason):
        _topk_router_custom_call(logits_type, per_expert_types, **kwargs)


def _topk_router_on(
    api: str, arch: str, n_routed_experts: int, n_experts_per_tok: int
) -> None:
    """Builds the top-k router as if the host accelerator were ``arch``."""
    with (
        mock.patch("max.nn._graph_ops.accelerator_api", return_value=api),
        mock.patch(
            "max.nn._graph_ops.accelerator_architecture_name",
            return_value=arch,
        ),
    ):
        _topk_router_custom_call(
            TensorType(
                DType.bfloat16, ("tokens", n_routed_experts), device=_GPU
            ),
            n_experts_per_tok=n_experts_per_tok,
        )


# The largest top k the stock kernel takes for each expert count, warp width
# 32 (NVIDIA, RDNA) or 64 (CDNA).
_TOPK_ROUTER_LIMITS = [
    ("cuda", "sm_100a", 512, 8),
    ("cuda", "sm_100a", 1024, 5),
    ("cuda", "sm_100a", 1000, 5),
    ("cuda", "sm_100a", 64, 16),
    ("hip", "gfx950", 1024, 16),
    ("hip", "gfx950", 128, 32),
    ("hip", "gfx1201", 1024, 5),
]


@pytest.mark.parametrize("api, arch, experts, top_k", _TOPK_ROUTER_LIMITS)
def test_topk_router_accepts_the_gpu_kernels_limits(
    api: str, arch: str, experts: int, top_k: int
) -> None:
    _topk_router_on(api, arch, experts, top_k)


@pytest.mark.parametrize("api, arch, experts, top_k", _TOPK_ROUTER_LIMITS)
def test_topk_router_rejects_one_past_the_gpu_kernels_limits(
    api: str, arch: str, experts: int, top_k: int
) -> None:
    """One more expert selected than the kernel can sort fails at build."""
    with pytest.raises(ValueError, match="survivors"):
        _topk_router_on(api, arch, experts, top_k + 1)


@pytest.mark.parametrize("api, arch", [("cuda", "sm_100a"), ("hip", "gfx950")])
def test_topk_router_rejects_more_experts_than_one_block(
    api: str, arch: str
) -> None:
    with pytest.raises(ValueError, match="at most 1024 experts"):
        _topk_router_on(api, arch, 1025, 1)


@pytest.mark.parametrize("api", ["npu", "cpu"])
def test_topk_router_leaves_other_backends_limits_to_their_kernels(
    api: str,
) -> None:
    """A shape past the stock GPU kernel's limits builds for another backend."""
    _topk_router_on(api, "", 1024, 8)


_FFN_GPU = DeviceRef.GPU(0)
# Every operand gets a distinct type, so a test can tell swapped operands apart
# by type alone.
_FFN_EXPERTS, _FFN_HIDDEN, _FFN_MOE_DIM = 8, 64, 16


def _ffn_types(
    *, bias: bool = False, finalize: bool = False
) -> dict[str, TensorType]:
    types = {
        "hidden_states": TensorType(
            DType.bfloat16, ("rows", _FFN_HIDDEN), device=_FFN_GPU
        ),
        "w_gate_up": TensorType(
            DType.bfloat16,
            (_FFN_EXPERTS, 2 * _FFN_MOE_DIM, _FFN_HIDDEN),
            device=_FFN_GPU,
        ),
        "w_down": TensorType(
            DType.bfloat16,
            (_FFN_EXPERTS, _FFN_HIDDEN, _FFN_MOE_DIM),
            device=_FFN_GPU,
        ),
        "expert_start_indices": TensorType(
            DType.uint32, (_FFN_EXPERTS + 1,), device=_FFN_GPU
        ),
        "expert_ids": TensorType(DType.int32, (_FFN_EXPERTS,), device=_FFN_GPU),
        "expert_usage_stats": TensorType(
            DType.uint32, (2,), device=DeviceRef.CPU()
        ),
    }
    if bias:
        types["gate_up_bias"] = TensorType(
            DType.bfloat16, (_FFN_EXPERTS, 2 * _FFN_MOE_DIM), device=_FFN_GPU
        )
        types["down_bias"] = TensorType(
            DType.bfloat16, (_FFN_EXPERTS, _FFN_HIDDEN), device=_FFN_GPU
        )
    if finalize:
        types["restore_token_order"] = TensorType(
            DType.uint32, ("rows",), device=_FFN_GPU
        )
        types["router_weight"] = TensorType(
            DType.float32, ("tokens", 4), device=_FFN_GPU
        )
    return types


def _expert_ffn_custom_call(
    types: dict[str, TensorType], **kwargs: Any
) -> tuple[mock.MagicMock, TensorType]:
    """Builds ``moe_expert_ffn`` from graph inputs of ``types`` and returns
    its ``ops.custom`` call and output type."""
    with (
        mock.patch.object(ops, "custom", wraps=ops.custom) as custom,
        Graph("moe_expert_ffn", input_types=list(types.values())) as graph,
    ):
        values = dict(zip(types, (v.tensor for v in graph.inputs), strict=True))
        out = moe_expert_ffn(
            values["hidden_states"],
            values["w_gate_up"],
            values["w_down"],
            values["expert_start_indices"],
            values["expert_ids"],
            values["expert_usage_stats"],
            gate_up_bias=values.get("gate_up_bias"),
            down_bias=values.get("down_bias"),
            restore_token_order=values.get("restore_token_order"),
            router_weight=values.get("router_weight"),
            **kwargs,
        )
        return custom, out.type


@pytest.mark.parametrize(
    "bias, finalize, name",
    [
        (False, False, "moe.expert.ffn"),
        (True, False, "moe.expert.ffn.bias"),
        (False, True, "moe.expert.ffn.finalize"),
        (True, True, "moe.expert.ffn.bias.finalize"),
    ],
)
def test_expert_ffn_emits_one_op(bias: bool, finalize: bool, name: str) -> None:
    types = _ffn_types(bias=bias, finalize=finalize)
    custom, out_type = _expert_ffn_custom_call(types)
    custom.assert_called_once()
    assert custom.call_args.args == (name,)
    # The kernel reads the usage stats on the device.
    expected = {
        **types,
        "expert_usage_stats": TensorType(DType.uint32, (2,), device=_FFN_GPU),
    }
    order = ["hidden_states", "w_gate_up", "w_down"]
    if bias:
        order += ["gate_up_bias", "down_bias"]
    order += ["expert_start_indices", "expert_ids", "expert_usage_stats"]
    if finalize:
        order += ["restore_token_order", "router_weight"]
    values = custom.call_args.kwargs["values"]
    assert [v.type for v in values] == [expected[operand] for operand in order]
    rows = "tokens" if finalize else "rows"
    assert [str(dim) for dim in out_type.shape] == [rows, str(_FFN_HIDDEN)]
    assert out_type.dtype == DType.bfloat16


@pytest.mark.parametrize("finalize", [False, True])
def test_expert_ffn_takes_a_gate_up_bias_alone(finalize: bool) -> None:
    """Under tensor parallelism the caller adds the down bias itself."""
    types = _without(_ffn_types(bias=True, finalize=finalize), "down_bias")
    custom, _ = _expert_ffn_custom_call(types)
    name = "moe.expert.ffn.bias" + (".finalize" if finalize else "")
    assert custom.call_args.args == (name,)
    assert custom.call_args.kwargs["parameters"]["has_down_bias"] is False
    # The gate-up bias stands in, unread, for the down bias.
    values = custom.call_args.kwargs["values"]
    assert values[3].type == values[4].type == types["gate_up_bias"]


def test_expert_ffn_adds_a_given_down_bias() -> None:
    custom, _ = _expert_ffn_custom_call(_ffn_types(bias=True))
    assert custom.call_args.kwargs["parameters"]["has_down_bias"] is True


def test_expert_ffn_passes_the_activation() -> None:
    """gpt-oss's swigluoai on interleaved gate and up rows."""
    custom, _ = _expert_ffn_custom_call(
        _ffn_types(),
        activation=GatedActivation("swigluoai", alpha=1.702, limit=7.0),
        interleaved=True,
    )
    assert custom.call_args.kwargs["parameters"] == {
        "interleaved": True,
        "activation": "swigluoai",
        "swiglu_alpha": 1.702,
        "swiglu_limit": 7.0,
    }


def test_expert_ffn_defaults_to_silu() -> None:
    custom, _ = _expert_ffn_custom_call(_ffn_types())
    parameters = custom.call_args.kwargs["parameters"]
    assert parameters["activation"] == "silu"
    assert parameters["interleaved"] is False


def test_expert_ffn_combines_in_out_dtype() -> None:
    _, out_type = _expert_ffn_custom_call(
        _ffn_types(finalize=True), out_dtype=DType.float32
    )
    assert out_type.dtype == DType.float32


def _without(
    types: dict[str, TensorType], *names: str
) -> dict[str, TensorType]:
    return {k: v for k, v in types.items() if k not in names}


@pytest.mark.parametrize(
    "types, kwargs, reason",
    [
        (
            _without(_ffn_types(bias=True), "gate_up_bias"),
            {},
            "down_bias needs gate_up_bias",
        ),
        (
            _without(_ffn_types(finalize=True), "router_weight"),
            {},
            "restore_token_order and router_weight together",
        ),
        (_ffn_types(), {"out_dtype": DType.float32}, "out_dtype needs"),
        (
            {
                **_ffn_types(),
                "w_down": TensorType(
                    DType.bfloat16,
                    (_FFN_EXPERTS, _FFN_HIDDEN, _FFN_MOE_DIM + 1),
                    device=_FFN_GPU,
                ),
            },
            {},
            "2 \\* moe_dim",
        ),
        (
            {
                **_ffn_types(),
                "w_down": TensorType(
                    DType.float16,
                    (_FFN_EXPERTS, _FFN_HIDDEN, _FFN_MOE_DIM),
                    device=_FFN_GPU,
                ),
            },
            {},
            "dtype of hidden_states",
        ),
        (
            {
                **_ffn_types(),
                "expert_usage_stats": TensorType(
                    DType.uint32, (2,), device=DeviceRef.GPU(1)
                ),
            },
            {},
            r"host-resident \(CPU\) or already on the compute device",
        ),
        (
            {
                **_ffn_types(bias=True),
                "down_bias": TensorType(
                    DType.bfloat16, (_FFN_EXPERTS, 1), device=_FFN_GPU
                ),
            },
            {},
            "down_bias of shape",
        ),
        (
            {
                **_ffn_types(bias=True),
                "gate_up_bias": TensorType(
                    DType.bfloat16,
                    (_FFN_EXPERTS * 2 * _FFN_MOE_DIM,),
                    device=_FFN_GPU,
                ),
            },
            {},
            "gate_up_bias of shape",
        ),
        (
            {
                **_ffn_types(bias=True),
                "down_bias": TensorType(
                    DType.int32, (_FFN_EXPERTS, _FFN_HIDDEN), device=_FFN_GPU
                ),
            },
            {},
            "floating point down_bias",
        ),
        (
            {
                **_ffn_types(bias=True),
                "down_bias": TensorType(
                    DType.bfloat16,
                    (_FFN_EXPERTS, _FFN_HIDDEN),
                    device=DeviceRef.CPU(),
                ),
            },
            {},
            "same device",
        ),
        (
            {
                **_ffn_types(finalize=True),
                "restore_token_order": TensorType(
                    DType.int32, ("rows",), device=_FFN_GPU
                ),
            },
            {},
            "restore_token_order to have dtype uint32",
        ),
        (
            {
                **_ffn_types(finalize=True),
                "router_weight": TensorType(
                    DType.float32, ("rows",), device=_FFN_GPU
                ),
            },
            {},
            "router_weight to have rank 2",
        ),
    ],
    ids=[
        "down_bias_alone",
        "half_a_combine",
        "out_dtype_without_combine",
        "mismatched_moe_dim",
        "weights_of_another_dtype",
        "stats_on_another_gpu",
        "down_bias_one_column",
        "flat_gate_up_bias",
        "integer_bias",
        "bias_on_the_cpu",
        "signed_restore_order",
        "flat_router_weight",
    ],
)
def test_expert_ffn_rejects_bad_operands(
    types: dict[str, TensorType], kwargs: dict[str, Any], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        _expert_ffn_custom_call(types, **kwargs)


def _expert_ffn_with_moe_dim_on(api: str, moe_dim: int) -> None:
    """Builds the expert FFN as if the host accelerator API were ``api``."""
    types = {
        **_ffn_types(),
        "w_gate_up": TensorType(
            DType.bfloat16,
            (_FFN_EXPERTS, 2 * moe_dim, _FFN_HIDDEN),
            device=_FFN_GPU,
        ),
        "w_down": TensorType(
            DType.bfloat16,
            (_FFN_EXPERTS, _FFN_HIDDEN, moe_dim),
            device=_FFN_GPU,
        ),
    }
    with mock.patch("max.nn._graph_ops.accelerator_api", return_value=api):
        _expert_ffn_custom_call(types)


@pytest.mark.parametrize("api", ["cuda", "hip"])
def test_expert_ffn_rejects_a_moe_dim_off_the_gpu_vector_width(
    api: str,
) -> None:
    with pytest.raises(ValueError, match="moe_dim must be a multiple of 8"):
        _expert_ffn_with_moe_dim_on(api, 20)


def test_expert_ffn_leaves_moe_dim_to_other_backends() -> None:
    """Another backend's kernel checks its own limits when the op compiles."""
    _expert_ffn_with_moe_dim_on("cpu", 20)


def test_expert_ffn_rejects_before_staging() -> None:
    """A rejected activation leaves the CPU usage stats untransferred."""
    with (
        mock.patch.object(TensorValue, "to", autospec=True) as to,
        pytest.raises(ValueError, match="cannot be fused"),
    ):
        _expert_ffn_custom_call(
            _ffn_types(),
            activation=GatedActivation(gated_activation_fn=lambda x, _: x),
        )
    to.assert_not_called()
