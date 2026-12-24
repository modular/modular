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
"""Mixed bf16-A x fp32-B router-gate GEMV op (KERN-3098).

Covers the graph custom op (`moe.router.gate.mixed.gemv`) shape/dtype contract
and numerics, including the tiny-M GEMV and large-M matmul fallback paths.
"""

from __future__ import annotations

import pytest
import torch
from max.driver import CPU, LaunchTraceEntry, launch_trace
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops
from max.nn._graph_ops import _router_gate_mixed_gemv, moe_router_group_limited
from torch.utils.dlpack import from_dlpack

# Router-gate shape (KERN-3219): N experts, K hidden.
N = 128
K = 6144


def _build_op_graph(m: int) -> Graph:
    with Graph(
        "router_gate_mixed_gemv",
        input_types=(
            TensorType(DType.bfloat16, [m, K], device=DeviceRef.GPU()),
            TensorType(DType.float32, [N, K], device=DeviceRef.GPU()),
        ),
    ) as graph:
        a, b = (v.tensor for v in graph.inputs)
        graph.output(_router_gate_mixed_gemv(a, b))
    return graph


# m<=16 = the original mixed-GEMV band, 17-64 = the widened band (formerly
# fallback), 65-128 = the SM100 window (fallback on MI355X), 512 = the large-M
# fallback on both.
@pytest.mark.parametrize("m", [2, 16, 17, 24, 32, 64, 96, 128, 129, 512])
def test_router_gate_mixed_gemv_op(
    gpu_session: InferenceSession, m: int
) -> None:
    """The op returns fp32 [M, N] and is numerically equal to cast-A @ B.T on
    both the tiny-M fused route and the large-M cast + fp32-matmul fallback."""
    compiled = gpu_session.load(_build_op_graph(m))

    torch.manual_seed(0)
    a = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(N, K, dtype=torch.float32, device="cuda")
    got = from_dlpack(compiled.execute(a, b)[0])

    assert tuple(got.shape) == (m, N)
    assert got.dtype == torch.float32

    # Reference: widen bf16 A to fp32 (lossless) then fp32 GEMV — exactly the
    # cast + fp32-GEMV chain the fused op replaces.
    ref = a.to(torch.float32) @ b.t()
    assert torch.equal(got.argmax(dim=1), ref.argmax(dim=1))
    # The large-M fallback on NVIDIA is the SM100 tile GEMM, which truncates
    # the fp32 weight to TF32; the fused GEMV (IEEE fp32) is held to 1e-2.
    atol = 0.25 if torch.version.hip is None and m > 128 else 1e-2
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=atol)


@pytest.fixture(scope="module")
def bf16_weight_op(gpu_session: InferenceSession) -> Model:
    """One compiled bf16-weight op graph, symbolic M, shared by every case.

    The op branches on runtime M (the production graph passes it dynamic),
    so a single compile serves every case; per-case graphs would pay one
    GPU graph compile each.
    """
    with Graph(
        "router_gate_mixed_gemv_bf16_weight",
        input_types=(
            TensorType(DType.bfloat16, ["m", K], device=DeviceRef.GPU()),
            TensorType(DType.bfloat16, [N, K], device=DeviceRef.GPU()),
        ),
    ) as graph:
        a, b = (v.tensor for v in graph.inputs)
        graph.output(_router_gate_mixed_gemv(a, b))
    return gpu_session.load(graph)


@pytest.mark.parametrize("m", [2, 16, 32, 64, 96, 512, 1024])
def test_router_gate_mixed_gemv_op_bf16_weight(
    m: int, bf16_weight_op: Model
) -> None:
    """The op over a bf16 weight (the K3 checkpoint's own gate storage):
    fp32 [M, N] out, numerically close to the fp32-widened reference on the
    tiny-M fused route, and exercising the bf16 x bf16 -> fp32 matmul the
    large-M fallback takes (no activation cast launch). m=1024 stays inside
    the test sandbox's device-memory cap; the production prefill M range is
    covered by the kernel bench's bf16_matmul arm."""
    torch.manual_seed(0)
    a = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
    b16 = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
    got = from_dlpack(bf16_weight_op.execute(a, b16)[0])

    assert tuple(got.shape) == (m, N)
    assert got.dtype == torch.float32

    # Reference: both operands widened to fp32 (lossless) then fp32 GEMM.
    # The fused bf16 route's fdot2 and the bf16 matmul's MFMA both differ
    # from this only in summation order.
    ref = a.to(torch.float32) @ b16.to(torch.float32).t()
    assert torch.equal(got.argmax(dim=1), ref.argmax(dim=1))
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    torch.version.hip is not None, reason="SM100 tiling is pinned to NVIDIA"
)
def test_router_gate_mixed_gemv_matches_standard_path(
    gpu_session: InferenceSession,
) -> None:
    """Up to M = 64 the fused op is bit-identical to the router's standard
    chain (cast the activation, then the fp32 matmul dispatch), so expert
    selection cannot change. One graph with a runtime M, as in the model."""
    with Graph(
        "router_gate_mixed_gemv_vs_standard",
        input_types=(
            TensorType(DType.bfloat16, ["m", K], device=DeviceRef.GPU()),
            TensorType(DType.float32, [N, K], device=DeviceRef.GPU()),
        ),
    ) as graph:
        a, b = (v.tensor for v in graph.inputs)
        standard = ops.matmul(a.cast(DType.float32), ops.transpose(b, 0, 1))
        graph.output(_router_gate_mixed_gemv(a, b), standard)
    compiled = gpu_session.load(graph)

    torch.manual_seed(1)
    b_t = torch.randn(N, K, dtype=torch.float32, device="cuda")
    for m in [1, 5, 8, 9, 17, 25, 33, 36, 48, 64]:
        a_t = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
        fused, standard_out = compiled.execute(a_t, b_t)
        assert torch.equal(from_dlpack(fused), from_dlpack(standard_out)), m


@pytest.mark.skipif(
    torch.version.hip is not None, reason="SM100 tiling is pinned to NVIDIA"
)
@pytest.mark.parametrize("m", [8704, 9000])
def test_router_gate_mixed_gemv_large_m_matches_standard_path(
    gpu_session: InferenceSession, m: int
) -> None:
    """Above M = 8192 the standard chain rounds the weight to TF32 to nearest;
    the SM100 split-bf16 GEMM does too, so the logits agree to fp32 accumulation
    order and expert selection does not move."""
    with Graph(
        "router_gate_mixed_gemv_large_m",
        input_types=(
            TensorType(DType.bfloat16, [m, K], device=DeviceRef.GPU()),
            TensorType(DType.float32, [N, K], device=DeviceRef.GPU()),
        ),
    ) as graph:
        a, b = (v.tensor for v in graph.inputs)
        standard = ops.matmul(a.cast(DType.float32), ops.transpose(b, 0, 1))
        graph.output(_router_gate_mixed_gemv(a, b), standard)
    compiled = gpu_session.load(graph)

    torch.manual_seed(2)
    a_t = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
    b_t = 0.02 * torch.randn(N, K, dtype=torch.float32, device="cuda")
    fused, standard_out = (from_dlpack(t) for t in compiled.execute(a_t, b_t))
    # The activation takes most of the test's GPU memory budget.
    del a_t
    torch.testing.assert_close(fused, standard_out, rtol=1e-4, atol=1e-3)
    top4_fused = fused.topk(4, dim=1).indices.sort(dim=1).values
    top4_standard = standard_out.topk(4, dim=1).indices.sort(dim=1).values
    assert (top4_fused != top4_standard).any(dim=1).sum().item() <= m // 2000


@pytest.mark.parametrize(
    "n,k", [(8, 128), (127, 128), (120, 128), (144, 128), (128, 124)]
)
def test_router_gate_mixed_gemv_unsupported_gemm_shape(
    gpu_session: InferenceSession, n: int, k: int
) -> None:
    with Graph(
        "router_gate_mixed_gemv_unsupported_gemm_shape",
        input_types=(
            TensorType(DType.bfloat16, ["m", k], device=DeviceRef.GPU()),
            TensorType(DType.float32, [n, k], device=DeviceRef.GPU()),
        ),
    ) as graph:
        a, b = (v.tensor for v in graph.inputs)
        standard = ops.matmul(a.cast(DType.float32), ops.transpose(b, 0, 1))
        graph.output(_router_gate_mixed_gemv(a, b), standard)
    compiled = gpu_session.load(graph)

    torch.manual_seed(3)
    b_t = 0.02 * torch.randn(n, k, dtype=torch.float32, device="cuda")
    for m in (1, 129, 8704):
        a_t = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        fused, standard = (from_dlpack(t) for t in compiled.execute(a_t, b_t))
        if m > 128:
            torch.testing.assert_close(fused, standard, rtol=0, atol=0)
        else:
            reference = a_t.float() @ b_t.t()
            torch.testing.assert_close(fused, reference, rtol=1e-4, atol=1e-3)


@pytest.mark.skipif(
    torch.version.hip is not None,
    reason="the op's own default window is SM100's 128",
)
def test_router_gate_mixed_gemv_binds_without_a_max_m_attribute(
    gpu_session: InferenceSession,
) -> None:
    """A graph staged before ``max_m`` existed still binds, at the op's default.

    The attribute is optional on both sides of the boundary, so a graph that
    carries none must compile and run at the op's own window: 128 rows of SM100,
    where the fused mixed-input GEMV still covers the launch. A default of 64
    -- the window before this parameter existed -- would fall back to the cast
    and the tile GEMM here instead.
    """
    with Graph(
        "router_gate_mixed_gemv_default_window",
        input_types=(
            TensorType(DType.bfloat16, ["m", K], device=DeviceRef.GPU()),
            TensorType(DType.float32, [N, K], device=DeviceRef.GPU()),
        ),
    ) as graph:
        a, b = (v.tensor for v in graph.inputs)
        graph.output(
            ops.custom(
                "moe.router.gate.mixed.gemv",
                device=a.device,
                values=[a, b],
                parameters={},
                out_types=[
                    TensorType(DType.float32, ["m", N], device=a.device)
                ],
            )[0].tensor
        )
    compiled = gpu_session.load(graph)

    torch.manual_seed(3)
    a_t = torch.randn(128, K, dtype=torch.bfloat16, device="cuda")
    b_t = torch.randn(N, K, dtype=torch.float32, device="cuda")
    # Warm the graph, so no first-run work lands in the trace.
    compiled.execute(a_t, b_t)
    with launch_trace() as entries:
        for buf in compiled.execute(a_t, b_t):
            buf.to(CPU())
    names = [
        entry.name
        for entry in entries
        if entry.kind == LaunchTraceEntry.OperationKind.KERNEL_LAUNCH
    ]
    assert any(
        name.startswith("gemv_split_k_float32_bfloat16") for name in names
    ), (
        "128 rows did not take the fused GEMV with no max_m attribute;"
        f" launched {names}"
    )


@pytest.mark.skipif(
    torch.version.hip is not None,
    reason="SM100 extends the fused path to M=128",
)
def test_router_gate_mixed_gemv_corrected_top4(
    gpu_session: InferenceSession,
) -> None:
    """Preserves corrected top-4 routing against an fp64 projection reference."""
    with Graph(
        "router_gate_mixed_gemv_corrected_top4",
        input_types=(
            TensorType(DType.bfloat16, ["m", K], device=DeviceRef.GPU()),
            TensorType(DType.float32, [N, K], device=DeviceRef.GPU()),
            TensorType(DType.float32, [N], device=DeviceRef.GPU()),
            TensorType(DType.float32, ["m", N], device=DeviceRef.GPU()),
        ),
    ) as graph:
        a, b, bias, reference = (v.tensor for v in graph.inputs)
        outputs: list[TensorValue] = []
        for logits in (_router_gate_mixed_gemv(a, b), reference):
            indices, weights = moe_router_group_limited(
                ops.sigmoid(logits),
                bias,
                n_routed_experts=N,
                n_experts_per_tok=4,
                n_groups=1,
                topk_group=1,
                norm_weights=True,
                routed_scaling_factor=1.0,
            )
            outputs.extend((indices, weights))
        graph.output(*outputs)
    compiled = gpu_session.load(graph)

    torch.manual_seed(7)
    for near_cutoff in (False, True):
        b_host = torch.randn(N, K) * K**-0.5
        bias_host = 0.05 * torch.randn(N)
        if near_cutoff:
            b_host.zero_()
            b_host[:, 0] = -2.0
            b_host[:6, 0] = torch.tensor(
                [1.5, 1.0, 0.75, 0.25006, 0.25002, 2.0]
            )
            bias_host.zero_()
            bias_host[:6] = torch.tensor(
                [0.01, 0.02, 0.03, 0.03 - 4e-6, 0.03 + 4e-6, -1.0]
            )
        b_device, bias_device = b_host.cuda(), bias_host.cuda()
        for m in (96, 128):
            a_host = torch.randn(m, K, dtype=torch.bfloat16)
            if near_cutoff:
                a_host.zero_()
                a_host[:, 0] = 1.0
            reference = (a_host.double() @ b_host.double().t()).float()
            if near_cutoff:
                # Both cutoff logits round to the same TF32 value. The bias
                # then reverses their order, while raw top-1 stays expert 5.
                corrected = torch.sigmoid(reference) + bias_host
                best = corrected.topk(5, dim=-1)
                gap = best.values[:, 3] - best.values[:, 4]
                assert torch.all((gap > 0) & (gap < 1e-5))
                assert torch.equal(
                    best.indices[:, :4], torch.arange(4).expand(m, 4)
                )
                assert torch.all(reference.argmax(dim=-1) == 5)
            a_device, reference_device = a_host.cuda(), reference.cuda()
            got_idx, got_weight, ref_idx, ref_weight = (
                from_dlpack(t)
                for t in compiled.execute(
                    a_device, b_device, bias_device, reference_device
                )
            )
            got_order = got_idx.argsort(dim=-1)
            ref_order = ref_idx.argsort(dim=-1)
            expected_idx = (
                (torch.sigmoid(reference) + bias_host).topk(4).indices
            )
            torch.testing.assert_close(
                ref_idx.gather(-1, ref_order).long(),
                expected_idx.sort(dim=-1).values.cuda(),
            )
            torch.testing.assert_close(
                got_idx.gather(-1, got_order), ref_idx.gather(-1, ref_order)
            )
            torch.testing.assert_close(
                got_weight.gather(-1, got_order),
                ref_weight.gather(-1, ref_order),
                rtol=1e-5,
                atol=1e-6,
            )


def test_router_gate_mixed_gemv_validation() -> None:
    """The wrapper rejects wrong dtypes and dynamic N/K at graph build."""
    with Graph(
        "router_gate_mixed_gemv_validation",
        input_types=(
            TensorType(DType.float32, [8, K], device=DeviceRef.GPU()),
            TensorType(DType.bfloat16, [N, K], device=DeviceRef.GPU()),
            TensorType(DType.bfloat16, [8, K], device=DeviceRef.GPU()),
            TensorType(DType.float32, ["N", "K"], device=DeviceRef.GPU()),
        ),
    ) as graph:
        a_f32, b_bf16, a_bf16, b_dyn = (v.tensor for v in graph.inputs)
        # fp32 activation rejected (must be bf16).
        try:
            _router_gate_mixed_gemv(a_f32, b_bf16)
        except ValueError:
            pass
        else:
            raise AssertionError("fp32 hidden states must be rejected")
        # bf16 weight accepted (the K3 checkpoint's own gate storage).
        _router_gate_mixed_gemv(a_bf16, b_bf16)
        # fp16 weight rejected (the op binds fp32 or bf16 only).
        try:
            _router_gate_mixed_gemv(a_bf16, b_bf16.cast(DType.float16))
        except ValueError:
            pass
        else:
            raise AssertionError("fp16 gate weights must be rejected")
        # Dynamic N/K rejected (must be static).
        try:
            _router_gate_mixed_gemv(a_bf16, b_dyn)
        except ValueError:
            pass
        else:
            raise AssertionError("dynamic gate shapes must be rejected")


_PRECISE_BOUND = 256
"""The bound the Mistral Large 4 gate passes; any positive value gates alike."""


@pytest.mark.parametrize(
    ("n", "k", "accepted"),
    [
        (N, K, True),
        (256, 2048, True),
        (257, K, False),
        (256, 2047, False),
        (256, 2050, False),
        (512, K, False),
    ],
    ids=[
        "served_gate",
        "both_caps",
        "wide_n",
        "short_k",
        "unaligned_k",
        "tile_gemm_gate",
    ],
)
def test_router_gate_mixed_gemv_gates_the_precise_route_on_shape(
    n: int, k: int, accepted: bool
) -> None:
    """A bounded `precise_max_m` needs the shape the fp32 split-K GEMV serves.

    The static-N cap (256) and the K floor (2048) are checked at their exact
    edges, not just well inside them: 256x2048 is the smallest gate the precise
    route covers and 257 or 2047 the first shapes it does not. 2050 clears the
    floor and misses the fp32 SIMD width, which is the third term of the same
    gate. Each case's activation matches its weight's K, so the shape check
    under test is the precise-route one and not the earlier K mismatch.
    """
    with Graph(
        f"router_gate_mixed_gemv_precise_{n}x{k}",
        input_types=(
            TensorType(DType.bfloat16, [8, k], device=DeviceRef.GPU()),
            TensorType(DType.float32, [n, k], device=DeviceRef.GPU()),
        ),
    ) as graph:
        a, weight = (v.tensor for v in graph.inputs)
        rejection: str | None
        try:
            logits = _router_gate_mixed_gemv(
                a, weight, precise_max_m=_PRECISE_BOUND
            )
        except ValueError as error:
            rejection = str(error)
        else:
            rejection = None
            graph.output(logits)
    if accepted:
        assert rejection is None, (
            f"precise_max_m must accept a {weight.shape} gate weight: {rejection}"
        )
        assert f"precise_max_m = {_PRECISE_BOUND}" in str(graph), (
            f"an accepted {weight.shape} gate weight staged no bound: {graph}"
        )
    else:
        assert rejection is not None, (
            f"precise_max_m must reject a {weight.shape} gate weight"
        )
        assert "IEEE-fp32 split-K GEMV shape" in rejection, rejection
    # The bound is what gates it: the default keeps the chain on any shape.
    with Graph(
        f"router_gate_mixed_gemv_default_{n}x{k}",
        input_types=(
            TensorType(DType.bfloat16, [8, k], device=DeviceRef.GPU()),
            TensorType(DType.float32, [n, k], device=DeviceRef.GPU()),
        ),
    ) as default_graph:
        a, weight = (v.tensor for v in default_graph.inputs)
        default_graph.output(_router_gate_mixed_gemv(a, weight))
    assert "precise_max_m" not in str(default_graph), (
        f"an unbounded call on a {weight.shape} gate weight staged the"
        " attribute anyway"
    )


@pytest.mark.skipif(
    torch.version.hip is not None, reason="the precise route is SM100's"
)
def test_router_gate_mixed_gemv_precise_rows_are_the_same_at_every_row_count(
    gpu_session: InferenceSession,
) -> None:
    """With `precise_max_m` a row's logits do not depend on the row count.

    The fused GEMV serves every row count up to the bound, so a row computed in
    a 64-row launch equals the same row in a 129-, 200- or 256-row one bit for
    bit, and each row is the IEEE-fp32 product to fp32 rounding. One graph with
    a runtime M, as in the model.
    """
    with Graph(
        "router_gate_mixed_gemv_precise_rows",
        input_types=(
            TensorType(DType.bfloat16, ["m", K], device=DeviceRef.GPU()),
            TensorType(DType.float32, [N, K], device=DeviceRef.GPU()),
        ),
    ) as graph:
        a, b = (v.tensor for v in graph.inputs)
        graph.output(
            _router_gate_mixed_gemv(
                a, b, max_m=64, precise_max_m=_PRECISE_BOUND
            )
        )
    compiled = gpu_session.load(graph)

    torch.manual_seed(3)
    b_t = torch.randn(N, K, dtype=torch.float32, device="cuda")
    a_full = torch.randn(_PRECISE_BOUND, K, dtype=torch.bfloat16, device="cuda")
    base = from_dlpack(
        compiled.execute(a_full[:4].contiguous(), b_t)[0]
    ).clone()
    for m in [4, 64, 65, 96, 128, 129, 200, _PRECISE_BOUND]:
        got = from_dlpack(compiled.execute(a_full[:m].contiguous(), b_t)[0])
        assert torch.equal(got[:4], base), m
        ref = a_full[:m].to(torch.float64) @ b_t.to(torch.float64).t()
        torch.testing.assert_close(
            got.to(torch.float64), ref, rtol=1e-5, atol=1e-3
        )
