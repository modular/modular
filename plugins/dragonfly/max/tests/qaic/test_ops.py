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
"""End-to-end tests: qaic graph op overlays on QAIC hardware."""

import functools
import importlib.util
import itertools
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from _kernel_launches import launches_for_one_execute
from max.driver import (
    CPU,
    Accelerator,
    Buffer,
    accelerator_count,
    bfloat16_as_uint16_to_float32,
    float32_array_to_buffer,
    float32_to_bfloat16_as_uint16,
)
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import (
    BufferType,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.nn import _graph_ops as kernels
from max.nn.activation import GatedActivation
from max.nn.attention_mask import MHAMaskVariant
from max.nn.kv_cache import PACKED_PAGE_STRIDE
from max.nn.kv_cache.input_types import MIXED_STEP_SPLIT_SIZE


def test_qaic_matmul() -> None:
    """Graph @ on rank-2 fp16 tensors: dispatches to qaic mo.matmul."""
    dev = Accelerator(0)
    M, K, N = 4, 8, 4
    rng = np.random.default_rng(seed=42)
    a_np = rng.standard_normal((M, K)).astype(np.float16)
    b_np = rng.standard_normal((K, N)).astype(np.float16)

    a_type = TensorType(
        dtype=DType.float16, shape=(M, K), device=DeviceRef.from_device(dev)
    )
    b_type = TensorType(
        dtype=DType.float16, shape=(K, N), device=DeviceRef.from_device(dev)
    )

    with Graph(
        "qaic_matmul",
        input_types=[a_type, b_type],
    ) as graph:
        out = graph.inputs[0] @ graph.inputs[1]
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    a_buf = Buffer.from_numpy(a_np).to(model.input_devices[0])
    b_buf = Buffer.from_numpy(b_np).to(model.input_devices[1])
    (result,) = model.execute(a_buf, b_buf)

    expected = (a_np.astype(np.float32) @ b_np.astype(np.float32)).astype(
        np.float16
    )
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=1e-2, atol=1e-2
    )


@pytest.mark.parametrize(
    "M,K,N",
    [
        (4, 128, 64),  # small-M: b_vtcm / n_partition + elementwise epilogue
        (512, 128, 64),  # large-M: M-partition fused epilogue
    ],
)
def test_qaic_matmul_epilogue_fusion(M: int, K: int, N: int) -> None:
    """matmul + bias_add: verifies the epilogue lambda is applied.

    If has_epilogue_fusion is wired but the lambda is silently dropped, the
    output would be A@B with no bias — the assert_allclose would catch it.
    """
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=7)
    a_np = rng.standard_normal((M, K)).astype(np.float16)
    b_np = rng.standard_normal((K, N)).astype(np.float16)
    bias_np = rng.standard_normal((N,)).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    a_type = TensorType(dtype=DType.float16, shape=(M, K), device=dev_ref)
    b_type = TensorType(dtype=DType.float16, shape=(K, N), device=dev_ref)
    bias_type = TensorType(dtype=DType.float16, shape=(N,), device=dev_ref)

    with Graph(
        "qaic_matmul_bias",
        input_types=[a_type, b_type, bias_type],
    ) as graph:
        out = graph.inputs[0] @ graph.inputs[1] + graph.inputs[2]
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    a_buf = Buffer.from_numpy(a_np).to(model.input_devices[0])
    b_buf = Buffer.from_numpy(b_np).to(model.input_devices[1])
    bias_buf = Buffer.from_numpy(bias_np).to(model.input_devices[2])
    (result,) = model.execute(a_buf, b_buf, bias_buf)

    expected = (
        a_np.astype(np.float32) @ b_np.astype(np.float32)
        + bias_np.astype(np.float32)
    ).astype(np.float16)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=1e-2, atol=1e-2
    )


def test_qaic_grouped_matmul_ragged_epilogue_fusion() -> None:
    """grouped matmul + bias_add: verifies the epilogue lambda the graph
    compiler fuses onto `matmul.grouped.ragged`'s output actually fires,
    mirroring `test_qaic_matmul_epilogue_fusion` above for the ragged/MoE op.

    Non-uniform per-expert row counts exercise `row_offset` (the true global
    row each tile reports to the fused epilogue, not just its local row
    range). If has_epilogue_fusion is wired but the lambda is silently
    dropped, the output would be the plain grouped matmul with no bias —
    assert_allclose would catch it.
    """
    dev = Accelerator(0)
    K, N = 128, 64
    m_per_expert = [4, 8, 5]  # ragged, non-uniform token counts per expert
    num_experts = len(m_per_expert)
    total_tokens = sum(m_per_expert)

    rng = np.random.default_rng(seed=17)
    a_np = rng.standard_normal((total_tokens, K)).astype(np.float16)
    b_np = rng.standard_normal((num_experts, N, K)).astype(np.float16)
    bias_np = rng.standard_normal((N,)).astype(np.float16)

    starts_np = np.zeros(num_experts + 1, dtype=np.uint32)
    starts_np[1:] = np.cumsum(m_per_expert)
    ids_np = np.arange(num_experts, dtype=np.int32)
    usage_np = np.array([max(m_per_expert), num_experts], dtype=np.uint32)

    dev_ref = DeviceRef.from_device(dev)
    a_type = TensorType(
        dtype=DType.float16, shape=(total_tokens, K), device=dev_ref
    )
    b_type = TensorType(
        dtype=DType.float16, shape=(num_experts, N, K), device=dev_ref
    )
    starts_type = TensorType(
        dtype=DType.uint32, shape=(num_experts + 1,), device=dev_ref
    )
    ids_type = TensorType(
        dtype=DType.int32, shape=(num_experts,), device=dev_ref
    )
    usage_type = TensorType(dtype=DType.uint32, shape=(2,), device=dev_ref)
    bias_type = TensorType(dtype=DType.float16, shape=(N,), device=dev_ref)

    with Graph(
        "qaic_grouped_matmul_ragged_bias",
        input_types=[
            a_type,
            b_type,
            starts_type,
            ids_type,
            usage_type,
            bias_type,
        ],
    ) as graph:
        # b_form="transposed": weight is raw [E, N, K], no host-side
        # crouton pre-packing needed. The `grouped_matmul_ragged` Python
        # wrapper always omits `b_form` (defaulting to "packed", which
        # expects pre-packed crouton data) — call `ops.custom` directly to
        # override it for this raw-weight test.
        matmul_out = ops.custom(
            "matmul.grouped.ragged",
            device=graph.inputs[0].device,
            values=[
                graph.inputs[0],
                graph.inputs[1],
                graph.inputs[2],
                graph.inputs[3],
                graph.inputs[4],
            ],
            out_types=[
                TensorType(
                    dtype=DType.float16,
                    shape=[total_tokens, N],
                    device=dev_ref,
                ),
            ],
            parameters={"b_form": "transposed"},
        )[0].tensor
        out = matmul_out + graph.inputs[5]
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    a_buf = Buffer.from_numpy(a_np).to(model.input_devices[0])
    b_buf = Buffer.from_numpy(b_np).to(model.input_devices[1])
    starts_buf = Buffer.from_numpy(starts_np).to(model.input_devices[2])
    ids_buf = Buffer.from_numpy(ids_np).to(model.input_devices[3])
    usage_buf = Buffer.from_numpy(usage_np).to(model.input_devices[4])
    bias_buf = Buffer.from_numpy(bias_np).to(model.input_devices[5])
    (result,) = model.execute(
        a_buf, b_buf, starts_buf, ids_buf, usage_buf, bias_buf
    )

    expected = np.zeros((total_tokens, N), dtype=np.float32)
    for e in range(num_experts):
        s, t = int(starts_np[e]), int(starts_np[e + 1])
        expected[s:t] = a_np[s:t].astype(np.float32) @ b_np[e].astype(
            np.float32
        ).T + bias_np.astype(np.float32)
    expected = expected.astype(np.float16)

    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=1e-2, atol=1e-2
    )


@pytest.mark.parametrize("K", [176, 88, 40])
def test_qaic_grouped_matmul_ragged_k_not_multiple_of_32(K: int) -> None:
    """`matmul.grouped.ragged` at a contraction dim K % 32 != 0.

    Regression for the ``HmxBackend.pack_a`` K-pad defect (skip_pack_a=True /
    a_packed=False in-kernel A pack). When K % 32 != 0 the kernel pads to
    K_pad = ceildiv(K, 32) * 32 and previously (1) DMA'd kc (padded) columns
    per row from an A whose rows are only k_real wide -> over-read past each
    A row (OOB on the last row, device-poison), and (2) used the padded row
    stride ``self.k`` rather than ``self.k_real`` for the DMA base offset ->
    read the wrong A rows for any tile whose start row > 0.

    This mirrors the TP=4 MoE down-projection (per-device K = moe_dim / TP =
    704 / 4 = 176). Expert 0 has 96 rows so the base-offset path
    (row_start_chunk > 0) is exercised, not just the last-tile width clamp.
    K = 176 is the exact failing shape; 88 and 40 add coverage. K multiples
    of 32 (e.g. the K=128 test above) always worked and must keep working.
    """
    dev = Accelerator(0)
    N = 2816  # realistic MoE hidden dim (down-proj output)
    m_per_expert = [96, 40, 33, 40]  # ragged; expert 0 spans 3 x 32-row tiles
    num_experts = len(m_per_expert)
    total_tokens = sum(m_per_expert)

    rng = np.random.default_rng(seed=2026)
    a_np = rng.standard_normal((total_tokens, K)).astype(np.float16)
    b_np = rng.standard_normal((num_experts, N, K)).astype(np.float16)

    starts_np = np.zeros(num_experts + 1, dtype=np.uint32)
    starts_np[1:] = np.cumsum(m_per_expert)
    ids_np = np.arange(num_experts, dtype=np.int32)
    usage_np = np.array([max(m_per_expert), num_experts], dtype=np.uint32)

    dev_ref = DeviceRef.from_device(dev)
    a_type = TensorType(
        dtype=DType.float16, shape=(total_tokens, K), device=dev_ref
    )
    b_type = TensorType(
        dtype=DType.float16, shape=(num_experts, N, K), device=dev_ref
    )
    starts_type = TensorType(
        dtype=DType.uint32, shape=(num_experts + 1,), device=dev_ref
    )
    ids_type = TensorType(
        dtype=DType.int32, shape=(num_experts,), device=dev_ref
    )
    usage_type = TensorType(dtype=DType.uint32, shape=(2,), device=dev_ref)

    with Graph(
        "qaic_grouped_matmul_ragged_k_pad",
        input_types=[a_type, b_type, starts_type, ids_type, usage_type],
    ) as graph:
        # b_form="transposed": raw [E, N, K] weights, but the same
        # skip_pack_a=True / a_packed=False in-kernel A pack path the MoE
        # down-proj uses (b_form="packed" shares pack_a).
        out = ops.custom(
            "matmul.grouped.ragged",
            device=graph.inputs[0].device,
            values=[
                graph.inputs[0],
                graph.inputs[1],
                graph.inputs[2],
                graph.inputs[3],
                graph.inputs[4],
            ],
            out_types=[
                TensorType(
                    dtype=DType.float16,
                    shape=[total_tokens, N],
                    device=dev_ref,
                ),
            ],
            parameters={"b_form": "transposed"},
        )[0].tensor
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    a_buf = Buffer.from_numpy(a_np).to(model.input_devices[0])
    b_buf = Buffer.from_numpy(b_np).to(model.input_devices[1])
    starts_buf = Buffer.from_numpy(starts_np).to(model.input_devices[2])
    ids_buf = Buffer.from_numpy(ids_np).to(model.input_devices[3])
    usage_buf = Buffer.from_numpy(usage_np).to(model.input_devices[4])
    (result,) = model.execute(a_buf, b_buf, starts_buf, ids_buf, usage_buf)

    expected = np.zeros((total_tokens, N), dtype=np.float32)
    for e in range(num_experts):
        s, t = int(starts_np[e]), int(starts_np[e + 1])
        expected[s:t] = (
            a_np[s:t].astype(np.float32) @ b_np[e].astype(np.float32).T
        )

    got = result.to_numpy().astype(np.float32)
    max_abs_err = float(np.max(np.abs(got - expected)))
    print(f"grouped_matmul_ragged K={K}: max_abs_err={max_abs_err:.4g}")
    # fp16 rounding of ~sqrt(K)-magnitude dot products is O(1e-2) and scales
    # with |output| (rtol term); the pre-fix bug produced O(1)+ errors on
    # small-magnitude elements (wrong rows / garbage pad lanes), which the
    # element-wise (atol + rtol*|expected|) tolerance cleanly rejects.
    np.testing.assert_allclose(
        got,
        expected.astype(np.float16).astype(np.float32),
        rtol=1e-2,
        atol=2e-2,
    )


@pytest.mark.parametrize(
    "M,inter",
    [
        (64, 528),
        (64, 176),
        (64, 88),
        # A prefill chunk this long takes the auto-prepack B path, which reads
        # the K-tail with its own code.
        (8192, 528),
    ],
)
def test_qaic_matmul_k_not_multiple_of_32_in_sequence(
    M: int, inter: int
) -> None:
    """Regular `mo.matmul` (transpose_b) down-projection at K % 32 != 0,
    preceded by gate/up matmuls that dirty VTCM — the dense-MLP tail.

    Mirrors the Gemma4 dense-MLP branch at TP=4 (intermediate_size 2112 shards
    to 2112/4 = 528, not a multiple of 32). A single down-proj in isolation is
    correct (clean VTCM); the bug needs the preceding gate/up matmuls to leave
    stale values in the down-proj B (`down_proj_transposed`) VTCM K-pad lanes
    that `matmul_device_n_partition`'s crouton pack would otherwise feed into
    the HMX dot product. Small M -> N-partition (`matmul_small_m` is guarded
    off for K % 32 != 0). Small-magnitude inputs so the fixed stale-VTCM
    contribution is exposed against a small true output. K = 528 is the exact
    failing shape; 176 and 88 add coverage. K multiples of 32 always worked.
    """
    dev = Accelerator(0)
    hidden = 2816
    rng = np.random.default_rng(seed=528)
    s = 0.1  # keep values O(1) so the stale-VTCM spurious term is exposed
    x = (rng.standard_normal((M, hidden)) * s).astype(np.float16)
    wg = (rng.standard_normal((inter, hidden)) * s).astype(np.float16)
    wu = (rng.standard_normal((inter, hidden)) * s).astype(np.float16)
    wd = (rng.standard_normal((hidden, inter)) * s).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    xt = TensorType(DType.float16, (M, hidden), dev_ref)
    wgt = TensorType(DType.float16, (inter, hidden), dev_ref)
    wut = TensorType(DType.float16, (inter, hidden), dev_ref)
    wdt = TensorType(DType.float16, (hidden, inter), dev_ref)

    with Graph(
        "qaic_mlp_seq_kpad",
        input_types=[xt, wgt, wut, wdt],
    ) as graph:
        xg, wgg, wug, wdg = graph.inputs
        # transpose_b matmuls (x @ W.T), matching the dense MLP's linear().
        # gate/up: K=hidden (mult 32); down: K=inter (the K % 32 != 0 case).
        gate = xg @ ops.transpose(wgg, 0, 1)  # [M, inter]
        up = xg @ ops.transpose(wug, 0, 1)  # [M, inter]
        h = gate * up  # gate/up matmuls dirty VTCM before the down-proj
        out = h @ ops.transpose(wdg, 0, 1)  # [M, hidden], K=inter
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    x_buf = Buffer.from_numpy(x).to(model.input_devices[0])
    wg_buf = Buffer.from_numpy(wg).to(model.input_devices[1])
    wu_buf = Buffer.from_numpy(wu).to(model.input_devices[2])
    wd_buf = Buffer.from_numpy(wd).to(model.input_devices[3])
    (result,) = model.execute(x_buf, wg_buf, wu_buf, wd_buf)

    xf = x.astype(np.float32)
    gate_ref = xf @ wg.astype(np.float32).T
    up_ref = xf @ wu.astype(np.float32).T
    h_ref = gate_ref * up_ref
    out_ref = h_ref @ wd.astype(np.float32).T

    got = result.to_numpy().astype(np.float32)
    max_abs_err = float(np.max(np.abs(got - out_ref)))
    print(
        f"mlp_seq K={inter}: down max_abs_err={max_abs_err:.4g}"
        f" (absmax {np.abs(out_ref).max():.4g})"
    )
    # The pre-fix stale-VTCM bug injects an O(0.05) absolute spurious term into
    # the small-magnitude down output; the element-wise (atol + rtol*|expected|)
    # tolerance rejects it while passing correct fp16 rounding.
    np.testing.assert_allclose(
        got,
        out_ref.astype(np.float16).astype(np.float32),
        rtol=1e-2,
        atol=2e-2,
    )


def test_qaic_batch_matmul() -> None:
    """Graph @ on rank-4 fp16 tensors: dispatches to qaic mo.batch_matmul."""
    dev = Accelerator(0)
    B, H, M, K, N = 1, 2, 4, 8, 4
    rng = np.random.default_rng(seed=13)
    a_np = rng.standard_normal((B, H, M, K)).astype(np.float16)
    b_np = rng.standard_normal((B, H, K, N)).astype(np.float16)

    a_type = TensorType(
        dtype=DType.float16,
        shape=(B, H, M, K),
        device=DeviceRef.from_device(dev),
    )
    b_type = TensorType(
        dtype=DType.float16,
        shape=(B, H, K, N),
        device=DeviceRef.from_device(dev),
    )

    with Graph(
        "qaic_batch_matmul",
        input_types=[a_type, b_type],
    ) as graph:
        out = graph.inputs[0] @ graph.inputs[1]
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    a_buf = Buffer.from_numpy(a_np).to(model.input_devices[0])
    b_buf = Buffer.from_numpy(b_np).to(model.input_devices[1])
    (result,) = model.execute(a_buf, b_buf)

    expected = np.einsum(
        "bhik,bhkj->bhij",
        a_np.astype(np.float32),
        b_np.astype(np.float32),
    ).astype(np.float16)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=1e-2, atol=1e-2
    )


def test_qaic_batch_matmul_k_not_multiple_of_32() -> None:
    """mo.batch_matmul is correct when the contraction dim K is not a multiple
    of the HMX tile size (32), even after a prior kernel has dirtied VTCM.

    Regression for a K-padding bug in the small-M ``matmul_n_partition`` HMX
    path: A is DMA'd into an ``M_pad*K_pad`` VTCM buffer that was never zeroed,
    so the K-pad lanes ``[K_real, K_pad)`` kept stale bytes from a
    previously-executed kernel and fed them into the dot product as
    ``A[i,k]*B[k,j]`` for ``k in [K_real, K_pad)`` — corrupting every output.

    The bug only bites once a *prior* matmul has dirtied the VTCM K-lanes, and
    independent graph ops have no execution-order guarantee. So each ``K=2``
    (``K%32!=0``) victim is *chained* to consume the output of a ``K=32``
    dirtier as its ``A``: the dataflow edge forces the ``K=32`` matmul — which
    fully populates the VTCM K-lanes ``[0,32)`` with its ``A`` — to run
    immediately before the ``K=2`` matmul reads lanes ``[2,32)`` as padding.
    Pre-fix the ``K=2`` outputs were wrong by >100%; the ``K=32`` dirtier
    outputs were always correct. ``(M=1, K=2)`` is the Gemma4 MoE
    router-weight combine shape that this bug corrupted.
    """
    dev = Accelerator(0)
    batch, n = 8, 256
    ms = [1, 4, 32]  # victim M values; M=1 is the Gemma4 MoE router shape

    rng = np.random.default_rng(seed=1234)
    dev_ref = DeviceRef.from_device(dev)

    # Per victim M: Ad[batch,M,32] @ Bd[batch,32,2] -> Va[batch,M,2] (K=32
    # dirtier), then Va @ Bv[batch,2,n] -> out[batch,M,n] (K=2 victim).
    ad_nps: list[np.ndarray] = []
    bd_nps: list[np.ndarray] = []
    bv_nps: list[np.ndarray] = []
    input_types: list[TensorType] = []
    for m in ms:
        ad_nps.append(rng.standard_normal((batch, m, 32)).astype(np.float16))
        bd_nps.append(rng.standard_normal((batch, 32, 2)).astype(np.float16))
        bv_nps.append(rng.standard_normal((batch, 2, n)).astype(np.float16))
        input_types.append(
            TensorType(
                dtype=DType.float16, shape=(batch, m, 32), device=dev_ref
            )
        )
        input_types.append(
            TensorType(
                dtype=DType.float16, shape=(batch, 32, 2), device=dev_ref
            )
        )
        input_types.append(
            TensorType(dtype=DType.float16, shape=(batch, 2, n), device=dev_ref)
        )

    with Graph(
        "qaic_batch_matmul_k_pad",
        input_types=input_types,
    ) as graph:
        outs = []
        for i in range(len(ms)):
            ad, bd, bv = graph.inputs[3 * i : 3 * i + 3]
            va = ad @ bd  # K=32 dirtier -> fills VTCM K-lanes [0,32)
            out = va @ bv  # K=2 victim -> reads lanes [2,32) as padding
            outs.append(va)
            outs.append(out)
        graph.output(*outs)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    bufs: list[Buffer] = []
    for i in range(len(ms)):
        bufs.append(Buffer.from_numpy(ad_nps[i]).to(model.input_devices[3 * i]))
        bufs.append(
            Buffer.from_numpy(bd_nps[i]).to(model.input_devices[3 * i + 1])
        )
        bufs.append(
            Buffer.from_numpy(bv_nps[i]).to(model.input_devices[3 * i + 2])
        )
    results = model.execute(*bufs)

    for i, m in enumerate(ms):
        # Va matches the device's fp16 K=32 result, then feeds the K=2 victim.
        va_ref = np.einsum(
            "bik,bkj->bij",
            ad_nps[i].astype(np.float32),
            bd_nps[i].astype(np.float32),
        ).astype(np.float16)
        out_ref = np.einsum(
            "bik,bkj->bij",
            va_ref.astype(np.float32),
            bv_nps[i].astype(np.float32),
        ).astype(np.float16)

        np.testing.assert_allclose(
            results[2 * i].to_numpy(),
            va_ref,
            rtol=1e-2,
            atol=1e-2,
            err_msg=f"K=32 dirtier (M={m}) mismatch",
        )
        np.testing.assert_allclose(
            results[2 * i + 1].to_numpy(),
            out_ref,
            rtol=1e-2,
            atol=1e-2,
            err_msg=f"K=2 victim (M={m}, N={n}) mismatch after dirtied VTCM",
        )


@pytest.mark.parametrize(
    "M,K",
    [
        (4, 64),  # few-row GEMV band, which only takes a transposed B
        (16, 40),  # HMX, with K not a multiple of 32
    ],
)
def test_dragonfly_batch_matmul_transpose_b(M: int, K: int) -> None:
    """Checks `a @ transpose(b)` on rank-4 fp16 tensors.

    The graph compiler folds the transpose into the batch matmul as
    `transpose_b`. The kernel then reads `b` as `[B, H, N, K]`.
    """
    dev = Accelerator(0)
    B, H, N = 1, 2, 32
    rng = np.random.default_rng(seed=17)
    a_np = rng.standard_normal((B, H, M, K)).astype(np.float16)
    b_np = rng.standard_normal((B, H, N, K)).astype(np.float16)

    device = DeviceRef.from_device(dev)
    a_type = TensorType(dtype=DType.float16, shape=(B, H, M, K), device=device)
    b_type = TensorType(dtype=DType.float16, shape=(B, H, N, K), device=device)

    with Graph(
        "dragonfly_batch_matmul_transpose_b",
        input_types=[a_type, b_type],
    ) as graph:
        a, b = graph.inputs
        graph.output(a.tensor @ ops.transpose(b.tensor, -1, -2))

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    a_buf = Buffer.from_numpy(a_np).to(model.input_devices[0])
    b_buf = Buffer.from_numpy(b_np).to(model.input_devices[1])
    (result,) = model.execute(a_buf, b_buf)

    expected = np.einsum(
        "bhik,bhjk->bhij",
        a_np.astype(np.float32),
        b_np.astype(np.float32),
    ).astype(np.float16)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=1e-2, atol=2e-2
    )


def _scatter_skip_oob_reference(
    data: np.ndarray, indices: np.ndarray, updates: np.ndarray
) -> np.ndarray:
    out = data.copy()
    size = data.shape[0]
    for idx, upd in zip(indices[:, 0], updates, strict=True):
        if -size <= idx < size:
            out[idx] = upd
    return out


@pytest.mark.parametrize(
    "size,indices",
    [
        # The overlap scheduler's shapes: batch-sized, one index per row,
        # int32-min marking "no slot".
        (8, [3, np.iinfo(np.int32).min, 0, 7]),
        # Negative indices in range wrap; out-of-range ones are skipped.
        (5, [-1, -5, 5, -6, 2]),
        # Every index skipped: a plain copy.
        (6, [np.iinfo(np.int32).min, 6, -7]),
    ],
)
def test_qaic_scatter_nd_skip_oob_indices(
    size: int, indices: list[int]
) -> None:
    """gather_scatter.scatter_nd.skip_oob_indices on 1-D data, as the overlap pipeline
    uses it."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=3)
    data_np = rng.integers(0, 1 << 40, size=(size,), dtype=np.int64)
    indices_np = np.array(indices, dtype=np.int64).reshape(-1, 1)
    updates_np = rng.integers(0, 1 << 40, size=(len(indices),), dtype=np.int64)

    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_scatter_nd_skip_oob",
        input_types=[
            TensorType(DType.int64, (size,), device=dev_ref),
            TensorType(DType.int64, (len(indices),), device=dev_ref),
            TensorType(DType.int64, (len(indices), 1), device=dev_ref),
        ],
    ) as graph:
        data, updates, idx = (v.tensor for v in graph.inputs)
        graph.output(kernels.scatter_nd_skip_oob_indices(data, updates, idx))

    model = InferenceSession(devices=[dev]).load(graph)
    (result,) = model.execute(
        Buffer.from_numpy(data_np).to(dev),
        Buffer.from_numpy(updates_np).to(dev),
        Buffer.from_numpy(indices_np).to(dev),
    )
    np.testing.assert_array_equal(
        result.to_numpy(),
        _scatter_skip_oob_reference(data_np, indices_np, updates_np),
    )


# 0.1 is large enough that the test fails if the kernel ignores the epsilon.
@pytest.mark.parametrize("epsilon", [1e-5, 0.1])
def test_qaic_layer_norm(epsilon: float) -> None:
    """Graph ops.layer_norm: dispatches to qaic mo.composite.reduce.layer_norm."""
    dev = Accelerator(0)
    B, S, H = 2, 4, 8
    rng = np.random.default_rng(seed=7)
    x_np = rng.standard_normal((B, S, H)).astype(np.float16)
    gamma_np = np.ones((H,), dtype=np.float16)
    beta_np = np.zeros((H,), dtype=np.float16)

    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(dtype=DType.float16, shape=(B, S, H), device=dev_ref)
    gamma_type = TensorType(dtype=DType.float16, shape=(H,), device=dev_ref)
    beta_type = TensorType(dtype=DType.float16, shape=(H,), device=dev_ref)

    with Graph(
        "qaic_layer_norm",
        input_types=[x_type, gamma_type, beta_type],
    ) as graph:
        out = ops.layer_norm(
            graph.inputs[0], graph.inputs[1], graph.inputs[2], epsilon=epsilon
        )
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    x_buf = Buffer.from_numpy(x_np).to(model.input_devices[0])
    gamma_buf = Buffer.from_numpy(gamma_np).to(model.input_devices[1])
    beta_buf = Buffer.from_numpy(beta_np).to(model.input_devices[2])
    (result,) = model.execute(x_buf, gamma_buf, beta_buf)

    x_f32 = x_np.astype(np.float32)
    mean = x_f32.mean(axis=-1, keepdims=True)
    var = x_f32.var(axis=-1, keepdims=True)
    expected = ((x_f32 - mean) / np.sqrt(var + epsilon)).astype(np.float16)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=5e-3, atol=5e-3
    )


def test_qaic_group_norm() -> None:
    """Graph ops.group_norm: dispatches to qaic mo.reduce.group_norm."""
    dev = Accelerator(0)
    n, c, h, w = 1, 128, 8, 8
    groups = 32
    epsilon = 1e-6
    rng = np.random.default_rng(seed=17)
    x_np = rng.standard_normal((n, c, h, w)).astype(np.float16)
    gamma_np = (1.0 + 0.1 * rng.standard_normal(c)).astype(np.float16)
    beta_np = (0.1 * rng.standard_normal(c)).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(dtype=DType.float16, shape=(n, c, h, w), device=dev_ref)
    gamma_type = TensorType(dtype=DType.float16, shape=(c,), device=dev_ref)
    beta_type = TensorType(dtype=DType.float16, shape=(c,), device=dev_ref)

    with Graph(
        "qaic_group_norm",
        input_types=[x_type, gamma_type, beta_type],
    ) as graph:
        out = ops.group_norm(
            graph.inputs[0],
            graph.inputs[1],
            graph.inputs[2],
            num_groups=groups,
            epsilon=epsilon,
        )
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    x_buf = Buffer.from_numpy(x_np).to(model.input_devices[0])
    gamma_buf = Buffer.from_numpy(gamma_np).to(model.input_devices[1])
    beta_buf = Buffer.from_numpy(beta_np).to(model.input_devices[2])
    (result,) = model.execute(x_buf, gamma_buf, beta_buf)

    x_grouped = x_np.astype(np.float32).reshape(n, groups, c // groups, h, w)
    mean = x_grouped.mean(axis=(2, 3, 4), keepdims=True)
    var = x_grouped.var(axis=(2, 3, 4), keepdims=True)
    normalized = ((x_grouped - mean) / np.sqrt(var + epsilon)).reshape(
        n, c, h, w
    )
    expected = (
        normalized * gamma_np.astype(np.float32).reshape(1, c, 1, 1)
        + beta_np.astype(np.float32).reshape(1, c, 1, 1)
    ).astype(np.float16)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=5e-3, atol=5e-3
    )


def test_qaic_rms_norm() -> None:
    """Graph ops.rms_norm: dispatches to qaic mo.composite.reduce.rms_norm."""
    dev = Accelerator(0)
    B, S, H = 2, 4, 8
    rng = np.random.default_rng(seed=7)
    x_np = rng.standard_normal((B, S, H)).astype(np.float16)
    # Non-unit gamma so the test actually validates the weight is applied;
    # all-ones gamma (with weight_offset=0) would make the weight a no-op and
    # mask any gamma load/multiply bug on the mbc=False path.
    gamma_np = rng.standard_normal((H,)).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(dtype=DType.float16, shape=(B, S, H), device=dev_ref)
    gamma_type = TensorType(dtype=DType.float16, shape=(H,), device=dev_ref)

    with Graph(
        "qaic_rms_norm",
        input_types=[x_type, gamma_type],
    ) as graph:
        out = ops.rms_norm(graph.inputs[0], graph.inputs[1], epsilon=1e-5)
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    x_buf = Buffer.from_numpy(x_np).to(model.input_devices[0])
    gamma_buf = Buffer.from_numpy(gamma_np).to(model.input_devices[1])
    (result,) = model.execute(x_buf, gamma_buf)

    # Llama-style: weight_offset=0, multiply_before_cast=False → normed * gamma.
    x_f32 = x_np.astype(np.float32)
    ms = (x_f32**2).mean(axis=-1, keepdims=True)
    expected = (
        (x_f32 / np.sqrt(ms + 1e-5)) * gamma_np.astype(np.float32)
    ).astype(np.float16)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=5e-3, atol=5e-3
    )


@pytest.mark.parametrize("inter", [512, 528])
@pytest.mark.parametrize("rows", [1, 128])
def test_qaic_gelu_tanh_gated_tail(rows: int, inter: int) -> None:
    """`split -> gelu_tanh(gate) * up` stays one fused launch on dragonfly."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=rows)
    gate_up_np = (rng.standard_normal((rows, 2 * inter)) * 2.0).astype(
        np.float16
    )
    # Pins the dragonfly kernel: its fp16 `tanh` rounds to -1 at a gate of -4, so
    # the first output is exactly 0, where fp32 math gives -7e-5. Only full
    # vectors take the fp16 path, and a single row runs per element.
    gate_up_np[0, 0] = -4.0
    gate_up_np[0, inter] = 1.0

    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_gelu_tanh_gated_tail",
        input_types=[
            TensorType(DType.float16, (rows, 2 * inter), device=dev_ref)
        ],
    ) as graph:
        gate, up = ops.split(graph.inputs[0].tensor, [inter, inter], axis=1)
        graph.output(ops.gelu(gate, approximate="tanh") * up)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)
    args = [Buffer.from_numpy(gate_up_np).to(model.input_devices[0])]
    (result,) = model.execute(*args)

    g = gate_up_np[:, :inter].astype(np.float32)
    u = gate_up_np[:, inter:].astype(np.float32)
    inner = np.sqrt(2.0 / np.pi) * (g + 0.044715 * g**3)
    expected = 0.5 * g * (1.0 + np.tanh(inner)) * u
    out = result.to_numpy()
    np.testing.assert_allclose(
        out.astype(np.float32), expected, rtol=1e-2, atol=1e-2
    )
    if rows > 1:
        assert out[0, 0] == 0
    assert launches_for_one_execute(model, args, [dev]) == 1


def test_qaic_rms_norm_gemma_style() -> None:
    """Gemma-style mo.composite.reduce.rms_norm: weight_offset=1.0, multiply_before_cast.

    Uses a non-unit weight so the weight_offset actually changes the output;
    this verifies the registration forwards both weight_offset and
    multiply_before_cast through to the kernel.
    """
    dev = Accelerator(0)
    B, S, H = 2, 4, 8
    rng = np.random.default_rng(seed=11)
    x_np = rng.standard_normal((B, S, H)).astype(np.float16)
    gamma_np = rng.standard_normal((H,)).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(dtype=DType.float16, shape=(B, S, H), device=dev_ref)
    gamma_type = TensorType(dtype=DType.float16, shape=(H,), device=dev_ref)

    with Graph(
        "qaic_rms_norm_gemma",
        input_types=[x_type, gamma_type],
    ) as graph:
        out = ops.rms_norm(
            graph.inputs[0],
            graph.inputs[1],
            epsilon=1e-6,
            weight_offset=1.0,
            multiply_before_cast=True,
        )
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    x_buf = Buffer.from_numpy(x_np).to(model.input_devices[0])
    gamma_buf = Buffer.from_numpy(gamma_np).to(model.input_devices[1])
    (result,) = model.execute(x_buf, gamma_buf)

    # out = x / sqrt(ms + eps) * (gamma + 1.0)
    x_f32 = x_np.astype(np.float32)
    ms = (x_f32**2).mean(axis=-1, keepdims=True)
    normed = x_f32 / np.sqrt(ms + 1e-6)
    expected = (normed * (gamma_np.astype(np.float32) + 1.0)).astype(np.float16)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=5e-3, atol=5e-3
    )


def test_qaic_rms_norm_fused_residual_add() -> None:
    """Fused rms_norm + residual + rms_norm.

    Runs ``norm.rms_norm_fused_residual_add``, the custom op the Gemma4 layers
    emit for ``rms_norm(rms_norm(x, g1) + residual, g2)``, and checks both the
    final result and the post-add residual. Gemma-style params:
    weight_offset=1.0, multiply_before_cast=True.
    """
    dev = Accelerator(0)
    B, S, H = 2, 4, 16
    eps = 1e-6
    wo = 1.0
    rng = np.random.default_rng(seed=17)
    x_np = rng.standard_normal((B, S, H)).astype(np.float16)
    residual_np = rng.standard_normal((B, S, H)).astype(np.float16)
    g1_np = rng.standard_normal((H,)).astype(np.float16)
    g2_np = rng.standard_normal((H,)).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(dtype=DType.float16, shape=(B, S, H), device=dev_ref)
    res_type = TensorType(dtype=DType.float16, shape=(B, S, H), device=dev_ref)
    gamma_type = TensorType(dtype=DType.float16, shape=(H,), device=dev_ref)

    with Graph(
        "qaic_rms_norm_fused_residual_add",
        input_types=[x_type, gamma_type, res_type, gamma_type],
    ) as graph:
        x, g1, residual, g2 = graph.inputs
        out, added = ops.custom(
            "norm.rms_norm_fused_residual_add",
            device=x.device,
            values=[x, residual, g1, g2],
            out_types=[x_type, x_type],
            parameters={
                "epsilon1": eps,
                "epsilon2": eps,
                "weight_offset1": wo,
                "weight_offset2": wo,
                "multiply_before_cast": True,
            },
        )
        graph.output(out, added)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    x_buf = Buffer.from_numpy(x_np).to(model.input_devices[0])
    g1_buf = Buffer.from_numpy(g1_np).to(model.input_devices[1])
    res_buf = Buffer.from_numpy(residual_np).to(model.input_devices[2])
    g2_buf = Buffer.from_numpy(g2_np).to(model.input_devices[3])
    out_res, resid_res = model.execute(x_buf, g1_buf, res_buf, g2_buf)

    # fp32 reference, mirroring the kernel's dtype handling (fp32 inv-RMS
    # accumulation + multiply_before_cast=True down-cast once; fp16 add).
    def rms_norm_ref(arr_f16: np.ndarray, gamma_f16: np.ndarray) -> np.ndarray:
        arr = arr_f16.astype(np.float32)
        ms = (arr**2).mean(axis=-1, keepdims=True)
        inv = 1.0 / np.sqrt(ms + eps)
        return (arr * inv * (gamma_f16.astype(np.float32) + wo)).astype(
            np.float16
        )

    inner_ref = rms_norm_ref(x_np, g1_np)
    added_ref = (inner_ref + residual_np).astype(np.float16)  # fp16 add
    out_ref = rms_norm_ref(added_ref, g2_np)

    np.testing.assert_allclose(
        resid_res.to_numpy(), added_ref, rtol=5e-3, atol=5e-3
    )
    np.testing.assert_allclose(
        out_res.to_numpy(), out_ref, rtol=5e-3, atol=5e-3
    )


@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 16),
        (512, 5120),  # a FLUX.2-dev text encoder pre-norm boundary
    ],
)
def test_qaic_rms_norm_residual_add(shape: tuple[int, ...]) -> None:
    """Fused residual add + rms_norm.

    Builds ``rms_norm(x + residual, gamma)`` and outputs both the result and
    the sum, which the graph compiler fuses into
    ``mo.composite.rms_norm_residual_add``. Mistral-style params:
    weight_offset=0.0, multiply_before_cast=False.
    """
    dev = Accelerator(0)
    eps = 1e-5
    rng = np.random.default_rng(seed=19)
    x_np = rng.standard_normal(shape).astype(np.float16)
    residual_np = rng.standard_normal(shape).astype(np.float16)
    gamma_np = rng.standard_normal(shape[-1:]).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(dtype=DType.float16, shape=shape, device=dev_ref)
    gamma_type = TensorType(
        dtype=DType.float16, shape=shape[-1:], device=dev_ref
    )

    with Graph(
        "qaic_rms_norm_residual_add",
        input_types=[x_type, x_type, gamma_type],
    ) as graph:
        x, residual, gamma = graph.inputs
        added = x + residual
        out = ops.rms_norm(
            added,
            gamma,
            epsilon=eps,
            weight_offset=0.0,
            multiply_before_cast=False,
        )
        graph.output(out, added)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    x_buf = Buffer.from_numpy(x_np).to(model.input_devices[0])
    res_buf = Buffer.from_numpy(residual_np).to(model.input_devices[1])
    gamma_buf = Buffer.from_numpy(gamma_np).to(model.input_devices[2])
    out_res, added_res = model.execute(x_buf, res_buf, gamma_buf)

    # multiply_before_cast=False: down-cast the normalized row, then multiply
    # by gamma in fp16.
    added_ref = x_np + residual_np
    added_f32 = added_ref.astype(np.float32)
    ms = (added_f32**2).mean(axis=-1, keepdims=True)
    normed = (added_f32 / np.sqrt(ms + eps)).astype(np.float16)
    out_ref = normed * gamma_np

    np.testing.assert_allclose(
        added_res.to_numpy(), added_ref, rtol=5e-3, atol=5e-3
    )
    np.testing.assert_allclose(
        out_res.to_numpy(), out_ref, rtol=5e-3, atol=5e-3
    )


@pytest.mark.parametrize(
    "rows,cols",
    [
        (8, 8),  # scratch path, sub-width row (the MoE router gate shape)
        (1, 8),  # single sub-width row
        (8, 7),  # sub-width, length not a power of two
        (64, 8),  # non-scratch path, sub-width row
        (128, 8),  # non-scratch, multi-tile, sub-width row
        (128, 64),  # non-scratch, length == HVX fp16 vector width (no tail)
    ],
)
def test_qaic_softmax(rows: int, cols: int) -> None:
    """Graph ops.softmax over the last axis: dispatches to qaic
    mo.composite.reduce.softmax.

    Regression for a sub-vector-width row bug in the HVX softmax tail. A row
    whose length is below the fp16 HVX vector width has no full-width iteration,
    so the whole row went through the masked SIMD tail. The per-lane predicate
    did not keep out-of-row lanes out of the row-max reduction (and the masked
    store scattered into neighbour lanes), so the subtracted max was corrupted
    and the normalized output collapsed to a near-uniform distribution
    independent of the input. The MoE router gate softmax runs on
    num_experts=8 rows (8 << width), so every token routed to the same experts.

    Distinct per-row values give a peaked softmax reference, so a uniform (or
    wrongly one-hot) device output fails the tight tolerance. Shapes cover both
    the scratch (rows <= compute threads, column-partitioned) and non-scratch
    (row-partitioned, multi-tile) kernel paths, plus the length == width case
    that takes no tail at all.
    """
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=1)
    x_np = rng.standard_normal((rows, cols)).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(dtype=DType.float16, shape=(rows, cols), device=dev_ref)

    with Graph(
        "qaic_softmax",
        input_types=[x_type],
    ) as graph:
        out = ops.softmax(graph.inputs[0])
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    x_buf = Buffer.from_numpy(x_np).to(model.input_devices[0])
    (result,) = model.execute(x_buf)

    # fp32 max-subtracted softmax reference, down-cast once to fp16.
    x_f32 = x_np.astype(np.float32)
    x_f32 -= x_f32.max(axis=-1, keepdims=True)
    e = np.exp(x_f32)
    expected = (e / e.sum(axis=-1, keepdims=True)).astype(np.float16)

    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=1e-2, atol=2e-2
    )


def test_qaic_masked_flash_attention() -> None:
    """Graph masked_flash_attention_gpu: dispatches to qaic SDPA overlay."""
    dev = Accelerator(0)
    B, S, H, D = 1, 16, 2, 64
    scale = float(1.0 / np.sqrt(D))
    rng = np.random.default_rng(seed=5)
    q_np = rng.standard_normal((B, S, H, D)).astype(np.float16)
    k_np = rng.standard_normal((B, S, H, D)).astype(np.float16)
    v_np = rng.standard_normal((B, S, H, D)).astype(np.float16)
    # Zero additive mask — our kernel synthesises the causal mask internally.
    mask_np = np.zeros((B, S, S), dtype=np.float16)

    dev_ref = DeviceRef.from_device(dev)
    qkv_type = TensorType(
        dtype=DType.float16, shape=(B, S, H, D), device=dev_ref
    )
    mask_type = TensorType(dtype=DType.float16, shape=(B, S, S), device=dev_ref)

    with Graph(
        "qaic_sdpa",
        input_types=[qkv_type, qkv_type, qkv_type, mask_type],
    ) as graph:
        out = ops.custom(
            "attention.masked_flash_attention_gpu",
            values=[
                graph.inputs[0],
                graph.inputs[1],
                graph.inputs[2],
                graph.inputs[3],
                ops.constant(
                    scale, dtype=DType.float32, device=DeviceRef.CPU()
                ),
            ],
            out_types=[
                TensorType(
                    dtype=DType.float16, shape=(B, S, H, D), device=dev_ref
                )
            ],
            device=dev_ref,
        )[0].tensor
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    q_buf = Buffer.from_numpy(q_np).to(model.input_devices[0])
    k_buf = Buffer.from_numpy(k_np).to(model.input_devices[1])
    v_buf = Buffer.from_numpy(v_np).to(model.input_devices[2])
    mask_buf = Buffer.from_numpy(mask_np).to(model.input_devices[3])
    (result,) = model.execute(q_buf, k_buf, v_buf, mask_buf)

    # Reference: causal self-attention in fp32 (BSHD → BHSD for matmul).
    q_f32 = q_np.astype(np.float32).transpose(0, 2, 1, 3)  # [B, H, S, D]
    k_f32 = k_np.astype(np.float32).transpose(0, 2, 1, 3)
    v_f32 = v_np.astype(np.float32).transpose(0, 2, 1, 3)
    scores = np.einsum("bhqd,bhkd->bhqk", q_f32, k_f32) * scale
    causal = np.triu(np.full((S, S), float("-inf")), k=1)
    scores = scores + causal
    scores -= scores.max(axis=-1, keepdims=True)
    attn = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
    out_bhsd = np.einsum("bhqk,bhkd->bhqd", attn, v_f32)
    expected = out_bhsd.transpose(0, 2, 1, 3).astype(np.float16)  # [B, S, H, D]
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=5e-2, atol=5e-2
    )


@pytest.mark.parametrize("q_len", [1, 3], ids=["single-query", "multi-query"])
@pytest.mark.parametrize(
    ("mask_variant", "local_window_size"),
    [
        (MHAMaskVariant.CAUSAL_MASK, -1),
        (MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK, 3),
        (MHAMaskVariant.SLIDING_WINDOW_NONCAUSAL_MASK, 3),
    ],
    ids=["causal", "sliding-window-causal", "sliding-window-noncausal"],
)
def test_qaic_mha_no_cache_short_query_matches_builtin_alignment(
    q_len: int,
    mask_variant: MHAMaskVariant,
    local_window_size: int,
) -> None:
    """Aligns shorter query rows to the end of the key sequence."""
    dev = Accelerator(0)
    batch_size, kv_len, num_heads, head_dim = 1, 5, 2, 64
    scale = float(1.0 / np.sqrt(head_dim))
    rng = np.random.default_rng(seed=17)
    q_np = rng.standard_normal((batch_size, q_len, num_heads, head_dim)).astype(
        np.float16
    )
    k_np = rng.standard_normal(
        (batch_size, kv_len, num_heads, head_dim)
    ).astype(np.float16)
    v_np = rng.standard_normal(
        (batch_size, kv_len, num_heads, head_dim)
    ).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    q_type = TensorType(
        dtype=DType.float16,
        shape=(batch_size, q_len, num_heads, head_dim),
        device=dev_ref,
    )
    kv_type = TensorType(
        dtype=DType.float16,
        shape=(batch_size, kv_len, num_heads, head_dim),
        device=dev_ref,
    )
    with Graph(
        "qaic_mha_no_cache_short_query",
        input_types=[q_type, kv_type, kv_type],
    ) as graph:
        graph.output(
            kernels.flash_attention_gpu(
                graph.inputs[0],
                graph.inputs[1],
                graph.inputs[2],
                mask_variant=mask_variant,
                scale=scale,
                local_window_size=local_window_size,
            )
        )

    model = InferenceSession(devices=[dev]).load(graph)
    q_buf = Buffer.from_numpy(q_np).to(model.input_devices[0])
    k_buf = Buffer.from_numpy(k_np).to(model.input_devices[1])
    v_buf = Buffer.from_numpy(v_np).to(model.input_devices[2])
    (result,) = model.execute(q_buf, k_buf, v_buf)

    q_f32 = q_np.astype(np.float32).transpose(0, 2, 1, 3)
    k_f32 = k_np.astype(np.float32).transpose(0, 2, 1, 3)
    v_f32 = v_np.astype(np.float32).transpose(0, 2, 1, 3)
    scores = np.einsum("bhqd,bhkd->bhqk", q_f32, k_f32) * scale
    query_positions = kv_len - q_len + np.arange(q_len)
    key_positions = np.arange(kv_len)
    for query_index, query_position in enumerate(query_positions):
        if mask_variant == MHAMaskVariant.CAUSAL_MASK:
            allowed = key_positions <= query_position
        elif mask_variant == MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK:
            allowed = (key_positions <= query_position) & (
                key_positions > query_position - local_window_size
            )
        else:
            allowed = key_positions > query_position - local_window_size
        scores[:, :, query_index, ~allowed] = -np.inf

    scores -= scores.max(axis=-1, keepdims=True)
    attn = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
    expected = np.einsum("bhqk,bhkd->bhqd", attn, v_f32)
    expected = expected.transpose(0, 2, 1, 3).astype(np.float16)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=5e-2, atol=5e-2
    )


def _ragged_attention_reference(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    """Unmasked attention within each sequence, in fp32, at a scale of 1."""
    expected = np.empty(q.shape, dtype=np.float32)
    for start, end in itertools.pairwise(offsets):
        q_f32 = q[start:end].astype(np.float32).transpose(1, 0, 2)
        k_f32 = k[start:end].astype(np.float32).transpose(1, 0, 2)
        v_f32 = v[start:end].astype(np.float32).transpose(1, 0, 2)
        scores = np.einsum("hqd,hkd->hqk", q_f32, k_f32)
        scores -= scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores)
        attn = weights / weights.sum(axis=-1, keepdims=True)
        expected[start:end] = np.einsum("hqk,hkd->hqd", attn, v_f32).transpose(
            1, 0, 2
        )
    return expected


def _ragged_no_cache_declarative(
    q: TensorValue, k: TensorValue, v: TensorValue, offsets: TensorValue
) -> TensorValue:
    """Calls `attention.mha.ragged.no_cache.declarative` at a scale of 1."""
    return ops.custom(
        "attention.mha.ragged.no_cache.declarative",
        device=q.device,
        values=[
            q,
            k,
            v,
            offsets,
            ops.constant(1.0, dtype=DType.float32, device=DeviceRef.CPU()),
        ],
        out_types=[TensorType(dtype=q.dtype, shape=q.shape, device=q.device)],
    )[0].tensor


@pytest.mark.parametrize(
    ("seq_lens", "num_heads", "head_dim", "rms_normalized", "declarative"),
    [
        # The Gemma 4 vision tower: 16 heads of 72, which the op pads to 96.
        ([300, 64, 700], 16, 72, False, False),
        ([2520], 16, 72, False, False),
        # A head dimension that needs no padding.
        ([130, 257], 4, 96, False, False),
        # Q and K as the tower's RMS norms leave them.
        ([300, 64, 700], 16, 72, True, False),
        # The declarative op, which pads in its workspace.
        ([300, 64, 700], 16, 72, False, True),
        ([130, 257], 4, 96, False, True),
    ],
)
def test_qaic_mha_ragged_no_cache_null_mask(
    seq_lens: list[int],
    num_heads: int,
    head_dim: int,
    rms_normalized: bool,
    declarative: bool,
) -> None:
    """Attends within each sequence of a ragged batch, with no mask."""
    dev = Accelerator(0)
    total = sum(seq_lens)
    offsets_np = np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.uint32)
    rng = np.random.default_rng(seed=29)
    shape = (total, num_heads, head_dim)
    q_np, k_np, v_np = (
        rng.standard_normal(shape).astype(np.float16) for _ in range(3)
    )
    if rms_normalized:
        # Each head vector has an RMS of 1, so the logits spread over about
        # `sqrt(head_dim)` and the softmax is sharp.
        q_np, k_np = (
            (
                x
                / np.sqrt(
                    np.mean(
                        np.square(x, dtype=np.float32), axis=-1, keepdims=True
                    )
                )
            ).astype(np.float16)
            for x in (q_np, k_np)
        )
    else:
        # Keep the logits near 1, where the softmax is broad.
        q_np /= np.float16(np.sqrt(head_dim))

    dev_ref = DeviceRef.from_device(dev)
    tensor_type = TensorType(dtype=DType.float16, shape=shape, device=dev_ref)
    input_types = [
        tensor_type,
        tensor_type,
        tensor_type,
        TensorType(DType.uint32, [len(seq_lens) + 1], device=dev_ref),
    ]
    if not declarative:
        input_types.append(TensorType(DType.uint32, [], device=DeviceRef.CPU()))
    with Graph(
        "qaic_mha_ragged_no_cache_null_mask", input_types=input_types
    ) as graph:
        q, k, v, offsets = (x.tensor for x in graph.inputs[:4])
        if declarative:
            graph.output(_ragged_no_cache_declarative(q, k, v, offsets))
        else:
            graph.output(
                kernels.flash_attention_ragged_gpu(
                    q,
                    k,
                    v,
                    input_row_offsets=offsets,
                    max_seq_len=graph.inputs[4],
                    mask_variant=MHAMaskVariant.NULL_MASK,
                    scale=1.0,
                )
            )

    model = InferenceSession(devices=[dev]).load(graph)
    args = [
        Buffer.from_numpy(q_np).to(dev),
        Buffer.from_numpy(k_np).to(dev),
        Buffer.from_numpy(v_np).to(dev),
        Buffer.from_numpy(offsets_np).to(dev),
    ]
    if not declarative:
        args.append(Buffer.from_numpy(np.array(max(seq_lens), dtype=np.uint32)))
    # The second run gets device memory that the first run used.
    results = [model.execute(*args)[0] for _ in range(2)]
    if declarative:
        # One launch for every image, with the padding inside it.
        assert launches_for_one_execute(model.execute, args, [dev]) == 1

    expected = _ragged_attention_reference(q_np, k_np, v_np, offsets_np)
    for result in results:
        assert isinstance(result, Buffer)
        np.testing.assert_allclose(
            result.to_numpy(),
            expected.astype(np.float16),
            rtol=5e-2,
            atol=5e-2,
        )


def test_qaic_mha_ragged_no_cache_declarative_graph_blob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Launches two chained declarative ragged attentions as one graph blob.

    Each one pads in its workspace and waits at its own barriers.
    """
    seq_lens, num_heads, head_dim = [300, 64, 700], 16, 72
    dev = Accelerator(0)
    total = sum(seq_lens)
    offsets_np = np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.uint32)
    rng = np.random.default_rng(seed=31)
    shape = (total, num_heads, head_dim)
    q_np, k_np, v_np = (
        rng.standard_normal(shape).astype(np.float16) for _ in range(3)
    )
    q_np /= np.float16(np.sqrt(head_dim))

    dev_ref = DeviceRef.from_device(dev)
    tensor_type = TensorType(dtype=DType.float16, shape=shape, device=dev_ref)
    with Graph(
        "qaic_mha_ragged_no_cache_declarative_graph_blob",
        input_types=[
            tensor_type,
            tensor_type,
            tensor_type,
            TensorType(DType.uint32, [len(seq_lens) + 1], device=dev_ref),
        ],
    ) as graph:
        q, k, v, offsets = (x.tensor for x in graph.inputs)
        first = _ragged_no_cache_declarative(q, k, v, offsets)
        graph.output(_ragged_no_cache_declarative(first, k, v, offsets))

    monkeypatch.setenv("MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", "8")
    model = InferenceSession(devices=[dev]).load(graph)
    args = [
        Buffer.from_numpy(x).to(dev) for x in (q_np, k_np, v_np, offsets_np)
    ]
    result = model.execute(*args)[0]
    assert launches_for_one_execute(model.execute, args, [dev]) == 1

    # The second attention reads the first one's fp16 result.
    first_np = _ragged_attention_reference(q_np, k_np, v_np, offsets_np)
    expected = _ragged_attention_reference(
        first_np.astype(np.float16), k_np, v_np, offsets_np
    )
    assert isinstance(result, Buffer)
    np.testing.assert_allclose(
        result.to_numpy(), expected.astype(np.float16), rtol=5e-2, atol=5e-2
    )


def test_qaic_mha_no_cache_rejects_query_longer_than_key() -> None:
    """Rejects query rows that cannot align to the key sequence."""
    dev = Accelerator(0)
    batch_size, q_len, kv_len, num_heads, head_dim = 1, 3, 2, 2, 64
    dev_ref = DeviceRef.from_device(dev)
    q_type = TensorType(
        dtype=DType.float16,
        shape=(batch_size, q_len, num_heads, head_dim),
        device=dev_ref,
    )
    kv_type = TensorType(
        dtype=DType.float16,
        shape=(batch_size, kv_len, num_heads, head_dim),
        device=dev_ref,
    )
    with Graph(
        "qaic_mha_no_cache_query_longer_than_key",
        input_types=[q_type, kv_type, kv_type],
    ) as graph:
        graph.output(
            kernels.flash_attention_gpu(
                graph.inputs[0],
                graph.inputs[1],
                graph.inputs[2],
                mask_variant=MHAMaskVariant.CAUSAL_MASK,
                scale=1.0 / np.sqrt(head_dim),
            )
        )

    q_np = np.zeros((batch_size, q_len, num_heads, head_dim), dtype=np.float16)
    kv_np = np.zeros(
        (batch_size, kv_len, num_heads, head_dim), dtype=np.float16
    )
    with pytest.raises(RuntimeError, match="query length exceeds key length"):
        model = InferenceSession(devices=[dev]).load(graph)
        q_buf = Buffer.from_numpy(q_np).to(model.input_devices[0])
        k_buf = Buffer.from_numpy(kv_np).to(model.input_devices[1])
        v_buf = Buffer.from_numpy(kv_np).to(model.input_devices[2])
        model.execute(q_buf, k_buf, v_buf)


def test_qaic_fused_post_mha() -> None:
    """Graph fused_post_mha: dispatches to qaic fused post-MHA kernel.

    Computes ``out = residual_in + mha_out + MLP(LN(residual_in + mha_out))``
    in a single device kernel. E and I are comptime constants in the kernel
    matching GPT-2 small (768 / 3072), so only seq_len is variable here.
    """
    dev = Accelerator(0)
    B, S, E, I = 1, 5, 768, 3072
    rng = np.random.default_rng(seed=11)
    residual_in_np = (rng.standard_normal((B, S, E)) * 0.1).astype(np.float16)
    mha_out_np = (rng.standard_normal((B, S, E)) * 0.1).astype(np.float16)
    ln2_w_np = np.ones((E,), dtype=np.float16)
    ln2_b_np = np.zeros((E,), dtype=np.float16)
    # Xavier scale keeps MLP activations at unit scale so fp16 accumulation
    # doesn't drift far from the numpy reference. The kernel's MLP runs
    # convd_impl[b_transposed=True], so weights are laid out as (N, K) =
    # (out_dim, in_dim): fc_w as (I, E), proj_w as (E, I). The numpy
    # reference transposes them back to (in, out) for the matmul.
    fc_w_np = (rng.standard_normal((I, E)) / np.sqrt(E)).astype(np.float16)
    fc_b_np = np.zeros((I,), dtype=np.float16)
    proj_w_np = (rng.standard_normal((E, I)) / np.sqrt(I)).astype(np.float16)
    proj_b_np = np.zeros((E,), dtype=np.float16)

    dev_ref = DeviceRef.from_device(dev)

    def tt(shape: tuple[int, ...]) -> TensorType:
        return TensorType(dtype=DType.float16, shape=shape, device=dev_ref)

    in_types = [
        tt((B, S, E)),
        tt((B, S, E)),
        tt((E,)),
        tt((E,)),
        tt((I, E)),
        tt((I,)),
        tt((E, I)),
        tt((E,)),
    ]

    with Graph(
        "qaic_fused_post_mha",
        input_types=in_types,
    ) as graph:
        out = ops.custom(
            "fused_post_mha",
            values=[graph.inputs[i] for i in range(8)],
            out_types=[tt((B, S, E))],
            device=dev_ref,
        )[0].tensor
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    bufs = [
        Buffer.from_numpy(residual_in_np).to(model.input_devices[0]),
        Buffer.from_numpy(mha_out_np).to(model.input_devices[1]),
        Buffer.from_numpy(ln2_w_np).to(model.input_devices[2]),
        Buffer.from_numpy(ln2_b_np).to(model.input_devices[3]),
        Buffer.from_numpy(fc_w_np).to(model.input_devices[4]),
        Buffer.from_numpy(fc_b_np).to(model.input_devices[5]),
        Buffer.from_numpy(proj_w_np).to(model.input_devices[6]),
        Buffer.from_numpy(proj_b_np).to(model.input_devices[7]),
    ]
    (result,) = model.execute(*bufs)

    # Reference: residual + LN + (c_fc → tanh-GELU → c_proj) + residual.
    residual1 = residual_in_np + mha_out_np
    r32 = residual1.astype(np.float32)
    mean = r32.mean(axis=-1, keepdims=True)
    var = r32.var(axis=-1, keepdims=True)
    normed = ((r32 - mean) / np.sqrt(var + 1e-5)).astype(np.float16)
    normed = normed * ln2_w_np + ln2_b_np
    # Kernel weights are (out, in); transpose for the (in, out) matmul.
    fc_out = (normed.astype(np.float32) @ fc_w_np.astype(np.float32).T).astype(
        np.float16
    ) + fc_b_np
    fc32 = fc_out.astype(np.float32)
    inner = np.sqrt(2.0 / np.pi) * (fc32 + 0.044715 * fc32**3)
    gelu_out = (0.5 * fc32 * (1.0 + np.tanh(inner))).astype(np.float16)
    proj_out = (
        gelu_out.astype(np.float32) @ proj_w_np.astype(np.float32).T
    ).astype(np.float16) + proj_b_np
    expected = residual1 + proj_out

    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=1e-2, atol=1e-2
    )


def _run_qaic_flash_attention_shape(
    B: int,
    S: int,
    H: int,
    Hkv: int,
    D: int,
    seed: int,
    scale: float,
) -> None:
    """Drive `qaic_flash_attention` at a BSHD shape and compare against an
    fp32 causal-attention reference. `mask` is zero — the kernel applies a
    causal mask internally.
    """
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=seed)
    q_np = (rng.standard_normal((B, S, H, D)) * 0.5).astype(np.float16)
    k_np = (rng.standard_normal((B, S, Hkv, D)) * 0.5).astype(np.float16)
    v_np = (rng.standard_normal((B, S, Hkv, D)) * 0.5).astype(np.float16)
    mask_np = np.zeros((B, S, S), dtype=np.float16)

    dev_ref = DeviceRef.from_device(dev)
    q_type = TensorType(dtype=DType.float16, shape=(B, S, H, D), device=dev_ref)
    kv_type = TensorType(
        dtype=DType.float16, shape=(B, S, Hkv, D), device=dev_ref
    )
    mask_type = TensorType(dtype=DType.float16, shape=(B, S, S), device=dev_ref)

    with Graph(
        "qaic_flash_attention",
        input_types=[q_type, kv_type, kv_type, mask_type],
    ) as graph:
        out = ops.custom(
            "qaic_flash_attention",
            values=[
                graph.inputs[0],
                graph.inputs[1],
                graph.inputs[2],
                graph.inputs[3],
                ops.constant(
                    scale, dtype=DType.float32, device=DeviceRef.CPU()
                ),
            ],
            out_types=[
                TensorType(
                    dtype=DType.float16, shape=(B, S, H, D), device=dev_ref
                )
            ],
            device=dev_ref,
        )[0].tensor
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    q_buf = Buffer.from_numpy(q_np).to(model.input_devices[0])
    k_buf = Buffer.from_numpy(k_np).to(model.input_devices[1])
    v_buf = Buffer.from_numpy(v_np).to(model.input_devices[2])
    mask_buf = Buffer.from_numpy(mask_np).to(model.input_devices[3])
    (result,) = model.execute(q_buf, k_buf, v_buf, mask_buf)

    # fp32 reference: BSHD → BHSD for matmul, causal mask, GQA broadcast via
    # K/V head repeat.
    group_size = H // Hkv
    q_f32 = q_np.astype(np.float32).transpose(0, 2, 1, 3)  # [B, H, S, D]
    k_f32 = k_np.astype(np.float32).transpose(0, 2, 1, 3)  # [B, Hkv, S, D]
    v_f32 = v_np.astype(np.float32).transpose(0, 2, 1, 3)
    k_rep = np.repeat(k_f32, group_size, axis=1)  # [B, H, S, D]
    v_rep = np.repeat(v_f32, group_size, axis=1)
    scores = np.einsum("bhqd,bhkd->bhqk", q_f32, k_rep) * scale
    causal = np.triu(np.full((S, S), float("-inf")), k=1)
    scores = scores + causal
    scores -= scores.max(axis=-1, keepdims=True)
    attn = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
    out_bhsd = np.einsum("bhqk,bhkd->bhqd", attn, v_rep)
    expected = out_bhsd.transpose(0, 2, 1, 3).astype(np.float16)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=5e-2, atol=5e-2
    )


def test_qaic_flash_attention_mha() -> None:
    """qaic_flash_attention BSHD path, MHA (H == Hkv == 8, D=64, S=128)."""
    _run_qaic_flash_attention_shape(
        B=1, S=128, H=8, Hkv=8, D=64, seed=7, scale=float(1.0 / np.sqrt(64))
    )


def test_qaic_flash_attention_gqa() -> None:
    """qaic_flash_attention BSHD path, GQA group=2 (H=8, Hkv=4, D=64, S=128)."""
    _run_qaic_flash_attention_shape(
        B=1, S=128, H=8, Hkv=4, D=64, seed=11, scale=float(1.0 / np.sqrt(64))
    )


def test_qaic_flash_attention_scale() -> None:
    """Non-default scale (0.5 vs 1/sqrt(64)=0.125) verifies the runtime
    scale arg is plumbed through and not silently dropped."""
    _run_qaic_flash_attention_shape(
        B=1, S=128, H=8, Hkv=8, D=64, seed=13, scale=0.5
    )


_NP_TO_DTYPE = {
    np.dtype(np.float32): DType.float32,
    np.dtype(np.float16): DType.float16,
}


def _run_qaic_concat(
    dev: Accelerator, arrays: list[np.ndarray], axis: int
) -> None:
    """Build+run a qaic mo.concat graph and assert it matches np.concatenate."""
    dev_ref = DeviceRef.from_device(dev)
    dtype = _NP_TO_DTYPE[arrays[0].dtype]
    input_types = [
        TensorType(dtype=dtype, shape=a.shape, device=dev_ref) for a in arrays
    ]

    with Graph(
        "qaic_concat",
        input_types=input_types,
    ) as graph:
        out = ops.concat(list(graph.inputs), axis=axis)
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    bufs = [
        Buffer.from_numpy(a).to(model.input_devices[i])
        for i, a in enumerate(arrays)
    ]
    (result,) = model.execute(*bufs)

    expected = np.concatenate(arrays, axis=axis)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=1e-5, atol=1e-5
    )


def test_qaic_concat() -> None:
    """Graph ops.concat: dispatches to qaic mo.concat across axes/ranks/dtypes."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=11)

    def randf(shape: tuple[int, ...], dtype: object = np.float32) -> np.ndarray:
        return rng.standard_normal(shape).astype(dtype)

    # rank-2, concat along the outer (contiguous) axis.
    _run_qaic_concat(dev, [randf((2, 3)), randf((4, 3))], axis=0)
    # rank-2, concat along the inner axis (strided per-row copies).
    _run_qaic_concat(dev, [randf((2, 3)), randf((2, 5))], axis=1)
    # rank-1, three inputs.
    _run_qaic_concat(dev, [randf((2,)), randf((3,)), randf((4,))], axis=0)
    # negative axis indexes from the end.
    _run_qaic_concat(dev, [randf((2, 3)), randf((2, 4))], axis=-1)
    # rank-3, middle axis, fp16.
    _run_qaic_concat(
        dev,
        [randf((2, 3, 4), np.float16), randf((2, 5, 4), np.float16)],
        axis=1,
    )
    # single input: identity copy.
    _run_qaic_concat(dev, [randf((5, 4))], axis=0)
    # large outer with inner > 1: rank-3 inner-axis concat split across cores.
    _run_qaic_concat(dev, [randf((128, 3, 8)), randf((128, 5, 8))], axis=1)
    # eight inputs (fills the marshalling pool, no padding slots).
    _run_qaic_concat(dev, [randf((32, i + 1)) for i in range(8)], axis=1)
    # nine inputs: exceeds the pool, so execute splits into two dispatches.
    _run_qaic_concat(dev, [randf((16, 1)) for _ in range(9)], axis=1)
    # outer past the DMA 16-bit height limit: exercises submit_2d_tall.
    _run_qaic_concat(
        dev,
        [randf((1 << 20, 1), np.float16), randf((1 << 20, 1), np.float16)],
        axis=1,
    )


def _run_qaic_split(
    dev: Accelerator, arr: np.ndarray, sizes: list[int], axis: int
) -> None:
    """Build+run a qaic mo.split graph and assert it matches np.split."""
    dev_ref = DeviceRef.from_device(dev)
    dtype = _NP_TO_DTYPE[arr.dtype]
    t = TensorType(dtype=dtype, shape=arr.shape, device=dev_ref)

    with Graph(
        "qaic_split",
        input_types=[t],
    ) as graph:
        chunks = ops.split(graph.inputs[0], sizes, axis=axis)
        graph.output(*chunks)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    buf = Buffer.from_numpy(arr).to(model.input_devices[0])
    results = model.execute(buf)

    norm_axis = axis if axis >= 0 else axis + arr.ndim
    expected = np.split(arr, np.cumsum(sizes)[:-1], axis=norm_axis)
    assert len(results) == len(expected)
    for result, want in zip(results, expected, strict=True):
        np.testing.assert_allclose(
            result.to_numpy(), want, rtol=1e-5, atol=1e-5
        )


def test_qaic_split() -> None:
    """Graph ops.split: dispatches to qaic mo.split across axes/ranks/dtypes."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=17)

    def randf(shape: tuple[int, ...], dtype: object = np.float32) -> np.ndarray:
        return rng.standard_normal(shape).astype(dtype)

    # rank-2, split along the outer (contiguous) axis — the scatter case.
    _run_qaic_split(dev, randf((6, 3)), [2, 4], axis=0)
    # rank-2, split along the inner axis (strided per-row copies).
    _run_qaic_split(dev, randf((2, 8)), [3, 5], axis=1)
    # rank-1, three outputs.
    _run_qaic_split(dev, randf((9,)), [2, 3, 4], axis=0)
    # negative axis indexes from the end.
    _run_qaic_split(dev, randf((2, 7)), [3, 4], axis=-1)
    # rank-3, middle axis, fp16.
    _run_qaic_split(dev, randf((2, 8, 4), np.float16), [3, 5], axis=1)
    # single output: identity copy.
    _run_qaic_split(dev, randf((5, 4)), [5], axis=0)
    # large outer with inner > 1: rank-3 inner-axis split across cores.
    _run_qaic_split(dev, randf((128, 8, 8)), [3, 5], axis=1)
    # eight outputs (fills the marshalling pool, no padding slots).
    _run_qaic_split(dev, randf((2, 8)), [1, 1, 1, 1, 1, 1, 1, 1], axis=1)
    # nine outputs: exceeds the pool, so execute splits into two dispatches.
    _run_qaic_split(dev, randf((2, 9)), [1] * 9, axis=1)
    # outer past the DMA 16-bit height limit: exercises submit_2d_tall.
    _run_qaic_split(dev, randf((1 << 20, 2), np.float16), [1, 1], axis=1)
    # the sharding-probe case: (8, 4) into four 2-row chunks along axis 0, fp16.
    _run_qaic_split(
        dev, np.arange(32, dtype=np.float16).reshape(8, 4), [2, 2, 2, 2], axis=0
    )


def test_qaic_allgather() -> None:
    """Graph ops.allgather across 2 devices: dispatches to the qaic
    mo.distributed.allgather overlay backed by qccl_all_gather_discrete.

    Device i contributes a tensor full of (i + 1); ops.allgather concatenates
    the per-rank inputs along axis 0 and broadcasts the result back, so every
    device must hold 64 rows of 1.0 stacked on 64 rows of 2.0. Values are small
    ints so the fp16 round-trip is exact and the gather can be checked for bit
    equality — which also verifies the ranks land in order.
    """
    num_devices = 2
    if accelerator_count() < num_devices:
        pytest.skip("requires >=2 QAIC devices")

    shape = (64, 128)
    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    inputs_np = [
        np.full(shape, i + 1, dtype=np.float16) for i in range(num_devices)
    ]
    expected = np.concatenate(inputs_np, axis=0)

    # qccl ignores the signal buffers (it has its own JIT semaphores), so any
    # small uint8 buffer satisfies the op's per-device signal operand.
    sig_bytes = 1024
    input_types = [
        TensorType(dtype=DType.float16, shape=shape, device=dev_refs[i])
        for i in range(num_devices)
    ]
    signal_types = [
        BufferType(dtype=DType.uint8, shape=(sig_bytes,), device=dev_refs[i])
        for i in range(num_devices)
    ]

    with Graph(
        "qaic_allgather",
        input_types=[*input_types, *signal_types],
    ) as graph:
        tensor_inputs = [graph.inputs[i].tensor for i in range(num_devices)]
        signal_buffers = [
            graph.inputs[num_devices + i].buffer for i in range(num_devices)
        ]
        outputs = ops.allgather(tensor_inputs, signal_buffers)
        graph.output(*outputs)

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_bufs = [
        Buffer.from_numpy(inputs_np[i]).to(devs[i]) for i in range(num_devices)
    ]
    sig_bufs = [
        Buffer.zeros((sig_bytes,), dtype=DType.uint8).to(devs[i])
        for i in range(num_devices)
    ]
    for d in devs:
        d.synchronize()

    results = model.execute(*in_bufs, *sig_bufs)

    assert len(results) == num_devices
    for result in results:
        assert isinstance(result, Buffer)
        np.testing.assert_array_equal(result.to_numpy(), expected)


def test_qaic_broadcast() -> None:
    """Graph ops.distributed_broadcast across 2 devices: dispatches to the qaic
    mo.distributed.broadcast overlay backed by qccl_broadcast.

    The input lives on device 0 (the root); every device's output must receive
    the root's data. Values stay in [0, 100) so the fp16 round-trip is exact and
    the broadcast can be checked for bit equality.
    """
    num_devices = 2
    if accelerator_count() < num_devices:
        pytest.skip("requires >=2 QAIC devices")

    shape = (64, 128)
    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    src_np = (
        (np.arange(int(np.prod(shape))) % 100).reshape(shape).astype(np.float16)
    )

    # qccl ignores the signal buffers (it has its own JIT semaphores); the count
    # of signal buffers determines the participating devices.
    sig_bytes = 1024
    input_type = TensorType(
        dtype=DType.float16, shape=shape, device=dev_refs[0]
    )
    signal_types = [
        BufferType(dtype=DType.uint8, shape=(sig_bytes,), device=dev_refs[i])
        for i in range(num_devices)
    ]

    with Graph(
        "qaic_broadcast",
        input_types=[input_type, *signal_types],
    ) as graph:
        tensor_input = graph.inputs[0].tensor
        signal_buffers = [
            graph.inputs[1 + i].buffer for i in range(num_devices)
        ]
        outputs = ops.distributed_broadcast(tensor_input, signal_buffers)
        graph.output(*outputs)

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_buf = Buffer.from_numpy(src_np).to(devs[0])
    sig_bufs = [
        Buffer.zeros((sig_bytes,), dtype=DType.uint8).to(devs[i])
        for i in range(num_devices)
    ]
    for d in devs:
        d.synchronize()

    results = model.execute(in_buf, *sig_bufs)

    assert len(results) == num_devices
    for result in results:
        assert isinstance(result, Buffer)
        np.testing.assert_array_equal(result.to_numpy(), src_np)


def test_qaic_flash_attention_ragged_mha() -> None:
    """Ragged prefill MHA (B=3 variable seq lengths) via `attention.mha.ragged.paged`.

    Ported from the deleted `attention.mha.ragged.no_cache` op: pure prefill (no
    history) is `cache_lens_prior=[0]*B` on the paged path; the paged kernel
    is now the sole production ragged entry point (Gemma 4, GPT-2).
    """
    _run_qaic_mo_mha_ragged_paged_shape(
        q_lens=[64, 128, 32],
        cache_lens_prior=[0, 0, 0],
        H=8,
        Hkv=8,
        D=64,
        page_size=128,
        seed=23,
        scale=float(1.0 / np.sqrt(64)),
    )


def test_qaic_flash_attention_ragged_gqa() -> None:
    """Ragged prefill GQA (group=2, B=4 variable seq lengths) via
    `attention.mha.ragged.paged`.

    Ported from the deleted `attention.mha.ragged.no_cache` op: `cache_lens_prior=0`
    reduces the paged path to the pure-prefill scenario this test exercises.
    """
    _run_qaic_mo_mha_ragged_paged_shape(
        q_lens=[96, 64, 160, 32],
        cache_lens_prior=[0, 0, 0, 0],
        H=8,
        Hkv=4,
        D=64,
        page_size=128,
        seed=29,
        scale=float(1.0 / np.sqrt(64)),
    )


def test_qaic_flash_attention_ragged_lopsided() -> None:
    """Ragged prefill with one dominant sequence (load-balance edge) via
    `attention.mha.ragged.paged`.

    Ported from the deleted `attention.mha.ragged.no_cache` op: `cache_lens_prior=0`
    for pure prefill; the 512-length seq spans 4 pages at page_size=128,
    exercising multi-page lookup.
    """
    _run_qaic_mo_mha_ragged_paged_shape(
        q_lens=[512, 16, 16, 16],
        cache_lens_prior=[0, 0, 0, 0],
        H=8,
        Hkv=8,
        D=64,
        page_size=128,
        seed=31,
        scale=float(1.0 / np.sqrt(64)),
    )


def test_qaic_broadcast_int64() -> None:
    """Graph ops.distributed_broadcast of int64 across 2 devices."""
    num_devices = 2
    if accelerator_count() < num_devices:
        pytest.skip("requires >=2 QAIC devices")

    shape = (64, 128)
    devs = [Accelerator(i) for i in range(num_devices)]
    dev_refs = [DeviceRef.from_device(d) for d in devs]

    src_np = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)

    # qccl ignores the signal buffers (it has its own JIT semaphores); the count
    # of signal buffers determines the participating devices.
    sig_bytes = 1024
    input_type = TensorType(dtype=DType.int64, shape=shape, device=dev_refs[0])
    signal_types = [
        BufferType(dtype=DType.uint8, shape=(sig_bytes,), device=dev_refs[i])
        for i in range(num_devices)
    ]

    with Graph(
        "qaic_broadcast_int64",
        input_types=[input_type, *signal_types],
    ) as graph:
        tensor_input = graph.inputs[0].tensor
        signal_buffers = [
            graph.inputs[1 + i].buffer for i in range(num_devices)
        ]
        outputs = ops.distributed_broadcast(tensor_input, signal_buffers)
        graph.output(*outputs)

    session = InferenceSession(devices=devs)
    model = session.load(graph)

    in_buf = Buffer.from_numpy(src_np).to(devs[0])
    sig_bufs = [
        Buffer.zeros((sig_bytes,), dtype=DType.uint8).to(devs[i])
        for i in range(num_devices)
    ]
    for d in devs:
        d.synchronize()

    results = model.execute(in_buf, *sig_bufs)

    assert len(results) == num_devices
    for result in results:
        assert isinstance(result, Buffer)
        np.testing.assert_array_equal(result.to_numpy(), src_np)


def test_qaic_flash_attention_ragged_cached_decode() -> None:
    """Ragged decode with per-batch cache (q=1, cl varied) via
    `attention.mha.ragged.paged`.

    Ported from the deleted `qaic_flash_attention_ragged_cached` op: cache
    length was carried as a per-batch contiguous KV; the paged path carries
    the same information as `cache_lens_prior` + a paged K/V pool.
    """
    _run_qaic_mo_mha_ragged_paged_shape(
        q_lens=[1, 1],
        cache_lens_prior=[31, 63],
        H=8,
        Hkv=8,
        D=64,
        page_size=128,
        seed=41,
        scale=float(1.0 / np.sqrt(64)),
    )


def test_qaic_flash_attention_ragged_cached_chunked() -> None:
    """Ragged chunked prefill with cache (mid q_len, cl>0) via
    `attention.mha.ragged.paged`.

    Ported from the deleted `qaic_flash_attention_ragged_cached` op.
    """
    _run_qaic_mo_mha_ragged_paged_shape(
        q_lens=[32, 16],
        cache_lens_prior=[64, 128],
        H=8,
        Hkv=8,
        D=64,
        page_size=128,
        seed=43,
        scale=float(1.0 / np.sqrt(64)),
    )


def test_qaic_flash_attention_ragged_cached_sliding() -> None:
    """Ragged decode + sliding window (Gemma 4 local-attn proxy: q=1 decode
    against cl=200 with window=64) via `attention.mha.ragged.paged`.

    Ported from the deleted `qaic_flash_attention_ragged_cached` op.
    """
    _run_qaic_mo_mha_ragged_paged_shape(
        q_lens=[1],
        cache_lens_prior=[200],
        H=8,
        Hkv=8,
        D=64,
        page_size=128,
        seed=47,
        scale=float(1.0 / np.sqrt(64)),
        local_window_size=64,
    )


def _run_qaic_mo_mha_ragged_paged_shape(
    q_lens: list[int],
    cache_lens_prior: list[int],
    H: int,
    Hkv: int,
    D: int,
    page_size: int,
    seed: int,
    scale: float,
    num_layers: int = 1,
    layer_idx: int = 0,
    mask_str: str = "causal",
    local_window_size: int = -1,
) -> None:
    """Drive `attention.mha.ragged.paged` (canonical name; QAIC overlay matches the
    monorepo signature byte-for-byte). Builds rank-6 paged kv_blocks +
    lookup_table from random data, then compares against an fp32 reference.

    `cache_lens_prior[b]` is the per-seq cache length BEFORE this step. The
    test pre-writes the new step's K/V into the paged blocks (production
    convention: store kernel runs before attention) so paged data covers
    `[0, cache_lens_prior[b] + q_lens[b])`. The kernel takes pre-step
    `cache_lengths[b] = cache_lens_prior[b]` and adds `q_len_b` internally
    (matches `PagedKVCacheManager` + `rope_split_store`; see PR #512).
    """
    assert len(q_lens) == len(cache_lens_prior), (
        "q_lens / cache_lens_prior length mismatch"
    )
    assert mask_str in {
        "causal",
        "sliding_window_causal",
        "sliding_window_noncausal",
    }
    if mask_str != "causal":
        assert local_window_size > 0
    dev = Accelerator(0)
    B = len(q_lens)
    q_offs_np = np.zeros((B + 1,), dtype=np.uint32)
    # Pre-step cache_lengths convention: cache_lengths[b] = cache_lens_prior[b].
    # total_kv_lens[b] = cache_lens_prior[b] + q_lens[b] is the post-store length
    # used for sizing paged blocks + the reference computation; the kernel adds
    # q_len_b to cache_lens_np[b] internally.
    cache_lens_np = np.zeros((B,), dtype=np.uint32)
    total_kv_lens = [0] * B
    for i in range(B):
        q_offs_np[i + 1] = q_offs_np[i] + np.uint32(q_lens[i])
        cache_lens_np[i] = np.uint32(cache_lens_prior[i])
        total_kv_lens[i] = cache_lens_prior[i] + q_lens[i]
    total_q_S = int(q_offs_np[B])

    # Pages per seq + block-id assignment (sequential per seq).
    pages_per_seq = [
        (total_kv_lens[b] + page_size - 1) // page_size for b in range(B)
    ]
    max_pages_per_seq = max(max(pages_per_seq), 1)
    total_blocks = max(sum(pages_per_seq), 1)
    lookup_np = np.zeros((B, max_pages_per_seq), dtype=np.uint32)
    next_block = 0
    for b in range(B):
        for p in range(pages_per_seq[b]):
            lookup_np[b, p] = np.uint32(next_block)
            next_block += 1

    rng = np.random.default_rng(seed=seed)
    q_np = (rng.standard_normal((total_q_S, H, D)) * 0.5).astype(np.float16)
    # kv_blocks: [num_blocks, 2, num_layers, page_size, Hkv, D]
    kv_blocks_np = np.zeros(
        (total_blocks, 2, num_layers, page_size, Hkv, D), dtype=np.float16
    )
    for b in range(B):
        kv_len_b = total_kv_lens[b]
        for c in range(kv_len_b):
            page_idx = c // page_size
            row_in_page = c % page_size
            block_id = int(lookup_np[b, page_idx])
            kv_blocks_np[block_id, 0, layer_idx, row_in_page, :, :] = (
                rng.standard_normal((Hkv, D)) * 0.5
            ).astype(np.float16)
            kv_blocks_np[block_id, 1, layer_idx, row_in_page, :, :] = (
                rng.standard_normal((Hkv, D)) * 0.5
            ).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    q_type = TensorType(
        dtype=DType.float16, shape=(total_q_S, H, D), device=dev_ref
    )
    kv_blocks_type = BufferType(
        dtype=DType.float16,
        shape=(total_blocks, 2, num_layers, page_size, Hkv, D),
        device=dev_ref,
    )
    qoffs_type = TensorType(dtype=DType.uint32, shape=(B + 1,), device=dev_ref)
    clens_type = TensorType(dtype=DType.uint32, shape=(B,), device=dev_ref)
    lookup_type = TensorType(
        dtype=DType.uint32, shape=(B, max_pages_per_seq), device=dev_ref
    )
    max_prompt_length_type = TensorType(
        dtype=DType.uint32, shape=(1,), device=dev_ref
    )
    max_cache_length_type = TensorType(
        dtype=DType.uint32, shape=(1,), device=dev_ref
    )
    dispatch_meta_type = TensorType(
        dtype=DType.int64, shape=(4,), device=dev_ref
    )

    with Graph(
        "qaic_mo_mha_ragged_paged",
        input_types=[
            q_type,
            qoffs_type,
            kv_blocks_type,
            clens_type,
            lookup_type,
            max_prompt_length_type,
            max_cache_length_type,
            dispatch_meta_type,
        ],
    ) as graph:
        out = ops.inplace_custom(
            "attention.mha.ragged.paged",
            values=[
                graph.inputs[0],  # q
                graph.inputs[1],  # input_row_offsets
                graph.inputs[2],  # kv_blocks (mutable)
                ops.constant(
                    [PACKED_PAGE_STRIDE],
                    dtype=DType.int64,
                    device=DeviceRef.CPU(),
                ),  # page_stride: these pools are contiguous
                graph.inputs[3],  # cache_lengths
                graph.inputs[4],  # kv_lookup_table
                graph.inputs[5],  # max_prompt_length (ignored on QAIC)
                graph.inputs[6],  # max_cache_length (ignored on QAIC)
                ops.constant(
                    layer_idx, dtype=DType.uint32, device=DeviceRef.CPU()
                ),
                ops.constant(
                    scale, dtype=DType.float32, device=DeviceRef.CPU()
                ),
                graph.inputs[7],  # mha_decode_dispatch_metadata (ignored)
                ops.constant(
                    np.zeros(MIXED_STEP_SPLIT_SIZE, dtype=np.uint32),
                    dtype=DType.uint32,
                    device=DeviceRef.CPU(),
                ),  # mixed_step_split (ignored on QAIC)
            ],
            out_types=[
                TensorType(
                    dtype=DType.float16,
                    shape=(total_q_S, H, D),
                    device=dev_ref,
                )
            ],
            parameters={
                "mask_str": mask_str,
                "local_window_size": local_window_size,
            },
            device=dev_ref,
        )[0].tensor
        graph.output(out)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    # Ignored inputs filled with zeros — kernel doesn't read them.
    max_prompt_length_np = np.zeros((1,), dtype=np.uint32)
    max_cache_length_np = np.zeros((1,), dtype=np.uint32)
    dispatch_meta_np = np.zeros((4,), dtype=np.int64)

    q_buf = Buffer.from_numpy(q_np).to(model.input_devices[0])
    qoffs_buf = Buffer.from_numpy(q_offs_np).to(model.input_devices[1])
    kv_buf = Buffer.from_numpy(kv_blocks_np).to(model.input_devices[2])
    clens_buf = Buffer.from_numpy(cache_lens_np).to(model.input_devices[3])
    lookup_buf = Buffer.from_numpy(lookup_np).to(model.input_devices[4])
    max_prompt_buf = Buffer.from_numpy(max_prompt_length_np).to(
        model.input_devices[5]
    )
    max_cache_buf = Buffer.from_numpy(max_cache_length_np).to(
        model.input_devices[6]
    )
    dmeta_buf = Buffer.from_numpy(dispatch_meta_np).to(model.input_devices[7])
    (result,) = model.execute(
        q_buf,
        qoffs_buf,
        kv_buf,
        clens_buf,
        lookup_buf,
        max_prompt_buf,
        max_cache_buf,
        dmeta_buf,
    )

    # fp32 reference: walk paged blocks via lookup_table to reconstruct K/V
    # per global cache position; sliding-window + causal mask applied.
    group_size = H // Hkv
    expected = np.zeros((total_q_S, H, D), dtype=np.float16)
    for b in range(B):
        q0, q1 = int(q_offs_np[b]), int(q_offs_np[b + 1])
        kv_len_b = total_kv_lens[b]
        q_len_b = q1 - q0
        if q_len_b <= 0:
            continue
        q_global_first = kv_len_b - q_len_b
        # Reconstruct contiguous K/V for this seq from paged blocks.
        k_flat = np.zeros((kv_len_b, Hkv, D), dtype=np.float32)
        v_flat = np.zeros((kv_len_b, Hkv, D), dtype=np.float32)
        for c in range(kv_len_b):
            page_idx = c // page_size
            row_in_page = c % page_size
            block_id = int(lookup_np[b, page_idx])
            k_flat[c] = kv_blocks_np[
                block_id, 0, layer_idx, row_in_page, :, :
            ].astype(np.float32)
            v_flat[c] = kv_blocks_np[
                block_id, 1, layer_idx, row_in_page, :, :
            ].astype(np.float32)
        q_f32 = q_np[q0:q1].astype(np.float32).transpose(1, 0, 2)
        k_f32 = k_flat.transpose(1, 0, 2)
        v_f32 = v_flat.transpose(1, 0, 2)
        k_rep = np.repeat(k_f32, group_size, axis=0)
        v_rep = np.repeat(v_f32, group_size, axis=0)
        scores = np.einsum("hqd,hkd->hqk", q_f32, k_rep) * scale
        for qr in range(q_len_b):
            q_global = q_global_first + qr
            if mask_str != "sliding_window_noncausal":
                scores[:, qr, q_global + 1 :] = -np.inf
            if local_window_size > 0:
                lower_excl = q_global - local_window_size
                if lower_excl >= 0:
                    scores[:, qr, : lower_excl + 1] = -np.inf
        scores -= scores.max(axis=-1, keepdims=True)
        attn = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
        out_hsd = np.einsum("hqk,hkd->hqd", attn, v_rep).transpose(1, 0, 2)
        expected[q0:q1] = out_hsd.astype(np.float16)

    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=5e-2, atol=5e-2
    )


def test_qaic_mo_mha_ragged_paged_decode() -> None:
    """attention.mha.ragged.paged (canonical): pure decode (q=1, cl_prior varied)."""
    _run_qaic_mo_mha_ragged_paged_shape(
        q_lens=[1, 1],
        cache_lens_prior=[31, 63],
        H=8,
        Hkv=8,
        D=64,
        page_size=128,
        seed=51,
        scale=float(1.0 / np.sqrt(64)),
    )


def test_qaic_mo_mha_ragged_paged_chunked() -> None:
    """attention.mha.ragged.paged: chunked prefill (mid q_len, cl_prior > 0)."""
    _run_qaic_mo_mha_ragged_paged_shape(
        q_lens=[32, 16],
        cache_lens_prior=[64, 128],
        H=8,
        Hkv=8,
        D=64,
        page_size=128,
        seed=53,
        scale=float(1.0 / np.sqrt(64)),
    )


def test_qaic_mo_mha_ragged_paged_sliding() -> None:
    """attention.mha.ragged.paged + sliding window (Gemma 4 local-attn proxy:
    q=1 decode against cl_prior=199 with window=64).
    """
    _run_qaic_mo_mha_ragged_paged_shape(
        q_lens=[1],
        cache_lens_prior=[199],
        H=8,
        Hkv=8,
        D=64,
        page_size=128,
        seed=57,
        scale=float(1.0 / np.sqrt(64)),
        local_window_size=64,
    )


def test_qaic_mo_mha_ragged_paged_sliding_noncausal_draft() -> None:
    """Seven-row draft block with non-causal sliding-window attention."""
    _run_qaic_mo_mha_ragged_paged_shape(
        q_lens=[7],
        cache_lens_prior=[62],
        H=8,
        Hkv=8,
        D=64,
        page_size=128,
        seed=59,
        scale=float(1.0 / np.sqrt(64)),
        mask_str="sliding_window_noncausal",
        local_window_size=8,
    )


def _rope_freqs_cis(max_pos: int, rope_dim: int, theta: float) -> np.ndarray:
    """Gives the fp16 `[max_pos, rope_dim]` table of interleaved `(cos, sin)`."""
    inv_freq = 1.0 / (
        theta ** (np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim)
    )
    ang = np.arange(max_pos, dtype=np.float64)[:, None] * inv_freq[None, :]
    freqs = np.empty((max_pos, rope_dim), dtype=np.float32)
    freqs[:, 0::2] = np.cos(ang)
    freqs[:, 1::2] = np.sin(ang)
    return freqs.astype(np.float16)


def _rope_rotate_half_f32(
    vec_f32: np.ndarray, freq_row_f32: np.ndarray, half: int
) -> np.ndarray:
    """rotate_half RoPE over the last axis (fp32 math), matching the kernel.

    `freq_row_f32` holds interleaved `(cos, sin)` pairs per frequency; pair `p`
    rotates data elements `(p, p + half)` (HuggingFace `rotate_half`).
    Channels past `2 * half` pass through (partial rope).
    """
    cos = freq_row_f32[..., 0 : 2 * half : 2]
    sin = freq_row_f32[..., 1 : 2 * half : 2]
    x_re = vec_f32[..., :half]
    x_im = vec_f32[..., half : 2 * half]
    out = vec_f32.copy()
    out[..., :half] = x_re * cos - x_im * sin
    out[..., half : 2 * half] = x_re * sin + x_im * cos
    return out


def test_qaic_rope_split_store_ragged_paged() -> None:
    """Graph `kv_cache.rope_split_store.ragged.paged`: dispatches to the qaic NPU
    kernel. Validates BOTH the roped Q output and the K/V paged-cache scatter
    against a numpy reference (`interleaved=False` — the HF `rotate_half`
    convention Gemma4 uses). The in-place cache mutation is read back with
    `ops.buffer_load`.
    """
    dev = Accelerator(0)

    # Gemma4-tiny-like shapes (mirrors test_rope_split_store.mojo).
    head_size = 32
    num_q_heads = 4
    num_kv_heads = 2
    q_dim = num_q_heads * head_size  # 128
    kv_dim = num_kv_heads * head_size  # 64
    combined_dim = q_dim + 2 * kv_dim  # 256 (Q | K | V)
    half = head_size // 2

    batch_size = 2
    prompt_lens = [3, 5]
    total_seq_len = sum(prompt_lens)  # 8
    max_pos = 16  # rows in the freqs table

    page_size = 4
    num_layers = 2
    layer_idx = 1  # non-zero, to exercise the layer offset
    num_blocks = 8
    max_blocks = 2  # lookup-table columns per sequence

    rng = np.random.default_rng(seed=7)

    # --- Inputs (fp16 data; reference does fp32 math then casts to fp16). ---
    qkv = (rng.standard_normal((total_seq_len, combined_dim)) * 0.5).astype(
        np.float16
    )

    freqs_cis = _rope_freqs_cis(max_pos, head_size, 10000.0)

    input_row_offsets = np.array([0, 3, total_seq_len], dtype=np.uint32)
    cache_lengths = np.array([0, 0], dtype=np.uint32)

    # Non-identity page table (exercises the gather across a page boundary):
    #   seq0 logical block0 -> physical 3
    #   seq1 logical block0 -> physical 1, logical block1 -> physical 4
    lookup_table = np.zeros((batch_size, max_blocks), dtype=np.uint32)
    lookup_table[0, 0] = 3
    lookup_table[1, 0] = 1
    lookup_table[1, 1] = 4

    kv_blocks_init = np.zeros(
        (num_blocks, 2, num_layers, page_size, num_kv_heads, head_size),
        dtype=np.float16,
    )
    # `max_prompt_length` / `max_cache_length` are part of the op signature but
    # unused by the flat kernel.
    max_prompt_length = np.zeros((1,), dtype=np.uint32)
    max_cache_length = np.zeros((1,), dtype=np.uint32)

    # --- numpy reference (mirrors the kernel: fp32 math, fp16 storage). ---
    q_ref = np.zeros((total_seq_len, q_dim), dtype=np.float16)
    cache_ref = kv_blocks_init.copy()
    qkv_f32 = qkv.astype(np.float32)
    freqs_f32 = freqs_cis.astype(np.float32)

    for token in range(total_seq_len):
        bi = next(
            b
            for b in range(batch_size)
            if token < int(input_row_offsets[b + 1])
        )
        ti = token - int(input_row_offsets[bi])
        pos = int(cache_lengths[bi]) + ti
        freq_row = freqs_f32[pos]

        # Q region: rope each query head -> q_ref.
        for h in range(num_q_heads):
            src = qkv_f32[token, h * head_size : (h + 1) * head_size]
            q_ref[token, h * head_size : (h + 1) * head_size] = (
                _rope_rotate_half_f32(src, freq_row, half).astype(np.float16)
            )

        # K + V regions: scatter into the paged pool.
        block_idx = int(lookup_table[bi, pos // page_size])
        tok_in_block = pos % page_size
        for h in range(num_kv_heads):
            k0 = q_dim + h * head_size
            v0 = q_dim + kv_dim + h * head_size
            k_src = qkv_f32[token, k0 : k0 + head_size]
            v_src = qkv_f32[token, v0 : v0 + head_size]
            cache_ref[block_idx, 0, layer_idx, tok_in_block, h, :] = (
                _rope_rotate_half_f32(k_src, freq_row, half).astype(np.float16)
            )
            cache_ref[block_idx, 1, layer_idx, tok_in_block, h, :] = (
                v_src.astype(np.float16)
            )

    # --- Build + run the graph. ---
    dev_ref = DeviceRef.from_device(dev)
    qkv_t = TensorType(
        DType.float16, (total_seq_len, combined_dim), device=dev_ref
    )
    roff_t = TensorType(DType.uint32, (batch_size + 1,), device=dev_ref)
    freqs_t = TensorType(DType.float16, (max_pos, head_size), device=dev_ref)
    blocks_t = BufferType(
        DType.float16,
        (num_blocks, 2, num_layers, page_size, num_kv_heads, head_size),
        device=dev_ref,
    )
    clen_t = TensorType(DType.uint32, (batch_size,), device=dev_ref)
    lut_t = TensorType(DType.uint32, (batch_size, max_blocks), device=dev_ref)
    max_prompt_t = TensorType(DType.uint32, (1,), device=dev_ref)
    max_cache_t = TensorType(DType.uint32, (1,), device=dev_ref)

    with Graph(
        "qaic_rope_split_store",
        input_types=[
            qkv_t,
            roff_t,
            freqs_t,
            blocks_t,
            clen_t,
            lut_t,
            max_prompt_t,
            max_cache_t,
        ],
    ) as graph:
        (
            qkv_in,
            roff_in,
            freqs_in,
            blocks_in,
            clen_in,
            lut_in,
            max_prompt_in,
            max_cache_in,
        ) = graph.inputs
        layer_const = ops.constant(
            layer_idx, dtype=DType.uint32, device=DeviceRef.CPU()
        )
        roped_q = ops.inplace_custom(
            "kv_cache.rope_split_store.ragged.paged",
            device=dev_ref,
            values=[
                qkv_in.tensor,
                roff_in.tensor,
                freqs_in.tensor,
                blocks_in.buffer,
                ops.constant(
                    [PACKED_PAGE_STRIDE],
                    dtype=DType.int64,
                    device=DeviceRef.CPU(),
                ),  # page_stride: these pools are contiguous
                clen_in.tensor,
                lut_in.tensor,
                max_prompt_in.tensor,
                max_cache_in.tensor,
                layer_const,
            ],
            out_types=[
                TensorType(
                    DType.float16, (total_seq_len, q_dim), device=dev_ref
                )
            ],
            parameters={"interleaved": False},
        )[0].tensor
        cache_after = ops.buffer_load(blocks_in.buffer)
        graph.output(roped_q, cache_after)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    qkv_buf = Buffer.from_numpy(qkv).to(model.input_devices[0])
    roff_buf = Buffer.from_numpy(input_row_offsets).to(model.input_devices[1])
    freqs_buf = Buffer.from_numpy(freqs_cis).to(model.input_devices[2])
    blocks_buf = Buffer.from_numpy(kv_blocks_init).to(model.input_devices[3])
    clen_buf = Buffer.from_numpy(cache_lengths).to(model.input_devices[4])
    lut_buf = Buffer.from_numpy(lookup_table).to(model.input_devices[5])
    max_prompt_buf = Buffer.from_numpy(max_prompt_length).to(
        model.input_devices[6]
    )
    max_cache_buf = Buffer.from_numpy(max_cache_length).to(
        model.input_devices[7]
    )

    q_out, cache_out = model.execute(
        qkv_buf,
        roff_buf,
        freqs_buf,
        blocks_buf,
        clen_buf,
        lut_buf,
        max_prompt_buf,
        max_cache_buf,
    )

    np.testing.assert_allclose(q_out.to_numpy(), q_ref, rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(
        cache_out.to_numpy(), cache_ref, rtol=1e-2, atol=2e-2
    )


def _rms_norm_head_f32(
    vec_f32: np.ndarray, gamma_f32: np.ndarray | None, eps: float
) -> np.ndarray:
    """`x * 1/sqrt(mean(x^2) + eps) * gamma` over the last axis, cast to fp16.

    Mirrors `_rms_norm_head` in `rope_split_store.mojo`: fp32 sum-of-squares and
    scale, one down-cast to fp16 (the kernel's scratch dtype) before RoPE.
    `gamma_f32 is None` is the bare `v_norm` (gamma == 1).
    """
    inv = 1.0 / np.sqrt(
        np.mean(vec_f32 * vec_f32, axis=-1, keepdims=True, dtype=np.float32)
        + eps
    )
    out = vec_f32 * inv
    if gamma_f32 is not None:
        out = out * gamma_f32
    return out.astype(np.float16)


def _run_rope_qk_norm_case(dev: Accelerator, *, k_eq_v: bool) -> None:
    """Build+run `kv_cache.rope_split_store.ragged.paged.with_qk_norm` and compare the
    roped Q and the K/V paged scatter against a numpy reference.

    `k_eq_v=False` is the sliding-attention layout (`qkv` is `[q|k|v]`);
    `k_eq_v=True` is the Gemma4 global layout, where V has no projection so
    `qkv` is `[q|k]` and the kernel reads the K region for V as well (K gets
    `k_gamma` + RoPE, V gets a bare norm and no RoPE, sharing one `inv_rms`).
    """
    head_size = 64
    num_q_heads = 4
    num_kv_heads = 2
    q_dim = num_q_heads * head_size
    kv_dim = num_kv_heads * head_size
    # `k_eq_v` drops the V region from the projection output.
    combined_dim = q_dim + kv_dim if k_eq_v else q_dim + 2 * kv_dim
    half = head_size // 2

    batch_size = 2
    prompt_lens = [3, 5]
    total_seq_len = sum(prompt_lens)
    max_pos = 16

    page_size = 4
    num_layers = 2
    layer_idx = 1
    num_blocks = 8
    max_blocks = 2

    # Gemma4's `rms_norm_eps`.
    eps = 1e-6

    rng = np.random.default_rng(seed=11)

    qkv = (rng.standard_normal((total_seq_len, combined_dim)) * 0.5).astype(
        np.float16
    )
    # Non-unit, non-identical gammas so a swapped q/k weight is caught.
    q_gamma = (1.0 + 0.25 * rng.standard_normal(head_size)).astype(np.float16)
    k_gamma = (1.0 + 0.25 * rng.standard_normal(head_size)).astype(np.float16)

    freqs_cis = _rope_freqs_cis(max_pos, head_size, 10000.0)

    input_row_offsets = np.array([0, 3, total_seq_len], dtype=np.uint32)
    cache_lengths = np.array([0, 0], dtype=np.uint32)

    lookup_table = np.zeros((batch_size, max_blocks), dtype=np.uint32)
    lookup_table[0, 0] = 3
    lookup_table[1, 0] = 1
    lookup_table[1, 1] = 4

    kv_blocks_init = np.zeros(
        (num_blocks, 2, num_layers, page_size, num_kv_heads, head_size),
        dtype=np.float16,
    )
    max_prompt_length = np.zeros((1,), dtype=np.uint32)
    max_cache_length = np.zeros((1,), dtype=np.uint32)

    # --- numpy reference ---
    q_ref = np.zeros((total_seq_len, q_dim), dtype=np.float16)
    cache_ref = kv_blocks_init.copy()
    qkv_f32 = qkv.astype(np.float32)
    freqs_f32 = freqs_cis.astype(np.float32)
    q_gamma_f32 = q_gamma.astype(np.float32)
    k_gamma_f32 = k_gamma.astype(np.float32)

    for token in range(total_seq_len):
        bi = next(
            b
            for b in range(batch_size)
            if token < int(input_row_offsets[b + 1])
        )
        ti = token - int(input_row_offsets[bi])
        pos = int(cache_lengths[bi]) + ti
        freq_row = freqs_f32[pos]

        # Q: norm(q_gamma) -> RoPE.
        for h in range(num_q_heads):
            src = qkv_f32[token, h * head_size : (h + 1) * head_size]
            normed = _rms_norm_head_f32(src, q_gamma_f32, eps)
            q_ref[token, h * head_size : (h + 1) * head_size] = (
                _rope_rotate_half_f32(
                    normed.astype(np.float32), freq_row, half
                ).astype(np.float16)
            )

        block_idx = int(lookup_table[bi, pos // page_size])
        tok_in_block = pos % page_size
        for h in range(num_kv_heads):
            k0 = q_dim + h * head_size
            k_src = qkv_f32[token, k0 : k0 + head_size]
            # K: norm(k_gamma) -> RoPE.
            k_normed = _rms_norm_head_f32(k_src, k_gamma_f32, eps)
            cache_ref[block_idx, 0, layer_idx, tok_in_block, h, :] = (
                _rope_rotate_half_f32(
                    k_normed.astype(np.float32), freq_row, half
                ).astype(np.float16)
            )
            # V: bare norm (no gamma, no RoPE). Under `k_eq_v` it reads the K
            # region; otherwise its own V region.
            v_src = (
                k_src
                if k_eq_v
                else qkv_f32[
                    token,
                    q_dim + kv_dim + h * head_size : q_dim
                    + kv_dim
                    + (h + 1) * head_size,
                ]
            )
            cache_ref[block_idx, 1, layer_idx, tok_in_block, h, :] = (
                _rms_norm_head_f32(v_src, None, eps)
            )

    # --- Build + run the graph. ---
    dev_ref = DeviceRef.from_device(dev)
    qkv_t = TensorType(
        DType.float16, (total_seq_len, combined_dim), device=dev_ref
    )
    roff_t = TensorType(DType.uint32, (batch_size + 1,), device=dev_ref)
    freqs_t = TensorType(DType.float16, (max_pos, head_size), device=dev_ref)
    qg_t = TensorType(DType.float16, (head_size,), device=dev_ref)
    kg_t = TensorType(DType.float16, (head_size,), device=dev_ref)
    blocks_t = BufferType(
        DType.float16,
        (num_blocks, 2, num_layers, page_size, num_kv_heads, head_size),
        device=dev_ref,
    )
    clen_t = TensorType(DType.uint32, (batch_size,), device=dev_ref)
    lut_t = TensorType(DType.uint32, (batch_size, max_blocks), device=dev_ref)
    max_prompt_t = TensorType(DType.uint32, (1,), device=dev_ref)
    max_cache_t = TensorType(DType.uint32, (1,), device=dev_ref)

    with Graph(
        "qaic_rope_split_store_qk_norm",
        input_types=[
            qkv_t,
            roff_t,
            freqs_t,
            qg_t,
            kg_t,
            blocks_t,
            clen_t,
            lut_t,
            max_prompt_t,
            max_cache_t,
        ],
    ) as graph:
        (
            qkv_in,
            roff_in,
            freqs_in,
            qg_in,
            kg_in,
            blocks_in,
            clen_in,
            lut_in,
            max_prompt_in,
            max_cache_in,
        ) = graph.inputs
        layer_const = ops.constant(
            layer_idx, dtype=DType.uint32, device=DeviceRef.CPU()
        )
        roped_q = ops.inplace_custom(
            "kv_cache.rope_split_store.ragged.paged.with_qk_norm",
            device=dev_ref,
            values=[
                qkv_in.tensor,
                roff_in.tensor,
                freqs_in.tensor,
                qg_in.tensor,
                kg_in.tensor,
                blocks_in.buffer,
                ops.constant(
                    [PACKED_PAGE_STRIDE],
                    dtype=DType.int64,
                    device=DeviceRef.CPU(),
                ),  # page_stride: these pools are contiguous
                clen_in.tensor,
                lut_in.tensor,
                max_prompt_in.tensor,
                max_cache_in.tensor,
                layer_const,
            ],
            out_types=[
                TensorType(
                    DType.float16, (total_seq_len, q_dim), device=dev_ref
                )
            ],
            parameters={
                "interleaved": False,
                "epsilon": eps,
                "k_eq_v": k_eq_v,
            },
        )[0].tensor
        cache_after = ops.buffer_load(blocks_in.buffer)
        graph.output(roped_q, cache_after)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    bufs = [
        Buffer.from_numpy(arr).to(model.input_devices[i])
        for i, arr in enumerate(
            [
                qkv,
                input_row_offsets,
                freqs_cis,
                q_gamma,
                k_gamma,
                kv_blocks_init,
                cache_lengths,
                lookup_table,
                max_prompt_length,
                max_cache_length,
            ]
        )
    ]
    q_out, cache_out = model.execute(*bufs)

    np.testing.assert_allclose(q_out.to_numpy(), q_ref, rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(
        cache_out.to_numpy(), cache_ref, rtol=1e-2, atol=2e-2
    )


def test_qaic_rope_split_store_ragged_paged_with_qk_norm() -> None:
    """Graph `kv_cache.rope_split_store.ragged.paged.with_qk_norm`, `[q|k|v]` layout.

    The fused per-head Q/K RMS-norm + RoPE + paged KV store that every Gemma4
    sliding-attention layer emits (the un-normed
    `kv_cache.rope_split_store.ragged.paged` above is the GPT-2-style path). Checks
    that Q and K get their own learned gamma before RoPE and that V is stored
    with a bare (gamma-free) norm and no rotation.
    """
    _run_rope_qk_norm_case(Accelerator(0), k_eq_v=False)


def test_qaic_rope_split_store_ragged_paged_with_qk_norm_k_eq_v() -> None:
    """Same op with `k_eq_v=True`: the Gemma4 global-attention layout.

    Those layers have no V projection, so the op receives `[q|k]` and must read
    the K region for V — normed bare and stored un-roped — while K itself is
    normed with `k_gamma` and roped.
    """
    _run_rope_qk_norm_case(Accelerator(0), k_eq_v=True)


def _scatter_page_table(
    rng: np.random.Generator, seq_lens: list[int], page_size: int
) -> tuple[np.ndarray, int]:
    """Gives each sequence distinct, shuffled physical pages.

    Returns the `[batch, max_pages]` lookup table and the pool's page count,
    which leaves two pages no sequence owns.
    """
    pages = [-(-n // page_size) for n in seq_lens]
    num_blocks = sum(pages) + 2
    perm = rng.permutation(num_blocks)
    lut = np.zeros((len(seq_lens), max(pages)), dtype=np.uint32)
    used = 0
    for b, n in enumerate(pages):
        lut[b, :n] = perm[used : used + n]
        used += n
    return lut, num_blocks


def _run_rope_qk_norm_dual_case(
    dev: Accelerator,
    *,
    num_q_heads: int,
    prompt_lens: list[int],
    cache_lens: list[int],
    seed: int,
) -> None:
    """Runs `kv_cache.rope_split_store.ragged.paged.with_qk_norm.dual` against numpy.

    MiniMax-M3.1 attention per token row `[q | k | v | iq | ik]`: head size
    128, rope over the first 64 channels, Gemma `1 + w` norms folded into the
    gammas. Checks both Q outputs, both planes of the main cache and the
    one-plane index cache, and that every slot the op must not write keeps
    its sentinel bit for bit.
    """
    head_size = 128
    rope_dim = 64
    num_kv_heads = 4
    num_iq_heads = 4
    num_ik_heads = 1
    q_dim = num_q_heads * head_size
    kv_dim = num_kv_heads * head_size
    iq_dim = num_iq_heads * head_size
    ik_dim = num_ik_heads * head_size
    combined_dim = q_dim + 2 * kv_dim + iq_dim + ik_dim

    batch_size = len(prompt_lens)
    total_seq_len = sum(prompt_lens)
    seq_lens = [c + p for c, p in zip(cache_lens, prompt_lens, strict=True)]
    max_pos = max(seq_lens)
    # Different page sizes so a main/index operand mix-up lands elsewhere.
    page_size = 16
    index_page_size = 8
    num_layers = 3
    layer_idx = 2
    eps = 1e-6
    eps_recip = round(1.0 / eps)

    rng = np.random.default_rng(seed=seed)
    qkv = rng.standard_normal((total_seq_len, combined_dim)).astype(np.float16)

    def gemma_gamma() -> np.ndarray:
        w = 0.25 * rng.standard_normal(head_size).astype(np.float32)
        return (1.0 + w).astype(np.float16)

    q_gamma, k_gamma, iq_gamma, ik_gamma = (gemma_gamma() for _ in range(4))

    freqs_cis = _rope_freqs_cis(max_pos, rope_dim, 1e7)

    input_row_offsets = np.concatenate([[0], np.cumsum(prompt_lens)]).astype(
        np.uint32
    )
    cache_lengths = np.array(cache_lens, dtype=np.uint32)
    lut, num_blocks = _scatter_page_table(rng, seq_lens, page_size)
    ilut, index_num_blocks = _scatter_page_table(rng, seq_lens, index_page_size)
    max_prompt_length = np.array([max(prompt_lens)], dtype=np.uint32)
    max_cache_length = np.array([max(cache_lens)], dtype=np.uint32)

    # Sentinels, not zeros, so a stray write to any untouched slot shows.
    blocks_init = (
        3.0
        * rng.standard_normal(
            (num_blocks, 2, num_layers, page_size, num_kv_heads, head_size)
        )
    ).astype(np.float16)
    iblocks_init = (
        3.0
        * rng.standard_normal(
            (
                index_num_blocks,
                1,
                num_layers,
                index_page_size,
                num_ik_heads,
                head_size,
            )
        )
    ).astype(np.float16)

    # --- numpy reference ---
    x = qkv.astype(np.float32)
    batch_of = np.repeat(np.arange(batch_size), prompt_lens)
    pos = cache_lengths[batch_of].astype(np.int64) + (
        np.arange(total_seq_len) - input_row_offsets[batch_of].astype(np.int64)
    )
    freq_rows = freqs_cis.astype(np.float32)[pos]

    def band(col0: int, heads: int) -> np.ndarray:
        return x[:, col0 : col0 + heads * head_size].reshape(
            total_seq_len, heads, head_size
        )

    k_col0 = q_dim
    v_col0 = k_col0 + kv_dim
    iq_col0 = v_col0 + kv_dim
    ik_col0 = iq_col0 + iq_dim

    def norm_rope(col0: int, heads: int, gamma: np.ndarray) -> np.ndarray:
        normed = _rms_norm_head_f32(
            band(col0, heads), gamma.astype(np.float32), eps
        )
        return _rope_rotate_half_f32(
            normed.astype(np.float32), freq_rows[:, None, :], rope_dim // 2
        ).astype(np.float16)

    q_ref = norm_rope(0, num_q_heads, q_gamma).reshape(total_seq_len, q_dim)
    iq_ref = norm_rope(iq_col0, num_iq_heads, iq_gamma).reshape(
        total_seq_len, iq_dim
    )
    k_rows = norm_rope(k_col0, num_kv_heads, k_gamma)
    v_rows = band(v_col0, num_kv_heads).astype(np.float16)
    ik_rows = norm_rope(ik_col0, num_ik_heads, ik_gamma)

    blocks_ref = blocks_init.copy()
    iblocks_ref = iblocks_init.copy()
    written = np.zeros(blocks_init.shape, dtype=bool)
    iwritten = np.zeros(iblocks_init.shape, dtype=bool)
    for t in range(total_seq_len):
        b, p = batch_of[t], int(pos[t])
        blk, slot = int(lut[b, p // page_size]), p % page_size
        blocks_ref[blk, 0, layer_idx, slot] = k_rows[t]
        blocks_ref[blk, 1, layer_idx, slot] = v_rows[t]
        written[blk, :, layer_idx, slot] = True
        iblk, islot = int(ilut[b, p // index_page_size]), p % index_page_size
        iblocks_ref[iblk, 0, layer_idx, islot] = ik_rows[t]
        iwritten[iblk, 0, layer_idx, islot] = True

    # --- Build + run the graph. ---
    dev_ref = DeviceRef.from_device(dev)

    def f16(shape: tuple[int, ...]) -> TensorType:
        return TensorType(DType.float16, shape, device=dev_ref)

    # The index cache shares the main cache's lengths, so those operands are
    # fed once and passed to both.
    inputs = [
        qkv,
        input_row_offsets,
        freqs_cis,
        q_gamma,
        k_gamma,
        iq_gamma,
        ik_gamma,
        blocks_init,
        cache_lengths,
        lut,
        max_prompt_length,
        max_cache_length,
        iblocks_init,
        ilut,
    ]
    input_types: list[TensorType | BufferType] = [
        (BufferType if arr.ndim == 6 else TensorType)(
            DType.from_numpy(arr.dtype), arr.shape, device=dev_ref
        )
        for arr in inputs
    ]

    with Graph(
        "qaic_rope_split_store_qk_norm_dual",
        input_types=input_types,
    ) as graph:
        (
            qkv_in,
            roff_in,
            freqs_in,
            qg_in,
            kg_in,
            iqg_in,
            ikg_in,
            blocks_in,
            clen_in,
            lut_in,
            max_prompt_in,
            max_cache_in,
            iblocks_in,
            ilut_in,
        ) = graph.inputs

        def page_stride() -> TensorValue:
            return ops.constant(
                [PACKED_PAGE_STRIDE], dtype=DType.int64, device=DeviceRef.CPU()
            )

        q_out, iq_out = ops.inplace_custom(
            "kv_cache.rope_split_store.ragged.paged.with_qk_norm.dual",
            device=dev_ref,
            values=[
                qkv_in.tensor,
                roff_in.tensor,
                freqs_in.tensor,
                qg_in.tensor,
                kg_in.tensor,
                iqg_in.tensor,
                ikg_in.tensor,
                blocks_in.buffer,
                page_stride(),
                clen_in.tensor,
                lut_in.tensor,
                max_prompt_in.tensor,
                max_cache_in.tensor,
                iblocks_in.buffer,
                page_stride(),
                clen_in.tensor,
                ilut_in.tensor,
                max_prompt_in.tensor,
                max_cache_in.tensor,
                ops.constant(
                    layer_idx, dtype=DType.uint32, device=DeviceRef.CPU()
                ),
            ],
            out_types=[
                f16((total_seq_len, q_dim)),
                f16((total_seq_len, iq_dim)),
            ],
            parameters={
                "interleaved": False,
                "eps_recip": eps_recip,
                "index_eps_recip": eps_recip,
            },
        )
        graph.output(
            q_out.tensor,
            iq_out.tensor,
            ops.buffer_load(blocks_in.buffer),
            ops.buffer_load(iblocks_in.buffer),
        )

    session = InferenceSession(devices=[dev])
    model = session.load(graph)
    bufs = [
        Buffer.from_numpy(np.ascontiguousarray(arr)).to(model.input_devices[i])
        for i, arr in enumerate(inputs)
    ]
    q_got, iq_got, blocks_got, iblocks_got = (
        out.to_numpy() for out in model.execute(*bufs)
    )

    np.testing.assert_allclose(q_got, q_ref, rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(iq_got, iq_ref, rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(
        blocks_got[written], blocks_ref[written], rtol=1e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        iblocks_got[iwritten], iblocks_ref[iwritten], rtol=1e-2, atol=2e-2
    )
    np.testing.assert_array_equal(blocks_got[~written], blocks_ref[~written])
    np.testing.assert_array_equal(
        iblocks_got[~iwritten], iblocks_ref[~iwritten]
    )


@pytest.mark.parametrize(
    "num_q_heads,prompt_lens,cache_lens",
    [
        # Ragged prefill: a fresh prompt, a prefix-cached one that straddles
        # pages of both caches, and a single token after a prefix.
        (16, [5, 37, 1], [0, 21, 9]),
        # Speculative verify of 8 tokens per sequence at TP1 head counts.
        (64, [8, 8, 8], [30, 13, 0]),
    ],
)
def test_qaic_rope_split_store_ragged_paged_with_qk_norm_dual(
    num_q_heads: int, prompt_lens: list[int], cache_lens: list[int]
) -> None:
    """Graph `kv_cache.rope_split_store.ragged.paged.with_qk_norm.dual`.

    The MiniMax-M3.1 sparse layer's projection epilogue: two Q/K pairs, each
    normed with its own gamma and roped over a partial width, Q and IndexQ
    written out, K/V stored to the main cache and IndexK to the one-plane
    index cache.
    """
    _run_rope_qk_norm_dual_case(
        Accelerator(0),
        num_q_heads=num_q_heads,
        prompt_lens=prompt_lens,
        cache_lens=cache_lens,
        seed=sum(prompt_lens) + num_q_heads,
    )


# ===-----------------------------------------------------------------------===#
# Last-axis reductions: ops.{sum,mean,max,min,prod} -> qaic
# mo.reduce.{add,mean,max,min,mul}.
# ===-----------------------------------------------------------------------===#

# Shapes flatten to (num_rows, length): one with num_rows > 16 (multiple rows
# per NSP core) and a clean SIMD-width length, one with num_rows < 16 (remainder
# path, idle cores) and a length whose tail is a partial SIMD vector.
_REDUCE_SHAPES = [(8, 4, 128), (2, 3, 100)]


def _run_qaic_reduce(
    dev: Accelerator,
    x_np: np.ndarray,
    graph_op: Callable[[TensorValue], TensorValue],
    np_ref: Callable[[np.ndarray], np.ndarray],
    *,
    rtol: float = 2e-2,
    atol: float = 2e-2,
    launches: int | None = None,
) -> None:
    """Build+run a single-input qaic reduction graph and compare to numpy.

    `np_ref` runs in fp32 (mirroring the kernel's accumulation) and is cast
    back to fp16 for the comparison. When `launches` is set, one warm
    execute must take exactly that many kernel launches.
    """
    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(dtype=DType.float16, shape=x_np.shape, device=dev_ref)

    with Graph(
        "qaic_reduce",
        input_types=[x_type],
    ) as graph:
        graph.output(graph_op(graph.inputs[0]))

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    x_buf = Buffer.from_numpy(x_np).to(model.input_devices[0])
    (result,) = model.execute(x_buf)

    expected = np_ref(x_np.astype(np.float32)).astype(np.float16)
    np.testing.assert_allclose(
        result.to_numpy(), expected, rtol=rtol, atol=atol
    )

    if launches is not None:
        got = launches_for_one_execute(model.execute, [x_buf], [dev])
        assert got == launches, f"expected {launches} launches, got {got}"


@pytest.mark.parametrize("shape", _REDUCE_SHAPES)
def test_qaic_reduce_sum(shape: tuple[int, int, int]) -> None:
    """Graph ops.sum(axis=-1): dispatches to qaic mo.reduce.add."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=101)
    x_np = rng.standard_normal(shape).astype(np.float16)
    _run_qaic_reduce(
        dev,
        x_np,
        lambda x: ops.sum(x, axis=-1),
        lambda x: x.sum(axis=-1, keepdims=True),
        launches=1,
    )


@pytest.mark.parametrize("shape", _REDUCE_SHAPES)
def test_qaic_reduce_mean(shape: tuple[int, int, int]) -> None:
    """Graph ops.mean(axis=-1): a qaic mo.reduce.add, then a scale by the
    reciprocal of the axis length."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=103)
    x_np = rng.standard_normal(shape).astype(np.float16)
    _run_qaic_reduce(
        dev,
        x_np,
        lambda x: ops.mean(x, axis=-1),
        lambda x: x.mean(axis=-1, keepdims=True),
    )


@pytest.mark.parametrize("shape", _REDUCE_SHAPES)
def test_qaic_reduce_max(shape: tuple[int, int, int]) -> None:
    """Graph ops.max(axis=-1) reduction: dispatches to qaic mo.reduce.max."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=107)
    x_np = rng.standard_normal(shape).astype(np.float16)
    # max/min pick an actual element, so the fp16 result is exact.
    _run_qaic_reduce(
        dev,
        x_np,
        lambda x: ops.max(x, axis=-1),
        lambda x: x.max(axis=-1, keepdims=True),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("shape", _REDUCE_SHAPES)
def test_qaic_reduce_min(shape: tuple[int, int, int]) -> None:
    """Graph ops.min(axis=-1) reduction: dispatches to qaic mo.reduce.min."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=109)
    x_np = rng.standard_normal(shape).astype(np.float16)
    _run_qaic_reduce(
        dev,
        x_np,
        lambda x: ops.min(x, axis=-1),
        lambda x: x.min(axis=-1, keepdims=True),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("shape", _REDUCE_SHAPES)
def test_qaic_reduce_prod(shape: tuple[int, int, int]) -> None:
    """Graph ops.prod(axis=-1): dispatches to qaic mo.reduce.mul.

    Inputs are kept near 1.0 so the product of a full row stays in fp16 range.
    """
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=113)
    x_np = (1.0 + 0.05 * rng.standard_normal(shape)).astype(np.float16)
    _run_qaic_reduce(
        dev,
        x_np,
        lambda x: ops.prod(x, axis=-1),
        lambda x: x.prod(axis=-1, keepdims=True),
        rtol=5e-2,
        atol=5e-2,
    )


def test_qaic_reduce_sum_router_graph_blob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A MoE router's softmax, top_k, sum, divide and per-expert gather
    launch as one graph blob, bit-identical to launching them one by one.

    The sum is `mo.reduce.add`, which ended the blob while it launched itself.
    """
    num_tokens, num_experts, top_k = 8, 128, 8
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    rng = np.random.default_rng(seed=127)
    logits_np = rng.standard_normal((num_tokens, num_experts)).astype(
        np.float16
    )
    scale_np = rng.uniform(0.5, 1.5, num_experts).astype(np.float16)

    with Graph(
        "qaic_router_graph_blob",
        input_types=[
            TensorType(DType.float16, logits_np.shape, device=dev_ref),
            TensorType(DType.float16, scale_np.shape, device=dev_ref),
        ],
    ) as graph:
        logits, scale = (v.tensor for v in graph.inputs)
        weights, indices = ops.top_k(ops.softmax(logits), top_k, axis=-1)
        weights = weights / ops.sum(weights, axis=-1)
        graph.output(indices, weights * ops.gather(scale, indices, axis=0))

    inputs = [
        Buffer.from_numpy(logits_np).to(dev),
        Buffer.from_numpy(scale_np).to(dev),
    ]
    outputs: dict[bool, list[np.ndarray]] = {}
    launches: dict[bool, int] = {}
    for blobs in (False, True):
        if blobs:
            monkeypatch.setenv("MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", "8")
        else:
            monkeypatch.delenv(
                "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", raising=False
            )
        model = InferenceSession(devices=[dev]).load(graph)
        outputs[blobs] = [o.to_numpy() for o in model.execute(*inputs)]
        launches[blobs] = launches_for_one_execute(model.execute, inputs, [dev])

    assert launches[False] > 1, launches
    assert launches[True] == 1, launches
    for blob_out, ref_out in zip(outputs[True], outputs[False], strict=True):
        np.testing.assert_array_equal(blob_out, ref_out)

    indices_np, weights_np = outputs[False]
    logits32 = logits_np.astype(np.float32)
    probs = np.exp(logits32 - logits32.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    picked = np.take_along_axis(probs, indices_np, axis=-1)
    expected = (
        picked / picked.sum(axis=-1, keepdims=True) * scale_np[indices_np]
    )
    np.testing.assert_allclose(weights_np, expected, rtol=2e-2, atol=1e-3)


def test_qaic_graph_blob_without_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """A graph blob launches when every buffer it takes is empty."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    cols = 32
    with Graph(
        "qaic_graph_blob_without_rows",
        input_types=[
            TensorType(DType.float32, ["rows", cols], device=dev_ref),
            TensorType(DType.float16, [1, "padded"], device=dev_ref),
        ],
    ) as graph:
        x, scales = (v.tensor for v in graph.inputs)
        # The slice puts more than one call in the blob.
        size = x.shape[0] * cols
        kept = scales[:, (slice(0, TensorValue(size)), size)]
        kept = kept.reshape((x.shape[0], cols)).cast(DType.float32)
        graph.output(x * kept * 0.5)

    monkeypatch.setenv("MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", "8")
    model = InferenceSession(devices=[dev]).load(graph)
    for rows in (2, 0):
        x_np = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
        scales_np = np.full((1, rows * cols), 3.0, dtype=np.float16)
        args = [Buffer.from_numpy(a).to(dev) for a in (x_np, scales_np)]
        (result,) = model.execute(*args)
        np.testing.assert_array_equal(result.to_numpy(), x_np * 1.5)
        assert launches_for_one_execute(model.execute, args, [dev]) == 1


# Each graph op, and its numpy reference.
_ZERO_ROW_OPS: dict[
    str,
    tuple[
        Callable[[TensorValue], list[TensorValue]],
        Callable[[np.ndarray], list[np.ndarray]],
    ],
] = {
    "softmax": (
        lambda x: [ops.softmax(x)],
        lambda a: [np.exp(a) / np.exp(a).sum(-1, keepdims=True)],
    ),
    "top_k": (
        lambda x: list(ops.top_k(x, 3)),
        lambda a: [-np.sort(-a)[:, :3], np.argsort(-a)[:, :3]],
    ),
    "sum": (lambda x: [ops.sum(x)], lambda a: [a.sum(-1, keepdims=True)]),
    "mean": (lambda x: [ops.mean(x)], lambda a: [a.mean(-1, keepdims=True)]),
    "max": (lambda x: [ops.max(x)], lambda a: [a.max(-1, keepdims=True)]),
    "min": (lambda x: [ops.min(x)], lambda a: [a.min(-1, keepdims=True)]),
    "prod": (lambda x: [ops.prod(x)], lambda a: [a.prod(-1, keepdims=True)]),
    "split": (
        lambda x: ops.split(x, [16, 48], axis=1),
        lambda a: [a[:, :16], a[:, 16:]],
    ),
    "concat": (
        lambda x: [ops.concat([x, x], axis=0)],
        lambda a: [np.concatenate([a, a])],
    ),
    "argmax": (
        lambda x: [ops.argmax(x)],
        lambda a: [a.argmax(-1, keepdims=True)],
    ),
}


@pytest.mark.parametrize(
    "names",
    [
        [name for name in _ZERO_ROW_OPS if name != "argmax"],
        # Has a non-empty buffer,
        # which the empty tensors of other ops in its graph can be views of.
        ["argmax"],
    ],
    ids=["all_empty", "argmax"],
)
@pytest.mark.parametrize("static", [True, False], ids=["static", "symbolic"])
def test_qaic_ops_without_rows(
    static: bool, names: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ops on zero rows return empty results,
    and a graph with symbolic rows still matches numpy on two."""
    # Each op gets its own launch, instead of sharing a graph blob.
    monkeypatch.setenv("MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", "0")
    dev = Accelerator(0)
    cols = 64
    x_type = TensorType(
        DType.float16,
        [0 if static else "rows", cols],
        device=DeviceRef.from_device(dev),
    )
    with Graph("qaic_ops_without_rows", input_types=[x_type]) as graph:
        x = graph.inputs[0].tensor
        graph.output(*(y for name in names for y in _ZERO_ROW_OPS[name][0](x)))
    model = InferenceSession(devices=[dev]).load(graph)

    rng = np.random.default_rng(seed=127)
    # Distinct values whose product stays in the fp16 range.
    values = np.linspace(0.55, 1.55, cols, dtype=np.float16)
    for rows in (0,) if static else (2, 0, 2):
        x_np = rng.permuted(np.tile(values, (rows, 1)), axis=1)
        results = iter(model.execute(Buffer.from_numpy(x_np).to(dev)))
        for name in names:
            for expected in _ZERO_ROW_OPS[name][1](x_np.astype(np.float32)):
                np.testing.assert_allclose(
                    next(results).to_numpy(),
                    expected,
                    # Indices match exactly.
                    rtol=5e-2 if expected.dtype.kind == "f" else 0,
                    err_msg=f"{name} on {rows} rows",
                )
        assert next(results, None) is None


def _moe_create_indices_numpy(
    topk_ids: np.ndarray, num_experts: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference for ``moe.create.indices`` (see ``nn/moe.mojo`` docstring).

    Groups the flattened token-slots (``[num_tokens * top_k]``, value = assigned
    expert id) by expert so a grouped matmul can batch each expert's rows. The
    GPU kernel's cross-expert ordering is atomic-race-dependent, but any
    self-consistent permutation is valid downstream; the QAIC kernel commits to
    the deterministic stable-ascending order this reference produces (a counting
    sort): experts ascending, token-slots ascending within an expert.

    Returns ``(token_expert_order, expert_start_indices, restore_token_order,
    expert_ids, expert_usage_stats)`` matching the op's five outputs.
    """
    n = topk_ids.shape[0]
    counts = np.bincount(
        topk_ids.astype(np.int64), minlength=num_experts
    ).astype(np.uint32)
    # expert_start_indices[e] = first slot of expert e in the grouped order;
    # [num_experts] = total (n). Zero-token experts get an empty range.
    expert_start_indices = np.zeros(num_experts + 1, dtype=np.uint32)
    expert_start_indices[1:] = np.cumsum(counts)
    # Stable sort by expert id: groups experts ascending, slots ascending within.
    token_expert_order = np.argsort(topk_ids, kind="stable").astype(np.uint32)
    # Inverse permutation: where each original slot landed in the grouped order.
    restore_token_order = np.empty(n, dtype=np.uint32)
    restore_token_order[token_expert_order] = np.arange(n, dtype=np.uint32)
    # Slot e handles expert e (ascending).
    expert_ids = np.arange(num_experts, dtype=np.int32)
    # [max tokens assigned to any expert, number of active experts].
    expert_usage_stats = np.array(
        [int(counts.max()), int((counts > 0).sum())], dtype=np.uint32
    )
    return (
        token_expert_order,
        expert_start_indices,
        restore_token_order,
        expert_ids,
        expert_usage_stats,
    )


@pytest.mark.parametrize("topk_dtype", [DType.int32, DType.int64])
def test_qaic_moe_create_indices(topk_dtype: DType) -> None:
    """moe.create.indices groups token-slots by expert on QAIC, matching the
    deterministic counting-sort reference (``_moe_create_indices_numpy``).

    The graph casts the ids to int32, as a model casts ``F.top_k``'s int64
    indices; with int64 ids the cast fuses into the op's ``topk_ids``, so the
    graph is one launch for either dtype."""
    dev = Accelerator(0)
    num_tokens, top_k, num_experts = 8, 2, 4
    n = num_tokens * top_k
    rng = np.random.default_rng(seed=3)
    # Assign to experts [0, num_experts-1); expert (num_experts-1) gets no
    # tokens, exercising the empty-range / inactive-expert path.
    topk_ids_np = rng.integers(
        0, num_experts - 1, size=(n,), dtype=topk_dtype.to_numpy()
    )

    dev_ref = DeviceRef.from_device(dev)
    topk_type = TensorType(dtype=topk_dtype, shape=(n,), device=dev_ref)

    with Graph(
        "qaic_moe_create_indices",
        input_types=[topk_type],
    ) as graph:
        outs = ops.custom(
            "moe.create.indices",
            values=[ops.cast(graph.inputs[0].tensor, DType.int32)],
            out_types=[
                TensorType(dtype=DType.uint32, shape=(n,), device=dev_ref),
                TensorType(
                    dtype=DType.uint32,
                    shape=(num_experts + 1,),
                    device=dev_ref,
                ),
                TensorType(dtype=DType.uint32, shape=(n,), device=dev_ref),
                TensorType(
                    dtype=DType.int32, shape=(num_experts,), device=dev_ref
                ),
                TensorType(dtype=DType.uint32, shape=(2,), device=dev_ref),
            ],
            device=dev_ref,
        )
        graph.output(*[o.tensor for o in outs])

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    topk_buf = Buffer.from_numpy(topk_ids_np).to(model.input_devices[0])
    results = model.execute(topk_buf)

    expected = _moe_create_indices_numpy(topk_ids_np, num_experts)
    labels = (
        "token_expert_order",
        "expert_start_indices",
        "restore_token_order",
        "expert_ids",
        "expert_usage_stats",
    )
    for result, exp, label in zip(results, expected, labels, strict=False):
        np.testing.assert_array_equal(
            result.to_numpy(), exp, err_msg=f"mismatch in {label}"
        )

    # The first execute recorded the command buffers, so this one is warm. A
    # cast that didn't fuse would be a launch of its own.
    launches = launches_for_one_execute(model.execute, [topk_buf], [dev])
    assert launches == 1, f"expected 1 launch, got {launches}"


_MXFP6_CONVERTER = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "gemma4"
    / "convert_fp16_to_crouton_to_mxfp6.py"
)


@functools.cache
def _mxfp6_converter() -> ModuleType:
    """Imports the checkpoint converter, which quantizes and packs the MXFP6
    weights as every real checkpoint was packed.

    ``_gemma4_common`` has the same loader, but importing it would make this
    target depend on the whole Gemma4 pipeline."""
    spec = importlib.util.spec_from_file_location(
        "mxfp6_converter", _MXFP6_CONVERTER
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["mxfp6_converter"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        # Leave no half-loaded module for the next call to pick up.
        del sys.modules["mxfp6_converter"]
        raise
    return module


def _mxfp6_expert_stack(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Packs each expert of a ``[E, N, K]`` stack into the MXFP6 grid, as the
    uint16 ``[E, ceildiv(N, 32), ceildiv(K, 128) * 1600]`` stack the MoE ops
    read, and returns it with the values the device decodes."""
    converter = _mxfp6_converter()
    packed = []
    decoded = []
    for weight in raw:
        codes, scales, _, _ = converter.mxfp6_quantize_block(weight)
        packed.append(converter.pack_caller_packed_crouton(codes, scales))
        decoded.append(converter.mxfp6_dequantize(codes, scales))
    return np.stack(packed), np.stack(decoded).astype(np.float32)


def _mxfp6_ffn_weights(
    rng: np.random.Generator, num_experts: int, hidden: int, moe_dim: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns the packed gate-up and down stacks for ``moe.ffn.mega.mxfp6``,
    then their decoded values: gate-up ``[E, 2 * leg, hidden]``, gate rows
    then up rows, each padded to ``leg = round32(moe_dim)``, and down
    ``[E, hidden, moe_dim]``."""
    leg = -(-moe_dim // 32) * 32
    # The pad rows hold noise, not zeros: an all-zero 32-element block has no
    # MXFP6 scale and faults the device. The op never reads them.
    gate_up = rng.standard_normal((num_experts, 2 * leg, hidden)) * 0.05
    # The quantizer takes whole 32-element blocks of K. The extra columns are
    # zero, and the op contracts over `moe_dim` columns only.
    down = np.zeros((num_experts, hidden, leg))
    down[:, :, :moe_dim] = (
        rng.standard_normal((num_experts, hidden, moe_dim)) * 0.05
    )
    w_gate_up, gate_up_dec = _mxfp6_expert_stack(gate_up)
    w_down, down_dec = _mxfp6_expert_stack(down)
    return w_gate_up, w_down, gate_up_dec, down_dec[:, :, :moe_dim]


def _ffn_mega_reference(
    a: np.ndarray,
    expert_start_indices: np.ndarray,
    expert_ids: np.ndarray,
    gate_up: np.ndarray,
    down: np.ndarray,
    activation: str = "gelu_tanh",
    gate_up_bias: np.ndarray | None = None,
    interleaved: bool = False,
    alpha: float = 0.0,
    limit: float = 0.0,
) -> np.ndarray:
    """Runs each slot's rows of ``a`` through its expert's gate-up, plus
    ``gate_up_bias``, the gated ``activation`` (``gelu_tanh``, ``silu`` or
    ``swigluoai``) and the down projection, holding the activation in fp16 as
    the kernel does. With ``interleaved``, each expert's gate and up rows
    come in pairs."""
    moe_dim = down.shape[2]
    leg = gate_up.shape[1] // 2
    out = np.zeros((a.shape[0], down.shape[1]), dtype=np.float32)
    for slot, expert in enumerate(expert_ids):
        rows = slice(
            int(expert_start_indices[slot]), int(expert_start_indices[slot + 1])
        )
        if expert < 0:
            assert rows.start == rows.stop, "an idle slot must have no rows"
            continue
        h = a[rows].astype(np.float32) @ gate_up[expert].T
        if gate_up_bias is not None:
            h = h + gate_up_bias[expert].astype(np.float32)
        if interleaved:
            gate, up = h[:, 0::2], h[:, 1::2]
        else:
            gate, up = h[:, :moe_dim], h[:, leg : leg + moe_dim]
        if activation == "swigluoai":
            gate = np.minimum(gate, limit)
            up = np.clip(up, -limit, limit) + 1
            act = gate / (1 + np.exp(-alpha * gate))
        elif activation == "silu":
            act = gate / (1 + np.exp(-gate))
        else:
            act = (
                0.5
                * gate
                * (1 + np.tanh(0.7978845608 * (gate + 0.044715 * gate**3)))
            )
        mid = (act * up).astype(np.float16)
        out[rows] = mid.astype(np.float32) @ down[expert].T
    return out


def _ffn_mega_mxfp6(
    a: TensorValue,
    w_gate_up: TensorValue,
    w_down: TensorValue,
    moe_dim: int,
    b_scale: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats: TensorValue,
) -> TensorValue:
    """Stages ``moe.ffn.mega.mxfp6`` as the Gemma4 MoE layer calls it, with
    ``moe_dim`` a host scalar."""
    return ops.custom(
        "moe.ffn.mega.mxfp6",
        device=a.device,
        values=[
            a,
            w_gate_up,
            w_down,
            ops.constant(moe_dim, dtype=DType.uint32, device=DeviceRef.CPU()),
            b_scale,
            b_scale,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
        ],
        out_types=[TensorType(DType.float16, a.shape, device=a.device)],
        parameters={"format": 0},
    )[0].tensor


@pytest.mark.parametrize("moe_dim", [176, 704])
def test_qaic_moe_ffn_mega_mxfp6(moe_dim: int) -> None:
    """``moe.ffn.mega.mxfp6`` runs each slot's rows through its expert's
    gate-up, gelu-tanh gate and down projection over the MXFP6 grids, in one
    launch.

    ``moe_dim`` 176 and 704 are Gemma4 26B-A4B's expert width at TP4 and TP1.
    One graph runs 8 rows (one decode token's top 8) and 1024 rows (prefill),
    whose tile points differ, so the device's tile search must find each
    point ``execute_configuration`` found. Slot 1 is idle and the slots map to
    the weight stack out of order, as an expert-parallel shard's do."""
    hidden, num_weight_experts = 2816, 4
    expert_ids = np.array([2, -1, 0, 3, 1], dtype=np.int32)
    rng = np.random.default_rng(seed=moe_dim)
    w_gate_up, w_down, gate_up, down = _mxfp6_ffn_weights(
        rng, num_weight_experts, hidden, moe_dim
    )

    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    num_slots = len(expert_ids)
    with Graph(
        f"qaic_moe_ffn_mega_mxfp6_{moe_dim}",
        input_types=[
            TensorType(DType.float16, ("rows", hidden), device=dev_ref),
            TensorType(DType.uint16, w_gate_up.shape, device=dev_ref),
            TensorType(DType.uint16, w_down.shape, device=dev_ref),
            TensorType(DType.uint8, (1, 1), device=dev_ref),
            TensorType(DType.uint32, (num_slots + 1,), device=dev_ref),
            TensorType(DType.int32, (num_slots,), device=dev_ref),
            TensorType(DType.uint32, (2,), device=dev_ref),
        ],
    ) as graph:
        a, w_gu, w_dn, b_scale, starts, ids, stats = (
            inp.tensor for inp in graph.inputs
        )
        graph.output(
            _ffn_mega_mxfp6(a, w_gu, w_dn, moe_dim, b_scale, starts, ids, stats)
        )
    model = InferenceSession(devices=[dev]).load(graph)

    weights = [
        Buffer.from_numpy(w_gate_up).to(dev),
        Buffer.from_numpy(w_down).to(dev),
        Buffer.from_numpy(np.zeros((1, 1), dtype=np.uint8)).to(dev),
    ]
    active_slots = np.flatnonzero(expert_ids >= 0)
    for rows in (8, 1024):
        counts = np.bincount(
            rng.choice(active_slots, size=rows), minlength=num_slots
        )
        starts_np = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)
        a_np = (rng.standard_normal((rows, hidden)) * 0.5).astype(np.float16)
        args = [
            Buffer.from_numpy(a_np).to(dev),
            *weights,
            Buffer.from_numpy(starts_np).to(dev),
            Buffer.from_numpy(expert_ids).to(dev),
            Buffer.from_numpy(
                np.array([counts.max(), len(active_slots)], dtype=np.uint32)
            ).to(dev),
        ]
        (out,) = model.execute(*args)
        np.testing.assert_allclose(
            out.to_numpy().astype(np.float32),
            _ffn_mega_reference(a_np, starts_np, expert_ids, gate_up, down),
            rtol=2e-2,
            atol=2e-2,
            err_msg=f"{rows} rows",
        )
        launches = launches_for_one_execute(model.execute, args, [dev])
        assert launches == 1, f"{rows} rows: expected 1 launch, got {launches}"


def test_qaic_moe_ffn_mega_mxfp6_graph_blob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With graph blobs on, the Gemma4 MoE layer's unfused expert path (the
    permute gather, ``moe.ffn.mega.mxfp6``, the un-permute gather and
    ``moe.combine``) runs as one launch and gives the same bytes as with
    blobs off.

    The gathers and ``moe.combine`` run vector code on threads 0 to 3, so
    this also checks that the FFN keeps its vector lanes on those threads:
    with a lane on thread 4, the blob hangs.
    """
    hidden, moe_dim, num_experts, top_k, num_tokens = 2816, 176, 4, 2, 4
    n = num_tokens * top_k
    rng = np.random.default_rng(seed=29)
    w_gate_up, w_down, gate_up, down = _mxfp6_ffn_weights(
        rng, num_experts, hidden, moe_dim
    )
    topk_ids = np.argsort(rng.random((num_tokens, num_experts)), axis=1)[
        :, :top_k
    ]
    order, starts, restore, expert_ids, stats = _moe_create_indices_numpy(
        topk_ids.reshape(-1).astype(np.int32), num_experts
    )
    router_weight = rng.random((num_tokens, top_k)).astype(np.float16)
    x = (rng.standard_normal((num_tokens, hidden)) * 0.5).astype(np.float16)
    token_of_row = (order // top_k).astype(np.int32)

    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_moe_ffn_mega_mxfp6_graph_blob",
        input_types=[
            TensorType(DType.float16, (num_tokens, hidden), device=dev_ref),
            TensorType(DType.int32, (n,), device=dev_ref),
            TensorType(DType.uint16, w_gate_up.shape, device=dev_ref),
            TensorType(DType.uint16, w_down.shape, device=dev_ref),
            TensorType(DType.uint8, (1, 1), device=dev_ref),
            TensorType(DType.uint32, (num_experts + 1,), device=dev_ref),
            TensorType(DType.int32, (num_experts,), device=dev_ref),
            TensorType(DType.uint32, (2,), device=dev_ref),
            TensorType(DType.uint32, (n,), device=dev_ref),
            TensorType(DType.float16, (num_tokens, top_k), device=dev_ref),
        ],
    ) as graph:
        (
            x_in,
            token_of_row_in,
            w_gu,
            w_dn,
            b_scale,
            starts_in,
            ids_in,
            stats_in,
            restore_in,
            weight_in,
        ) = (inp.tensor for inp in graph.inputs)
        expert_out = _ffn_mega_mxfp6(
            ops.gather(x_in, token_of_row_in, axis=0),
            w_gu,
            w_dn,
            moe_dim,
            b_scale,
            starts_in,
            ids_in,
            stats_in,
        )
        unpermuted = ops.gather(expert_out, restore_in, axis=0).reshape(
            (num_tokens, top_k, hidden)
        )
        graph.output(
            ops.custom(
                "moe.combine",
                device=dev_ref,
                values=[unpermuted, weight_in],
                out_types=[
                    TensorType(
                        DType.float16, (num_tokens, hidden), device=dev_ref
                    )
                ],
            )[0].tensor
        )

    args = [
        Buffer.from_numpy(a).to(dev)
        for a in (
            x,
            token_of_row,
            w_gate_up,
            w_down,
            np.zeros((1, 1), dtype=np.uint8),
            starts,
            expert_ids,
            stats,
            restore,
            router_weight,
        )
    ]
    outputs = {}
    launches = {}
    for blobs in (False, True):
        if blobs:
            monkeypatch.setenv("MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", "8")
        else:
            monkeypatch.delenv(
                "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", raising=False
            )
        model = InferenceSession(devices=[dev]).load(graph)
        outputs[blobs] = model.execute(*args)[0].to_numpy()
        launches[blobs] = launches_for_one_execute(model.execute, args, [dev])

    assert launches[False] > 1, f"blobs off: {launches[False]} launches"
    assert launches[True] == 1, f"blobs on: {launches[True]} launches"
    np.testing.assert_array_equal(outputs[True], outputs[False])
    expert_ref = _ffn_mega_reference(
        x[token_of_row], starts, expert_ids, gate_up, down
    ).astype(np.float16)
    combined_ref = np.einsum(
        "tk,tkh->th",
        router_weight.astype(np.float32),
        expert_ref[restore]
        .reshape(num_tokens, top_k, hidden)
        .astype(np.float32),
    )
    np.testing.assert_allclose(
        outputs[True].astype(np.float32), combined_ref, rtol=2e-2, atol=2e-2
    )


def _fp16_ffn_weights(
    rng: np.random.Generator, num_experts: int, hidden: int, moe_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Returns fp16 gate-up ``[E, 2 * moe_dim, hidden]``, gate rows then up
    rows, and down ``[E, hidden, moe_dim]``, as ``moe.expert.ffn`` reads
    them."""
    gate_up = rng.standard_normal((num_experts, 2 * moe_dim, hidden)) * 0.05
    down = rng.standard_normal((num_experts, hidden, moe_dim)) * 0.05
    return gate_up.astype(np.float16), down.astype(np.float16)


def _expert_ffn(
    a: TensorValue,
    w_gate_up: TensorValue,
    w_down: TensorValue,
    expert_start_indices: TensorValue,
    expert_ids: TensorValue,
    expert_usage_stats: TensorValue,
    activation: str = "gelu_tanh",
) -> TensorValue:
    """Stages the builtin ``moe.expert.ffn``, by default with Gemma 4's
    activation."""
    return kernels.moe_expert_ffn(
        a,
        w_gate_up,
        w_down,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
        activation=GatedActivation(fused_activation=activation),
    )


@pytest.mark.parametrize(
    "moe_dim, activation",
    [(176, "gelu_tanh"), (704, "gelu_tanh"), (176, "silu")],
)
def test_qaic_moe_expert_ffn(moe_dim: int, activation: str) -> None:
    """The builtin ``moe.expert.ffn`` runs each slot's rows through its
    expert's gate-up, gated ``activation`` and down projection, in one launch.

    ``moe_dim`` 176 and 704 are Gemma4 26B-A4B's expert width at TP4 and TP1,
    with its gelu-tanh; ``silu`` is the op's default activation.
    One graph runs 8 rows (one decode token's top 8) and 1024 rows (prefill),
    whose tile points differ, so the device's tile search must find each
    point ``execute_configuration`` found. Slot 1 is idle and the slots map to
    the weight stack out of order, as an expert-parallel shard's do."""
    hidden, num_weight_experts = 2816, 4
    expert_ids = np.array([2, -1, 0, 3, 1], dtype=np.int32)
    rng = np.random.default_rng(seed=moe_dim)
    w_gate_up, w_down = _fp16_ffn_weights(
        rng, num_weight_experts, hidden, moe_dim
    )

    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    num_slots = len(expert_ids)
    with Graph(
        f"qaic_moe_expert_ffn_{moe_dim}_{activation}",
        input_types=[
            TensorType(DType.float16, ("rows", hidden), device=dev_ref),
            TensorType(DType.float16, w_gate_up.shape, device=dev_ref),
            TensorType(DType.float16, w_down.shape, device=dev_ref),
            TensorType(DType.uint32, (num_slots + 1,), device=dev_ref),
            TensorType(DType.int32, (num_slots,), device=dev_ref),
            TensorType(DType.uint32, (2,), device=dev_ref),
        ],
    ) as graph:
        a, w_gu, w_dn, starts, ids, stats = (inp.tensor for inp in graph.inputs)
        graph.output(_expert_ffn(a, w_gu, w_dn, starts, ids, stats, activation))
    model = InferenceSession(devices=[dev]).load(graph)

    weights = [
        Buffer.from_numpy(w_gate_up).to(dev),
        Buffer.from_numpy(w_down).to(dev),
    ]
    active_slots = np.flatnonzero(expert_ids >= 0)
    for rows in (8, 1024):
        counts = np.bincount(
            rng.choice(active_slots, size=rows), minlength=num_slots
        )
        starts_np = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)
        a_np = (rng.standard_normal((rows, hidden)) * 0.5).astype(np.float16)
        args = [
            Buffer.from_numpy(a_np).to(dev),
            *weights,
            Buffer.from_numpy(starts_np).to(dev),
            Buffer.from_numpy(expert_ids).to(dev),
            Buffer.from_numpy(
                np.array([counts.max(), len(active_slots)], dtype=np.uint32)
            ).to(dev),
        ]
        (out,) = model.execute(*args)
        np.testing.assert_allclose(
            out.to_numpy().astype(np.float32),
            _ffn_mega_reference(
                a_np,
                starts_np,
                expert_ids,
                w_gate_up.astype(np.float32),
                w_down.astype(np.float32),
                activation,
            ),
            rtol=2e-2,
            atol=2e-2,
            err_msg=f"{rows} rows",
        )
        launches = launches_for_one_execute(model.execute, args, [dev])
        assert launches == 1, f"{rows} rows: expected 1 launch, got {launches}"


@pytest.mark.parametrize(
    "hidden, moe_dim, activation, interleaved",
    [
        (2880, 720, "swigluoai", True),
        (2880, 2880, "swigluoai", True),
        (2816, 176, "silu", False),
    ],
)
def test_qaic_moe_expert_ffn_bias(
    hidden: int, moe_dim: int, activation: str, interleaved: bool
) -> None:
    """The builtin ``moe.expert.ffn.bias``, staged without a down bias, adds
    each expert's gate/up bias before the activation, in one launch.

    The ``swigluoai`` cases are gpt-oss's experts at TP4 and TP1: gate and up
    rows interleaved, alpha 1.702 and limit 7. Its TP4 width, 720, is not a
    multiple of the 32-column tile. The ``silu`` case has ``[gate | up]``
    rows. As in ``test_qaic_moe_expert_ffn``, the graph runs 8 and 1024 rows,
    slot 1 is idle and the slots map to the weight stack out of order."""
    num_weight_experts = 4
    alpha, limit = (1.702, 7.0) if activation == "swigluoai" else (0.0, 0.0)
    expert_ids = np.array([2, -1, 0, 3, 1], dtype=np.int32)
    rng = np.random.default_rng(seed=moe_dim + hidden)
    w_gate_up, w_down = _fp16_ffn_weights(
        rng, num_weight_experts, hidden, moe_dim
    )
    bias = (
        rng.standard_normal((num_weight_experts, 2 * moe_dim)) * 0.5
    ).astype(np.float16)

    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    num_slots = len(expert_ids)
    with Graph(
        f"qaic_moe_expert_ffn_bias_{hidden}_{moe_dim}_{activation}",
        input_types=[
            TensorType(DType.float16, ("rows", hidden), device=dev_ref),
            TensorType(DType.float16, w_gate_up.shape, device=dev_ref),
            TensorType(DType.float16, w_down.shape, device=dev_ref),
            TensorType(DType.float16, bias.shape, device=dev_ref),
            TensorType(DType.uint32, (num_slots + 1,), device=dev_ref),
            TensorType(DType.int32, (num_slots,), device=dev_ref),
            TensorType(DType.uint32, (2,), device=dev_ref),
        ],
    ) as graph:
        a, w_gu, w_dn, b_gu, starts, ids, stats = (
            inp.tensor for inp in graph.inputs
        )
        graph.output(
            kernels.moe_expert_ffn(
                a,
                w_gu,
                w_dn,
                starts,
                ids,
                stats,
                activation=GatedActivation(
                    fused_activation=activation, alpha=alpha, limit=limit
                ),
                interleaved=interleaved,
                gate_up_bias=b_gu,
            )
        )
    model = InferenceSession(devices=[dev]).load(graph)

    weights = [
        Buffer.from_numpy(w_gate_up).to(dev),
        Buffer.from_numpy(w_down).to(dev),
        Buffer.from_numpy(bias).to(dev),
    ]
    active_slots = np.flatnonzero(expert_ids >= 0)
    for rows in (8, 1024):
        counts = np.bincount(
            rng.choice(active_slots, size=rows), minlength=num_slots
        )
        starts_np = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)
        a_np = (rng.standard_normal((rows, hidden)) * 0.5).astype(np.float16)
        args = [
            Buffer.from_numpy(a_np).to(dev),
            *weights,
            Buffer.from_numpy(starts_np).to(dev),
            Buffer.from_numpy(expert_ids).to(dev),
            Buffer.from_numpy(
                np.array([counts.max(), len(active_slots)], dtype=np.uint32)
            ).to(dev),
        ]
        (out,) = model.execute(*args)
        np.testing.assert_allclose(
            out.to_numpy().astype(np.float32),
            _ffn_mega_reference(
                a_np,
                starts_np,
                expert_ids,
                w_gate_up.astype(np.float32),
                w_down.astype(np.float32),
                activation,
                gate_up_bias=bias,
                interleaved=interleaved,
                alpha=alpha,
                limit=limit,
            ),
            rtol=2e-2,
            atol=2e-2,
            err_msg=f"{rows} rows",
        )
        launches = launches_for_one_execute(model.execute, args, [dev])
        assert launches == 1, f"{rows} rows: expected 1 launch, got {launches}"


def test_qaic_moe_expert_ffn_graph_blob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With graph blobs on, the stock MoE expert path (the permute gather,
    ``moe.expert.ffn``, the un-permute gather and ``moe.combine``) runs as one
    launch and gives the same bytes as with blobs off.

    The gathers and ``moe.combine`` run vector code on threads 0 to 3, so
    this also checks that the FFN keeps its vector lanes on those threads:
    with a lane on thread 4, the blob hangs.
    """
    hidden, moe_dim, num_experts, top_k, num_tokens = 2816, 176, 4, 2, 4
    n = num_tokens * top_k
    rng = np.random.default_rng(seed=31)
    w_gate_up, w_down = _fp16_ffn_weights(rng, num_experts, hidden, moe_dim)
    topk_ids = np.argsort(rng.random((num_tokens, num_experts)), axis=1)[
        :, :top_k
    ]
    order, starts, restore, expert_ids, stats = _moe_create_indices_numpy(
        topk_ids.reshape(-1).astype(np.int32), num_experts
    )
    router_weight = rng.random((num_tokens, top_k)).astype(np.float16)
    x = (rng.standard_normal((num_tokens, hidden)) * 0.5).astype(np.float16)
    token_of_row = (order // top_k).astype(np.int32)

    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_moe_expert_ffn_graph_blob",
        input_types=[
            TensorType(DType.float16, (num_tokens, hidden), device=dev_ref),
            TensorType(DType.int32, (n,), device=dev_ref),
            TensorType(DType.float16, w_gate_up.shape, device=dev_ref),
            TensorType(DType.float16, w_down.shape, device=dev_ref),
            TensorType(DType.uint32, (num_experts + 1,), device=dev_ref),
            TensorType(DType.int32, (num_experts,), device=dev_ref),
            TensorType(DType.uint32, (2,), device=dev_ref),
            TensorType(DType.uint32, (n,), device=dev_ref),
            TensorType(DType.float16, (num_tokens, top_k), device=dev_ref),
        ],
    ) as graph:
        (
            x_in,
            token_of_row_in,
            w_gu,
            w_dn,
            starts_in,
            ids_in,
            stats_in,
            restore_in,
            weight_in,
        ) = (inp.tensor for inp in graph.inputs)
        expert_out = _expert_ffn(
            ops.gather(x_in, token_of_row_in, axis=0),
            w_gu,
            w_dn,
            starts_in,
            ids_in,
            stats_in,
        )
        unpermuted = ops.gather(expert_out, restore_in, axis=0).reshape(
            (num_tokens, top_k, hidden)
        )
        graph.output(
            ops.custom(
                "moe.combine",
                device=dev_ref,
                values=[unpermuted, weight_in],
                out_types=[
                    TensorType(
                        DType.float16, (num_tokens, hidden), device=dev_ref
                    )
                ],
            )[0].tensor
        )

    args = [
        Buffer.from_numpy(a).to(dev)
        for a in (
            x,
            token_of_row,
            w_gate_up,
            w_down,
            starts,
            expert_ids,
            stats,
            restore,
            router_weight,
        )
    ]
    outputs = {}
    launches = {}
    for blobs in (False, True):
        if blobs:
            monkeypatch.setenv("MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", "8")
        else:
            monkeypatch.delenv(
                "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", raising=False
            )
        model = InferenceSession(devices=[dev]).load(graph)
        outputs[blobs] = model.execute(*args)[0].to_numpy()
        launches[blobs] = launches_for_one_execute(model.execute, args, [dev])

    assert launches[False] > 1, f"blobs off: {launches[False]} launches"
    assert launches[True] == 1, f"blobs on: {launches[True]} launches"
    np.testing.assert_array_equal(outputs[True], outputs[False])
    expert_ref = _ffn_mega_reference(
        x[token_of_row],
        starts,
        expert_ids,
        w_gate_up.astype(np.float32),
        w_down.astype(np.float32),
    ).astype(np.float16)
    combined_ref = np.einsum(
        "tk,tkh->th",
        router_weight.astype(np.float32),
        expert_ref[restore]
        .reshape(num_tokens, top_k, hidden)
        .astype(np.float32),
    )
    np.testing.assert_allclose(
        outputs[True].astype(np.float32), combined_ref, rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize("vocab", [1000, 5000])
def test_qaic_vocab_shard_argmax(vocab: int) -> None:
    """``dragonfly.vocab_shard_argmax`` packs each row's greedy pick as a key,
    copies the logits into the caller's buffer, and zeroes the key rows past
    the batch, in one launch.

    The 1000-wide shard leaves each thread a scalar-only slice; the 5000-wide
    one reaches the vector loops. Each row's max is larger than the row
    before's. The larger batch runs first, so a key row the op doesn't zero
    would keep that run's key.

    A key's low word is the inverted vocab index, which the test checks
    exactly. Its high word orders the values but isn't their IEEE bits on
    every path, so the test checks only that the high words increase.
    """
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    key_rows, max_batch, vocab_start = 32, 8, 3000
    rng = np.random.default_rng(seed=11)

    with Graph(
        "qaic_vocab_shard_argmax",
        input_types=[
            TensorType(DType.float16, ("batch", vocab), device=dev_ref),
            BufferType(DType.float16, (max_batch, vocab), device=dev_ref),
        ],
    ) as graph:
        logits_in, copy_in = graph.inputs
        keys = ops.inplace_custom(
            "dragonfly.vocab_shard_argmax",
            device=dev_ref,
            values=[
                copy_in.buffer,
                logits_in.tensor,
                ops.constant(
                    vocab_start, dtype=DType.int64, device=DeviceRef.CPU()
                ),
                ops.constant(
                    vocab_start + vocab,
                    dtype=DType.int64,
                    device=DeviceRef.CPU(),
                ),
            ],
            out_types=[
                TensorType(DType.float16, (key_rows, 4), device=dev_ref)
            ],
        )[0].tensor
        graph.output(keys)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    # Rows 0 and 1 tie, at the same offset into slices that the same kind of
    # loop scans: row 0 inside one thread's slice, row 1 in the first thread
    # of core 0 and of core 1 (16 cores). A tie between the vector loop and a
    # scalar tail picks the wrong index (see `_monotone_bits_vec`).
    core_cols = -(-vocab // 16)
    tie_columns = [(1, 2), (1, core_cols + 1)]
    sentinel = np.float16(-7.0)
    for batch in (5, 1):
        logits = np.clip(
            rng.normal(scale=4.0, size=(batch, vocab)), -15.0, 15.0
        ).astype(np.float16)
        for r, row in enumerate(logits):
            columns = tie_columns[r] if r < 2 else (rng.integers(vocab),)
            row[list(columns)] = np.float16(16 + r)
        logits_buf = Buffer.from_numpy(logits).to(dev)
        copy_buf = Buffer.from_numpy(
            np.full((max_batch, vocab), sentinel, dtype=np.float16)
        ).to(dev)

        (keys_out,) = model.execute(logits_buf, copy_buf)

        packed = keys_out.to_numpy().view(np.uint64).reshape(key_rows)
        low_word = packed[:batch] & np.uint64(0xFFFFFFFF)
        np.testing.assert_array_equal(
            np.uint64(0xFFFFFFFF) - low_word,
            vocab_start + logits.argmax(axis=1),
            err_msg=f"token index, batch {batch}",
        )
        high_word = (packed[:batch] >> np.uint64(32)).astype(np.int64)
        assert high_word[0] != 0 and np.all(np.diff(high_word) > 0), high_word
        np.testing.assert_array_equal(
            packed[batch:], 0, err_msg=f"key padding, batch {batch}"
        )
        copy = copy_buf.to_numpy()
        np.testing.assert_array_equal(
            copy[:batch], logits, err_msg=f"logits copy, batch {batch}"
        )
        np.testing.assert_array_equal(
            copy[batch:], sentinel, err_msg=f"rows past batch {batch}"
        )

    # The batch-1 execute recorded the command buffers, so this one is warm.
    launches = launches_for_one_execute(
        model.execute, [logits_buf, copy_buf], [dev]
    )
    assert launches == 1, f"expected 1 launch, got {launches}"


def _pack_greedy_keys(value_bits: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Packs keys as ``_pack`` does: the value bits in the high word and the
    inverted index in the low word, so an unsigned max wins on value, then on
    the smallest index."""
    return (value_bits.astype(np.uint64) << np.uint64(32)) | (
        np.uint64(0xFFFFFFFF) - index.astype(np.uint64)
    )


@pytest.mark.parametrize("batch", [1, 5])
@pytest.mark.parametrize("num_ranks", [1, 4])
def test_qaic_pick_greedy_token(num_ranks: int, batch: int) -> None:
    """``dragonfly.pick_greedy_token`` takes each row's largest key over the ranks
    and writes its token, in one launch.

    Each rank's rows past the batch hold keys larger than any real one, so the
    test fails if the op reads past the batch or misplaces a rank's rows. With
    more than one rank, row 0's top value is on two ranks, and the later rank
    holds the smaller index, which must win.
    """
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    key_rows = 32
    rng = np.random.default_rng(seed=13)

    with Graph(
        "qaic_pick_greedy_token",
        input_types=[
            TensorType(DType.float16, (num_ranks * key_rows, 4), device=dev_ref)
        ],
    ) as graph:
        tokens = ops.custom(
            "dragonfly.pick_greedy_token",
            device=dev_ref,
            values=[
                graph.inputs[0].tensor,
                ops.constant(
                    num_ranks, dtype=DType.int64, device=DeviceRef.CPU()
                ),
            ],
            out_types=[TensorType(DType.int64, (batch,), device=dev_ref)],
        )[0].tensor
        graph.output(tokens)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    shape = (num_ranks, key_rows)
    value_bits = rng.integers(1, 1 << 31, size=shape)
    value_bits[:, batch:] = rng.integers(
        1 << 31, 1 << 32, size=(num_ranks, key_rows - batch)
    )
    index = rng.integers(0, 1 << 18, size=shape)
    if num_ranks > 1:
        value_bits[1, 0] = value_bits[-1, 0] = value_bits[:, 0].max() + 1
        index[1, 0], index[-1, 0] = 900, 100
    keys = _pack_greedy_keys(value_bits, index)
    best = keys[:, :batch].max(axis=0)
    expected = (np.uint64(0xFFFFFFFF) - (best & np.uint64(0xFFFFFFFF))).astype(
        np.int64
    )
    if num_ranks > 1:
        assert expected[0] == 100

    keys_buf = Buffer.from_numpy(
        keys.reshape(-1).view(np.float16).reshape(num_ranks * key_rows, 4)
    ).to(dev)
    (tokens_out,) = model.execute(keys_buf)
    np.testing.assert_array_equal(tokens_out.to_numpy(), expected)

    # The first execute recorded the command buffers, so this one is warm.
    launches = launches_for_one_execute(model.execute, [keys_buf], [dev])
    assert launches == 1, f"expected 1 launch, got {launches}"


def test_qaic_greedy_tail_one_blob(monkeypatch: pytest.MonkeyPatch) -> None:
    """At one rank, ``dragonfly.vocab_shard_argmax`` and ``dragonfly.pick_greedy_token``
    launch as one graph blob and give the logits' argmax.

    Without a blob, each op is a launch of its own, so one launch means the two
    ops share a blob.
    """
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    key_rows, max_batch, vocab = 32, 8, 5000
    rng = np.random.default_rng(seed=17)

    with Graph(
        "qaic_greedy_tail_one_blob",
        input_types=[
            TensorType(DType.float16, ("batch", vocab), device=dev_ref),
            BufferType(DType.float16, (max_batch, vocab), device=dev_ref),
        ],
    ) as graph:
        logits_in, copy_in = graph.inputs
        keys = ops.inplace_custom(
            "dragonfly.vocab_shard_argmax",
            device=dev_ref,
            values=[
                copy_in.buffer,
                logits_in.tensor,
                ops.constant(0, dtype=DType.int64, device=DeviceRef.CPU()),
                ops.constant(vocab, dtype=DType.int64, device=DeviceRef.CPU()),
            ],
            out_types=[
                TensorType(DType.float16, (key_rows, 4), device=dev_ref)
            ],
        )[0].tensor
        tokens = ops.custom(
            "dragonfly.pick_greedy_token",
            device=dev_ref,
            values=[
                keys,
                ops.constant(1, dtype=DType.int64, device=DeviceRef.CPU()),
            ],
            out_types=[
                TensorType(
                    DType.int64, (logits_in.tensor.shape[0],), device=dev_ref
                )
            ],
        )[0].tensor
        graph.output(tokens)

    monkeypatch.setenv("MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", "8")
    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    # Each row's max is unique, so the argmax's tie-break (HWB-1294) can't
    # decide the token.
    for batch in (5, 1):
        logits = np.clip(
            rng.normal(scale=4.0, size=(batch, vocab)), -15.0, 15.0
        ).astype(np.float16)
        for r, row in enumerate(logits):
            row[rng.integers(vocab)] = np.float16(16 + r)
        logits_buf = Buffer.from_numpy(logits).to(dev)
        copy_buf = Buffer.from_numpy(
            np.zeros((max_batch, vocab), dtype=np.float16)
        ).to(dev)

        (tokens_out,) = model.execute(logits_buf, copy_buf)
        np.testing.assert_array_equal(
            tokens_out.to_numpy(),
            logits.argmax(axis=1),
            err_msg=f"tokens, batch {batch}",
        )

        launches = launches_for_one_execute(
            model.execute, [logits_buf, copy_buf], [dev]
        )
        assert launches == 1, (
            f"batch {batch}: expected 1 launch, got {launches}"
        )


def test_dragonfly_moe_finalize() -> None:
    """The stock moe.finalize gathers each token's expert rows through
    ``restore_token_order`` and sums them by router weight on Dragonfly, into the
    output dtype the call asks for.

    The builtin compiles for a GPU only, so the graph loads only through
    Dragonfly's registration. Five tokens launch on five of the cores."""
    dev = Accelerator(0)
    num_tokens, top_k, hidden = 5, 4, 200
    rng = np.random.default_rng(seed=11)
    down_np = rng.uniform(-1, 1, (num_tokens * top_k, hidden)).astype(
        np.float16
    )
    restore_np = rng.permutation(num_tokens * top_k).astype(np.uint32)
    weight_np = rng.uniform(0, 1, (num_tokens, top_k)).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "dragonfly_moe_finalize",
        input_types=[
            TensorType(DType.float16, down_np.shape, dev_ref),
            TensorType(DType.uint32, restore_np.shape, dev_ref),
            TensorType(DType.float16, weight_np.shape, dev_ref),
        ],
    ) as graph:
        down, restore, weight = (value.tensor for value in graph.inputs)
        graph.output(kernels.moe_finalize(down, restore, weight, DType.float32))

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    (out,) = model.execute(
        Buffer.from_numpy(down_np).to(model.input_devices[0]),
        Buffer.from_numpy(restore_np).to(model.input_devices[1]),
        Buffer.from_numpy(weight_np).to(model.input_devices[2]),
    )
    out_np = out.to_numpy()

    rows = down_np.astype(np.float32)[restore_np].reshape(
        num_tokens, top_k, hidden
    )
    expected = (weight_np.astype(np.float32)[:, :, None] * rows).sum(axis=1)
    assert out_np.dtype == np.float32
    np.testing.assert_allclose(out_np, expected, rtol=1e-3, atol=1e-3)


def test_dragonfly_moe_finalize_sliced_down() -> None:
    """A ``down`` that is a column slice of a wider tensor gives the same sum
    as a dense one.

    The kernel addresses row ``r`` of ``down`` at ``r * hidden``, so it must
    get the slice as a dense tensor, and it refuses a strided view."""
    dev = Accelerator(0)
    num_tokens, top_k, hidden = 5, 4, 200
    rng = np.random.default_rng(seed=11)
    wide_np = rng.uniform(-1, 1, (num_tokens * top_k, 2 * hidden)).astype(
        np.float16
    )
    restore_np = rng.permutation(num_tokens * top_k).astype(np.uint32)
    weight_np = rng.uniform(0, 1, (num_tokens, top_k)).astype(np.float16)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "dragonfly_moe_finalize_sliced_down",
        input_types=[
            TensorType(DType.float16, wide_np.shape, dev_ref),
            TensorType(DType.uint32, restore_np.shape, dev_ref),
            TensorType(DType.float16, weight_np.shape, dev_ref),
        ],
    ) as graph:
        wide, restore, weight = (value.tensor for value in graph.inputs)
        graph.output(
            kernels.moe_finalize(
                wide[:, :hidden], restore, weight, DType.float32
            )
        )
    model = InferenceSession(devices=[dev]).load(graph)
    (out,) = model.execute(
        Buffer.from_numpy(wide_np).to(model.input_devices[0]),
        Buffer.from_numpy(restore_np).to(model.input_devices[1]),
        Buffer.from_numpy(weight_np).to(model.input_devices[2]),
    )
    rows = (
        wide_np[:, :hidden]
        .astype(np.float32)[restore_np]
        .reshape(num_tokens, top_k, hidden)
    )
    expected = (weight_np.astype(np.float32)[:, :, None] * rows).sum(axis=1)
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(
    "scoring,operands",
    [
        ("softmax", "given"),
        ("sigmoid", "given"),
        ("softmax", "omitted"),
        ("sigmoid", "float16_bias"),
    ],
)
def test_dragonfly_moe_topk_router(scoring: str, operands: str) -> None:
    """The stock moe.topk.router picks each token's top 8 of 128 experts by
    biased score on Dragonfly, and weighs them by their renormalized unbiased
    scores, the per-expert scale and the routed scaling factor.

    ``operands`` passes a float32 bias and a float16 scale, omits both so the
    op's float32 defaults reach the kernel, or passes a float16 bias and a
    float32 scale.

    The builtin compiles for a GPU only, so the graph loads only through
    Dragonfly's registration."""
    dev = Accelerator(0)
    num_tokens, num_experts, top_k, factor = 5, 128, 8, 2.5
    rng = np.random.default_rng(seed=7)
    logits_np = rng.uniform(-4, 4, (num_tokens, num_experts)).astype(np.float16)
    bias_dtype, scale_dtype = {
        "given": (np.float32, np.float16),
        "omitted": (np.float32, np.float32),
        "float16_bias": (np.float16, np.float32),
    }[operands]
    if operands == "omitted":
        bias_np = np.zeros(num_experts, np.float32)
        scale_np = np.ones(num_experts, np.float32)
    else:
        bias_np = rng.uniform(-0.01, 0.01, num_experts).astype(bias_dtype)
        scale_np = rng.uniform(0.5, 2, num_experts).astype(scale_dtype)
    dev_ref = DeviceRef.from_device(dev)
    input_types = [TensorType(DType.float16, logits_np.shape, dev_ref)]
    if operands != "omitted":
        input_types += [
            TensorType(DType.from_numpy(bias_np.dtype), bias_np.shape, dev_ref),
            TensorType(
                DType.from_numpy(scale_np.dtype), scale_np.shape, dev_ref
            ),
        ]
    with Graph(
        f"dragonfly_moe_topk_router_{scoring}_{operands}",
        input_types=input_types,
    ) as graph:
        inputs = [value.tensor for value in graph.inputs]
        bias: TensorValue | None = None
        scale: TensorValue | None = None
        if operands != "omitted":
            bias, scale = inputs[1], inputs[2]
        graph.output(
            *kernels.moe_topk_router(
                inputs[0],
                top_k,
                scoring=scoring,
                expert_bias=bias,
                expert_scale=scale,
                routed_scaling_factor=factor,
            )
        )
    model = InferenceSession(devices=[dev]).load(graph)
    arrays = [logits_np]
    if operands != "omitted":
        arrays += [bias_np, scale_np]
    indices, weights = model.execute(
        *(
            Buffer.from_numpy(array).to(device)
            for array, device in zip(arrays, model.input_devices, strict=True)
        )
    )

    x = logits_np.astype(np.float32)
    if scoring == "softmax":
        scores = np.exp(x - x.max(axis=1, keepdims=True))
        scores /= scores.sum(axis=1, keepdims=True)
    else:
        scores = 1 / (1 + np.exp(-x))
    # A stable sort of the negated scores breaks a tie to the lower expert.
    picks = np.argsort(
        -(scores + bias_np.astype(np.float32)), axis=1, kind="stable"
    )[:, :top_k]
    picked = np.take_along_axis(scores, picks, axis=1)
    expected = (
        picked
        / picked.sum(axis=1, keepdims=True)
        * scale_np.astype(np.float32)[picks]
        * factor
    )
    np.testing.assert_array_equal(indices.to_numpy(), picks.astype(np.int32))
    np.testing.assert_allclose(
        weights.to_numpy().astype(np.float32), expected, rtol=2e-3, atol=1e-4
    )


@pytest.mark.parametrize(
    "logits_dtype", [DType.float32, DType.float16, DType.bfloat16]
)
def test_dragonfly_compute_log_probabilities_ragged(
    logits_dtype: DType,
) -> None:
    """`compute_log_probabilities_ragged` matches a numpy log-softmax.

    It covers the echo path, with logits for every token,
    and the decode path, with just the next-token logits.
    The long echo case has 65 outputs, one more than the 16 cores
    times 4 compute threads take in one pass,
    so one thread computes a second output.
    The kernel widens each logit to float32,
    so the reference is the log-softmax of the values `logits_dtype` holds.
    """
    levels = 3
    num_top = 2**levels - 1
    vocab_size = 1000
    seq_lens = [2, 3, 1, 59]
    batch_size = len(seq_lens)

    rng = np.random.default_rng(0)
    token_row_offsets = np.concatenate([[0], np.cumsum(seq_lens)])
    token_row_offsets = token_row_offsets.astype(np.uint32)
    num_tokens = int(token_row_offsets[-1])
    logits = rng.normal(scale=4.0, size=(num_tokens, vocab_size))
    logits = logits.astype(np.float32)
    if logits_dtype == DType.bfloat16:
        logits = bfloat16_as_uint16_to_float32(
            float32_to_bfloat16_as_uint16(logits)
        )
    else:
        logits = logits.astype(logits_dtype.to_numpy()).astype(np.float32)
    tokens = rng.integers(0, vocab_size, size=num_tokens).astype(np.uint32)
    sampled = rng.integers(0, vocab_size, size=batch_size).astype(np.uint32)
    cases = [
        ("echo", logits, token_row_offsets, [False, True, False, False]),
        ("long echo", logits, token_row_offsets, [True] * batch_size),
        (
            "decode",
            logits[token_row_offsets[1:] - 1],
            np.arange(batch_size + 1, dtype=np.uint32),
            [False] * batch_size,
        ),
    ]

    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "dragonfly_log_probabilities",
        input_types=[
            TensorType(logits_dtype, ("logit_rows", "vocab"), dev_ref),
            TensorType(DType.uint32, ("num_tokens",), dev_ref),
            TensorType(DType.uint32, ("batch",), dev_ref),
            TensorType(DType.uint32, ("batch_p1",), dev_ref),
            TensorType(DType.uint32, ("batch_p1",), dev_ref),
            TensorType(DType.uint32, ("batch_p1",), dev_ref),
            TensorType(DType.uint32, ("batch_p1",), DeviceRef.CPU()),
        ],
    ) as graph:
        # Two output dim names, as in `log_probabilities_ragged_graph`,
        # since one shared name fails in KGEN (GEX-2198).
        graph.output(
            *ops.custom(
                "compute_log_probabilities_ragged",
                device=dev_ref,
                values=list(graph.inputs),
                out_types=[
                    TensorType(
                        DType.float32, ("num_outputs", num_top + 1), dev_ref
                    ),
                    TensorType(
                        DType.uint32, ("num_outputs2", num_top + 1), dev_ref
                    ),
                ],
                parameters={"levels": levels},
            )
        )

    model = InferenceSession(devices=[CPU(), dev]).load(graph)
    for label, case_logits, logit_row_offsets, echo in cases:
        counts = [n if e else 1 for n, e in zip(seq_lens, echo, strict=True)]
        output_offsets = np.concatenate([[0], np.cumsum(counts)])
        output_offsets = output_offsets.astype(np.uint32)
        lp_logits, lp_tokens = model.execute(
            float32_array_to_buffer(
                case_logits, dtype=logits_dtype, device=dev
            ),
            Buffer.from_numpy(tokens).to(dev),
            Buffer.from_numpy(sampled).to(dev),
            Buffer.from_numpy(logit_row_offsets).to(dev),
            Buffer.from_numpy(token_row_offsets).to(dev),
            Buffer.from_numpy(output_offsets).to(dev),
            Buffer.from_numpy(output_offsets),
        )
        assert isinstance(lp_logits, Buffer)
        assert isinstance(lp_tokens, Buffer)
        got_logits = lp_logits.to_numpy()
        got_tokens = lp_tokens.to_numpy()
        assert got_logits.shape == (int(output_offsets[-1]), num_top + 1)

        for batch in range(batch_size):
            end = int(output_offsets[batch + 1])
            for output_index in range(int(output_offsets[batch]), end):
                reverse = end - output_index - 1
                row_index = int(logit_row_offsets[batch + 1]) - reverse - 1
                row = case_logits[row_index]
                shifted = row - row.max()
                log_softmax = shifted - np.log(np.exp(shifted).sum())
                want_sampled = (
                    sampled[batch]
                    if reverse == 0
                    else tokens[int(token_row_offsets[batch + 1]) - reverse]
                )
                want_top = np.argsort(-log_softmax)[:num_top]
                msg = f"{label} output {output_index}"

                top_tokens = got_tokens[output_index, :num_top]
                # Narrow logits can tie at the cutoff,
                # so the top tokens are compared by their logits.
                assert len(set(top_tokens)) == num_top, msg
                np.testing.assert_array_equal(
                    np.sort(row[top_tokens]),
                    np.sort(row[want_top]),
                    err_msg=msg,
                )
                np.testing.assert_allclose(
                    got_logits[output_index, :num_top],
                    log_softmax[top_tokens],
                    rtol=1e-4,
                    atol=1e-4,
                    err_msg=msg,
                )
                assert got_tokens[output_index, num_top] == want_sampled, msg
                np.testing.assert_allclose(
                    got_logits[output_index, num_top],
                    log_softmax[want_sampled],
                    rtol=1e-4,
                    atol=1e-4,
                    err_msg=msg,
                )
