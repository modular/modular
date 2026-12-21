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
"""Graph-level tests for the KDA (Kimi Delta Attention) graph ops.

The two ops are exposed via ``ops.inplace_custom("kda_decode")`` and
``ops.inplace_custom("kda_chunk")``. Both mutate a shared ``BufferType``
state pool at slot ``state_indices[batch_item]``, mirroring the
slot-indexed Gated DeltaNet ops (`test_gated_delta_ops.py`). These tests
exercise the graph-compiler registration end to end — dispatch across both
compiled head dimensions, tensor binding, and the mutable-buffer binding —
which the direct-launch Mojo KDA tests cannot catch. They verify:

* per-token output against an fp64 NumPy oracle of the recurrence;
* in-place mutation of the pool slots named in ``state_indices``, also
  against the oracle;
* untouched slots elsewhere in the pool remain byte-identical.

``kda_verify_ring`` and ``kda_state_fold`` are checked bit-for-bit against
``kda_decode`` in :func:`test_kda_verify_ring_and_fold_match_decode`.

``kda_chunk`` additionally exercises the host-side work that only its
registration performs: the ``cu_seqlens`` readback, the chunk map built
from it, and the scratch workspaces sized off the resulting chunk count.
"""

from __future__ import annotations

import max.driver as md
import numpy as np
import pytest
import torch
from max.driver import (
    accelerator_api,
    accelerator_architecture_name,
    accelerator_count,
)
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import BufferType, DeviceRef, Graph, TensorType, TensorValue, ops
from max.nn._graph_ops.state_space import (
    kda_chunk,
    kda_chunk_supports_head_dims,
    kda_decode,
    verify_width_operand,
)
from max.nn._graph_ops.state_space.kimi_delta import (
    KDA_GATE_LOWER_BOUND,
    KdaStateLayout,
    kda_ring_record_elements,
    kda_state_fold,
    kda_verify_ring,
)

# The chunk pipeline reassociates the fp32 arithmetic, so it is graded on
# relative RMSE at the tolerance its kernel suite documents rather than on
# elementwise `allclose`, which a reassociated result fails on near-zero
# elements alone. See `test_kda_chunk_parallel.mojo`, which grades the same
# kernels by the same metric at the same threshold.
_CHUNK_REL_RMSE_TOL = 5e-3
# RMSE alone can average away a single corrupt element; this bounds one.
_CHUNK_MAX_ABS_TOL = 1e-2


def _is_sm100_gpu() -> bool:
    """Checks if the current accelerator is NVIDIA SM100+ (Blackwell)."""
    try:
        return accelerator_architecture_name().startswith("sm_10")
    except Exception:
        return False


def _is_gfx950_gpu() -> bool:
    """Checks if the current accelerator is AMD gfx950 (MI355X)."""
    try:
        return accelerator_architecture_name().startswith("gfx950")
    except Exception:
        return False


def _rel_rmse(actual: np.ndarray, desired: np.ndarray) -> float:
    """Returns the RMSE of ``actual`` against ``desired``, relative to it."""
    diff = np.sqrt(np.mean((actual.astype(np.float64) - desired) ** 2))
    gold = np.sqrt(np.mean(desired**2))
    return float(diff / (gold + 1e-8))


def _assert_matches_oracle(
    actual: np.ndarray, desired: np.ndarray, what: str
) -> None:
    """Asserts ``actual`` tracks the reference on both error measures."""
    rel_rmse = _rel_rmse(actual, desired)
    max_abs = float(np.abs(actual - desired).max())
    assert rel_rmse < _CHUNK_REL_RMSE_TOL, (
        f"{what} diverges from the reference: rel_rmse={rel_rmse:.3e} "
        f"exceeds {_CHUNK_REL_RMSE_TOL:.0e}"
    )
    assert max_abs < _CHUNK_MAX_ABS_TOL, (
        f"{what} has an outlier element: max_abs={max_abs:.3e} exceeds "
        f"{_CHUNK_MAX_ABS_TOL:.0e}"
    )


def _kda_recurrence_oracle(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    raw_gate: np.ndarray,
    beta_logits: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
    cu_seqlens: np.ndarray,
    pool: np.ndarray,
    state_indices: np.ndarray,
    *,
    gate_mode: str = "original",
    beta_mode: str = "logits",
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the KDA recurrence in fp64 NumPy.

    Mirrors ``Kernels/lib/kda/reference.mojo`` with the default axes
    (gate_mode="original", beta_mode="logits") on a K_FIRST pool; callers
    with a V_FIRST pool transpose its last two axes around the call.
    Both ``kda_decode`` and ``kda_chunk`` are checked against this: the
    chunk-parallel pipeline restructures the recurrence's evaluation order
    but is contracted to the same numerics within tolerance.

    Returns:
        The per-token output ``[1, total_T, HV, V]`` and the updated pool,
        both in fp64.
    """
    _, total_t, num_key_heads, key_head_dim = q.shape
    num_value_heads = v.shape[2]
    expansion = num_value_heads // num_key_heads
    query_scale = 1.0 / np.sqrt(np.float64(key_head_dim))

    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    raw_gate64 = raw_gate.astype(np.float64)
    beta64 = beta_logits.astype(np.float64)
    a64 = a_log.astype(np.float64)
    dt_bias64 = dt_bias.astype(np.float64)
    pool64 = pool.astype(np.float64)
    out = np.zeros((1, total_t, num_value_heads, v.shape[3]), dtype=np.float64)

    for b in range(len(state_indices)):
        slot = int(state_indices[b])
        for vh in range(num_value_heads):
            kh = vh // expansion
            state = pool64[slot, vh].copy()  # [K, V]
            for t in range(int(cu_seqlens[b]), int(cu_seqlens[b + 1])):
                qv = q64[0, t, kh]
                kv = k64[0, t, kh]
                q_n = qv / np.sqrt((qv * qv).sum() + 1e-6) * query_scale
                k_n = kv / np.sqrt((kv * kv).sum() + 1e-6)
                pre = raw_gate64[0, t, vh] + dt_bias64[vh]
                if gate_mode == "original":
                    alpha = np.exp(-np.exp(a64[vh]) * np.logaddexp(0.0, pre))
                else:
                    sig = 1.0 / (1.0 + np.exp(-np.exp(a64[vh]) * pre))
                    alpha = np.exp(KDA_GATE_LOWER_BOUND * sig)
                if beta_mode == "logits":
                    beta = 1.0 / (1.0 + np.exp(-beta64[0, t, vh]))
                else:
                    beta = beta64[0, t, vh]
                state = alpha[:, None] * state
                err = v64[0, t, vh] - k_n @ state
                state = state + beta * np.outer(k_n, err)
                out[0, t, vh] = q_n @ state
            pool64[slot, vh] = state

    return out, pool64


# The (KEY_HEAD_DIM, VALUE_HEAD_DIM) pairs compiled into the `kda_decode`
# registration; (32, 32) is Kimi-K3 and (128, 128) is Kimi-Linear. The
# (32, 32) case uses GQA expansion (H < HV) to exercise the key-head mapping.
@pytest.mark.skipif(accelerator_count() == 0, reason="Requires GPU")
@pytest.mark.parametrize(
    ("kd", "vd", "num_key_heads", "num_value_heads"),
    [(32, 32, 1, 2), (128, 128, 2, 2)],
)
def test_kda_decode_output_and_slot_isolation(
    session: InferenceSession,
    kd: int,
    vd: int,
    num_key_heads: int,
    num_value_heads: int,
) -> None:
    """kda_decode via the graph op: fp64-oracle output and slot isolation.

    Two variable-length sequences map to slots 1 and 3 of a 4-slot pool.
    After execute, the output and those two slots must match the fp64
    oracle, and slots 0 and 2 must be byte-identical to the initial fill.
    """
    gpu = DeviceRef.GPU()
    batch = 2
    total_t = 8
    max_slots = 4
    referenced_slots = [1, 3]
    untouched_slots = [s for s in range(max_slots) if s not in referenced_slots]
    # Uneven lengths [3, 5] -> exclusive prefix offsets [0, 3, 8].
    cu_seqlens_np = np.array([0, 3, total_t], dtype=np.int32)
    state_indices_np = np.asarray(referenced_slots, dtype=np.int32)

    with Graph(
        f"kda_decode_test_k{kd}_v{vd}",
        input_types=[
            TensorType(
                DType.float32, [1, total_t, num_key_heads, kd], device=gpu
            ),
            TensorType(
                DType.float32, [1, total_t, num_key_heads, kd], device=gpu
            ),
            TensorType(
                DType.float32, [1, total_t, num_value_heads, vd], device=gpu
            ),
            TensorType(
                DType.float32, [1, total_t, num_value_heads, kd], device=gpu
            ),
            TensorType(
                DType.float32, [1, total_t, num_value_heads], device=gpu
            ),
            TensorType(DType.float32, [num_value_heads], device=gpu),
            TensorType(DType.float32, [num_value_heads, kd], device=gpu),
            TensorType(DType.int32, [batch + 1], device=gpu),
            BufferType(
                DType.float32, [max_slots, num_value_heads, kd, vd], device=gpu
            ),
            TensorType(DType.int32, [batch], device=gpu),
        ],
    ) as graph:
        values = [
            inp.buffer if isinstance(inp.type, BufferType) else inp.tensor
            for inp in graph.inputs
        ]
        results = ops.inplace_custom(
            "kda_decode",
            device=gpu,
            values=values,
            out_types=[
                TensorType(
                    DType.float32,
                    [1, total_t, num_value_heads, vd],
                    device=gpu,
                )
            ],
        )
        graph.output(results[0])

    model = session.load(graph)
    gpu_device = model.input_devices[0]

    rng = np.random.default_rng(42)
    q_np = rng.standard_normal((1, total_t, num_key_heads, kd)).astype(
        np.float32
    )
    k_np = rng.standard_normal((1, total_t, num_key_heads, kd)).astype(
        np.float32
    )
    v_np = rng.standard_normal((1, total_t, num_value_heads, vd)).astype(
        np.float32
    )
    raw_gate_np = rng.standard_normal((1, total_t, num_value_heads, kd)).astype(
        np.float32
    )
    beta_logits_np = rng.standard_normal((1, total_t, num_value_heads)).astype(
        np.float32
    )
    # a_log in a moderate range so alpha stays away from hard saturation.
    a_log_np = (rng.standard_normal(num_value_heads) * 0.5).astype(np.float32)
    dt_bias_np = rng.standard_normal((num_value_heads, kd)).astype(np.float32)
    pool_initial_np = rng.standard_normal(
        (max_slots, num_value_heads, kd, vd)
    ).astype(np.float32)

    ref_out, ref_pool = _kda_recurrence_oracle(
        q_np,
        k_np,
        v_np,
        raw_gate_np,
        beta_logits_np,
        a_log_np,
        dt_bias_np,
        cu_seqlens_np,
        pool_initial_np,
        state_indices_np,
    )

    pool_buf = md.Buffer.from_numpy(pool_initial_np.copy()).to(gpu_device)
    outputs = model.execute(
        md.Buffer.from_numpy(q_np).to(gpu_device),
        md.Buffer.from_numpy(k_np).to(gpu_device),
        md.Buffer.from_numpy(v_np).to(gpu_device),
        md.Buffer.from_numpy(raw_gate_np).to(gpu_device),
        md.Buffer.from_numpy(beta_logits_np).to(gpu_device),
        md.Buffer.from_numpy(a_log_np).to(gpu_device),
        md.Buffer.from_numpy(dt_bias_np).to(gpu_device),
        md.Buffer.from_numpy(cu_seqlens_np).to(gpu_device),
        pool_buf,
        md.Buffer.from_numpy(state_indices_np).to(gpu_device),
    )

    out_np = torch.from_dlpack(outputs[0]).cpu().numpy()
    assert out_np.shape == (1, total_t, num_value_heads, vd)
    assert np.all(np.isfinite(out_np))
    np.testing.assert_allclose(
        out_np,
        ref_out,
        rtol=1e-3,
        atol=1e-4,
        err_msg="kda_decode output diverges from the fp64 oracle",
    )

    pool_after_np = torch.from_dlpack(pool_buf).cpu().numpy()
    for s in referenced_slots:
        np.testing.assert_allclose(
            pool_after_np[s],
            ref_pool[s],
            rtol=1e-3,
            atol=1e-4,
            err_msg=f"state_pool slot {s} diverges from the fp64 oracle",
        )
    for s in untouched_slots:
        np.testing.assert_array_equal(
            pool_after_np[s],
            pool_initial_np[s],
            err_msg=f"state_pool slot {s} must be untouched",
        )


# `kda_chunk` compiles the same head-dim pairs as `kda_decode`, but
# `num_value_heads` must be a multiple of 4 where decode takes any count: the
# op builds a beta-logits TMA descriptor over a `[total_T, num_value_heads]`
# fp32 view, and `cuTensorMapEncodeTiled` rejects the resulting stride unless
# it is 16-byte aligned. A count of 2 fails with CUDA_ERROR_INVALID_VALUE
# before any kernel runs, on both geometries here -- neither of which reads
# the descriptor, since the TMA arm needs bf16 q/k and 128-wide heads.
# TODO(alexandrnikitin): build the descriptors only under the kernel's own `L1_TMA`
# predicate, then widen this parametrization to odd head counts.
#
# The prepare/scan/output kernels assert `is_nvidia_gpu()` and reach for the
# SM100 tensor pipe, so off Blackwell the graph fails to compile rather than
# falling back -- which is why their own suite is gated to `//:b200_gpu`.
@pytest.mark.skipif(
    not _is_sm100_gpu(), reason="kda_chunk kernels are NVIDIA SM100-only"
)
@pytest.mark.parametrize(
    ("kd", "vd", "num_key_heads", "num_value_heads"),
    [(32, 32, 2, 4), (128, 128, 4, 4)],
)
def test_kda_chunk_output_and_slot_isolation(
    session: InferenceSession,
    kd: int,
    vd: int,
    num_key_heads: int,
    num_value_heads: int,
) -> None:
    """kda_chunk via the graph op: fp64-oracle output and slot isolation.

    Sequence lengths [40, 24] straddle the op's internal chunk size of 16, so
    both sequences end in a partial chunk and the batch spans five chunks
    total -- the host chunk map, the ragged tail, and the L2 scan's
    cross-chunk state carry are all live. The oracle is the same fp64
    recurrence `kda_decode` is checked against, which is the numerical
    contract between the two ops.
    """
    gpu = DeviceRef.GPU()
    batch = 2
    seq_lens = [40, 24]
    total_t = sum(seq_lens)
    max_slots = 4
    referenced_slots = [1, 3]
    untouched_slots = [s for s in range(max_slots) if s not in referenced_slots]
    cu_seqlens_np = np.array([0, seq_lens[0], total_t], dtype=np.int32)
    state_indices_np = np.asarray(referenced_slots, dtype=np.int32)

    with Graph(
        f"kda_chunk_test_k{kd}_v{vd}",
        input_types=[
            TensorType(
                DType.float32, [1, total_t, num_key_heads, kd], device=gpu
            ),
            TensorType(
                DType.float32, [1, total_t, num_key_heads, kd], device=gpu
            ),
            TensorType(
                DType.float32, [1, total_t, num_value_heads, vd], device=gpu
            ),
            TensorType(
                DType.float32, [1, total_t, num_value_heads, kd], device=gpu
            ),
            TensorType(
                DType.float32, [1, total_t, num_value_heads], device=gpu
            ),
            TensorType(DType.float32, [num_value_heads], device=gpu),
            TensorType(DType.float32, [num_value_heads, kd], device=gpu),
            TensorType(DType.int32, [batch + 1], device=gpu),
            BufferType(
                DType.float32, [max_slots, num_value_heads, kd, vd], device=gpu
            ),
            TensorType(DType.int32, [batch], device=gpu),
        ],
    ) as graph:
        values = [
            inp.buffer if isinstance(inp.type, BufferType) else inp.tensor
            for inp in graph.inputs
        ]
        results = ops.inplace_custom(
            "kda_chunk",
            device=gpu,
            values=values,
            out_types=[
                TensorType(
                    DType.float32,
                    [1, total_t, num_value_heads, vd],
                    device=gpu,
                )
            ],
        )
        graph.output(results[0])

    model = session.load(graph)
    gpu_device = model.input_devices[0]

    rng = np.random.default_rng(42)
    q_np = rng.standard_normal((1, total_t, num_key_heads, kd)).astype(
        np.float32
    )
    k_np = rng.standard_normal((1, total_t, num_key_heads, kd)).astype(
        np.float32
    )
    v_np = rng.standard_normal((1, total_t, num_value_heads, vd)).astype(
        np.float32
    )
    raw_gate_np = rng.standard_normal((1, total_t, num_value_heads, kd)).astype(
        np.float32
    )
    beta_logits_np = rng.standard_normal((1, total_t, num_value_heads)).astype(
        np.float32
    )
    a_log_np = (rng.standard_normal(num_value_heads) * 0.5).astype(np.float32)
    dt_bias_np = rng.standard_normal((num_value_heads, kd)).astype(np.float32)
    pool_initial_np = rng.standard_normal(
        (max_slots, num_value_heads, kd, vd)
    ).astype(np.float32)

    ref_out, ref_pool = _kda_recurrence_oracle(
        q_np,
        k_np,
        v_np,
        raw_gate_np,
        beta_logits_np,
        a_log_np,
        dt_bias_np,
        cu_seqlens_np,
        pool_initial_np,
        state_indices_np,
    )

    pool_buf = md.Buffer.from_numpy(pool_initial_np.copy()).to(gpu_device)
    outputs = model.execute(
        md.Buffer.from_numpy(q_np).to(gpu_device),
        md.Buffer.from_numpy(k_np).to(gpu_device),
        md.Buffer.from_numpy(v_np).to(gpu_device),
        md.Buffer.from_numpy(raw_gate_np).to(gpu_device),
        md.Buffer.from_numpy(beta_logits_np).to(gpu_device),
        md.Buffer.from_numpy(a_log_np).to(gpu_device),
        md.Buffer.from_numpy(dt_bias_np).to(gpu_device),
        md.Buffer.from_numpy(cu_seqlens_np).to(gpu_device),
        pool_buf,
        md.Buffer.from_numpy(state_indices_np).to(gpu_device),
    )

    out_np = torch.from_dlpack(outputs[0]).cpu().numpy()
    assert out_np.shape == (1, total_t, num_value_heads, vd)
    assert np.all(np.isfinite(out_np))
    _assert_matches_oracle(out_np, ref_out, "kda_chunk output")

    pool_after_np = torch.from_dlpack(pool_buf).cpu().numpy()
    for s in referenced_slots:
        _assert_matches_oracle(
            pool_after_np[s], ref_pool[s], f"state_pool slot {s}"
        )
    for s in untouched_slots:
        np.testing.assert_array_equal(
            pool_after_np[s],
            pool_initial_np[s],
            err_msg=f"state_pool slot {s} must be untouched",
        )


def _kda_chunk_amd_graph(
    name: str,
    *,
    heads: int,
    total_t: int,
    batch: int,
    pool_dims: list[int],
    head_dim: int = 128,
    k_total_t: int | None = None,
    gate_mode: str = "safe",
    beta_mode: str = "logits",
    state_layout: str = "V_FIRST",
    gate_pad: int | None = None,
) -> Graph:
    """Builds a graph that calls ``kda_chunk`` directly, past the wrapper.

    With ``gate_pad``, the op gets strided views instead of dense inputs:
    q, k and v slice one ``[1, T, 3, H, D]`` projection, the gate slices a
    ``[1, T, H, D + gate_pad]`` tensor and beta transposes a ``[1, H, T]``
    one, so every stride differs from the dense layout and from each other.
    """
    gpu = DeviceRef.GPU()
    d = head_dim
    k_t = total_t if k_total_t is None else k_total_t
    if gate_pad is None:
        activation_types = [
            TensorType(DType.bfloat16, [1, total_t, heads, d], device=gpu),
            TensorType(DType.bfloat16, [1, k_t, heads, d], device=gpu),
            TensorType(DType.bfloat16, [1, total_t, heads, d], device=gpu),
            TensorType(DType.float32, [1, total_t, heads, d], device=gpu),
            TensorType(DType.float32, [1, total_t, heads], device=gpu),
        ]
    else:
        activation_types = [
            TensorType(DType.bfloat16, [1, total_t, 3, heads, d], device=gpu),
            TensorType(
                DType.float32, [1, total_t, heads, d + gate_pad], device=gpu
            ),
            TensorType(DType.float32, [1, heads, total_t], device=gpu),
        ]
    with Graph(
        name,
        input_types=[
            *activation_types,
            TensorType(DType.float32, [heads], device=gpu),
            TensorType(DType.float32, [heads, d], device=gpu),
            TensorType(DType.int32, [batch + 1], device=gpu),
            BufferType(DType.float32, pool_dims, device=gpu),
            TensorType(DType.int32, [batch], device=gpu),
        ],
    ) as graph:
        values = [
            inp.buffer if isinstance(inp.type, BufferType) else inp.tensor
            for inp in graph.inputs
        ]
        if gate_pad is not None:
            qkv, gate, beta = (inp.tensor for inp in graph.inputs[:3])
            values = [
                qkv[:, :, 0],
                qkv[:, :, 1],
                qkv[:, :, 2],
                gate[:, :, :, :d],
                ops.transpose(beta, 1, 2),
                *values[3:],
            ]
        results = ops.inplace_custom(
            "kda_chunk",
            device=gpu,
            values=values,
            out_types=[
                TensorType(DType.bfloat16, [1, total_t, heads, d], device=gpu)
            ],
            parameters={
                "gate_mode": gate_mode,
                "beta_mode": beta_mode,
                "state_layout": state_layout,
                "use_computebound": False,
            },
        )
        graph.output(results[0])
    return graph


def _run_kda_chunk_amd_case(
    session: InferenceSession,
    *,
    state_layout: str,
    beta_mode: str,
    heads: int,
    seq_lens: list[int],
    capture: bool = False,
    gate_pad: int | None = None,
) -> None:
    """Checks one gfx950 ``kda_chunk`` call against the fp64 oracle.

    The sequences map to non-identity slots of a pool with one more slot than
    sequences and a nonzero initial state, and the gate (``0.5 * randn - 6``)
    decays slowly enough that the carried state matters across chunks. With
    ``capture``, the op is captured into a device graph and the graded output
    and pool come from a replay that starts from the initial pool again. With
    ``gate_pad``, the inputs reach the op as the strided views of
    :func:`_kda_chunk_amd_graph`.
    """
    kd = vd = 128
    batch = len(seq_lens)
    total_t = sum(seq_lens)
    max_slots = batch + 4
    referenced_slots = [batch + 1 - n for n in range(batch)]
    untouched_slots = [s for s in range(max_slots) if s not in referenced_slots]
    cu_seqlens_np = np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.int32)
    state_indices_np = np.asarray(referenced_slots, dtype=np.int32)
    k_first = state_layout == "K_FIRST"
    pool_dims = (
        [max_slots, heads, kd, vd] if k_first else [max_slots, heads, vd, kd]
    )

    model = session.load(
        _kda_chunk_amd_graph(
            f"kda_chunk_amd_{state_layout}_{beta_mode}_h{heads}_t{total_t}"
            + ("_capture" if capture else "")
            + ("" if gate_pad is None else f"_strided{gate_pad}"),
            heads=heads,
            total_t=total_t,
            batch=batch,
            pool_dims=pool_dims,
            beta_mode=beta_mode,
            state_layout=state_layout,
            gate_pad=gate_pad,
        )
    )
    gpu_device = model.input_devices[0]

    rng = np.random.default_rng(7)

    def bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.from_numpy(
            rng.standard_normal(shape).astype(np.float32)
        ).to(torch.bfloat16)

    q_t = bf16((1, total_t, heads, kd))
    k_t = bf16((1, total_t, heads, kd))
    v_t = bf16((1, total_t, heads, vd))
    raw_gate_np = (
        0.5 * rng.standard_normal((1, total_t, heads, kd)) - 6.0
    ).astype(np.float32)
    if beta_mode == "logits":
        beta_np = rng.standard_normal((1, total_t, heads)).astype(np.float32)
    else:
        beta_np = rng.uniform(0.1, 0.9, (1, total_t, heads)).astype(np.float32)
    a_log_np = (rng.standard_normal(heads) * 0.5).astype(np.float32)
    dt_bias_np = rng.standard_normal((heads, kd)).astype(np.float32)
    # Oracle pool is always K-first; the op's pool follows `state_layout`.
    pool_k_first_np = (
        0.5 * rng.standard_normal((max_slots, heads, kd, vd))
    ).astype(np.float32)
    pool_initial_np = (
        pool_k_first_np
        if k_first
        else np.ascontiguousarray(pool_k_first_np.transpose(0, 1, 3, 2))
    )

    ref_out, ref_pool = _kda_recurrence_oracle(
        q_t.float().numpy(),
        k_t.float().numpy(),
        v_t.float().numpy(),
        raw_gate_np,
        beta_np,
        a_log_np,
        dt_bias_np,
        cu_seqlens_np,
        pool_k_first_np,
        state_indices_np,
        gate_mode="safe",
        beta_mode=beta_mode,
    )

    pool_buf = md.Buffer.from_numpy(pool_initial_np.copy()).to(gpu_device)
    if gate_pad is None:
        activations = [
            md.Buffer.from_dlpack(q_t).to(gpu_device),
            md.Buffer.from_dlpack(k_t).to(gpu_device),
            md.Buffer.from_dlpack(v_t).to(gpu_device),
            md.Buffer.from_numpy(raw_gate_np).to(gpu_device),
            md.Buffer.from_numpy(beta_np).to(gpu_device),
        ]
    else:
        # NaN padding: a read of it would surface in the graded output.
        gate_padded = np.full(
            (1, total_t, heads, kd + gate_pad), np.nan, dtype=np.float32
        )
        gate_padded[..., :kd] = raw_gate_np
        activations = [
            md.Buffer.from_dlpack(
                torch.stack([q_t, k_t, v_t], dim=2).contiguous()
            ).to(gpu_device),
            md.Buffer.from_numpy(gate_padded).to(gpu_device),
            md.Buffer.from_numpy(
                np.ascontiguousarray(beta_np.transpose(0, 2, 1))
            ).to(gpu_device),
        ]
    inputs = [
        *activations,
        md.Buffer.from_numpy(a_log_np).to(gpu_device),
        md.Buffer.from_numpy(dt_bias_np).to(gpu_device),
        md.Buffer.from_numpy(cu_seqlens_np).to(gpu_device),
        pool_buf,
        md.Buffer.from_numpy(state_indices_np).to(gpu_device),
    ]
    if capture:
        graph_key = 1
        (out_buf,) = model.capture(graph_key, *inputs)
        pool_buf.inplace_copy_from(
            md.Buffer.from_numpy(pool_initial_np.copy()).to(gpu_device)
        )
        model.replay(graph_key, *inputs)
    else:
        (out_buf,) = model.execute(*inputs)

    tag = f"[{state_layout}/{beta_mode}/H={heads}/T={total_t}]"
    out = torch.from_dlpack(out_buf)
    assert out.dtype == torch.bfloat16
    out_np = out.cpu().float().numpy().astype(np.float64)
    assert out_np.shape == (1, total_t, heads, vd)
    assert np.all(np.isfinite(out_np))
    out_err = float(np.abs(out_np - ref_out).max())
    out_rel_l2 = _rel_rmse(out_np, ref_out)
    print(
        f"{tag} output: max_abs={out_err:.3e} rel_l2={out_rel_l2:.3e} "
        f"(|ref| max={np.abs(ref_out).max():.3e})"
    )
    np.testing.assert_allclose(
        out_np,
        ref_out,
        rtol=2e-2,
        atol=2e-2,
        err_msg="kda_chunk output diverges from the fp64 oracle",
    )
    assert out_rel_l2 <= 2e-2, f"output rel-L2 {out_rel_l2:.3e} exceeds 2e-2"

    pool_after_np = torch.from_dlpack(pool_buf).cpu().numpy()
    pool_after_k_first = (
        pool_after_np
        if k_first
        else np.ascontiguousarray(pool_after_np.transpose(0, 1, 3, 2))
    )
    # The pool starts at 0.5 * randn, five times the kernel suite's initial
    # state, so the bf16-intermediate tier's absolute error scales with it.
    for s in referenced_slots:
        got = pool_after_k_first[s].astype(np.float64)
        ref = ref_pool[s]
        state_rel_l2 = _rel_rmse(got, ref)
        print(
            f"{tag} state slot {s}: "
            f"max_abs={np.abs(got - ref).max():.3e} "
            f"rel_l2={state_rel_l2:.3e}"
        )
        np.testing.assert_allclose(
            got,
            ref,
            rtol=1e-2,
            atol=2e-2,
            err_msg=f"state_pool slot {s} diverges from the fp64 oracle",
        )
        assert state_rel_l2 <= 1e-2, (
            f"state slot {s} rel-L2 {state_rel_l2:.3e} exceeds 1e-2"
        )
    for s in untouched_slots:
        np.testing.assert_array_equal(
            pool_after_np[s],
            pool_initial_np[s],
            err_msg=f"state_pool slot {s} must be untouched",
        )


def _error_chain(exc: BaseException) -> str:
    """Joins an exception's messages with those of its causes."""
    parts = []
    cur: BaseException | None = exc
    while cur is not None:
        parts.append(str(cur))
        cur = cur.__cause__ or cur.__context__
    return "\n".join(parts)


# The AMD path is a narrower scope than the SM100 one: 128-wide heads with
# Hk == Hv, bf16 q/k/v, a bf16 or fp32 output, fp32 gates and state, and the
# bounded "safe" gate. Both pool layouts and both beta modes are covered.
@pytest.mark.skipif(
    not _is_gfx950_gpu(), reason="AMD kda_chunk path is gfx950-only"
)
@pytest.mark.parametrize("state_layout", ["V_FIRST", "K_FIRST"])
@pytest.mark.parametrize("beta_mode", ["logits", "probability"])
def test_kda_chunk_amd_output_and_slot_isolation(
    session: InferenceSession,
    state_layout: str,
    beta_mode: str,
) -> None:
    """kda_chunk on gfx950 via the graph op: fp64-oracle output and state.

    Lengths [300, 65, 1] cover a sequence spanning several 32-token chunks,
    a one-token ragged tail after full chunks, and a single-token sequence.
    """
    _run_kda_chunk_amd_case(
        session,
        state_layout=state_layout,
        beta_mode=beta_mode,
        heads=4,
        seq_lens=[300, 65, 1],
    )


@pytest.mark.skipif(
    not _is_gfx950_gpu(), reason="AMD kda_chunk path is gfx950-only"
)
@pytest.mark.parametrize(
    ("heads", "seq_lens"),
    [
        (8, [300, 65, 1]),
        (12, [300, 65, 1]),
        (4, [4096]),
        (4, [4096, 4096, 64]),
    ],
    ids=["h8", "h12", "h4_split", "h4_split_ragged"],
)
def test_kda_chunk_amd_shapes(
    session: InferenceSession, heads: int, seq_lens: list[int]
) -> None:
    """kda_chunk on gfx950 at the model's head counts and with a split walk.

    The group count follows the device's CU count, which the op does not
    report, so the kernel tests pin it with `force_groups`. On a 256-CU
    MI355X one 4096-token sequence at H = 4 takes 16 groups, so the group
    workspace, pass one and the scan all run inside the graph op, and
    [4096, 4096, 64] takes 10, which leaves nine of the 64-token sequence's
    groups empty. A 32-CU partition gives 4 and 1.
    """
    _run_kda_chunk_amd_case(
        session,
        state_layout="V_FIRST",
        beta_mode="logits",
        heads=heads,
        seq_lens=seq_lens,
    )


@pytest.mark.skipif(
    not _is_gfx950_gpu(), reason="AMD kda_chunk path is gfx950-only"
)
@pytest.mark.parametrize(
    "seq_lens", [[300, 65, 1], [4096]], ids=["one_group", "split"]
)
def test_kda_chunk_amd_graph_capture(
    session: InferenceSession, seq_lens: list[int]
) -> None:
    """kda_chunk on gfx950 captured into a device graph and replayed.

    The split case allocates the group workspace inside the captured op.
    """
    _run_kda_chunk_amd_case(
        session,
        state_layout="V_FIRST",
        beta_mode="logits",
        heads=4,
        seq_lens=seq_lens,
        capture=True,
    )


@pytest.mark.skipif(
    not _is_gfx950_gpu(), reason="AMD kda_chunk path is gfx950-only"
)
def test_kda_chunk_amd_k_first_flash_heads(session: InferenceSession) -> None:
    """kda_chunk on gfx950 at one GLM-5.3-Flash TP2 rank: K_FIRST, 32 heads."""
    _run_kda_chunk_amd_case(
        session,
        state_layout="K_FIRST",
        beta_mode="logits",
        heads=32,
        seq_lens=[300, 65, 1],
    )


_COND_HEADS = 4
_COND_HEAD_DIM = 128
_COND_SLOTS = 5


def _kda_prefill_cond_graph() -> Graph:
    """The GLM KDA layer's routing, as one graph over symbolic extents.

    Prefill (more tokens than sequences) takes bf16 ``kda_chunk`` and decode
    takes float32 ``kda_decode``; both mutate the same pool and return
    float32.
    """
    gpu = DeviceRef.GPU()
    f32 = DType.float32
    h, d = _COND_HEADS, _COND_HEAD_DIM
    act = TensorType(f32, ["total_tokens", h, d], device=gpu)
    with Graph(
        "kda_prefill_cond",
        input_types=[
            act,
            act,
            act,
            act,
            TensorType(f32, ["total_tokens", h], device=gpu),
            TensorType(f32, [h], device=gpu),
            TensorType(f32, [h, d], device=gpu),
            TensorType(DType.int32, ["batch_plus_one"], device=gpu),
            BufferType(f32, [_COND_SLOTS, h, d, d], device=gpu),
            TensorType(DType.int32, ["batch"], device=gpu),
        ],
    ) as graph:
        q, k, v, gate, beta, a_log, dt_bias, cu_seqlens = (
            inp.tensor for inp in graph.inputs[:8]
        )
        pool = graph.inputs[8].buffer
        state_indices = graph.inputs[9].tensor

        def recurrence(chunked: bool) -> TensorValue:
            op = kda_chunk if chunked else kda_decode
            io_dtype = DType.bfloat16 if chunked else f32
            out = op(
                q.cast(io_dtype),
                k.cast(io_dtype),
                v.cast(io_dtype),
                gate,
                beta,
                a_log,
                dt_bias,
                cu_seqlens,
                pool,
                state_indices,
                output_dtype=io_dtype,
                gate_mode="safe",
                beta_mode="logits",
                state_layout="K_FIRST",
            ).cast(f32)
            return ops.rebind(out, q.shape)

        total_tokens = ops.shape_to_tensor(q.shape)[0]
        batch = ops.shape_to_tensor(cu_seqlens.shape)[0] - 1
        graph.output(
            ops.cond(
                total_tokens > batch,
                [TensorType(f32, q.shape, gpu)],
                lambda: recurrence(chunked=True),
                lambda: recurrence(chunked=False),
            )[0]
        )
    return graph


@pytest.mark.skipif(
    not _is_gfx950_gpu(), reason="AMD kda_chunk path is gfx950-only"
)
def test_kda_chunk_amd_cond_graph_capture(session: InferenceSession) -> None:
    """The prefill/decode ``ops.cond`` captured per branch and replayed.

    Each branch is captured under its own key, then replayed twice from the
    initial pool. The second replay starts from the pool the first one left,
    so both must match two eager executions bit for bit. A chunk output is
    bf16-rounded and a decode output is not, which shows each capture recorded
    the branch its batch selects.
    """
    model = session.load(_kda_prefill_cond_graph())
    device = model.input_devices[0]
    h, d = _COND_HEADS, _COND_HEAD_DIM
    rng = np.random.default_rng(29)

    def normal(*shape: int, mean: float = 0.0) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.5 + mean).astype(np.float32)

    a_log = normal(h)
    dt_bias = normal(h, d)
    pool_initial = normal(_COND_SLOTS, h, d, d)
    state_indices = np.asarray([3, 1], dtype=np.int32)

    def inputs(seq_lens: list[int]) -> list[md.Buffer]:
        t = sum(seq_lens)
        arrays = [
            normal(t, h, d),
            normal(t, h, d),
            normal(t, h, d),
            normal(t, h, d, mean=-6.0),
            normal(t, h),
            a_log,
            dt_bias,
            np.concatenate([[0], np.cumsum(seq_lens)]).astype(np.int32),
            pool_initial.copy(),
            state_indices,
        ]
        return [md.Buffer.from_numpy(a).to(device) for a in arrays]

    def reset_pool(args: list[md.Buffer]) -> None:
        args[8].inplace_copy_from(
            md.Buffer.from_numpy(pool_initial.copy()).to(device)
        )

    def read(buf: md.Buffer) -> np.ndarray:
        return torch.from_dlpack(buf).cpu().numpy().copy()

    for graph_key, seq_lens, chunked in (
        (1, [300, 65], True),
        (2, [1, 1], False),
    ):
        args = inputs(seq_lens)
        eager = []
        for _ in range(2):
            (out,) = model.execute(*args)
            eager.append((read(out), read(args[8])))
        assert not np.array_equal(eager[1][1], pool_initial)
        rounded = (
            torch.from_numpy(eager[0][0]).to(torch.bfloat16).float().numpy()
        )
        assert np.array_equal(eager[0][0], rounded) == chunked

        reset_pool(args)
        (out_buf,) = model.capture(graph_key, *args)
        reset_pool(args)
        for replay, (want_out, want_pool) in enumerate(eager):
            model.replay(graph_key, *args)
            tag = f"chunked={chunked} replay {replay}"
            np.testing.assert_array_equal(read(out_buf), want_out, err_msg=tag)
            np.testing.assert_array_equal(read(args[8]), want_pool, err_msg=tag)


@pytest.mark.skipif(
    not _is_gfx950_gpu(), reason="AMD kda_chunk path is gfx950-only"
)
@pytest.mark.parametrize("seq_lens", [[300, 65, 1], [4096]])
def test_kda_chunk_amd_strided_views(
    session: InferenceSession, seq_lens: list[int]
) -> None:
    """kda_chunk on gfx950 fed q/k/v sliced from one fused projection, a
    sliced padded gate and a transposed beta.

    The graph compiler materializes these views before the custom op (the op
    sees dense strides), so this checks the graph-level composition; the
    non-dense strides themselves are covered by the padded cases in
    `test_kda_amd_prefill.mojo`, which also pad the output.
    """
    _run_kda_chunk_amd_case(
        session,
        state_layout="K_FIRST",
        beta_mode="logits",
        heads=3,
        seq_lens=seq_lens,
        gate_pad=8,
    )


@pytest.mark.compile_on_gpu(
    "asserts on the error its compile raises, which only compiling reproduces"
)
@pytest.mark.skipif(
    not _is_gfx950_gpu(), reason="AMD kda_chunk path is gfx950-only"
)
def test_kda_chunk_amd_rejects_unsupported(session: InferenceSession) -> None:
    """The AMD arm's compile-time and host-side guards fire."""
    t, h = 64, 2

    def pool(d: int) -> list[int]:
        return [2, h, d, d]

    with pytest.raises(RuntimeError) as exc_info:
        session.load(
            _kda_chunk_amd_graph(
                "kda_chunk_amd_original_gate",
                heads=h,
                total_t=t,
                batch=1,
                pool_dims=pool(128),
                gate_mode="original",
            )
        )
    assert "gate_mode 'safe' only" in _error_chain(exc_info.value)

    def zeros(model_dims: list[list[int]], d: int) -> list[md.Buffer]:
        dev = md.Accelerator()
        bufs = [
            md.Buffer.from_dlpack(torch.zeros(dims, dtype=torch.bfloat16)).to(
                dev
            )
            for dims in model_dims[:3]
        ]
        bufs += [
            md.Buffer.from_numpy(np.zeros(dims, dtype=np.float32)).to(dev)
            for dims in model_dims[3:7]
        ]
        bufs.append(
            md.Buffer.from_numpy(np.asarray([0, t], dtype=np.int32)).to(dev)
        )
        bufs.append(
            md.Buffer.from_numpy(np.zeros(pool(d), dtype=np.float32)).to(dev)
        )
        bufs.append(md.Buffer.from_numpy(np.zeros([1], dtype=np.int32)).to(dev))
        return bufs

    def dims(d: int, k_t: int = t) -> list[list[int]]:
        return [
            [1, t, h, d],
            [1, k_t, h, d],
            [1, t, h, d],
            [1, t, h, d],
            [1, t, h],
            [h],
            [h, d],
        ]

    narrow = session.load(
        _kda_chunk_amd_graph(
            "kda_chunk_amd_head_dim_64",
            heads=h,
            total_t=t,
            batch=1,
            pool_dims=pool(64),
            head_dim=64,
        )
    )
    with pytest.raises(ValueError) as narrow_info:
        narrow.execute(*zeros(dims(64), 64))
    assert "key_head_dim == value_head_dim" in _error_chain(narrow_info.value)

    short_k = session.load(
        _kda_chunk_amd_graph(
            "kda_chunk_amd_short_k",
            heads=h,
            total_t=t,
            batch=1,
            pool_dims=pool(128),
            k_total_t=t - 1,
        )
    )
    with pytest.raises(ValueError) as short_k_info:
        short_k.execute(*zeros(dims(128, t - 1), 128))
    assert "must match q's" in _error_chain(short_k_info.value)


@pytest.mark.skipif(
    not _is_gfx950_gpu(), reason="AMD kda_chunk path is gfx950-only"
)
def test_kda_chunk_wrapper_rejects_amd_unsupported() -> None:
    """On AMD the wrapper rejects what the AMD path does not implement."""
    assert kda_chunk_supports_head_dims(128, 128)
    assert not kda_chunk_supports_head_dims(32, 32)
    gpu = DeviceRef.GPU()
    t, h, d = 64, 2, 128
    with Graph(
        "kda_chunk_wrapper_amd",
        input_types=[
            TensorType(DType.bfloat16, [t, h, d], device=gpu),
            TensorType(DType.float32, [t, h, d], device=gpu),
            TensorType(DType.float32, [t, h], device=gpu),
            TensorType(DType.float32, [h], device=gpu),
            TensorType(DType.float32, [h, d], device=gpu),
            TensorType(DType.int32, [2], device=gpu),
            BufferType(DType.float32, [2, h, d, d], device=gpu),
            TensorType(DType.int32, [1], device=gpu),
            TensorType(DType.bfloat16, [t, h, d], device=gpu),
            TensorType(DType.bfloat16, [t, h, 64], device=gpu),
            TensorType(DType.bfloat16, [t, 2 * h, d], device=gpu),
            TensorType(DType.bfloat16, [t, h * d], device=gpu),
        ],
    ) as graph:
        qkv = graph.inputs[0].tensor
        raw_gate = graph.inputs[1].tensor
        beta_logits = graph.inputs[2].tensor
        a_log = graph.inputs[3].tensor
        dt_bias = graph.inputs[4].tensor
        cu_seqlens = graph.inputs[5].tensor
        pool = graph.inputs[6].buffer
        indices = graph.inputs[7].tensor
        args = (
            qkv,
            qkv,
            qkv,
            raw_gate,
            beta_logits,
            a_log,
            dt_bias,
            cu_seqlens,
            pool,
            indices,
        )

        with pytest.raises(ValueError, match="gate_mode='safe' only"):
            kda_chunk(*args, output_dtype=DType.bfloat16)
        with pytest.raises(ValueError, match="no compute-bound variant"):
            kda_chunk(
                *args,
                output_dtype=DType.bfloat16,
                gate_mode="safe",
                use_computebound=True,
            )
        with pytest.raises(ValueError, match="a bf16 or fp32 output"):
            kda_chunk(*args, output_dtype=DType.float16, gate_mode="safe")
        bf16_gate = graph.inputs[8].tensor
        with pytest.raises(ValueError, match=r"raw_gate DType\.bfloat16"):
            kda_chunk(
                qkv,
                qkv,
                qkv,
                bf16_gate,
                beta_logits,
                a_log,
                dt_bias,
                cu_seqlens,
                pool,
                indices,
                output_dtype=DType.bfloat16,
                gate_mode="safe",
            )
        # The wrapper's static shape checks, reached before the op's own.
        narrow = graph.inputs[9].tensor
        wide_v = graph.inputs[10].tensor
        flat = graph.inputs[11].tensor
        for q, v in ((narrow, narrow), (qkv, wide_v)):
            with pytest.raises(ValueError, match="num_key_heads == num_value"):
                kda_chunk(
                    q,
                    q,
                    v,
                    *args[3:],
                    output_dtype=DType.bfloat16,
                    gate_mode="safe",
                )
        with pytest.raises(ValueError, match="expected q to have rank 3"):
            kda_chunk(
                flat,
                qkv,
                qkv,
                *args[3:],
                output_dtype=DType.bfloat16,
                gate_mode="safe",
            )
        graph.output()


def test_kda_decode_wrapper_rejects_split_dtype_groups() -> None:
    """The wrapper's dtype check, which exists to beat the compiler to it.

    ``q/k/v`` bind one compile-time ``qkv_dtype`` and the gate tensors another,
    so a mixed group resolves no kernel; the graph-compiler diagnostic names a
    Mojo parameter instead of the tensor at fault.
    """
    gpu = DeviceRef.GPU()
    t, h, d, slots = 4, 2, 32, 2
    packed = TensorType(DType.float32, [t, h, d], device=gpu)
    with Graph(
        "kda_decode_wrapper_dtypes",
        input_types=[
            packed,
            packed,
            packed,
            TensorType(DType.float32, [t, h], device=gpu),
            TensorType(DType.float32, [h], device=gpu),
            TensorType(DType.float32, [h, d], device=gpu),
            TensorType(DType.int32, [2], device=gpu),
            BufferType(DType.float32, [slots, h, d, d], device=gpu),
            TensorType(DType.int32, [1], device=gpu),
        ],
    ) as graph:
        q = graph.inputs[0].tensor
        v = graph.inputs[1].tensor
        raw_gate = graph.inputs[2].tensor
        beta_logits = graph.inputs[3].tensor
        a_log = graph.inputs[4].tensor
        dt_bias = graph.inputs[5].tensor
        cu_seqlens = graph.inputs[6].tensor
        pool = graph.inputs[7].buffer
        indices = graph.inputs[8].tensor

        with pytest.raises(ValueError, match="q and k to have the same dtype"):
            kda_decode(
                q,
                q.cast(DType.bfloat16),
                v,
                raw_gate,
                beta_logits,
                a_log,
                dt_bias,
                cu_seqlens,
                pool,
                indices,
                output_dtype=DType.float32,
            )

        with pytest.raises(ValueError, match="beta_logits"):
            kda_decode(
                q,
                q,
                v,
                raw_gate,
                beta_logits.cast(DType.bfloat16),
                a_log,
                dt_bias,
                cu_seqlens,
                pool,
                indices,
                output_dtype=DType.float32,
            )

        with pytest.raises(ValueError, match="cu_seqlens to have dtype int32"):
            kda_decode(
                q,
                q,
                v,
                raw_gate,
                beta_logits,
                a_log,
                dt_bias,
                cu_seqlens.cast(DType.uint32),
                pool,
                indices,
                output_dtype=DType.float32,
            )

        graph.output()


def test_kda_wrapper_rejects_slots_too_large_for_32bit_strides() -> None:
    """One slot must fit the kernels' 32-bit strides.

    The pool is indexed at 64 bits, but a slot's extent is passed as a 32-bit
    stride, so a slot of 2**32 or more elements would wrap. Only the static
    head extents are checked; the slot count is a runtime dim.

    The dtypes are the ones the AMD ``kda_chunk`` contract accepts, so on
    gfx950 that contract passes and the shape check is what rejects the graph.
    """
    gpu = DeviceRef.GPU()
    t, h, kd, vd = 4, 2**18, 128, 128
    with Graph(
        "kda_wrapper_slot_size",
        input_types=[
            TensorType(DType.bfloat16, [t, h, kd], device=gpu),
            TensorType(DType.bfloat16, [t, h, vd], device=gpu),
            TensorType(DType.float32, [t, h, kd], device=gpu),
            TensorType(DType.float32, [t, h], device=gpu),
            TensorType(DType.float32, [h], device=gpu),
            TensorType(DType.float32, [h, kd], device=gpu),
            TensorType(DType.int32, [2], device=gpu),
            BufferType(DType.float32, ["slots", h, kd, vd], device=gpu),
            TensorType(DType.int32, [1], device=gpu),
        ],
    ) as graph:
        q = graph.inputs[0].tensor
        v = graph.inputs[1].tensor
        raw_gate = graph.inputs[2].tensor
        beta_logits = graph.inputs[3].tensor
        a_log = graph.inputs[4].tensor
        dt_bias = graph.inputs[5].tensor
        cu_seqlens = graph.inputs[6].tensor
        pool = graph.inputs[7].buffer
        indices = graph.inputs[8].tensor

        for op in (kda_decode, kda_chunk):
            with pytest.raises(ValueError, match="fewer than 2\\*\\*32"):
                op(
                    q,
                    q,
                    v,
                    raw_gate,
                    beta_logits,
                    a_log,
                    dt_bias,
                    cu_seqlens,
                    pool,
                    indices,
                    output_dtype=DType.bfloat16,
                    gate_mode="safe",
                )

        graph.output()


def test_kda_decode_wrapper_rejects_mismatched_shapes() -> None:
    """The wrapper's shape checks, which the kernel only has in debug builds.

    The kernel derives every ``k`` offset from ``q``'s head extents and scales
    it by ``k``'s own strides, so a narrower ``k`` reads across row boundaries
    instead of failing -- and its ``debug_assert`` guards compile out at the
    default assert level. These are build-time errors for that reason.
    """
    gpu = DeviceRef.GPU()
    t, h, kd, vd, slots = 4, 2, 32, 32, 2

    with Graph(
        "kda_decode_wrapper_shapes",
        input_types=[
            TensorType(DType.float32, [t, h, kd], device=gpu),
            TensorType(DType.float32, [t, h, kd - 1], device=gpu),
            TensorType(DType.float32, [t, h, vd], device=gpu),
            TensorType(DType.float32, [t, h, kd], device=gpu),
            TensorType(DType.float32, [t, h], device=gpu),
            TensorType(DType.float32, [h], device=gpu),
            TensorType(DType.float32, [h, kd], device=gpu),
            TensorType(DType.int32, [2], device=gpu),
            BufferType(DType.float32, [slots, h, kd, vd], device=gpu),
            TensorType(DType.int32, [1], device=gpu),
            TensorType(DType.float32, [t, h, kd, vd], device=gpu),
            BufferType(DType.float32, [slots, h, kd, vd + 1], device=gpu),
        ],
    ) as graph:
        q = graph.inputs[0].tensor
        narrow_k = graph.inputs[1].tensor
        v = graph.inputs[2].tensor
        raw_gate = graph.inputs[3].tensor
        beta_logits = graph.inputs[4].tensor
        a_log = graph.inputs[5].tensor
        dt_bias = graph.inputs[6].tensor
        cu_seqlens = graph.inputs[7].tensor
        pool = graph.inputs[8].buffer
        indices = graph.inputs[9].tensor
        rank4_q = graph.inputs[10].tensor
        wrong_pool = graph.inputs[11].buffer

        # The out-of-bounds read the kernel's debug_assert would have caught.
        with pytest.raises(ValueError, match="key-head width"):
            kda_decode(
                q,
                narrow_k,
                v,
                raw_gate,
                beta_logits,
                a_log,
                dt_bias,
                cu_seqlens,
                pool,
                indices,
                output_dtype=DType.float32,
            )

        with pytest.raises(ValueError, match="rank 3"):
            kda_decode(
                rank4_q,
                q,
                v,
                raw_gate,
                beta_logits,
                a_log,
                dt_bias,
                cu_seqlens,
                pool,
                indices,
                output_dtype=DType.float32,
            )

        # `cu_seqlens` is indexed as `batch_size + 1`, off `state_indices`.
        with pytest.raises(ValueError, match="one more entry"):
            kda_decode(
                q,
                q,
                v,
                raw_gate,
                beta_logits,
                a_log,
                dt_bias,
                indices,
                pool,
                indices,
                output_dtype=DType.float32,
            )

        # The pool's trailing axes are ordered by `state_layout`; a pool
        # whose extents disagree with (key_head_dim, value_head_dim) would
        # have the kernel index state it does not own.
        with pytest.raises(ValueError, match="trailing axes"):
            kda_decode(
                q,
                q,
                v,
                raw_gate,
                beta_logits,
                a_log,
                dt_bias,
                cu_seqlens,
                wrong_pool,
                indices,
                output_dtype=DType.float32,
            )

        graph.output()


# ---------------------------------------------------------------------------
# kda_verify_ring / kda_state_fold
# ---------------------------------------------------------------------------

_RING_LEN = 4
_RING_PADDING = 3
_RING_POISON = np.float32(-7.75e18)
_POOL_SLOTS = 6
_RING_ROWS = 5
_CONV_SLOTS = 6
_CONV_TAPS = 3
"""The conv pool's rows and window width, a kernel-size-4 conv."""


def _assert_reproduces(
    actual: np.ndarray, desired: np.ndarray, err_msg: str
) -> None:
    """Asserts ``actual`` reproduces ``desired``: bit for bit on NVIDIA.

    The verify, the fold and ``kda_decode`` are separate kernels, but on
    NVIDIA each spells every multiply-add of the token step as an explicit
    ``fma``, so its contraction cannot tell them apart. Elsewhere
    ``kda_decode`` keeps the compiler's arithmetic for speed, and MTP is
    NVIDIA-only, so they agree to rounding.
    """
    if accelerator_api() == "cuda":
        np.testing.assert_array_equal(actual, desired, err_msg=err_msg)
    else:
        np.testing.assert_allclose(
            actual, desired, rtol=1e-4, atol=1e-5, err_msg=err_msg
        )


def _pool_shape(kd: int, num_value_heads: int) -> list[int]:
    """The pool's shape, which the equal head widths make layout-independent."""
    return [_POOL_SLOTS, num_value_heads, kd, kd]


def _conv_dim(kd: int, num_value_heads: int) -> int:
    """The conv input's width: one q, k and v segment per value head."""
    return 3 * num_value_heads * kd


def _conv_shape(kd: int, num_value_heads: int) -> list[int]:
    """The conv pool's shape: windows ``_conv_dim`` wide, ``_CONV_TAPS``
    deep."""
    return [_CONV_SLOTS, _conv_dim(kd, num_value_heads), _CONV_TAPS]


def _expected_conv_pool(
    conv_init: np.ndarray,
    windows: np.ndarray,
    offsets: np.ndarray,
    lengths: list[int],
    accepted: list[int],
    conv_rows: np.ndarray,
) -> np.ndarray:
    """The conv windows the fold should place, one q, k and v segment wide.

    At an accepted length ``L`` (clamped to the request's rows), window
    slot ``j`` takes the captured input at position ``L - taps + j`` once
    that lies in the request's rows, and the pre-verify entry ``L + j``
    otherwise. The placement only copies, so this NumPy view of it is exact.
    """
    pool = conv_init.copy()
    taps = _CONV_TAPS
    for b, row in enumerate(conv_rows):
        kept = min(accepted[b], lengths[b])
        if kept <= 0:
            continue
        for j in range(taps):
            lookback = kept - taps + j
            if lookback >= 0:
                pool[row, :, j] = windows[offsets[b] + lookback]
            else:
                pool[row, :, j] = conv_init[row, :, kept + j]
    return pool


def _kda_graph_inputs(
    kd: int, num_key_heads: int, num_value_heads: int, batch: int
) -> list[TensorType | BufferType]:
    """The ``kda_decode`` operands up to the pool, over a symbolic token axis."""
    gpu = DeviceRef.GPU()
    f32 = DType.float32
    return [
        TensorType(f32, ["total_t", num_key_heads, kd], device=gpu),
        TensorType(f32, ["total_t", num_key_heads, kd], device=gpu),
        TensorType(f32, ["total_t", num_value_heads, kd], device=gpu),
        TensorType(f32, ["total_t", num_value_heads, kd], device=gpu),
        TensorType(f32, ["total_t", num_value_heads], device=gpu),
        TensorType(f32, [num_value_heads], device=gpu),
        TensorType(f32, [num_value_heads, kd], device=gpu),
        TensorType(DType.int32, [batch + 1], device=gpu),
    ]


def _decode_model(
    session: InferenceSession,
    kd: int,
    num_key_heads: int,
    num_value_heads: int,
    batch: int,
    state_layout: KdaStateLayout,
) -> Model:
    gpu = DeviceRef.GPU()
    with Graph(
        "kda_decode_reference",
        input_types=[
            *_kda_graph_inputs(kd, num_key_heads, num_value_heads, batch),
            BufferType(
                DType.float32,
                _pool_shape(kd, num_value_heads),
                device=gpu,
            ),
            TensorType(DType.int32, [batch], device=gpu),
        ],
    ) as graph:
        q, k, v, raw_gate, beta, a_log, dt_bias, cu_seqlens = (
            inp.tensor for inp in graph.inputs[:8]
        )
        pool = graph.inputs[8].buffer
        indices = graph.inputs[9].tensor
        graph.output(
            kda_decode(
                q,
                k,
                v,
                raw_gate,
                beta,
                a_log,
                dt_bias,
                cu_seqlens,
                pool,
                indices,
                output_dtype=DType.float32,
                state_layout=state_layout,
            )
        )
    return session.load(graph)


def _ring_model(
    session: InferenceSession,
    kd: int,
    num_key_heads: int,
    num_value_heads: int,
    batch: int,
    state_layout: KdaStateLayout,
    num_drafts: int,
    fold: bool,
    place_conv: bool = True,
) -> Model:
    """Builds the verify, then optionally the fold, over the same buffers.

    ``fold=False`` is the verify alone. Otherwise the fold also places the
    conv window, unless ``place_conv`` is false, which takes the no-conv arm
    a rollback that replays the conv itself uses. The conv operands stay
    graph inputs either way, so one caller feeds the same buffers to both.
    """
    gpu = DeviceRef.GPU()
    stride = kda_ring_record_elements(kd, kd) + _RING_PADDING
    conv_dim = _conv_dim(kd, num_value_heads)
    with Graph(
        "kda_verify_ring_and_fold",
        input_types=[
            *_kda_graph_inputs(kd, num_key_heads, num_value_heads, batch),
            BufferType(
                DType.float32,
                _pool_shape(kd, num_value_heads),
                device=gpu,
            ),
            TensorType(DType.int32, [batch], device=gpu),
            BufferType(
                DType.float32,
                [_RING_ROWS, num_value_heads, _RING_LEN, stride],
                device=gpu,
            ),
            TensorType(DType.int32, [batch], device=gpu),
            TensorType(DType.uint32, [batch], device=gpu),
            # The fold's conv operands: one captured window, the conv pool
            # and its rows.
            TensorType(DType.float32, ["total_t", conv_dim], device=gpu),
            TensorType(DType.uint32, [1, batch], device=gpu),
            BufferType(DType.float32, _conv_shape(kd, num_value_heads), gpu),
        ],
    ) as graph:
        q, k, v, raw_gate, beta, a_log, dt_bias, cu_seqlens = (
            inp.tensor for inp in graph.inputs[:8]
        )
        pool = graph.inputs[8].buffer
        indices = graph.inputs[9].tensor
        ring = graph.inputs[10].buffer
        ring_indices = graph.inputs[11].tensor
        accepted = graph.inputs[12].tensor
        window = graph.inputs[13].tensor
        conv_rows = graph.inputs[14].tensor
        conv_pool = graph.inputs[15].buffer
        verify_width = verify_width_operand(num_drafts)
        out = kda_verify_ring(
            q,
            k,
            v,
            raw_gate,
            beta,
            a_log,
            dt_bias,
            cu_seqlens,
            pool,
            indices,
            ring,
            ring_indices,
            verify_width,
            output_dtype=DType.float32,
            state_layout=state_layout,
        )
        if fold and place_conv:
            kda_state_fold(
                pool,
                ring,
                ops.unsqueeze(indices.cast(DType.uint32), 0),
                ops.unsqueeze(ring_indices.cast(DType.uint32), 0),
                accepted,
                cu_seqlens,
                verify_width,
                conv_pool=conv_pool,
                conv_row_ids=conv_rows,
                qkv_windows=[window],
                state_layout=state_layout,
            )
        elif fold:
            kda_state_fold(
                pool,
                ring,
                ops.unsqueeze(indices.cast(DType.uint32), 0),
                ops.unsqueeze(ring_indices.cast(DType.uint32), 0),
                accepted,
                cu_seqlens,
                verify_width,
                state_layout=state_layout,
            )
        graph.output(out)
    return session.load(graph)


@pytest.mark.skipif(accelerator_count() == 0, reason="Requires GPU")
@pytest.mark.parametrize("state_layout", ["K_FIRST", "V_FIRST"])
@pytest.mark.parametrize(
    ("kd", "num_key_heads", "num_value_heads"), [(32, 1, 2), (128, 2, 2)]
)
@pytest.mark.parametrize(
    ("num_drafts", "lengths", "accepted"),
    [
        # At width zero the op is `kda_decode` on the live pool, no ring.
        (0, [4, 2, 1], [0, 0, 0]),
        # Every window fits the ring; the fold lands each request's own count.
        (3, [4, 4, 4], [4, 1, 0]),
        # The second request is longer than the ring: it records nothing and
        # commits the pool itself, so the fold must skip its (full) count.
        (3, [4, 6, 2], [2, 6, 2]),
        # A one-token row without proposals folds its one record, and a
        # zero-length padding row folds nothing.
        (3, [4, 1, 0], [2, 1, 0]),
        # Counts past a row's length, which the fold clamps to it rather than
        # folding ring slots this verify never wrote. The kernel's
        # `debug_assert` would reject them, but the graph compiles kernels
        # without that assert level.
        (3, [4, 1, 0], [4, 3, 2]),
    ],
)
def test_kda_verify_ring_and_fold_match_decode(
    session: InferenceSession,
    kd: int,
    num_key_heads: int,
    num_value_heads: int,
    state_layout: KdaStateLayout,
    num_drafts: int,
    lengths: list[int],
    accepted: list[int],
) -> None:
    """Verify + fold land the state and readout ``kda_decode`` would.

    The reference is ``kda_decode`` on a host-sliced batch holding each
    request's accepted tokens, from a copy of the same pool. On NVIDIA the
    comparison is bit-exact: the verify shares ``kda_decode``'s arithmetic and
    the fold replays its update with the same operands.
    """
    batch = len(lengths)
    total = sum(lengths)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    state_indices = np.array([4, 1, 3], dtype=np.int32)
    ring_indices = np.array([2, 0, 3], dtype=np.int32)
    stride = kda_ring_record_elements(kd, kd) + _RING_PADDING

    rng = np.random.default_rng(7)

    def tensors(n: int) -> list[np.ndarray]:
        return [
            rng.standard_normal((n, num_key_heads, kd)).astype(np.float32),
            rng.standard_normal((n, num_key_heads, kd)).astype(np.float32),
            rng.standard_normal((n, num_value_heads, kd)).astype(np.float32),
            rng.standard_normal((n, num_value_heads, kd)).astype(np.float32),
            rng.standard_normal((n, num_value_heads)).astype(np.float32),
        ]

    q, k, v, raw_gate, beta = tensors(total)
    a_log = (rng.standard_normal(num_value_heads) * 0.5).astype(np.float32)
    dt_bias = rng.standard_normal((num_value_heads, kd)).astype(np.float32)
    pool_init = (
        rng.standard_normal(_pool_shape(kd, num_value_heads)) * 0.3
    ).astype(np.float32)

    ring_model = _ring_model(
        session,
        kd,
        num_key_heads,
        num_value_heads,
        batch,
        state_layout,
        num_drafts,
        fold=True,
    )
    decode_model = _decode_model(
        session, kd, num_key_heads, num_value_heads, batch, state_layout
    )
    device = ring_model.input_devices[0]

    def buf(array: np.ndarray) -> md.Buffer:
        return md.Buffer.from_numpy(np.ascontiguousarray(array)).to(device)

    def decode(
        token_idx: np.ndarray, cu: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        pool = buf(pool_init.copy())
        out = decode_model.execute(
            buf(q[token_idx]),
            buf(k[token_idx]),
            buf(v[token_idx]),
            buf(raw_gate[token_idx]),
            buf(beta[token_idx]),
            buf(a_log),
            buf(dt_bias),
            buf(cu),
            pool,
            buf(state_indices),
        )
        return (
            torch.from_dlpack(out[0]).cpu().numpy(),
            torch.from_dlpack(pool).cpu().numpy(),
        )

    full_out, full_pool = decode(np.arange(total), offsets)

    kept = [
        n if n > _RING_LEN else min(a, n)
        for n, a in zip(lengths, accepted, strict=True)
    ]
    if num_drafts == 0:
        kept = list(lengths)
    kept_idx = np.concatenate(
        [np.arange(offsets[b], offsets[b] + kept[b]) for b in range(batch)]
    )
    kept_cu = np.concatenate([[0], np.cumsum(kept)]).astype(np.int32)
    _, expected_pool = decode(kept_idx, kept_cu)

    pool = buf(pool_init.copy())
    ring = buf(
        np.full(
            (_RING_ROWS, num_value_heads, _RING_LEN, stride),
            _RING_POISON,
            dtype=np.float32,
        )
    )
    conv_dim = _conv_dim(kd, num_value_heads)
    window = rng.standard_normal((total, conv_dim)).astype(np.float32)
    conv_rows = np.array([2, 0, 3], dtype=np.uint32)
    conv_init = (
        rng.standard_normal(_conv_shape(kd, num_value_heads)) * 0.4
    ).astype(np.float32)
    conv_pool = buf(conv_init.copy())
    out = ring_model.execute(
        buf(q),
        buf(k),
        buf(v),
        buf(raw_gate),
        buf(beta),
        buf(a_log),
        buf(dt_bias),
        buf(offsets),
        pool,
        buf(state_indices),
        ring,
        buf(ring_indices),
        buf(np.array(accepted, dtype=np.uint32)),
        buf(window),
        buf(conv_rows.reshape(1, -1)),
        conv_pool,
    )
    _assert_reproduces(
        torch.from_dlpack(out[0]).cpu().numpy(),
        full_out,
        "kda_verify_ring readout differs from kda_decode",
    )
    _assert_reproduces(
        torch.from_dlpack(pool).cpu().numpy(),
        expected_pool,
        "the folded pool differs from kda_decode over the accepted tokens",
    )
    # The conv window placement is a copy, so it is exact whatever the target.
    expected_conv = (
        conv_init
        if num_drafts == 0
        else _expected_conv_pool(
            conv_init, window, offsets, lengths, accepted, conv_rows
        )
    )
    np.testing.assert_array_equal(
        torch.from_dlpack(conv_pool).cpu().numpy(),
        expected_conv,
        err_msg="the placed conv windows differ from the per-layer replay",
    )
    ring_after = torch.from_dlpack(ring).cpu().numpy()
    if num_drafts == 0:
        assert np.all(ring_after == _RING_POISON), (
            "K == 0 must not write the ring"
        )
    else:
        record = kda_ring_record_elements(kd, kd)
        for b in range(batch):
            row = ring_after[ring_indices[b]]
            if lengths[b] > _RING_LEN:
                assert np.all(row == _RING_POISON), "a long request recorded"
            else:
                assert not np.any(
                    row[:, : lengths[b], :record] == _RING_POISON
                ), "a record was left unwritten"
        assert np.all(ring_after[1] == _RING_POISON), (
            "an unowned ring row moved"
        )
    assert full_pool.shape == expected_pool.shape


@pytest.mark.skipif(accelerator_count() == 0, reason="Requires GPU")
def test_kda_state_fold_without_conv_folds_the_same_pool(
    session: InferenceSession,
) -> None:
    """A fold given no conv operands lands the pool the conv fold lands.

    Kimi K3's rollback replays the conv itself and folds without the window
    placement, which is a separate op. Its fold must be the same fold, so
    both arms run over equal pools from one batch of inputs, and the no-conv
    arm must leave the conv pool where it found it.
    """
    kd, num_key_heads, num_value_heads = 32, 1, 2
    state_layout: KdaStateLayout = "K_FIRST"
    num_drafts = 3
    lengths = [4, 3]
    accepted = [3, 0]
    batch = len(lengths)
    total = sum(lengths)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    rng = np.random.default_rng(11)
    stride = kda_ring_record_elements(kd, kd) + _RING_PADDING
    models = [
        _ring_model(
            session,
            kd,
            num_key_heads,
            num_value_heads,
            batch,
            state_layout,
            num_drafts,
            fold=True,
            place_conv=place_conv,
        )
        for place_conv in (True, False)
    ]
    device = models[0].input_devices[0]

    def buf(array: np.ndarray) -> md.Buffer:
        return md.Buffer.from_numpy(np.ascontiguousarray(array)).to(device)

    pool_init = (
        rng.standard_normal(_pool_shape(kd, num_value_heads)) * 0.3
    ).astype(np.float32)
    conv_init = (
        rng.standard_normal(_conv_shape(kd, num_value_heads)) * 0.4
    ).astype(np.float32)
    conv_rows = np.array([2, 0], dtype=np.uint32)
    # One batch of inputs for both arms: the folds differ only in whether they
    # place the window, so anything else that differed would hide a divergence.
    operands = [
        rng.standard_normal((total, num_key_heads, kd)).astype(np.float32),
        rng.standard_normal((total, num_key_heads, kd)).astype(np.float32),
        rng.standard_normal((total, num_value_heads, kd)).astype(np.float32),
        rng.standard_normal((total, num_value_heads, kd)).astype(np.float32),
        rng.standard_normal((total, num_value_heads)).astype(np.float32),
        (rng.standard_normal(num_value_heads) * 0.5).astype(np.float32),
        rng.standard_normal((num_value_heads, kd)).astype(np.float32),
        offsets,
    ]
    ring_init = np.full(
        (_RING_ROWS, num_value_heads, _RING_LEN, stride),
        _RING_POISON,
        dtype=np.float32,
    )
    window = rng.standard_normal(
        (total, _conv_dim(kd, num_value_heads))
    ).astype(np.float32)
    state_indices = np.array([4, 1], dtype=np.int32)
    ring_indices = np.array([2, 0], dtype=np.int32)
    pooled = []
    for model, place_conv in zip(models, (True, False), strict=True):
        pool = buf(pool_init.copy())
        conv_pool = buf(conv_init.copy())
        model.execute(
            *[buf(operand) for operand in operands],
            pool,
            buf(state_indices),
            buf(ring_init.copy()),
            buf(ring_indices),
            buf(np.array(accepted, dtype=np.uint32)),
            buf(window),
            buf(conv_rows.reshape(1, -1)),
            conv_pool,
        )
        pooled.append(torch.from_dlpack(pool).cpu().numpy())
        # Request 1 accepted nothing, so neither arm may write its pool row.
        np.testing.assert_array_equal(
            pooled[-1][state_indices[1]],
            pool_init[state_indices[1]],
            err_msg="a fold of zero accepted records wrote the pool",
        )
        conv_after = torch.from_dlpack(conv_pool).cpu().numpy()
        if place_conv:
            assert not np.array_equal(
                conv_after[conv_rows[0]], conv_init[conv_rows[0]]
            ), "the conv fold placed no window"
            np.testing.assert_array_equal(
                conv_after[conv_rows[1]],
                conv_init[conv_rows[1]],
                err_msg="a fold of zero accepted records placed a window",
            )
        else:
            np.testing.assert_array_equal(
                conv_after,
                conv_init,
                err_msg="a fold given no conv operands placed a window",
            )
    # The second request accepted nothing, so its row must be skipped and the
    # first request's records must still land.
    assert not np.array_equal(pooled[1], pool_init), (
        "the fold skipped both rows"
    )
    _assert_reproduces(
        pooled[1],
        pooled[0],
        "the fold without the conv placement differs from the conv fold",
    )


@pytest.mark.skipif(accelerator_count() == 0, reason="Requires GPU")
def test_kda_verify_ring_leaves_the_live_pool_alone(
    session: InferenceSession,
) -> None:
    """Without the fold, a verify of ring-sized windows never writes the pool."""
    kd, num_key_heads, num_value_heads = 32, 1, 2
    state_layout: KdaStateLayout = "K_FIRST"
    lengths = [4, 3]
    batch = len(lengths)
    total = sum(lengths)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    rng = np.random.default_rng(3)
    stride = kda_ring_record_elements(kd, kd) + _RING_PADDING
    model = _ring_model(
        session,
        kd,
        num_key_heads,
        num_value_heads,
        batch,
        state_layout,
        3,
        fold=False,
    )
    device = model.input_devices[0]

    def buf(array: np.ndarray) -> md.Buffer:
        return md.Buffer.from_numpy(np.ascontiguousarray(array)).to(device)

    pool_init = rng.standard_normal(_pool_shape(kd, num_value_heads)).astype(
        np.float32
    )
    pool = buf(pool_init.copy())
    conv_dim = _conv_dim(kd, num_value_heads)
    window = buf(rng.standard_normal((total, conv_dim)).astype(np.float32))
    conv_rows = np.array([5, 0], dtype=np.uint32)
    conv_init = (
        rng.standard_normal(_conv_shape(kd, num_value_heads)) * 0.4
    ).astype(np.float32)
    conv_pool = buf(conv_init.copy())
    model.execute(
        buf(rng.standard_normal((total, num_key_heads, kd)).astype(np.float32)),
        buf(rng.standard_normal((total, num_key_heads, kd)).astype(np.float32)),
        buf(
            rng.standard_normal((total, num_value_heads, kd)).astype(np.float32)
        ),
        buf(
            rng.standard_normal((total, num_value_heads, kd)).astype(np.float32)
        ),
        buf(rng.standard_normal((total, num_value_heads)).astype(np.float32)),
        buf(np.zeros(num_value_heads, dtype=np.float32)),
        buf(np.zeros((num_value_heads, kd), dtype=np.float32)),
        buf(offsets),
        pool,
        buf(np.array([4, 1], dtype=np.int32)),
        buf(
            np.full(
                (_RING_ROWS, num_value_heads, _RING_LEN, stride),
                _RING_POISON,
                dtype=np.float32,
            )
        ),
        buf(np.array([2, 0], dtype=np.int32)),
        buf(np.array([3, 3], dtype=np.uint32)),
        window,
        buf(conv_rows.reshape(1, -1)),
        conv_pool,
    )
    np.testing.assert_array_equal(
        torch.from_dlpack(pool).cpu().numpy(), pool_init
    )
    # Without the fold nothing writes the conv pool either.
    np.testing.assert_array_equal(
        torch.from_dlpack(conv_pool).cpu().numpy(), conv_init
    )


# ---------------------------------------------------------------------------
# kda_verify_ring over a mixed verify (chunk_long_rows, gfx950)
# ---------------------------------------------------------------------------

_MIXED_HEADS = 2
_MIXED_DRAFTS = 7
_MIXED_RING_LEN = _MIXED_DRAFTS + 1


def _mixed_ring_graph(
    batch: int, slots: int, qkv_dtype: DType = DType.bfloat16
) -> Graph:
    """``kda_verify_ring`` with ``chunk_long_rows`` over ``qkv_dtype`` q/k/v."""
    gpu = DeviceRef.GPU()
    kd = 128
    h = _MIXED_HEADS
    stride = kda_ring_record_elements(kd, kd) + _RING_PADDING
    with Graph(
        "kda_verify_ring_mixed",
        input_types=[
            TensorType(qkv_dtype, ["total_t", h, kd], device=gpu),
            TensorType(qkv_dtype, ["total_t", h, kd], device=gpu),
            TensorType(qkv_dtype, ["total_t", h, kd], device=gpu),
            TensorType(DType.float32, ["total_t", h, kd], device=gpu),
            TensorType(DType.float32, ["total_t", h], device=gpu),
            TensorType(DType.float32, [h], device=gpu),
            TensorType(DType.float32, [h, kd], device=gpu),
            TensorType(DType.int32, [batch + 1], device=gpu),
            BufferType(DType.float32, [slots, h, kd, kd], device=gpu),
            TensorType(DType.int32, [batch], device=gpu),
            BufferType(
                DType.float32,
                [batch, h, _MIXED_RING_LEN, stride],
                device=gpu,
            ),
            TensorType(DType.int32, [batch], device=gpu),
        ],
    ) as graph:
        q, k, v, raw_gate, beta, a_log, dt_bias, cu = (
            inp.tensor for inp in graph.inputs[:8]
        )
        graph.output(
            kda_verify_ring(
                q,
                k,
                v,
                raw_gate,
                beta,
                a_log,
                dt_bias,
                cu,
                graph.inputs[8].buffer,
                graph.inputs[9].tensor,
                graph.inputs[10].buffer,
                graph.inputs[11].tensor,
                verify_width_operand(_MIXED_DRAFTS),
                output_dtype=DType.float32,
                gate_mode="safe",
                chunk_long_rows=True,
            )
        )
    return graph


def _assert_long_rows_route_each_row(
    real: list[int],
    cu: np.ndarray,
    state_idx: np.ndarray,
    slots: int,
    pool0: np.ndarray,
    pool_after: np.ndarray,
    ring0: np.ndarray,
    ring_after: np.ndarray,
    out: np.ndarray,
) -> None:
    """Asserts each row took its route, and left the other buffer alone.

    A prompt row commits its pool slot, records nothing and zeroes its drafts;
    a ring row records and leaves the pool. Slots no row names are untouched.
    """
    prompt_rows = [b for b in range(len(real)) if real[b] > 1]
    for b in range(len(real)):
        s = state_idx[b]
        if b in prompt_rows:
            np.testing.assert_array_equal(
                ring_after[b], ring0[b], err_msg=f"prompt row {b} recorded"
            )
            assert not np.array_equal(pool_after[s], pool0[s]), (
                f"prompt row {b} committed nothing"
            )
            np.testing.assert_array_equal(
                out[cu[b] + real[b] : cu[b + 1]],
                0.0,
                err_msg=f"prompt row {b}'s drafts",
            )
        else:
            assert not np.array_equal(ring_after[b], ring0[b]), (
                f"ring row {b} recorded nothing"
            )
            np.testing.assert_array_equal(
                pool_after[s], pool0[s], err_msg=f"ring row {b} committed"
            )
    for s in range(slots):
        if s not in state_idx:
            np.testing.assert_array_equal(pool_after[s], pool0[s])


@pytest.mark.skipif(
    not _is_gfx950_gpu(), reason="a mixed verify's prompt rows are gfx950-only"
)
def test_kda_verify_ring_mixed_routes_each_row(
    session: InferenceSession,
) -> None:
    """A mixed verify routes each row to its path, and leaves the rest alone.

    The numerics of both paths are graded by the kernel tests
    (`test_kda_amd_chunk_rows.mojo`, `test_kda_spec_ring.mojo`); this checks
    the op's wiring. Decode rows record into the ring and leave the pool;
    prompt rows commit the pool, record nothing and zero their drafts'
    outputs; slots no row names are untouched.
    """
    kd = 128
    h = _MIXED_HEADS
    window = _MIXED_DRAFTS + 1
    real = [0, 50, 0, 70]
    lens = [window if r == 0 else r + _MIXED_DRAFTS for r in real]
    batch = len(lens)
    total_t = sum(lens)
    slots = batch + 2
    cu = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    state_idx = np.array([4, 1, 5, 2], dtype=np.int32)

    rng = np.random.default_rng(20261106)
    q_t, k_t, v_t = (
        torch.from_numpy(
            rng.standard_normal((total_t, h, kd)).astype(np.float32)
        ).to(torch.bfloat16)
        for _ in range(3)
    )
    pool0 = (0.5 * rng.standard_normal((slots, h, kd, kd))).astype(np.float32)
    stride = kda_ring_record_elements(kd, kd) + _RING_PADDING
    ring0 = np.full(
        (batch, h, _MIXED_RING_LEN, stride), _RING_POISON, dtype=np.float32
    )

    model = session.load(_mixed_ring_graph(batch, slots))
    dev = model.input_devices[0]
    pool = md.Buffer.from_numpy(pool0.copy()).to(dev)
    ring = md.Buffer.from_numpy(ring0.copy()).to(dev)
    (out_buf,) = model.execute(
        md.Buffer.from_dlpack(q_t).to(dev),
        md.Buffer.from_dlpack(k_t).to(dev),
        md.Buffer.from_dlpack(v_t).to(dev),
        md.Buffer.from_numpy(
            (0.5 * rng.standard_normal((total_t, h, kd)) - 6.0).astype(
                np.float32
            )
        ).to(dev),
        md.Buffer.from_numpy(
            rng.standard_normal((total_t, h)).astype(np.float32)
        ).to(dev),
        md.Buffer.from_numpy(np.zeros(h, dtype=np.float32)).to(dev),
        md.Buffer.from_numpy(np.zeros((h, kd), dtype=np.float32)).to(dev),
        md.Buffer.from_numpy(cu).to(dev),
        pool,
        md.Buffer.from_numpy(state_idx).to(dev),
        ring,
        md.Buffer.from_numpy(np.arange(batch, dtype=np.int32)).to(dev),
    )
    out = torch.from_dlpack(out_buf).cpu().numpy()
    pool_after = torch.from_dlpack(pool).cpu().numpy()
    ring_after = torch.from_dlpack(ring).cpu().numpy()

    assert np.all(np.isfinite(out))
    _assert_long_rows_route_each_row(
        real,
        cu,
        state_idx,
        slots,
        pool0,
        pool_after,
        ring0,
        ring_after,
        out,
    )


# kda_verify_ring's float32 long rows against kda_chunk (gfx950).


@pytest.mark.skipif(
    not _is_gfx950_gpu(), reason="a mixed verify's prompt rows are gfx950-only"
)
def test_kda_verify_ring_float32_long_rows_route_each_row(
    session: InferenceSession,
) -> None:
    """Float32 q/k/v reach the gfx950 chunk pipeline, and each row its path.

    The pipeline's numerics at both operand dtypes are the kernel test's
    (``test_kda_amd_chunk_rows.mojo``); this checks the graph compiler takes
    the float32 operand and that each row lands where its route says. The op
    routes on length: row 0 fits the window, so it records into the ring and
    leaves the pool. Row 1 is one token past the window and row 2 crosses a
    64-token chunk; both are prompt rows, which commit their pool slots,
    record nothing and zero their drafts.
    """
    kd = 128
    h = _MIXED_HEADS
    K = _MIXED_DRAFTS
    window = K + 1
    real = [0, 2, 70]
    lens = [window if r == 0 else r + K for r in real]
    batch = len(lens)
    total_t = sum(lens)
    slots = batch + 2
    cu = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    state_idx = np.array([3, 2, 1], dtype=np.int32)
    stride = kda_ring_record_elements(kd, kd) + _RING_PADDING

    rng = np.random.default_rng(20261216)
    q_np = rng.standard_normal((total_t, h, kd)).astype(np.float32)
    k_np = rng.standard_normal((total_t, h, kd)).astype(np.float32)
    v_np = rng.standard_normal((total_t, h, kd)).astype(np.float32)
    gate_np = (0.5 * rng.standard_normal((total_t, h, kd)) - 6.0).astype(
        np.float32
    )
    beta_np = rng.standard_normal((total_t, h)).astype(np.float32)
    a_log_np = (rng.standard_normal(h) * 0.5).astype(np.float32)
    dt_bias_np = rng.standard_normal((h, kd)).astype(np.float32)
    pool0 = (0.5 * rng.standard_normal((slots, h, kd, kd))).astype(np.float32)
    ring0 = np.full((batch, h, window, stride), _RING_POISON, dtype=np.float32)

    model = session.load(_mixed_ring_graph(batch, slots, DType.float32))
    dev = model.input_devices[0]

    def put(value: np.ndarray) -> md.Buffer:
        return md.Buffer.from_numpy(np.ascontiguousarray(value)).to(dev)

    pool = put(pool0.copy())
    ring = put(ring0)
    (out_buf,) = model.execute(
        put(q_np),
        put(k_np),
        put(v_np),
        put(gate_np),
        put(beta_np),
        put(a_log_np),
        put(dt_bias_np),
        put(cu),
        pool,
        put(state_idx),
        ring,
        put(np.arange(batch, dtype=np.int32)),
    )
    out = torch.from_dlpack(out_buf).cpu().numpy()
    pool_after = torch.from_dlpack(pool).cpu().numpy()
    ring_after = torch.from_dlpack(ring).cpu().numpy()

    assert np.all(np.isfinite(out))
    _assert_long_rows_route_each_row(
        real,
        cu,
        state_idx,
        slots,
        pool0,
        pool_after,
        ring0,
        ring_after,
        out,
    )


@pytest.mark.skipif(
    not _is_gfx950_gpu(), reason="a mixed verify's prompt rows are gfx950-only"
)
def test_kda_verify_ring_float32_long_rows_cross_the_segment_split(
    session: InferenceSession,
) -> None:
    """A float32 prompt past the split threshold tracks the prefill.

    The mixed step's table carries its decode row as an empty sequence, so the
    launch averages 2063 tokens over two sequences and walks the prompt row as
    one segment, where a standalone prefill's 2048 over one sequence split
    into eight. The state accumulates in a different order, so the readout and
    committed state compare at the prefill route's tolerance.
    """
    kd = 128
    h = _MIXED_HEADS
    K = _MIXED_DRAFTS
    window = K + 1
    real = [0, 2048]
    lens = [window, real[1] + K]
    batch = len(lens)
    total_t = sum(lens)
    slots = batch + 1
    cu = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    state_idx = np.array([2, 0], dtype=np.int32)

    rng = np.random.default_rng(20261217)
    q_np = rng.standard_normal((total_t, h, kd)).astype(np.float32)
    k_np = rng.standard_normal((total_t, h, kd)).astype(np.float32)
    v_np = rng.standard_normal((total_t, h, kd)).astype(np.float32)
    gate_np = (0.5 * rng.standard_normal((total_t, h, kd)) - 6.0).astype(
        np.float32
    )
    beta_np = rng.standard_normal((total_t, h)).astype(np.float32)
    a_log_np = (rng.standard_normal(h) * 0.5).astype(np.float32)
    dt_bias_np = rng.standard_normal((h, kd)).astype(np.float32)
    pool0 = (0.5 * rng.standard_normal((slots, h, kd, kd))).astype(np.float32)
    ring0 = np.full(
        (batch, h, window, kda_ring_record_elements(kd, kd) + _RING_PADDING),
        _RING_POISON,
        dtype=np.float32,
    )

    model = session.load(_mixed_ring_graph(batch, slots, DType.float32))
    # The prefill step runs the prompt row alone: one sequence, eight segments.
    p = 1
    oracle_model = session.load(
        _kda_chunk_amd_graph(
            "kda_chunk_f32_split",
            heads=h,
            total_t=real[p],
            batch=1,
            pool_dims=[slots, h, kd, kd],
            state_layout="K_FIRST",
        )
    )
    dev = model.input_devices[0]

    def put(value: np.ndarray) -> md.Buffer:
        return md.Buffer.from_numpy(np.ascontiguousarray(value)).to(dev)

    def bf16_1(value: np.ndarray) -> md.Buffer:
        return md.Buffer.from_dlpack(
            torch.from_numpy(np.ascontiguousarray(value))
            .to(torch.bfloat16)
            .unsqueeze(0)
        ).to(dev)

    pool = put(pool0.copy())
    ring = put(ring0)
    (out_buf,) = model.execute(
        put(q_np),
        put(k_np),
        put(v_np),
        put(gate_np),
        put(beta_np),
        put(a_log_np),
        put(dt_bias_np),
        put(cu),
        pool,
        put(state_idx),
        ring,
        put(np.arange(batch, dtype=np.int32)),
    )
    out = torch.from_dlpack(out_buf).cpu().numpy()
    pool_after = torch.from_dlpack(pool).cpu().numpy()
    ring_after = torch.from_dlpack(ring).cpu().numpy()

    assert np.all(np.isfinite(out))
    _assert_long_rows_route_each_row(
        real,
        cu,
        state_idx,
        slots,
        pool0,
        pool_after,
        ring0,
        ring_after,
        out,
    )

    gathered = np.arange(cu[p], cu[p] + real[p])
    oracle_pool = put(pool0.copy())
    (oracle_buf,) = oracle_model.execute(
        bf16_1(q_np[gathered]),
        bf16_1(k_np[gathered]),
        bf16_1(v_np[gathered]),
        put(gate_np[gathered].reshape(1, -1, h, kd)),
        put(beta_np[gathered].reshape(1, -1, h)),
        put(a_log_np),
        put(dt_bias_np),
        put(np.array([0, real[p]], dtype=np.int32)),
        oracle_pool,
        put(state_idx[p : p + 1]),
    )
    oracle_out = torch.from_dlpack(oracle_buf).cpu().float().numpy().squeeze(0)
    oracle_pool_after = torch.from_dlpack(oracle_pool).cpu().numpy()
    _assert_matches_oracle(
        out[cu[p] : cu[p] + real[p]], oracle_out, "the prompt row's readout"
    )
    _assert_matches_oracle(
        pool_after[state_idx[p]],
        oracle_pool_after[state_idx[p]],
        "the prompt row's committed state",
    )
