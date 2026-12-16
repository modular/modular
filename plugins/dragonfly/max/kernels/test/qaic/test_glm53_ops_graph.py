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
"""The GLM-5.3-Flash QAIC kernels through their graph registrations.

The per-kernel Mojo tests (`test_glm53_*.mojo`) launch each kernel directly at
T = 1, 64 and 2048. This test builds each op the way the pipeline will, with
`ops.custom` / `ops.inplace_custom` over the QAIC kernel sources, on one SoC,
and checks it against the same numpy goldens at T = 1 and 64 (and the ragged
batch for the two KDA ops, decode batches 1 and 8 for the fused KDA decode
core), so the op names, operand order, dtypes and the in-place pools are
pinned.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any

import glm53_golden as golden
import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    Value,
    ops,
)


@functools.cache
def _session() -> tuple[InferenceSession, Accelerator]:
    dev = Accelerator(0)
    return InferenceSession(devices=[dev]), dev


def _graph(
    name: str,
    input_types: list,
    body: Callable[..., Sequence[Value[Any]]],
) -> Graph:
    with Graph(name, input_types=input_types) as graph:
        graph.output(*body(*graph.inputs))
    return graph


def _run(graph: Graph, inputs: list[np.ndarray]) -> tuple[list, list]:
    """Returns the outputs and the (possibly mutated) input buffers."""
    session, dev = _session()
    model = session.load(graph)
    bufs = [Buffer.from_numpy(np.ascontiguousarray(a)).to(dev) for a in inputs]
    outs = model.execute(*bufs)
    return [o.to(CPU()).to_numpy() for o in outs], [
        b.to(CPU()).to_numpy() for b in bufs
    ]


def _check(
    name: str,
    got: np.ndarray,
    ref: np.ndarray,
    atol: float,
    rtol: float,
    atol_scale: np.ndarray | None = None,
) -> None:
    ok, line = golden.report(name, got, ref, atol, rtol, atol_scale)
    print(line)
    assert ok, line


def _check_rms(
    name: str,
    got: np.ndarray,
    ref: np.ndarray,
    rel_rms_tol: float,
    max_abs_tol: float,
) -> None:
    ok, line = golden.rms_report(name, got, ref, rel_rms_tol, max_abs_tol)
    print(line)
    assert ok, line


@pytest.mark.parametrize("case", ["T1", "T64", "ragged"])
def test_kda_conv1d(case: str) -> None:
    c = golden.kda_conv_named(case)
    dev = DeviceRef.from_device(_session()[1])
    total, channels = c["qkv"].shape
    rows, _, window = c["pool"].shape
    batch = c["slot_idx"].shape[0]

    def body(
        qkv: TensorValue,
        weight: TensorValue,
        pool: BufferValue,
        slot_idx: TensorValue,
        offsets: TensorValue,
    ) -> list[Value[Any]]:
        return ops.inplace_custom(
            "attention.glm53.kda.conv1d",
            device=dev,
            values=[qkv, weight, pool, slot_idx, offsets],
            out_types=[TensorType(DType.float32, [total, channels], dev)],
        )

    graph = _graph(
        f"glm53_kda_conv1d_{case}",
        [
            TensorType(DType.float32, [total, channels], dev),
            TensorType(DType.float32, [channels, window + 1], dev),
            BufferType(DType.float32, [rows, channels, window], dev),
            TensorType(DType.uint32, [batch], dev),
            TensorType(DType.uint32, [batch + 1], dev),
        ],
        body,
    )
    outs, bufs = _run(
        graph,
        [c["qkv"], c["weight"], c["pool"], c["slot_idx"], c["row_offsets"]],
    )
    _check(f"graph kda_conv1d {case} out", outs[0], c["out_ref"], 1e-6, 1e-5)
    _check(f"graph kda_conv1d {case} pool", bufs[2], c["pool_ref"], 0.0, 0.0)


@pytest.mark.parametrize("case", ["T1", "T64", "ragged"])
def test_kda_recurrence(case: str) -> None:
    c = golden.kda_recurrence_named(case)
    dev = DeviceRef.from_device(_session()[1])
    total, heads, dim = c["q"].shape
    rows = c["pool"].shape[0]
    batch = c["state_indices"].shape[0]
    qkv_type = TensorType(DType.float32, [total, heads, dim], dev)

    def body(
        q: TensorValue,
        k: TensorValue,
        v: TensorValue,
        gate: TensorValue,
        beta: TensorValue,
        decay_rate: TensorValue,
        dt_bias: TensorValue,
        cu: TensorValue,
        pool: BufferValue,
        idx: TensorValue,
    ) -> list[Value[Any]]:
        return ops.inplace_custom(
            "attention.glm53.kda.recurrence",
            device=dev,
            values=[q, k, v, gate, beta, decay_rate, dt_bias, cu, pool, idx],
            out_types=[TensorType(DType.float32, [total, heads, dim], dev)],
        )

    graph = _graph(
        f"glm53_kda_recurrence_{case}",
        [
            qkv_type,
            qkv_type,
            qkv_type,
            qkv_type,
            TensorType(DType.float32, [total, heads], dev),
            TensorType(DType.float32, [heads], dev),
            TensorType(DType.float32, [heads, dim], dev),
            TensorType(DType.int32, [batch + 1], dev),
            BufferType(DType.float32, [rows, heads, dim, dim], dev),
            TensorType(DType.int32, [batch], dev),
        ],
        body,
    )
    names = ["q", "k", "v", "raw_gate", "beta_logits", "decay_rate", "dt_bias"]
    outs, bufs = _run(
        graph,
        [c[n] for n in names]
        + [c["cu_seqlens"], c["pool"], c["state_indices"]],
    )
    # exp_approx_fp32 is within 1.05e-4: ~3 exps a step held over a few steps.
    _check_rms(
        f"graph kda_recurrence {case} out", outs[0], c["out_ref"], 1e-3, 1e-2
    )
    pool_ok, pool_line = golden.rms_pool_report(
        f"graph kda_recurrence {case} pool",
        bufs[8],
        c["pool_ref"],
        c["pool"],
        c["state_indices"],
        1e-3,
        1e-2,
    )
    print(pool_line)
    assert pool_ok, pool_line


@pytest.mark.parametrize("case", ["T64", "ragged"])
def test_kda_chunk(case: str) -> None:
    """`attention.glm53.kda.chunk` through the graph, graded as `kda_chunk` is."""
    c = golden.kda_chunk_named(case)
    dev = DeviceRef.from_device(_session()[1])
    total, heads, dim = c["q"].shape
    rows = c["pool"].shape[0]
    batch = c["state_indices"].shape[0]
    qkv_type = TensorType(DType.float32, [total, heads, dim], dev)

    def body(
        q: TensorValue,
        k: TensorValue,
        v: TensorValue,
        gate: TensorValue,
        beta: TensorValue,
        decay_rate: TensorValue,
        dt_bias: TensorValue,
        cu: TensorValue,
        pool: BufferValue,
        idx: TensorValue,
    ) -> list[Value[Any]]:
        return ops.inplace_custom(
            "attention.glm53.kda.chunk",
            device=dev,
            values=[q, k, v, gate, beta, decay_rate, dt_bias, cu, pool, idx],
            out_types=[TensorType(DType.float32, [total, heads, dim], dev)],
        )

    graph = _graph(
        f"glm53_kda_chunk_{case}",
        [
            qkv_type,
            qkv_type,
            qkv_type,
            qkv_type,
            TensorType(DType.float32, [total, heads], dev),
            TensorType(DType.float32, [heads], dev),
            TensorType(DType.float32, [heads, dim], dev),
            TensorType(DType.int32, [batch + 1], dev),
            BufferType(DType.float32, [rows, heads, dim, dim], dev),
            TensorType(DType.int32, [batch], dev),
        ],
        body,
    )
    names = ["q", "k", "v", "raw_gate", "beta_logits", "decay_rate", "dt_bias"]
    outs, bufs = _run(
        graph,
        [c[n] for n in names]
        + [c["cu_seqlens"], c["pool"], c["state_indices"]],
    )
    out_ok, out_line = golden.chunk_report(
        f"graph kda_chunk {case} out", outs[0], c["out_ref"]
    )
    pool_ok, pool_line = golden.chunk_pool_report(
        f"graph kda_chunk {case} pool",
        bufs[8],
        c["pool_ref"],
        c["pool"],
        c["state_indices"],
    )
    print(out_line)
    print(pool_line)
    assert out_ok, out_line
    assert pool_ok, pool_line


@pytest.mark.parametrize("case", ["b1", "b8"])
def test_kda_decode_core(case: str) -> None:
    """`attention.glm53.kda.decode_core` through the graph, operands as `kda.py`
    passes them, against the chained conv, recurrence and norm golden."""
    c = golden.kda_decode_core_named(case)
    dev = DeviceRef.from_device(_session()[1])
    batch, width = c["q"].shape
    heads, dim = c["dt_bias"].shape
    rows, channels, window = c["conv_pool"].shape
    act_type = TensorType(DType.float16, [batch, width], dev)

    def body(
        q: TensorValue,
        k: TensorValue,
        v: TensorValue,
        raw_gate: TensorValue,
        beta_logits: TensorValue,
        out_gate: TensorValue,
        conv_weight: TensorValue,
        decay_rate: TensorValue,
        dt_bias: TensorValue,
        norm_weight: TensorValue,
        conv_pool: BufferValue,
        state_pool: BufferValue,
        slot_idx: TensorValue,
    ) -> list[Value[Any]]:
        return ops.inplace_custom(
            "attention.glm53.kda.decode_core",
            device=dev,
            values=[
                q,
                k,
                v,
                raw_gate,
                beta_logits,
                out_gate,
                conv_weight,
                decay_rate,
                dt_bias,
                norm_weight,
                conv_pool,
                state_pool,
                slot_idx,
            ],
            out_types=[TensorType(DType.float16, [batch, width], dev)],
            parameters={"epsilon": golden.RMS_NORM_EPS},
        )

    graph = _graph(
        f"glm53_kda_decode_core_{case}",
        [
            act_type,
            act_type,
            act_type,
            act_type,
            TensorType(DType.float16, [batch, heads], dev),
            act_type,
            TensorType(DType.float32, [channels, window + 1], dev),
            TensorType(DType.float32, [heads], dev),
            TensorType(DType.float32, [heads, dim], dev),
            TensorType(DType.float32, [dim], dev),
            BufferType(DType.float32, [rows, channels, window], dev),
            BufferType(DType.float32, [rows, heads, dim, dim], dev),
            TensorType(DType.uint32, [batch], dev),
        ],
        body,
    )
    names = [
        "q",
        "k",
        "v",
        "raw_gate",
        "beta_logits",
        "out_gate",
        "conv_weight",
        "decay_rate",
        "dt_bias",
        "norm_weight",
        "conv_pool",
        "state_pool",
        "slot_idx",
    ]
    outs, bufs = _run(graph, [c[n] for n in names])
    # The recurrence's bounds plus the fp16 rounding of the output.
    _check_rms(
        f"graph kda_decode_core {case} out", outs[0], c["out_ref"], 2e-3, 1e-2
    )
    _check(
        f"graph kda_decode_core {case} conv_pool",
        bufs[10],
        c["conv_pool_ref"],
        0.0,
        0.0,
    )
    pool_ok, pool_line = golden.rms_pool_report(
        f"graph kda_decode_core {case} state_pool",
        bufs[11],
        c["state_pool_ref"],
        c["state_pool"],
        c["slot_idx"],
        1e-3,
        1e-2,
    )
    print(pool_line)
    assert pool_ok, pool_line


@pytest.mark.parametrize("case", ["T1", "T64_random_gates"])
def test_mhc_mapping(case: str) -> None:
    c = golden.mhc_mapping_named(case)
    dev = DeviceRef.from_device(_session()[1])
    tokens, hc, hidden = c["streams"].shape

    def body(
        streams: TensorValue,
        hc_fn: TensorValue,
        base: TensorValue,
        scale: TensorValue,
    ) -> list[Value[Any]]:
        return ops.custom(
            "hyper_connection.glm53.mhc.mapping",
            device=dev,
            values=[streams, hc_fn, base, scale],
            out_types=[
                TensorType(DType.float32, [tokens, hc], dev),
                TensorType(DType.float32, [tokens, hc, hc], dev),
                TensorType(DType.float16, [tokens, hidden], dev),
            ],
            parameters={
                "sinkhorn_iters": golden.SINKHORN_ITERS,
                "hc_eps": golden.HC_EPS,
                "rms_norm_eps": golden.RMS_NORM_EPS,
            },
        )

    graph = _graph(
        f"glm53_mhc_mapping_{case}",
        [
            TensorType(DType.float16, [tokens, hc, hidden], dev),
            TensorType(DType.float16, list(c["fn"].shape), dev),
            TensorType(DType.float32, [c["base"].shape[0]], dev),
            TensorType(DType.float32, [3], dev),
        ],
        body,
    )
    outs, _ = _run(graph, [c["streams"], c["fn"], c["base"], c["scale"]])
    # exp_approx_fp32's 1.05e-4 via sigmoid/softmax; collapsed adds fp16 2^-11.
    _check_rms(
        f"graph mhc_mapping {case} post", outs[0], c["post_ref"], 1e-3, 1e-2
    )
    _check_rms(
        f"graph mhc_mapping {case} comb", outs[1], c["comb_ref"], 1e-3, 1e-2
    )
    _check_rms(
        f"graph mhc_mapping {case} collapsed",
        outs[2],
        c["collapsed_ref"],
        1e-3 + 2.0**-11,
        0.25,
    )


@pytest.mark.parametrize("case", ["T1", "T64"])
def test_mhc_write_back(case: str) -> None:
    c = golden.mhc_write_back_named(case)
    dev = DeviceRef.from_device(_session()[1])
    tokens, hc, hidden = c["streams"].shape

    def body(
        streams: TensorValue,
        y: TensorValue,
        post: TensorValue,
        comb: TensorValue,
    ) -> list[Value[Any]]:
        return ops.custom(
            "hyper_connection.glm53.mhc.write_back",
            device=dev,
            values=[streams, y, post, comb],
            out_types=[TensorType(DType.float16, [tokens, hc, hidden], dev)],
        )

    graph = _graph(
        f"glm53_mhc_write_back_{case}",
        [
            TensorType(DType.float16, [tokens, hc, hidden], dev),
            TensorType(DType.float16, [tokens, hidden], dev),
            TensorType(DType.float32, [tokens, hc], dev),
            TensorType(DType.float32, [tokens, hc, hc], dev),
        ],
        body,
    )
    outs, _ = _run(graph, [c["streams"], c["y"], c["post"], c["comb"]])
    _check(
        f"graph mhc_write_back {case} out",
        outs[0],
        c["out_ref"],
        1.0,
        2.0**-9,
        c["out_atol"],
    )


@pytest.mark.parametrize("case", ["T64", "ragged"])
def test_mla_store_latent(case: str) -> None:
    c = golden.mla_store_named(case)
    dev = DeviceRef.from_device(_session()[1])
    cpu = DeviceRef.CPU()
    total, dim = c["kv"].shape
    batch = c["cache_lengths"].shape[0]

    def body(
        kv: TensorValue,
        gamma: TensorValue,
        pool: BufferValue,
        offsets: TensorValue,
        cache_lengths: TensorValue,
        lut: TensorValue,
    ) -> list[Value[Any]]:
        ops.inplace_custom(
            "attention.glm53.mla.store_latent",
            device=dev,
            values=[
                kv,
                gamma,
                pool,
                offsets,
                cache_lengths,
                lut,
                ops.constant(golden.MLA_LAYER, dtype=DType.uint32, device=cpu),
            ],
            parameters={"epsilon": golden.MLA_EPS},
        )
        return []

    graph = _graph(
        f"glm53_mla_store_latent_{case}",
        [
            TensorType(DType.float16, [total, dim], dev),
            TensorType(DType.float16, [dim], dev),
            BufferType(DType.float16, list(c["pool"].shape), dev),
            TensorType(DType.uint32, [batch + 1], dev),
            TensorType(DType.uint32, [batch], dev),
            TensorType(DType.uint32, list(c["lut"].shape), dev),
        ],
        body,
    )
    _, bufs = _run(
        graph,
        [
            c["kv"],
            c["gamma"],
            c["pool"],
            c["row_offsets"],
            c["cache_lengths"],
            c["lut"],
        ],
    )
    _check(
        f"graph mla_store_latent {case} pool",
        bufs[2],
        c["pool_ref"],
        1.0,
        0.0,
        c["pool_atol"],
    )


@pytest.mark.parametrize(
    "case", ["decode_ctx64", "decode_ragged", "prefill_T64", "prefill_ragged"]
)
def test_mla_decode(case: str) -> None:
    c = golden.mla_attention_named(case)
    session, accel = _session()
    dev = DeviceRef.from_device(accel)
    cpu = DeviceRef.CPU()
    total, heads, dim = c["q"].shape
    batch = c["cache_lengths"].shape[0]

    def body(
        q: TensorValue,
        offsets: TensorValue,
        pool: BufferValue,
        cache_lengths: TensorValue,
        lut: TensorValue,
        max_prompt: TensorValue,
    ) -> list[Value[Any]]:
        return ops.inplace_custom(
            "attention.glm53.mla.decode",
            device=dev,
            values=[
                q,
                offsets,
                pool,
                cache_lengths,
                lut,
                max_prompt,
                ops.constant(golden.MLA_LAYER, dtype=DType.uint32, device=cpu),
            ],
            out_types=[TensorType(DType.float16, [total, heads, dim], dev)],
            parameters={"num_heads": heads, "scale": golden.MLA_SCALE},
        )

    graph = _graph(
        f"glm53_mla_decode_{case}",
        [
            TensorType(DType.float16, [total, heads, dim], dev),
            TensorType(DType.uint32, [batch + 1], dev),
            BufferType(DType.float16, list(c["pool"].shape), dev),
            TensorType(DType.uint32, [batch], dev),
            TensorType(DType.uint32, list(c["lut"].shape), dev),
            TensorType(DType.uint32, [1], cpu),
        ],
        body,
    )
    model = session.load(graph)
    host = [
        c["q"],
        c["row_offsets"],
        c["pool"],
        c["cache_lengths"],
        c["lut"],
        c["max_prompt_length"],
    ]
    bufs = [
        Buffer.from_numpy(np.ascontiguousarray(a)).to(model.input_devices[i])
        for i, a in enumerate(host)
    ]
    out = model.execute(*bufs)[0].to(CPU()).to_numpy()
    _check(f"graph mla_decode {case} out_lat", out, c["out_ref"], 1e-2, 1e-2)


@pytest.mark.parametrize("case", ["decode_ctx8192", "prefill_ragged"])
def test_mla_sparse(case: str) -> None:
    c = golden.mla_sparse_named(case)
    session, accel = _session()
    dev = DeviceRef.from_device(accel)
    cpu = DeviceRef.CPU()
    total, heads, dim = c["q"].shape
    batch = c["cache_lengths"].shape[0]

    def body(
        q: TensorValue,
        offsets: TensorValue,
        pool: BufferValue,
        cache_lengths: TensorValue,
        lut: TensorValue,
        selection: TensorValue,
    ) -> list[Value[Any]]:
        return ops.inplace_custom(
            "attention.glm53.mla.sparse",
            device=dev,
            values=[
                q,
                offsets,
                pool,
                cache_lengths,
                lut,
                selection,
                ops.constant(golden.MLA_LAYER, dtype=DType.uint32, device=cpu),
            ],
            out_types=[TensorType(DType.float16, [total, heads, dim], dev)],
            parameters={"num_heads": heads, "scale": golden.MLA_SCALE},
        )

    graph = _graph(
        f"glm53_mla_sparse_{case}",
        [
            TensorType(DType.float16, [total, heads, dim], dev),
            TensorType(DType.uint32, [batch + 1], dev),
            BufferType(DType.float16, list(c["pool"].shape), dev),
            TensorType(DType.uint32, [batch], dev),
            TensorType(DType.uint32, list(c["lut"].shape), dev),
            TensorType(DType.int32, list(c["selection"].shape), dev),
        ],
        body,
    )
    model = session.load(graph)
    host = [
        c["q"],
        c["row_offsets"],
        c["pool"],
        c["cache_lengths"],
        c["lut"],
        c["selection"],
    ]
    bufs = [
        Buffer.from_numpy(np.ascontiguousarray(a)).to(model.input_devices[i])
        for i, a in enumerate(host)
    ]
    out = model.execute(*bufs)[0].to(CPU()).to_numpy()
    _check(f"graph mla_sparse {case} out_lat", out, c["out_ref"], 1e-2, 1e-2)
