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

The stock `gated_delta_conv1d_fwd` with `silu` and `kda_decode` are built
through their graph-op wrappers, with the parameters the stock KDA layer
passes, against the same goldens.
So are the stock `hyper_connection.gates` and `hyper_connection.mhc.post`,
with the parameters the stock mHC sites pass.
The stock sparse MLA op is built through `mla_decode_graph`,
with the operands and parameters the stock MLA layer passes in fp16.
Configurations the QAIC kernels leave out must fail to compile.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from typing import Any

import glm53_golden as golden
import numpy as np
import pytest
from max.driver import (
    CPU,
    Accelerator,
    Buffer,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.engine import InferenceSession, Model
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
from max.nn._graph_ops import (
    hyper_connection_gates,
    mhc_post,
    mla_decode_graph,
)
from max.nn._graph_ops.state_space import gated_delta_conv1d_fwd, kda_decode
from max.nn._graph_ops.state_space.kimi_delta import (
    KdaBetaMode,
    KdaGateMode,
    KdaInputMode,
    KdaStateLayout,
)
from max.nn.attention_mask import MHAMaskVariant
from max.nn.kv_cache import KVCacheInputsPerDevice, MLAKVCacheParams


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


def test_stock_conv1d_silu() -> None:
    """`gated_delta_conv1d_fwd` with `silu`, as the stock KDA layer calls it."""
    c = golden.kda_conv_named("ragged")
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
        return [
            gated_delta_conv1d_fwd(
                qkv, weight, pool, slot_idx, offsets, silu=True
            )
        ]

    graph = _graph(
        "stock_conv1d_silu",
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
    conv = c["out_ref"].astype(np.float64)
    silu = conv / (1.0 + np.exp(-conv))
    _check("graph stock conv1d silu out", outs[0], silu, 1e-6, 1e-5)
    _check("graph stock conv1d silu pool", bufs[2], c["pool_ref"], 0.0, 0.0)


def _stock_kda_decode_graph(
    c: dict[str, np.ndarray],
    gate_mode: KdaGateMode,
    pool_dtype: DType = DType.float32,
    beta_mode: KdaBetaMode = "logits",
    state_layout: KdaStateLayout = "K_FIRST",
    input_mode: KdaInputMode = "activated",
) -> Graph:
    """`kda_decode` over the shapes of `c`, as the stock KDA layer calls it.

    `q`, `k`, and `v` are split off one `[T, 3 * heads * dim]` conv output,
    as the layer splits them.
    The other modes build graphs that only the compile-failure cases load.
    """
    conv_raw = input_mode == "conv_raw"
    dev = DeviceRef.from_device(_session()[1])
    total, heads, dim = c["q"].shape
    rows = c["pool"].shape[0]
    batch = c["state_indices"].shape[0]
    head_type = TensorType(DType.float32, [total, heads, dim], dev)

    def body(
        qkv: TensorValue,
        gate: TensorValue,
        beta: TensorValue,
        a_log: TensorValue,
        dt_bias: TensorValue,
        cu: TensorValue,
        pool: BufferValue,
        idx: TensorValue,
    ) -> list[Value[Any]]:
        q, k, v = (
            part.reshape([total, heads, dim])
            for part in ops.split(qkv, [heads * dim] * 3, axis=-1)
        )
        return [
            kda_decode(
                q,
                k,
                v,
                gate,
                beta,
                a_log,
                dt_bias,
                cu,
                pool,
                idx,
                output_dtype=DType.float32,
                gate_mode=gate_mode,
                beta_mode=beta_mode,
                state_layout=state_layout,
                pin_fma=True,
                input_mode=input_mode,
                activation_dtype=DType.float32 if conv_raw else None,
            )
        ]

    return _graph(
        f"stock_kda_decode_{gate_mode}",
        [
            TensorType(DType.float32, [total, 3 * heads * dim], dev),
            head_type,
            TensorType(DType.float32, [total, heads], dev),
            TensorType(
                DType.float32, [heads, dim] if conv_raw else [heads], dev
            ),
            TensorType(DType.float32, [heads, dim], dev),
            TensorType(DType.int32, [batch + 1], dev),
            BufferType(pool_dtype, [rows, heads, dim, dim], dev),
            TensorType(DType.int32, [batch], dev),
        ],
        body,
    )


def test_stock_kda_decode() -> None:
    """`kda_decode` as the stock KDA layer calls it, from `A_log`."""
    c = golden.kda_recurrence_named("ragged")
    graph = _stock_kda_decode_graph(c, "safe")
    total = c["q"].shape[0]
    qkv = np.concatenate(
        [c[n].reshape(total, -1) for n in ("q", "k", "v")], axis=-1
    )
    names = ["raw_gate", "beta_logits", "a_log", "dt_bias"]
    outs, bufs = _run(
        graph,
        [qkv]
        + [c[n] for n in names]
        + [c["cu_seqlens"], c["pool"], c["state_indices"]],
    )
    # The tolerance of `test_glm53_kda_recurrence.mojo`, for the same kernel.
    _check_rms("graph stock kda_decode out", outs[0], c["out_ref"], 1e-3, 1e-2)
    pool_ok, pool_line = golden.rms_pool_report(
        "graph stock kda_decode pool",
        bufs[6],
        c["pool_ref"],
        c["pool"],
        c["state_indices"],
        1e-3,
        1e-2,
    )
    print(pool_line)
    assert pool_ok, pool_line


def _conv1d_silu_bf16_graph() -> Graph:
    """`gated_delta_conv1d_fwd` with `silu` on bf16 activations."""
    c = golden.kda_conv_named("T1")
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
            "gated_delta_conv1d_fwd",
            device=dev,
            values=[qkv, weight, pool, slot_idx, offsets],
            out_types=[TensorType(DType.bfloat16, [total, channels], dev)],
            parameters={"silu": True},
        )

    return _graph(
        "conv1d_silu_bf16",
        [
            TensorType(DType.bfloat16, [total, channels], dev),
            TensorType(DType.bfloat16, [channels, window + 1], dev),
            BufferType(DType.float32, [rows, channels, window], dev),
            TensorType(DType.uint32, [batch], dev),
            TensorType(DType.uint32, [batch + 1], dev),
        ],
        body,
    )


_UNSUPPORTED: dict[str, Callable[[], Graph]] = {
    "kda_decode_original_gate": lambda: _stock_kda_decode_graph(
        golden.kda_recurrence_named("T1"), "original"
    ),
    "kda_decode_bf16_pool": lambda: _stock_kda_decode_graph(
        golden.kda_recurrence_named("T1"), "safe", DType.bfloat16
    ),
    "kda_decode_beta_probability": lambda: _stock_kda_decode_graph(
        golden.kda_recurrence_named("T1"), "safe", beta_mode="probability"
    ),
    "kda_decode_v_first": lambda: _stock_kda_decode_graph(
        golden.kda_recurrence_named("T1"), "safe", state_layout="V_FIRST"
    ),
    "kda_decode_conv_raw": lambda: _stock_kda_decode_graph(
        golden.kda_recurrence_named("T1"), "safe", input_mode="conv_raw"
    ),
    "conv1d_silu_bf16": _conv1d_silu_bf16_graph,
    "gates_hc_mult_8": lambda: _stock_gates_graph(
        1, 8, golden.HC_EPS, golden.SINKHORN_ITERS
    ),
    "post_hc_mult_8": lambda: _stock_post_graph(1, 8, 1024, DType.float16),
    "post_bf16": lambda: _stock_post_graph(1, 4, 1024, DType.bfloat16),
    "post_hidden_0": lambda: _stock_post_graph(1, 4, 0, DType.float16),
    "mla_sink": lambda: _stock_mla_graph(16, sink=True),
    "mla_physical_indices": lambda: _stock_mla_graph(16, physical_indices=True),
    "mla_nope_inputs": lambda: _stock_mla_graph(16, nope_inputs=True),
    "mla_dcp": lambda: _stock_mla_graph(16, dcp_size=2),
    "mla_null_mask": lambda: _stock_mla_graph(
        16, mask_variant=MHAMaskVariant.NULL_MASK
    ),
    "mla_own_group": lambda: _stock_mla_graph(16, index_kpool_own_group=True),
    "mla_token_topk": lambda: _stock_mla_graph(
        16, index_kpool=1, index_pool_topk=0
    ),
    "mla_no_tail": lambda: _stock_mla_graph(16, index_kpool_select_tail=False),
    "mla_stride_2048": lambda: _stock_mla_graph(16, sparse_indices_stride=2048),
    "mla_norm_round_once": lambda: _stock_mla_graph(
        16, kv_norm_multiply_before_cast=True
    ),
    "mla_bf16": lambda: _stock_mla_graph(16, dtype=DType.bfloat16),
}


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("kda_decode_original_gate", "only gate_mode 'safe' is compiled"),
        ("kda_decode_bf16_pool", "only a float32 state pool is compiled"),
        (
            "kda_decode_beta_probability",
            "only beta_mode 'logits' is compiled",
        ),
        (
            "kda_decode_v_first",
            "only state_layout 'K_FIRST' is compiled",
        ),
        (
            "kda_decode_conv_raw",
            "only input_mode 'activated' is compiled",
        ),
        ("conv1d_silu_bf16", "SILU takes fp32 activations only"),
        ("gates_hc_mult_8", "only hc_mult 4 is compiled"),
        ("post_hc_mult_8", "only hc_mult 4 is compiled"),
        ("post_bf16", "only fp16 streams are compiled"),
        ("post_hidden_0", "hidden_size must be a positive multiple of 64"),
        ("mla_sink", "attn_sink is not supported"),
        ("mla_physical_indices", "only logical token positions are compiled"),
        ("mla_nope_inputs", "nope_inputs is not supported"),
        ("mla_dcp", "only dcp_size 1 is compiled"),
        ("mla_null_mask", "only mask_str 'causal' is compiled"),
        ("mla_own_group", "only rows of 2051 positions are compiled"),
        ("mla_token_topk", "only rows of 2051 positions are compiled"),
        ("mla_no_tail", "only rows of 2051 positions are compiled"),
        ("mla_stride_2048", "only rows of 2051 positions are compiled"),
        (
            "mla_norm_round_once",
            "kv_norm_multiply_before_cast is not supported",
        ),
        ("mla_bf16", "paged.sparse on QAIC: fp16 only"),
    ],
)
def test_unsupported_fails_to_compile(name: str, message: str) -> None:
    """A configuration the QAIC kernels leave out
    fails to compile on the assert of its kernel.

    The compile runs in a child process,
    since the compiler diagnostics reach its output, not the parent exception.
    """
    result = subprocess.run(
        [sys.executable, __file__, name],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(filter(None, sys.path)),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output[-4000:]
    assert message in output, output[-4000:]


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


def _stock_gates_graph(
    tokens: int, hc_mult: int, hc_eps: float, sinkhorn_iters: int
) -> Graph:
    """`hyper_connection.gates` through its stock wrapper."""
    dev = DeviceRef.from_device(_session()[1])
    width = 2 * hc_mult + hc_mult**2

    def body(
        hc_proj: TensorValue, base: TensorValue, scale: TensorValue
    ) -> list[Value[Any]]:
        return list(
            hyper_connection_gates(
                hc_proj,
                base,
                scale,
                hc_mult=hc_mult,
                hc_eps=hc_eps,
                hc_sinkhorn_iters=sinkhorn_iters,
            )
        )

    return _graph(
        f"stock_hyper_connection_gates_h{hc_mult}",
        [
            TensorType(DType.float32, [tokens, width], dev),
            TensorType(DType.float32, [width], dev),
            TensorType(DType.float32, [3], dev),
        ],
        body,
    )


@pytest.mark.parametrize("case", ["T1", "T64", "T64_eps_iters1"])
def test_stock_hyper_connection_gates(case: str) -> None:
    """`hyper_connection.gates` as the stock mHC layer calls it."""
    c = golden.mhc_gates_named(case)
    graph = _stock_gates_graph(
        c["mix"].shape[0], golden.HC_MULT, c["hc_eps"], c["sinkhorn_iters"]
    )
    outs, _ = _run(graph, [c["mix"], c["base"], c["scale"]])
    # The tolerance of `test_glm53_mhc_gates.mojo`, for the same kernel.
    refs = [c["pre_ref"], c["post_ref"], c["comb_ref"]]
    for name, out, ref in zip(["pre", "post", "comb"], outs, refs, strict=True):
        assert out.shape == ref.shape, name
        _check_rms(
            f"graph stock gates {case} {name}",
            out,
            ref,
            1e-4,
            2e-4,
        )


def test_stock_hyper_connection_gates_no_rows() -> None:
    """`hyper_connection.gates` of a step with no tokens."""
    width = 2 * golden.HC_MULT + golden.HC_MULT**2
    graph = _stock_gates_graph(0, golden.HC_MULT, 1e-6, 20)
    outs, _ = _run(
        graph,
        [
            np.zeros((0, width), np.float32),
            np.zeros((width,), np.float32),
            np.zeros((3,), np.float32),
        ],
    )
    assert [out.shape for out in outs] == [(0, 4), (0, 4), (0, 16)]


def _stock_post_graph(
    tokens: int,
    hc_mult: int,
    hidden: int,
    dtype: DType,
    y_tokens: int | None = None,
) -> Graph:
    """`hyper_connection.mhc.post` through its stock wrapper."""
    dev = DeviceRef.from_device(_session()[1])

    def body(
        streams: TensorValue,
        y: TensorValue,
        post: TensorValue,
        comb: TensorValue,
    ) -> list[Value[Any]]:
        return [mhc_post(streams, y, post, comb)]

    return _graph(
        f"stock_mhc_post_h{hc_mult}_{dtype}",
        [
            TensorType(dtype, [tokens, hc_mult, hidden], dev),
            TensorType(
                dtype, [tokens if y_tokens is None else y_tokens, hidden], dev
            ),
            TensorType(DType.float32, [tokens, hc_mult], dev),
            TensorType(DType.float32, [tokens, hc_mult, hc_mult], dev),
        ],
        body,
    )


@pytest.mark.parametrize("case", ["T1", "T64"])
def test_stock_mhc_post(case: str) -> None:
    """`hyper_connection.mhc.post` as the stock mHC layer calls it."""
    c = golden.mhc_post_named(case)
    tokens, hc, hidden = c["streams"].shape
    graph = _stock_post_graph(tokens, hc, hidden, DType.float16)
    outs, _ = _run(graph, [c["streams"], c["y"], c["post"], c["comb"]])
    assert outs[0].shape == c["out_ref"].shape
    _check(
        f"graph stock mhc_post {case} out",
        outs[0],
        c["out_ref"],
        1.0,
        0.0,
        c["out_atol"],
    )


@pytest.mark.parametrize("tokens", [1, 64])
def test_stock_mhc_post_broadcast_streams(tokens: int) -> None:
    """Layer 0 of the stock decoder broadcasts its embeddings to the streams."""
    c = golden.mhc_post_named(f"T{tokens}")
    hidden = c["y"].shape[1]
    x = c["streams"][:, 0]
    dev = DeviceRef.from_device(_session()[1])

    def body(
        x: TensorValue,
        y: TensorValue,
        post: TensorValue,
        comb: TensorValue,
    ) -> list[Value[Any]]:
        streams = ops.broadcast_to(
            ops.unsqueeze(x, 1), [x.shape[0], 4, x.shape[1]]
        )
        return [mhc_post(streams, y, post, comb)]

    graph = _graph(
        "stock_mhc_post_broadcast",
        [
            TensorType(DType.float16, [tokens, hidden], dev),
            TensorType(DType.float16, [tokens, hidden], dev),
            TensorType(DType.float32, [tokens, 4], dev),
            TensorType(DType.float32, [tokens, 4, 4], dev),
        ],
        body,
    )
    streams = np.broadcast_to(x[:, None], c["streams"].shape)
    ref, terms = golden.mhc_post(streams, c["y"], c["post"], c["comb"])
    outs, _ = _run(graph, [x, c["y"], c["post"], c["comb"]])
    assert outs[0].shape == ref.shape
    _check(
        f"graph stock mhc_post broadcast T{tokens} out",
        outs[0],
        ref,
        1.0,
        0.0,
        golden.mhc_post_atol(ref, terms),
    )


def test_stock_mhc_post_no_rows() -> None:
    """`hyper_connection.mhc.post` of a step with no tokens."""
    graph = _stock_post_graph(0, 4, 1024, DType.float16)
    outs, _ = _run(
        graph,
        [
            np.zeros((0, 4, 1024), np.float16),
            np.zeros((0, 1024), np.float16),
            np.zeros((0, 4), np.float32),
            np.zeros((0, 4, 4), np.float32),
        ],
    )
    assert outs[0].shape == (0, 4, 1024)


def test_stock_mhc_post_no_rows_checks_shapes() -> None:
    """A step with no tokens still has its shapes checked."""
    graph = _stock_post_graph(0, 4, 1024, DType.float16, y_tokens=1)
    with pytest.raises(
        Exception, match=r"mhc\.post: .*y must be \[T, hidden\]"
    ):
        _run(
            graph,
            [
                np.zeros((0, 4, 1024), np.float16),
                np.zeros((1, 1024), np.float16),
                np.zeros((0, 4), np.float32),
                np.zeros((0, 4, 4), np.float32),
            ],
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


_STOCK_MLA_INPUTS = (
    "q",
    "kv",
    "row_offsets",
    "freqs",
    "gamma",
    "w_uk",
    "w_uv",
    "pool",
    "page_stride",
    "cache_lengths",
    "lut",
    "max_prompt_length",
    "max_cache_length",
    "selection",
    "topk_lengths",
)
"""`StockMlaCase` keys in the order of the `_stock_mla_graph` inputs."""


def _stock_mla_graph(
    heads: int, dtype: DType = DType.float16, **overrides: Any
) -> Graph:
    """`mla_decode_graph` as `Glm5NextLatentAttention.attend_core` calls it.

    The rows, the batch, and the cache size are symbolic,
    so one compile serves every step.
    `overrides` replaces arguments of the wrapper,
    for the configurations the op rejects.
    """
    dev = DeviceRef.from_device(_session()[1])
    cpu = DeviceRef.CPU()
    params = MLAKVCacheParams(
        dtype=dtype,
        head_dim=golden.STOCK_MLA_ROW,
        num_layers=golden.MLA_LAYERS,
        page_size=golden.MLA_PAGE,
        devices=[dev],
        num_q_heads=heads,
    )
    u32, i32, i64 = DType.uint32, DType.int32, DType.int64

    def body(
        q: TensorValue,
        kv: TensorValue,
        offsets: TensorValue,
        freqs: TensorValue,
        gamma: TensorValue,
        w_uk: TensorValue,
        w_uv: TensorValue,
        pool: BufferValue,
        page_stride: TensorValue,
        cache_lengths: TensorValue,
        lut: TensorValue,
        max_prompt: TensorValue,
        max_cache: TensorValue,
        selection: TensorValue,
        topk_lengths: TensorValue,
    ) -> list[Value[Any]]:
        call: dict[str, Any] = {
            "mask_variant": MHAMaskVariant.CAUSAL_MASK,
            "scale": golden.MLA_SCALE,
            "epsilon": golden.MLA_EPS,
            "v_head_dim": golden.STOCK_MLA_V,
            # The two dispatch records only steer GPU launches.
            "scalar_args": ops.constant([0, 0, 0], dtype=i64, device=dev),
            "num_partitions_scalar": ops.constant([1], dtype=i64, device=cpu),
            "sparse_indices": selection,
            "sparse_indices_stride": golden.MLA_SELECTION_WIDTH,
            "sparse_topk_lengths": topk_lengths,
            "physical_indices": False,
            "index_kpool": golden.MLA_KPOOL,
            "index_pool_topk": golden.MLA_POOL_TOPK,
            "index_kpool_select_tail": True,
            "selection_lag": 0,
            "nope_inputs": False,
        }
        if overrides.get("nope_inputs"):
            q = q[:, :, : golden.STOCK_MLA_QK]
            kv = kv[:, : golden.MLA_DIM]
        if overrides.pop("sink", False):
            call["sparse_attn_sink"] = ops.constant(
                [0.0] * heads, dtype=DType.float32, device=dev
            )
        call.update(overrides)
        return [
            mla_decode_graph(
                q=q,
                kv=kv,
                input_row_offsets=offsets,
                freqs_cis=freqs,
                kv_norm_gamma=gamma,
                w_uk=w_uk,
                w_uv=w_uv,
                kv_params=params,
                kv_collection=KVCacheInputsPerDevice(
                    kv_blocks=pool,
                    cache_lengths=cache_lengths,
                    lookup_table=lut,
                    max_prompt_length=max_prompt,
                    max_cache_length=max_cache,
                    page_stride=page_stride,
                ),
                layer_idx=ops.constant(golden.MLA_LAYER, dtype=u32, device=cpu),
                **call,
            )
        ]

    row = golden.STOCK_MLA_ROW
    latent = golden.MLA_DIM
    qk, v = golden.STOCK_MLA_QK, golden.STOCK_MLA_V
    return _graph(
        f"stock_mla_sparse_h{heads}",
        [
            TensorType(dtype, ["rows", heads, qk + row - latent], dev),
            TensorType(dtype, ["rows", row], dev),
            TensorType(u32, ["offsets"], dev),
            TensorType(dtype, ["positions", row - latent], dev),
            TensorType(dtype, [latent], dev),
            TensorType(dtype, [heads, latent, qk], dev),
            TensorType(dtype, [heads, v, latent], dev),
            BufferType(dtype, ["blocks", *params.shape_per_block], dev),
            TensorType(i64, [1], cpu),
            TensorType(u32, ["batch"], dev),
            TensorType(u32, ["batch", "pages"], dev),
            TensorType(u32, [1], cpu),
            TensorType(u32, [1], cpu),
            TensorType(i32, ["rows", golden.MLA_SELECTION_WIDTH], dev),
            TensorType(i32, ["rows"], dev),
        ],
        body,
    )


@functools.cache
def _stock_mla_model(heads: int, selection_lag: int = 0) -> Model:
    return _session()[0].load(
        _stock_mla_graph(heads, selection_lag=selection_lag)
    )


def _run_stock_mla(
    c: golden.StockMlaCase, model: Model, page_stride: int = -1
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the output and the cache after the step."""
    host = {**c, "page_stride": np.asarray([page_stride], dtype=np.int64)}
    bufs = [
        Buffer.from_numpy(np.ascontiguousarray(host[name])).to(
            model.input_devices[i]
        )
        for i, name in enumerate(_STOCK_MLA_INPUTS)
    ]
    out = model.execute(*bufs)[0].to(CPU()).to_numpy()
    pool = bufs[_STOCK_MLA_INPUTS.index("pool")].to(CPU()).to_numpy()
    return out, pool


# `test_glm53_stock_mla.mojo` runs every case.
# These check the operand order of the registration on a step of each kind.
@pytest.mark.parametrize(
    ("case", "heads"),
    [
        ("decode_8", 16),
        ("ragged", 16),
        ("no_rows", 16),
        ("prefill_5", 8),
        ("decode_8", 64),
    ],
)
def test_stock_mla_sparse(case: str, heads: int) -> None:
    """The stock sparse MLA op as the stock `glm5_next` layer calls it."""
    c = golden.stock_mla_named(case, heads)
    out, pool = _run_stock_mla(c, _stock_mla_model(heads))
    assert out.shape == c["out_ref"].shape
    label = f"graph stock mla_sparse {case} {heads} heads"
    for ok, line in (
        golden.stock_mla_out_report(f"{label} out", out, c["out_ref"]),
        golden.stock_mla_pool_report(f"{label} pool", pool, c),
    ):
        print(line)
        assert ok, line


@pytest.mark.parametrize(
    ("selection_lag", "page_stride", "message"),
    [
        (1, -1, "selection_lag must be 0"),
        # The pool's true stride: the op takes only -1, for packed pages.
        (
            0,
            golden.MLA_LAYERS * golden.MLA_PAGE * golden.STOCK_MLA_ROW,
            "page_stride",
        ),
    ],
    ids=["selection_lag", "page_stride"],
)
def test_stock_mla_sparse_raises(
    selection_lag: int, page_stride: int, message: str
) -> None:
    """Runtime operands the QAIC kernels don't take."""
    c = golden.stock_mla_named("decode_first", 16)
    with pytest.raises(Exception, match=message):
        _run_stock_mla(c, _stock_mla_model(16, selection_lag), page_stride)


@pytest.mark.parametrize(
    ("batch", "pages", "message"),
    [(33, 64, "batch 33 is outside"), (1, 1025, "1025 pages per sequence")],
)
def test_stock_mla_sparse_limits_raise(
    batch: int, pages: int, message: str
) -> None:
    """A step over a limit of the attention."""
    c = golden.stock_mla_case(16, [1] * batch, [7] * batch, seed=751)
    lut = c["lut"]
    c["lut"] = np.pad(lut, ((0, 0), (0, pages - lut.shape[1])))
    with pytest.raises(Exception, match=message):
        _run_stock_mla(c, _stock_mla_model(16))


if __name__ == "__main__":
    # A compile that is rejected needs no device.
    set_virtual_device_api("qaic")
    set_virtual_device_target_arch("aic100")
    set_virtual_device_count(1)
    _session()[0].load(_UNSUPPORTED[sys.argv[1]]())
