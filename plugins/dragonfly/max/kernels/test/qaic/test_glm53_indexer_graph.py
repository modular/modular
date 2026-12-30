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
"""The six `attention.glm53.indexer.*` ops chained as the B200 graph chains its
indexer ops (`Indexer._select_pooled`), through `ops.custom` /
`ops.inplace_custom` on one SoC: one graph per case, run step by step on the
same index cache and tail ring, every step's `[T, 2051]` selection checked by
`glm53_indexer_golden.py`.

The stock indexer ops, built through their graph-op wrappers
with the parameters the stock layer passes,
against the FP8 references of the golden.
Configurations the QAIC kernels leave out must fail to compile.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from typing import Any

import glm53_indexer_golden as golden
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
    mla_fp8_index_top_k,
    mla_kpool_append,
    mla_kpool_expand_topk,
    mla_kpool_seed_tail,
    quantize_dynamic_scaled_float8,
)
from max.nn.attention_mask import MHAMaskVariant
from max.nn.kv_cache import PagedCacheValues
from max.nn.quant_config import (
    InputScaleSpec,
    ScaleGranularity,
    ScaleOrigin,
    WeightScaleSpec,
)

_POOL_PARAMS = {"head_dim": golden.DIM, "kpool": golden.KPOOL}


def _graph(c: golden.Case, dev: DeviceRef) -> Graph:
    cpu = DeviceRef.CPU()
    b = c.batch
    codes, scales, tail = golden.cache_buffers(c)
    f16, f32, u32, i32 = DType.float16, DType.float32, DType.uint32, DType.int32
    input_types = [
        TensorType(f16, ["T", golden.DIM], dev),  # k
        TensorType(f16, ["T", golden.DIM], dev),  # gate
        TensorType(f16, ["T", golden.HEADS, golden.DIM], dev),  # q
        TensorType(f32, ["T", golden.HEADS], dev),  # qs
        TensorType(u32, [b + 1], dev),  # input_row_offsets
        TensorType(u32, [b], dev),  # cache_lengths
        TensorType(u32, [b + 1], dev),  # pool_row_offsets
        TensorType(u32, [b + 1], dev),  # ring row offsets (0 .. B)
        TensorType(
            i32, [b], dev
        ),  # first pool of each request's compressed rows
        TensorType(u32, [b], dev),  # slot_idx
        TensorType(f32, [golden.KPOOL, golden.DIM], dev),  # ape
        TensorType(u32, list(c.lut.shape), dev),
        TensorType(u32, [1], cpu),  # max_prompt_length
        TensorType(u32, [1], cpu),  # max_cache_length
        BufferType(DType.int8, list(codes.shape), dev),
        BufferType(f16, list(scales.shape), dev),
        BufferType(f16, list(tail.shape), dev),
    ]
    with Graph(
        f"glm53_indexer_{c.name}",
        input_types=input_types,
    ) as graph:
        (
            k,
            gate,
            q,
            qs,
            iro,
            cl,
            pro,
            ring_off,
            first,
            slots,
            ape,
            lut,
            maxp,
            maxc,
            codes_v,
            scales_v,
            tail_v,
        ) = graph.inputs
        layer = ops.constant(golden.LAYER, dtype=u32, device=cpu)
        ring_pooled, closed = ops.inplace_custom(
            "attention.glm53.indexer.kpool_ring_close",
            device=dev,
            values=[tail_v, k, gate, ape, iro, cl, slots],
            out_types=[
                TensorType(f16, [b, golden.DIM], dev),
                TensorType(i32, [b], dev),
            ],
            parameters=_POOL_PARAMS,
        )
        ops.inplace_custom(
            "attention.glm53.indexer.store_pooled",
            device=dev,
            values=[
                ring_pooled,
                ring_off,
                closed,
                codes_v,
                scales_v,
                lut,
                layer,
            ],
        )
        pooled = ops.custom(
            "attention.glm53.indexer.kpool_compress",
            device=dev,
            values=[k, gate, ape, iro, pro, cl],
            out_types=[
                TensorType(
                    f16, [k.tensor.shape[0] // golden.KPOOL, golden.DIM], dev
                )
            ],
            parameters=_POOL_PARAMS,
        )[0]
        ops.inplace_custom(
            "attention.glm53.indexer.kpool_seed_tail",
            device=dev,
            values=[tail_v, k, gate, iro, cl, slots],
            parameters=_POOL_PARAMS,
        )
        ops.inplace_custom(
            "attention.glm53.indexer.store_pooled",
            device=dev,
            values=[pooled, pro, first, codes_v, scales_v, lut, layer],
        )
        pool_ids = ops.inplace_custom(
            "attention.glm53.indexer.score_topk",
            device=dev,
            values=[q, qs, iro, codes_v, scales_v, cl, lut, maxp, maxc, layer],
            out_types=[
                TensorType(i32, [q.tensor.shape[0], golden.POOL_TOPK], dev)
            ],
            parameters={
                "num_heads": golden.HEADS,
                "depth": golden.DIM,
                "k": golden.POOL_TOPK,
                "kpool": golden.KPOOL,
            },
        )[0]
        selection = ops.custom(
            "attention.glm53.indexer.kpool_expand_topk",
            device=dev,
            values=[pool_ids, iro, cl],
            out_types=[TensorType(i32, [q.tensor.shape[0], golden.WIDTH], dev)],
            parameters={
                "kpool": golden.KPOOL,
                "pool_topk": golden.POOL_TOPK,
                "always_select_tail": True,
            },
        )[0]
        graph.output(selection)
    return graph


@pytest.mark.parametrize("case", ["decode_ctx2048", "ragged"])
def test_indexer_graph(case: str) -> None:
    accel = Accelerator(0)
    session = InferenceSession(devices=[accel])
    dev = DeviceRef.from_device(accel)
    c = golden.case(case)
    model = session.load(_graph(c, dev))
    codes, scales, tail = golden.cache_buffers(c)
    persistent = [Buffer.from_numpy(a).to(accel) for a in (codes, scales, tail)]
    for s in range(c.nsteps):
        st = c.step(s)
        host = [
            st["k"],
            st["gate"],
            st["q"],
            st["qs"],
            st["row_offsets"],
            st["cache_lengths"],
            st["pool_row_offsets"],
            st["ring_offsets"],
            st["first_pool"],
            c.slots,
            c.ape,
            c.lut,
            np.asarray([st["max_seqlen_q"]], dtype=np.uint32),
            np.asarray([st["max_cache_length"]], dtype=np.uint32),
        ]
        bufs = [
            Buffer.from_numpy(np.ascontiguousarray(a)).to(
                model.input_devices[i]
            )
            for i, a in enumerate(host)
        ]
        selection = model.execute(*bufs, *persistent)[0].to(CPU()).to_numpy()
        c.keep_scores(s, None, 1, selection)
        c.finish_step(s)
    c.check_cache(
        persistent[0].to(CPU()).to_numpy(), persistent[1].to(CPU()).to_numpy()
    )
    assert c.ok


# ===----------------------------------------------------------------------=== #
# The stock ops.
# ===----------------------------------------------------------------------=== #

# The specs of `indexer_act_quant_config`.
# Their K granularity, 128, is what the stock layer passes as the ops'
# `quantization_granularity`, though a cache row is 32 wide.
_INPUT_SCALE = InputScaleSpec(
    granularity=ScaleGranularity.BLOCK,
    origin=ScaleOrigin.DYNAMIC,
    dtype=DType.float32,
    block_size=(1, golden.DIM),
)
_WEIGHT_SCALE = WeightScaleSpec(
    granularity=ScaleGranularity.BLOCK,
    dtype=DType.float32,
    block_size=(golden.DIM, golden.DIM),
)


@functools.cache
def _session() -> tuple[InferenceSession, Accelerator]:
    accel = Accelerator(0)
    return InferenceSession(devices=[accel]), accel


def _quantize(
    q: TensorValue,
    scales_type: DType = DType.float8_e8m0fnu,
    out_type: DType = DType.float8_e4m3fn,
    group_size: int = golden.DIM,
    amax_floor: float = 0.0,
) -> list[TensorValue]:
    """The call of the stock `act_quant`.

    Returns `[T * heads, 128]` codes and `[1, padded rows]` scales.
    """
    return list(
        quantize_dynamic_scaled_float8(
            q.reshape((-1, q.shape[-1])),
            _INPUT_SCALE,
            _WEIGHT_SCALE,
            scales_type=scales_type,
            group_size_or_per_token=group_size,
            out_type=out_type,
            amax_floor=amax_floor,
        )
    )


def _quantize_graph(
    name: str,
    dtype: DType = DType.float16,
    width: int = golden.DIM,
    **options: Any,
) -> Graph:
    dev = DeviceRef.from_device(_session()[1])
    q = TensorType(dtype, ["T", golden.HEADS, width], dev)
    with Graph(name, input_types=[q]) as graph:
        graph.output(*_quantize(graph.inputs[0].tensor, **options))
    return graph


@functools.cache
def _quantize_model() -> Model:
    return _session()[0].load(_quantize_graph("stock_quantize"))


@pytest.mark.parametrize("case", ["sweep", "edges", "rows0", "rows32"])
def test_stock_quantize(case: str) -> None:
    """The query quantize, exact against the reference."""
    c = golden.quantize_case(case)
    # Whole tokens of 32 heads, padded with rows of zeros.
    x = np.pad(c.x, ((0, -c.rows % golden.HEADS), (0, 0)))
    q = x.reshape(len(x) // golden.HEADS, golden.HEADS, golden.DIM)
    codes, scales = (
        out.view(DType.uint8).to(CPU()).to_numpy()
        for out in _quantize_model().execute(
            Buffer.from_numpy(q).to(_session()[1])
        )
    )
    want_codes, want_scales = golden.quantize_fp8_rows(x)
    assert scales.shape == (1, golden.padded_scales(len(x)))
    np.testing.assert_array_equal(codes, want_codes)
    np.testing.assert_array_equal(scales[0, : len(x)], want_scales)


def _input_types(
    names: list[str],
    *,
    kpool: int = golden.KPOOL,
    dim: int = golden.DIM,
    heads: int = golden.HEADS,
    pool_topk: int = golden.POOL_TOPK,
    key_dtype: DType = DType.float16,
    ring_dtype: DType = DType.float16,
    codes_dtype: DType = DType.float8_e4m3fn,
    scales_dtype: DType = DType.float32,
    page: int = golden.PAGE,
) -> list[TensorType | BufferType]:
    """Types of the named graph inputs.

    Every length is symbolic, so one model runs every case.
    """
    dev = DeviceRef.from_device(_session()[1])
    cpu = DeviceRef.CPU()
    f32, u32 = DType.float32, DType.uint32
    rows = [1, golden.LAYERS, page, 1]
    types: dict[str, TensorType | BufferType] = {
        "k": TensorType(key_dtype, ["T", dim], dev),
        "gate": TensorType(key_dtype, ["T", dim], dev),
        "q": TensorType(DType.float16, ["T", heads, dim], dev),
        "q_codes": TensorType(DType.float8_e4m3fn, ["T", heads, dim], dev),
        "w": TensorType(f32, ["T", heads], dev),
        "qs": TensorType(f32, ["T", heads], dev),
        "ape": TensorType(f32, [kpool, dim], dev),
        "pool_ids": TensorType(DType.int32, ["T", pool_topk], dev),
        "row_offsets": TensorType(u32, ["batch_plus_one"], dev),
        "cache_lengths": TensorType(u32, ["batch"], dev),
        "slots": TensorType(u32, ["batch"], dev),
        "lut": TensorType(u32, ["batch", "lut_cols"], dev),
        "scales_lut": TensorType(u32, ["batch", "scales_lut_cols"], dev),
        "max_seqlen_q": TensorType(u32, [1], cpu),
        "max_cache_length": TensorType(u32, [1], cpu),
        "page_stride": TensorType(DType.int64, [1], cpu),
        "scales_page_stride": TensorType(DType.int64, [1], cpu),
        "codes": BufferType(codes_dtype, ["pages", *rows, dim // kpool], dev),
        "scales": BufferType(scales_dtype, ["scale_pages", *rows, 1], dev),
        "tail": BufferType(ring_dtype, ["ring_rows", 2, kpool, dim], dev),
    }
    return [types[name] for name in names]


_CACHE = [
    "codes",
    "page_stride",
    "cache_lengths",
    "lut",
    "max_seqlen_q",
    "max_cache_length",
    "scales",
    "scales_page_stride",
    "scales_lut",
]
_APPEND = ["tail", "k", "gate", "ape", "row_offsets", "slots", *_CACHE]
_SEED = ["tail", "k", "gate", "row_offsets", "cache_lengths", "slots"]
_SCORE = ["q_codes", "qs", "row_offsets", *_CACHE]
_EXPAND = ["pool_ids", "row_offsets", "cache_lengths"]
_CHAIN = ["q", "w", *_APPEND]

_Inputs = dict[str, Any]


def _stock_graph(
    name: str,
    names: list[str],
    body: Callable[[_Inputs], list[Value[Any]]],
    **types: Any,
) -> Graph:
    with Graph(name, input_types=_input_types(names, **types)) as graph:
        values = dict(zip(names, graph.inputs, strict=True))
        graph.output(
            *body(
                {
                    n: v.buffer if isinstance(v, BufferValue) else v.tensor
                    for n, v in values.items()
                }
            )
        )
    return graph


def _collection(x: _Inputs) -> PagedCacheValues:
    return PagedCacheValues(
        kv_blocks=x["codes"],
        cache_lengths=x["cache_lengths"],
        lookup_table=x["lut"],
        max_prompt_length=x["max_seqlen_q"],
        max_cache_length=x["max_cache_length"],
        page_stride=x["page_stride"],
        kv_scales=x["scales"],
        scales_page_stride=x["scales_page_stride"],
        scales_lookup_table=x["scales_lut"],
    )


def _layer() -> TensorValue:
    return ops.constant(
        golden.LAYER, dtype=DType.uint32, device=DeviceRef.CPU()
    )


# About half of the pools of `ragged` have a value past it.
_LOW_SCALE_UB = 4.0


def _append(
    x: _Inputs,
    kpool: int = golden.KPOOL,
    granularity: int = golden.DIM,
    scale_ub: float = golden.SCALE_UB,
) -> list[Value[Any]]:
    mla_kpool_append(
        x["tail"],
        x["k"],
        x["gate"],
        x["ape"],
        x["row_offsets"],
        x["slots"],
        _collection(x),
        _layer(),
        kpool,
        granularity,
        scale_ub,
    )
    return []


def _seed_tail(x: _Inputs, kpool: int = golden.KPOOL) -> list[Value[Any]]:
    mla_kpool_seed_tail(
        x["tail"],
        x["k"],
        x["gate"],
        x["row_offsets"],
        x["cache_lengths"],
        x["slots"],
        kpool,
    )
    return []


def _score(
    x: _Inputs,
    top_k: int = golden.POOL_TOPK,
    mask: MHAMaskVariant = MHAMaskVariant.CAUSAL_MASK,
    kpool: int = golden.KPOOL,
    granularity: int = golden.DIM,
    **options: bool,
) -> list[Value[Any]]:
    return [
        mla_fp8_index_top_k(
            x["q_codes"],
            x["qs"],
            x["row_offsets"],
            _collection(x),
            _layer(),
            top_k,
            granularity,
            mask,
            kpool=kpool,
            **options,
        )
    ]


def _expand(
    x: _Inputs, kpool: int = golden.KPOOL, **options: bool
) -> list[Value[Any]]:
    return [
        mla_kpool_expand_topk(
            x["pool_ids"],
            x["row_offsets"],
            x["cache_lengths"],
            kpool,
            **options,
        )
    ]


def _chain(x: _Inputs) -> list[Value[Any]]:
    """`PooledIndexer.forward` after its projections, and `select_pooled`."""
    q = x["q"]
    q_codes, q_scales = _quantize(q)
    rows = q_codes.shape[0]
    q_scales = q_scales[:, (slice(0, TensorValue(rows)), rows)]
    q_scales = q_scales.reshape((q.shape[0], q.shape[1]))
    x["q_codes"] = q_codes.reshape(q.shape)
    x["qs"] = x["w"] * q_scales.cast(DType.float32) * golden.SOFTMAX_SCALE
    # The append reads the ring before the seed reuses its slots.
    _append(x)
    _seed_tail(x)
    [x["pool_ids"]] = _score(x)
    return [x["pool_ids"], *_expand(x)]


_STOCK_GRAPHS: dict[str, Callable[[], Graph]] = {
    # The chain covers the default bound.
    "append": lambda: _stock_graph(
        "stock_append", _APPEND, lambda x: _append(x, scale_ub=_LOW_SCALE_UB)
    ),
    "seed_tail": lambda: _stock_graph("stock_seed_tail", _SEED, _seed_tail),
    # The stock model turns `deterministic` off with a pipeline option,
    # so the op has to take it.
    # The chain covers the default.
    "score": lambda: _stock_graph(
        "stock_score", _SCORE, lambda x: _score(x, deterministic=False)
    ),
    "expand": lambda: _stock_graph("stock_expand", _EXPAND, _expand),
    "chain": lambda: _stock_graph("stock_chain", _CHAIN, _chain),
}


@functools.cache
def _stock_model(name: str) -> Model:
    return _session()[0].load(_STOCK_GRAPHS[name]())


_FP8_INPUTS = ("q_codes", "codes")


def _execute(
    model_name: str, names: list[str], values: Mapping[str, np.ndarray]
) -> tuple[list[np.ndarray], dict[str, np.ndarray]]:
    """Returns the outputs and the mutable inputs, FP8 ones as bytes."""
    model = _stock_model(model_name)
    buffers = []
    for name, device in zip(names, model.input_devices, strict=True):
        buffer = Buffer.from_numpy(np.ascontiguousarray(values[name]))
        if name in _FP8_INPUTS:
            buffer = buffer.view(DType.float8_e4m3fn)
        buffers.append(buffer.to(device))

    def host(buffer: Buffer) -> np.ndarray:
        if buffer.dtype == DType.float8_e4m3fn:
            buffer = buffer.view(DType.uint8)
        return buffer.to(CPU()).to_numpy()

    outputs = [host(out) for out in model.execute(*buffers)]
    mutated = {
        name: host(buffer)
        for name, buffer in zip(names, buffers, strict=True)
        if name in ("codes", "scales", "tail")
    }
    return outputs, mutated


def _stock_inputs(c: golden.StockCase, s: int) -> dict[str, np.ndarray]:
    """The step's inputs, and the case's buffers as the last op left them."""
    st = c.step(s)
    packed = np.asarray([-1], dtype=np.int64)
    return {
        **{name: x for name, x in st.items() if isinstance(x, np.ndarray)},
        "max_seqlen_q": np.asarray([st["max_seqlen_q"]], dtype=np.uint32),
        "max_cache_length": np.asarray(
            [st["max_cache_length"]], dtype=np.uint32
        ),
        "ape": c.ape,
        "slots": c.slots,
        "lut": c.lut,
        "scales_lut": c.scales_lut,
        "codes": c.codes,
        "scales": c.scales,
        "tail": c.tail,
        "page_stride": packed,
        "scales_page_stride": packed,
    }


@pytest.mark.parametrize("case", ["ragged", "no_rows", "no_requests"])
def test_stock_ops_alone(case: str) -> None:
    """Each op on the state of the reference,
    so an op is checked whatever the ones before it do."""
    # `precompile_mefs` records only the graphs loaded before one executes.
    for name in _STOCK_GRAPHS:
        _stock_model(name)
    c = golden.stock_case(case)
    c.scale_ub = _LOW_SCALE_UB
    for s in range(c.nsteps):
        x = _stock_inputs(c, s)
        _, out = _execute("append", _APPEND, x)
        # The append only reads the ring.
        np.testing.assert_array_equal(
            out["tail"].view(np.uint16), c.tail.view(np.uint16)
        )
        c.check_append(s, out["codes"], out["scales"])
        _, out = _execute("seed_tail", _SEED, x)
        c.check_tail(s, out["tail"])
        # The next step starts from the reference, so stop at an error.
        assert c.ok
        c.store_reference(s)
        x = _stock_inputs(c, s)
        (pool_ids,), out = _execute("score", _SCORE, x)
        np.testing.assert_array_equal(out["codes"], c.codes)
        c.check_pool_ids(s, pool_ids)
        (selection,), _ = _execute(
            "expand", _EXPAND, {**x, "pool_ids": pool_ids}
        )
        c.check_selection(s, selection, pool_ids)
        c.finish_step(s)
    assert c.finish()


def test_stock_expand_packs_holes() -> None:
    """The expansion keeps the slot order and skips a -1 between pools."""
    rng = np.random.default_rng(801)
    lengths, cached = [3, 0, 2], [4096, 9, 8191]
    pool_ids = np.stack([rng.permutation(1024)[:512] for _ in range(5)])
    pool_ids = pool_ids.astype(np.int32)
    pool_ids[1, rng.permutation(512)[:200]] = -1
    pool_ids[2] = -1
    (selection,), _ = _execute(
        "expand",
        _EXPAND,
        {
            "pool_ids": pool_ids,
            "row_offsets": np.asarray([0, 3, 3, 5], dtype=np.uint32),
            "cache_lengths": np.asarray(cached, dtype=np.uint32),
        },
    )
    visible = [
        c + i + 1
        for c, n in zip(cached, lengths, strict=True)
        for i in range(n)
    ]
    np.testing.assert_array_equal(
        selection, golden.expand_topk(pool_ids, visible)
    )


def test_stock_seed_of_no_rows() -> None:
    """A speculative step seeds nothing by passing offsets of zero
    with the rows of the step."""
    x = _stock_inputs(golden.stock_case("ragged"), 0)
    assert x["k"].size
    x["row_offsets"] = np.zeros_like(x["row_offsets"])
    _, out = _execute("seed_tail", _SEED, x)
    np.testing.assert_array_equal(
        out["tail"].view(np.uint16), x["tail"].view(np.uint16)
    )


def test_stock_seed_of_accepted_rows() -> None:
    """A speculative step pads the accepted rows,
    and its offsets stop before the padding."""
    c = golden.stock_case("ragged")
    x = _stock_inputs(c, 0)
    for name in ("k", "gate"):
        padding = np.full((5, golden.DIM), 7, dtype=np.float16)
        x[name] = np.concatenate([x[name], padding])
    assert 0 < x["row_offsets"][-1] < len(x["k"])
    _, out = _execute("seed_tail", _SEED, x)
    c.check_tail(0, out["tail"])
    assert c.ok


# `unmapped` needs a buffer with a page past the cache,
# so the Mojo test runs it.
@pytest.mark.parametrize(
    "case", [case for case in golden.STOCK_CASES if case != "unmapped"]
)
def test_stock_chain(case: str) -> None:
    """The ops in one graph, step by step on one cache and ring."""
    c = golden.stock_case(case)
    for s in range(c.nsteps):
        (pool_ids, selection), out = _execute(
            "chain", _CHAIN, _stock_inputs(c, s)
        )
        c.check_append(s, out["codes"], out["scales"])
        c.check_tail(s, out["tail"])
        c.check_pool_ids(s, pool_ids)
        c.check_selection(s, selection, pool_ids)
        c.finish_step(s)
    assert c.finish()


@pytest.mark.parametrize("op", ["append", "score"])
@pytest.mark.parametrize("stride", ["page_stride", "scales_page_stride"])
def test_stock_page_stride_raises(op: str, stride: str) -> None:
    """Pages with a gap between them are refused, not misread.
    The message names the cache."""
    x = _stock_inputs(golden.stock_case("no_pool"), 0)
    x[stride] = np.asarray([1 << 14], dtype=np.int64)
    cache = r"paged \(scales\)" if stride == "scales_page_stride" else "paged"
    with pytest.raises(Exception, match=f"{cache} on QAIC.*page_stride"):
        _execute(op, _APPEND if op == "append" else _SCORE, x)


_UNSUPPORTED: dict[str, tuple[Callable[[], Graph], str]] = {
    "append_kpool_2": (
        lambda: _stock_graph(
            "append_kpool_2", _APPEND, lambda x: _append(x, 2), kpool=2
        ),
        "only kpool 4 is compiled",
    ),
    "append_head_dim_64": (
        lambda: _stock_graph("append_head_dim_64", _APPEND, _append, dim=64),
        "only head_dim 128 is compiled",
    ),
    "score_heads_16": (
        lambda: _stock_graph("score_heads_16", _SCORE, _score, heads=16),
        "only 32 heads are compiled",
    ),
    "score_depth_64": (
        lambda: _stock_graph("score_depth_64", _SCORE, _score, dim=64),
        "only depth 128 is compiled",
    ),
    "score_kpool_2": (
        lambda: _stock_graph(
            "score_kpool_2", _SCORE, lambda x: _score(x, kpool=2), kpool=2
        ),
        "only kpool 4 is compiled",
    ),
    "score_granularity_64": (
        lambda: _stock_graph(
            "score_granularity_64", _SCORE, lambda x: _score(x, granularity=64)
        ),
        "only one scale per pooled key",
    ),
    "score_k_256": (
        lambda: _stock_graph(
            "score_k_256", _SCORE, lambda x: _score(x, top_k=256)
        ),
        "only k 512 is compiled",
    ),
    "score_null_mask": (
        lambda: _stock_graph(
            "score_null_mask",
            _SCORE,
            lambda x: _score(x, mask=MHAMaskVariant.NULL_MASK),
        ),
        "only the causal mask is compiled",
    ),
    "score_own_group": (
        lambda: _stock_graph(
            "score_own_group", _SCORE, lambda x: _score(x, own_group=True)
        ),
        "own_group is not compiled",
    ),
    "expand_own_group": (
        lambda: _stock_graph(
            "expand_own_group", _EXPAND, lambda x: _expand(x, own_group=True)
        ),
        "own_group is not compiled",
    ),
    "expand_kpool_2": (
        lambda: _stock_graph(
            "expand_kpool_2", _EXPAND, lambda x: _expand(x, kpool=2)
        ),
        "only kpool 4 is compiled",
    ),
    "expand_topk_256": (
        lambda: _stock_graph(
            "expand_topk_256", _EXPAND, _expand, pool_topk=256
        ),
        "only pool_topk 512 is compiled",
    ),
    "expand_no_tail": (
        lambda: _stock_graph(
            "expand_no_tail",
            _EXPAND,
            lambda x: _expand(x, always_select_tail=False),
        ),
        "the tail is always selected",
    ),
    "append_bf16_keys": (
        lambda: _stock_graph(
            "append_bf16_keys",
            _APPEND,
            _append,
            key_dtype=DType.bfloat16,
            ring_dtype=DType.bfloat16,
        ),
        "only fp16 keys and gates are compiled",
    ),
    "append_bf16_ring": (
        lambda: _stock_graph(
            "append_bf16_ring", _APPEND, _append, ring_dtype=DType.bfloat16
        ),
        "the tail ring must have the dtype of the keys",
    ),
    "append_fnuz_codes": (
        lambda: _stock_graph(
            "append_fnuz_codes",
            _APPEND,
            _append,
            codes_dtype=DType.float8_e4m3fnuz,
        ),
        "only e4m3fn keys with fp32 scales",
    ),
    "append_bf16_scales": (
        lambda: _stock_graph(
            "append_bf16_scales", _APPEND, _append, scales_dtype=DType.bfloat16
        ),
        "only e4m3fn keys with fp32 scales",
    ),
    "append_granularity_64": (
        lambda: _stock_graph(
            "append_granularity_64",
            _APPEND,
            lambda x: _append(x, granularity=64),
        ),
        "only one scale per pooled key",
    ),
    "append_page_256": (
        lambda: _stock_graph("append_page_256", _APPEND, _append, page=256),
        "only pages of 128 tokens",
    ),
    "seed_tail_kpool_2": (
        lambda: _stock_graph(
            "seed_tail_kpool_2", _SEED, lambda x: _seed_tail(x, 2), kpool=2
        ),
        "only kpool 4 is compiled",
    ),
    "seed_tail_head_dim_64": (
        lambda: _stock_graph(
            "seed_tail_head_dim_64", _SEED, _seed_tail, dim=64
        ),
        "only head_dim 128 is compiled",
    ),
    "seed_tail_bf16_keys": (
        lambda: _stock_graph(
            "seed_tail_bf16_keys",
            _SEED,
            _seed_tail,
            key_dtype=DType.bfloat16,
            ring_dtype=DType.bfloat16,
        ),
        "only fp16 keys and gates are compiled",
    ),
    "seed_tail_bf16_ring": (
        lambda: _stock_graph(
            "seed_tail_bf16_ring",
            _SEED,
            _seed_tail,
            ring_dtype=DType.bfloat16,
        ),
        "the tail ring must have the dtype of the keys",
    ),
    "quantize_bf16": (
        lambda: _quantize_graph("quantize_bf16", dtype=DType.bfloat16),
        "only fp16 input is compiled",
    ),
    "quantize_fnuz_codes": (
        lambda: _quantize_graph(
            "quantize_fnuz_codes", out_type=DType.float8_e4m3fnuz
        ),
        "only float8_e4m3fn codes are",
    ),
    "quantize_f32_scales": (
        lambda: _quantize_graph(
            "quantize_f32_scales", scales_type=DType.float32
        ),
        "only float8_e8m0fnu scales are compiled",
    ),
    "quantize_width_256": (
        lambda: _quantize_graph("quantize_width_256", width=2 * golden.DIM),
        "rows must have a static width of 128",
    ),
    "quantize_group_64": (
        lambda: _quantize_graph("quantize_group_64", group_size=64),
        "only one scale per row",
    ),
    "quantize_amax_floor": (
        lambda: _quantize_graph("quantize_amax_floor", amax_floor=1e-4),
        "amax_floor is not supported",
    ),
}


@pytest.mark.parametrize("name", list(_UNSUPPORTED))
def test_unsupported_fails_to_compile(name: str) -> None:
    """A configuration the QAIC kernels leave out fails to compile,
    on the assert of its op.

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
    assert _UNSUPPORTED[name][1] in output, output[-4000:]


if __name__ == "__main__":
    # A compile that is rejected needs no device.
    set_virtual_device_api("qaic")
    set_virtual_device_target_arch("aic100")
    set_virtual_device_count(1)
    _session()[0].load(_UNSUPPORTED[sys.argv[1]][0]())
