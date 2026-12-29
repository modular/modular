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
"""The stock sparse attention of one GLM-5.3-Flash layer, on one SoC.

The six stock ops run in one graph, in the order of `PooledIndexer.forward`,
`select_pooled`, and `Glm5NextLatentAttention.attend_core`:
the query quantize, the append, the tail seed, the scorer, the expansion,
and the sparse MLA over the selection.
Each op has its own tests in `test_glm53_indexer_graph.py` and
`test_glm53_ops_graph.py`.
This one checks that the ops order their writes and agree on the selection.
It writes out the indexer chain of `test_glm53_indexer_graph.py`,
since the attention takes its inputs from the same graph.
"""

from __future__ import annotations

from typing import Any

import glm53_golden as mla
import glm53_indexer_golden as indexer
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
    ops,
)
from max.nn._graph_ops import (
    mla_decode_graph,
    mla_fp8_index_top_k,
    mla_kpool_append,
    mla_kpool_expand_topk,
    mla_kpool_seed_tail,
    quantize_dynamic_scaled_float8,
)
from max.nn.attention_mask import MHAMaskVariant
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    MLAKVCacheParams,
    PagedCacheValues,
)
from max.nn.quant_config import (
    InputScaleSpec,
    ScaleGranularity,
    ScaleOrigin,
    WeightScaleSpec,
)

_MUTABLE = ("codes", "scales", "tail", "pool")


def _input_types(
    heads: int, dev: DeviceRef, params: MLAKVCacheParams
) -> dict[str, TensorType | BufferType]:
    """Every length is symbolic, so one compile serves every step."""
    cpu = DeviceRef.CPU()
    f16, f32, u32 = DType.float16, DType.float32, DType.uint32
    keys = [indexer.HEADS, indexer.DIM]
    index_page = [1, indexer.LAYERS, indexer.PAGE, 1]
    ring = [2, indexer.KPOOL, indexer.DIM]
    latent, qk, v = mla.MLA_DIM, mla.STOCK_MLA_QK, mla.STOCK_MLA_V
    rope, row = mla.STOCK_MLA_ROPE, mla.STOCK_MLA_ROW
    return {
        # Both caches share the step's layout.
        "row_offsets": TensorType(u32, ["offsets"], dev),
        "cache_lengths": TensorType(u32, ["batch"], dev),
        "max_prompt_length": TensorType(u32, [1], cpu),
        "max_cache_length": TensorType(u32, [1], cpu),
        "page_stride": TensorType(DType.int64, [1], cpu),
        # The indexer.
        "index_k": TensorType(f16, ["rows", indexer.DIM], dev),
        "gate": TensorType(f16, ["rows", indexer.DIM], dev),
        "index_q": TensorType(f16, ["rows", *keys], dev),
        "head_weights": TensorType(f32, ["rows", indexer.HEADS], dev),
        "ape": TensorType(f32, [indexer.KPOOL, indexer.DIM], dev),
        "slots": TensorType(u32, ["batch"], dev),
        "index_lut": TensorType(u32, ["batch", "index_pages"], dev),
        "scales_lut": TensorType(u32, ["batch", "scale_pages"], dev),
        "codes": BufferType(
            DType.float8_e4m3fn,
            ["code_blocks", *index_page, indexer.ROW],
            dev,
        ),
        "scales": BufferType(f32, ["scale_blocks", *index_page, 1], dev),
        "tail": BufferType(f16, ["ring_rows", *ring], dev),
        # The sparse MLA.
        "q": TensorType(f16, ["rows", heads, qk + rope], dev),
        "kv": TensorType(f16, ["rows", row], dev),
        "gamma": TensorType(f16, [latent], dev),
        "freqs": TensorType(f16, ["positions", rope], dev),
        "w_uk": TensorType(f16, [heads, latent, qk], dev),
        "w_uv": TensorType(f16, [heads, v, latent], dev),
        "lut": TensorType(u32, ["batch", "pages"], dev),
        "pool": BufferType(f16, ["blocks", *params.shape_per_block], dev),
    }


def _select(x: dict[str, Any]) -> list[TensorValue]:
    """`PooledIndexer.forward` past its projections, and `select_pooled`:
    the pool ids and the token positions."""
    offsets, cached = x["row_offsets"], x["cache_lengths"]
    block = indexer.DIM
    q = x["index_q"]
    codes, scales = quantize_dynamic_scaled_float8(
        q.reshape((-1, block)),
        InputScaleSpec(
            granularity=ScaleGranularity.BLOCK,
            origin=ScaleOrigin.DYNAMIC,
            dtype=DType.float32,
            block_size=(1, block),
        ),
        WeightScaleSpec(
            granularity=ScaleGranularity.BLOCK,
            dtype=DType.float32,
            block_size=(block, block),
        ),
        scales_type=DType.float8_e8m0fnu,
        group_size_or_per_token=block,
        out_type=DType.float8_e4m3fn,
    )
    # The op pads the scales past the quantized rows.
    rows = codes.shape[0]
    scales = scales[:, (slice(0, TensorValue(rows)), rows)]
    scales = scales.reshape((q.shape[0], q.shape[1])).cast(DType.float32)
    cache = PagedCacheValues(
        kv_blocks=x["codes"],
        cache_lengths=cached,
        lookup_table=x["index_lut"],
        max_prompt_length=x["max_prompt_length"],
        max_cache_length=x["max_cache_length"],
        page_stride=x["page_stride"],
        kv_scales=x["scales"],
        scales_page_stride=x["page_stride"],
        scales_lookup_table=x["scales_lut"],
    )
    layer = ops.constant(
        indexer.LAYER, dtype=DType.uint32, device=DeviceRef.CPU()
    )
    # The append reads the ring before the seed reuses its slots.
    mla_kpool_append(
        x["tail"],
        x["index_k"],
        x["gate"],
        x["ape"],
        offsets,
        x["slots"],
        cache,
        layer,
        indexer.KPOOL,
        block,
    )
    mla_kpool_seed_tail(
        x["tail"],
        x["index_k"],
        x["gate"],
        offsets,
        cached,
        x["slots"],
        indexer.KPOOL,
    )
    pool_ids = mla_fp8_index_top_k(
        codes.reshape(q.shape),
        x["head_weights"] * scales * indexer.SOFTMAX_SCALE,
        offsets,
        cache,
        layer,
        indexer.POOL_TOPK,
        block,
        MHAMaskVariant.CAUSAL_MASK,
        kpool=indexer.KPOOL,
        deterministic=True,
    )
    return [
        pool_ids,
        mla_kpool_expand_topk(pool_ids, offsets, cached, indexer.KPOOL, True),
    ]


def _attend(
    x: dict[str, Any],
    selection: TensorValue,
    params: MLAKVCacheParams,
    dev: DeviceRef,
) -> TensorValue:
    """`Glm5NextLatentAttention.attend_core` past its projections."""
    cpu = DeviceRef.CPU()
    width = mla.MLA_SELECTION_WIDTH
    i64 = DType.int64
    return mla_decode_graph(
        q=x["q"],
        kv=x["kv"],
        input_row_offsets=x["row_offsets"],
        freqs_cis=x["freqs"],
        kv_norm_gamma=x["gamma"],
        w_uk=x["w_uk"],
        w_uv=x["w_uv"],
        kv_params=params,
        kv_collection=KVCacheInputsPerDevice(
            kv_blocks=x["pool"],
            cache_lengths=x["cache_lengths"],
            lookup_table=x["lut"],
            max_prompt_length=x["max_prompt_length"],
            max_cache_length=x["max_cache_length"],
            page_stride=x["page_stride"],
        ),
        layer_idx=ops.constant(mla.MLA_LAYER, dtype=DType.uint32, device=cpu),
        mask_variant=MHAMaskVariant.CAUSAL_MASK,
        scale=mla.MLA_SCALE,
        epsilon=mla.MLA_EPS,
        v_head_dim=mla.STOCK_MLA_V,
        # The two dispatch records only steer GPU launches.
        scalar_args=ops.constant([0, 0, 0], dtype=i64, device=dev),
        num_partitions_scalar=ops.constant([1], dtype=i64, device=cpu),
        sparse_indices=selection,
        sparse_indices_stride=width,
        sparse_topk_lengths=ops.broadcast_to(
            ops.constant(width, dtype=DType.int32, device=dev),
            [selection.shape[0]],
        ),
        physical_indices=False,
        index_kpool=mla.MLA_KPOOL,
        index_pool_topk=mla.MLA_POOL_TOPK,
        index_kpool_select_tail=True,
        selection_lag=0,
        nope_inputs=False,
    )


def _layer_graph(heads: int, dev: DeviceRef) -> tuple[Graph, list[str]]:
    """The graph and the names of its inputs, in order."""
    params = MLAKVCacheParams(
        dtype=DType.float16,
        head_dim=mla.STOCK_MLA_ROW,
        num_layers=mla.MLA_LAYERS,
        page_size=mla.MLA_PAGE,
        devices=[dev],
        num_q_heads=heads,
    )
    types = _input_types(heads, dev, params)
    with Graph(
        f"stock_dsa_layer_h{heads}", input_types=list(types.values())
    ) as graph:
        x = {
            name: v.buffer if isinstance(v, BufferValue) else v.tensor
            for name, v in zip(types, graph.inputs, strict=True)
        }
        pool_ids, selection = _select(x)
        graph.output(pool_ids, selection, _attend(x, selection, params, dev))
    return graph, list(types)


def _step_inputs(
    ix: indexer.StockCase, s: int, heads: int
) -> tuple[dict[str, np.ndarray], mla.StockMlaCase]:
    """The step's inputs, and the sparse MLA case they come from.

    Its queries aim at positions of the float reference's selection,
    so a selection that reaches the attention wrong changes the output.
    """
    st = ix.step(s)
    pool_ids = np.full((st["total"], indexer.POOL_TOPK), -1, dtype=np.int32)
    lengths = ix.spec.steps[s]
    rows = mla.stock_mla_positions(lengths, ix.done)
    for t, (b, pos) in enumerate(rows):
        ids = np.sort(ix.float_selection(b, pos))
        pool_ids[t, : ids.size] = ids
    c = mla.stock_mla_case(
        heads,
        lengths,
        list(ix.done),
        seed=800 + s,
        selection=indexer.expand_topk(pool_ids, [pos + 1 for _, pos in rows]),
    )
    return {
        **c,
        "page_stride": np.asarray([-1], dtype=np.int64),
        "index_k": st["k"],
        "gate": st["gate"],
        "index_q": st["q"],
        "head_weights": st["w"],
        "ape": ix.ape,
        "slots": ix.slots,
        "index_lut": ix.lut,
        "scales_lut": ix.scales_lut,
        "codes": ix.codes,
        "scales": ix.scales,
        "tail": ix.tail,
    }, c


def _host(buffer: Buffer) -> np.ndarray:
    if buffer.dtype == DType.float8_e4m3fn:
        buffer = buffer.view(DType.uint8)
    return buffer.to(CPU()).to_numpy()


@pytest.mark.parametrize("heads", [16, 64])
def test_stock_dsa_layer(heads: int) -> None:
    """A long prefill chunk, decode rows past 2051 visible tokens,
    and an idle sequence in each batch,
    step by step on one index cache and ring."""
    accel = Accelerator(0)
    graph, names = _layer_graph(heads, DeviceRef.from_device(accel))
    model = InferenceSession(devices=[accel]).load(graph)
    ix = indexer.stock_case("ragged")
    failed = []
    for s in range(ix.nsteps):
        host, c = _step_inputs(ix, s, heads)
        bufs = {}
        for name, device in zip(names, model.input_devices, strict=True):
            buffer = Buffer.from_numpy(np.ascontiguousarray(host[name]))
            if name == "codes":
                buffer = buffer.view(DType.float8_e4m3fn)
            bufs[name] = buffer.to(device)
        pool_ids, selection, out = map(_host, model.execute(*bufs.values()))
        after = {name: _host(bufs[name]) for name in _MUTABLE}

        ix.check_append(s, after["codes"], after["scales"])
        ix.check_tail(s, after["tail"])
        ix.check_pool_ids(s, pool_ids)
        ix.check_selection(s, selection, pool_ids)
        # The indexer's checks grade the selection,
        # so the attention is graded on the positions it was given.
        ref = mla.stock_mla_ref(
            c["q"],
            c["kv"],
            c["gamma"],
            c["freqs"],
            c["w_uk"],
            c["w_uv"],
            c["pool"],
            c["lut"],
            ix.spec.steps[s],
            list(ix.done),
            selection,
        )
        label = f"stock layer {heads} heads step {s}"
        for ok, line in (
            mla.stock_mla_out_report(f"{label} out", out, ref["out"]),
            mla.stock_mla_pool_report(f"{label} pool", after["pool"], c),
        ):
            print(line)
            if not ok:
                failed.append(line)
        ix.finish_step(s)
    assert ix.finish()
    assert not failed, "\n".join(failed)
