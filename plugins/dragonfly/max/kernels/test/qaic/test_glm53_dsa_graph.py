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
"""`attention.glm53.dsa`'s decode step through `ops.inplace_custom` on one
SoC, next to the separate ops it replaces in the same graph.

Per case of `glm53_dsa_golden.py`, a prefill graph runs the indexer ops on
two copies of the index cache and tail ring. Each decode step runs one graph
holding both paths: copy A through the indexer ops,
`attention.glm53.mla.store_latent` and `attention.glm53.mla.sparse`, copy B through the
fused op. The index cache and the tail ring must agree bit for
bit, stored latents to one fp16 ulp (see `_MAX_ULP`), the output bit for bit
while the latents agree and to the attention tolerance after, and copy B is
checked against the goldens.
"""

from __future__ import annotations

import glm53_dsa_golden as dsa
import glm53_golden as mla
import glm53_indexer_golden as golden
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

_POOL_PARAMS = {"head_dim": golden.DIM, "kpool": golden.KPOOL}
_F16, _F32, _U32, _I32 = DType.float16, DType.float32, DType.uint32, DType.int32
_MAX_ULP = 1
"""Stored latent elements may differ by one fp16 ulp between the separately
compiled `attention.glm53.mla.store_latent` and the fused op, which graph
compilation rounds apart (both stay within an ulp of the golden)."""


def _step_types(c: golden.Case, dev: DeviceRef, rows: str | int) -> list:
    b = c.batch
    cpu = DeviceRef.CPU()
    return [
        TensorType(_F16, [rows, golden.DIM], dev),  # k
        TensorType(_F16, [rows, golden.DIM], dev),  # gate
        TensorType(_F16, [rows, golden.HEADS, golden.DIM], dev),  # q
        TensorType(_F32, [rows, golden.HEADS], dev),  # qs
        TensorType(_U32, [b + 1], dev),  # input_row_offsets
        TensorType(_U32, [b], dev),  # cache_lengths
        TensorType(_U32, [b + 1], dev),  # pool_row_offsets
        TensorType(_U32, [b + 1], dev),  # ring row offsets
        TensorType(_I32, [b], dev),  # first_pool
        TensorType(_U32, [b], dev),  # slot_idx
        TensorType(_F32, [golden.KPOOL, golden.DIM], dev),  # ape
        TensorType(_U32, list(c.lut.shape), dev),  # index lookup table
        TensorType(_U32, [1], cpu),  # max_prompt_length
        TensorType(_U32, [1], cpu),  # max_cache_length
    ]


def _index_types(c: golden.Case, dev: DeviceRef) -> list:
    codes, scales, tail = golden.cache_buffers(c)
    return [
        BufferType(DType.int8, list(codes.shape), dev),
        BufferType(_F16, list(scales.shape), dev),
        BufferType(_F16, list(tail.shape), dev),
    ]


def _indexer(
    step: list[TensorValue],
    cache: list[BufferValue],
    layer: TensorValue,
    dev: DeviceRef,
) -> TensorValue:
    """The indexer ops as `layers/mla.py` chains them; the selection."""
    k, gate, q, qs, iro, cl, pro, ring_off, first, slots, ape, lut = step[:12]
    maxp, maxc = step[12], step[13]
    codes, scales, tail = cache
    b = cl.shape[0]
    ring_pooled, closed = ops.inplace_custom(
        "attention.glm53.indexer.kpool_ring_close",
        device=dev,
        values=[tail, k, gate, ape, iro, cl, slots],
        out_types=[
            TensorType(_F16, [b, golden.DIM], dev),
            TensorType(_I32, [b], dev),
        ],
        parameters=_POOL_PARAMS,
    )
    ops.inplace_custom(
        "attention.glm53.indexer.store_pooled",
        device=dev,
        values=[ring_pooled, ring_off, closed, codes, scales, lut, layer],
    )
    pooled = ops.custom(
        "attention.glm53.indexer.kpool_compress",
        device=dev,
        values=[k, gate, ape, iro, pro, cl],
        out_types=[
            TensorType(_F16, [k.shape[0] // golden.KPOOL, golden.DIM], dev)
        ],
        parameters=_POOL_PARAMS,
    )[0]
    ops.inplace_custom(
        "attention.glm53.indexer.kpool_seed_tail",
        device=dev,
        values=[tail, k, gate, iro, cl, slots],
        parameters=_POOL_PARAMS,
    )
    ops.inplace_custom(
        "attention.glm53.indexer.store_pooled",
        device=dev,
        values=[pooled, pro, first, codes, scales, lut, layer],
    )
    pool_ids = ops.inplace_custom(
        "attention.glm53.indexer.score_topk",
        device=dev,
        values=[q, qs, iro, codes, scales, cl, lut, maxp, maxc, layer],
        out_types=[TensorType(_I32, [q.shape[0], golden.POOL_TOPK], dev)],
        parameters={
            "num_heads": golden.HEADS,
            "depth": golden.DIM,
            "k": golden.POOL_TOPK,
            "kpool": golden.KPOOL,
        },
    )[0]
    return ops.custom(
        "attention.glm53.indexer.kpool_expand_topk",
        device=dev,
        values=[pool_ids, iro, cl],
        out_types=[TensorType(_I32, [q.shape[0], golden.WIDTH], dev)],
        parameters={
            "kpool": golden.KPOOL,
            "pool_topk": golden.POOL_TOPK,
            "always_select_tail": True,
        },
    )[0]


def _prefill_graph(c: golden.Case, dev: DeviceRef) -> Graph:
    with Graph(
        f"glm53_dsa_prefill_{c.name}",
        input_types=_step_types(c, dev, "T") + _index_types(c, dev),
    ) as graph:
        values = list(graph.inputs)
        layer = ops.constant(golden.LAYER, dtype=_U32, device=DeviceRef.CPU())
        selection = _indexer(
            [v.tensor for v in values[:14]],
            [v.buffer for v in values[14:]],
            layer,
            dev,
        )
        graph.output(selection)
    return graph


def _decode_graph(case: dsa.DsaCase, dev: DeviceRef) -> Graph:
    c = case.ix
    b = c.batch
    pool_type = BufferType(_F16, list(case.pool.shape), dev)
    mla_types = [
        TensorType(_F16, [b, mla.MLA_DIM], dev),  # latent
        TensorType(_F16, [mla.MLA_DIM], dev),  # gamma
        TensorType(_F16, [b, mla.MLA_HEADS, mla.MLA_DIM], dev),  # q_latent
        TensorType(_U32, list(case.mla_lut.shape), dev),  # latent lookup
    ]
    with Graph(
        f"glm53_dsa_decode_{c.name}",
        input_types=_step_types(c, dev, b)
        + mla_types
        + _index_types(c, dev)
        + [pool_type]
        + _index_types(c, dev)
        + [pool_type],
    ) as graph:
        values = list(graph.inputs)
        step = [v.tensor for v in values[:14]]
        latent, gamma, q_latent, mla_lut = (v.tensor for v in values[14:18])
        cache_a = [v.buffer for v in values[18:21]]
        pool_a = values[21].buffer
        cache_b = [v.buffer for v in values[22:25]]
        pool_b = values[25].buffer
        layer = ops.constant(golden.LAYER, dtype=_U32, device=DeviceRef.CPU())
        k, gate, q, qs, iro, cl, pool_offsets, ring_offsets, first = step[:9]
        slots, ape, index_lut, max_prompt, max_cache = step[9:14]

        selection = _indexer(step, cache_a, layer, dev)
        ops.inplace_custom(
            "attention.glm53.mla.store_latent",
            device=dev,
            values=[latent, gamma, pool_a, iro, cl, mla_lut, layer],
            parameters={"epsilon": mla.MLA_EPS},
        )
        out_type = TensorType(_F16, [b, mla.MLA_HEADS, mla.MLA_DIM], dev)
        out_a = ops.inplace_custom(
            "attention.glm53.mla.sparse",
            device=dev,
            values=[q_latent, iro, pool_a, cl, mla_lut, selection, layer],
            out_types=[out_type],
            parameters={"num_heads": mla.MLA_HEADS, "scale": mla.MLA_SCALE},
        )[0]
        # `qs` is the golden's own, so both of its factors are 1.
        out_b = ops.inplace_custom(
            "attention.glm53.dsa",
            device=dev,
            values=[
                latent,
                gamma,
                q_latent,
                q,
                qs,
                k,
                gate,
                ape,
                iro,
                pool_b,
                cl,
                mla_lut,
                cache_b[2],
                slots,
                cache_b[0],
                cache_b[1],
                cl,
                index_lut,
                pool_offsets,
                ring_offsets,
                first,
                max_prompt,
                max_cache,
                layer,
            ],
            out_types=[out_type],
            parameters={
                "num_heads": mla.MLA_HEADS,
                "scale": mla.MLA_SCALE,
                "epsilon": mla.MLA_EPS,
                "qs_head_scale": 1.0,
                "qs_dim_scale": 1.0,
            },
        )[0]
        graph.output(selection, out_a, out_b)
    return graph


def _step_host(c: golden.Case, st: dict) -> list[np.ndarray]:
    return [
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


def _host(buffer: Buffer) -> np.ndarray:
    return buffer.to(CPU()).to_numpy()


@pytest.mark.parametrize("name", ["b1_ctx8192", "b8_mixed", "b20_mixed"])
def test_dsa_decode_core_graph(name: str) -> None:
    accel = Accelerator(0)
    session = InferenceSession(devices=[accel])
    dev = DeviceRef.from_device(accel)
    case = dsa.dsa_case(name)
    c = case.ix
    prefill = session.load(_prefill_graph(c, dev))
    decode = session.load(_decode_graph(case, dev))
    copies = []
    for _ in range(2):
        codes, scales, tail = golden.cache_buffers(c)
        copies.append(
            [Buffer.from_numpy(a).to(accel) for a in (codes, scales, tail)]
            + [Buffer.from_numpy(case.pool.copy()).to(accel)]
        )
    for s in range(c.nsteps):
        st = c.step(s)
        host = _step_host(c, st)
        if not case.is_decode(s):
            bufs = [
                Buffer.from_numpy(np.ascontiguousarray(a)).to(
                    prefill.input_devices[i]
                )
                for i, a in enumerate(host)
            ]
            for copy in copies:
                prefill.execute(*bufs, *copy[:3])
            c.finish_step(s)
            continue
        host += [
            case.latent[s],
            case.gamma,
            case.q_latent[s],
            case.mla_lut,
        ]
        bufs = [
            Buffer.from_numpy(np.ascontiguousarray(a)).to(
                decode.input_devices[i]
            )
            for i, a in enumerate(host)
        ]
        selection, out_a, out_b = decode.execute(*bufs, *copies[0], *copies[1])
        selection = _host(selection)
        out_a, out_b = _host(out_a), _host(out_b)
        a = [_host(x) for x in copies[0]]
        b = [_host(x) for x in copies[1]]
        case.check_decode(
            s,
            selection,
            out_b,
            b[3],
            b[0],
            b[1],
            b[2],
            selection,
            a[3],
            a[0],
            a[1],
            a[2],
            out_a,
            _MAX_ULP,
        )
        c.finish_step(s)
    assert case.finish(_host(copies[1][0]), _host(copies[1][1]))
