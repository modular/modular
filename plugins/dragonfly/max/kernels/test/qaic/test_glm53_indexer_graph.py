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
`glm53_indexer_golden.py`."""

from __future__ import annotations

import glm53_indexer_golden as golden
import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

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
