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
"""The DFly2 correction's fused context read, against its float32 formula.

The fused read runs the sparse MLA decode kernel over the cache's physical
rows; the host read is the eager formula it must match. The kernel's numerics
are the kernel tests'; this pins the wiring: the packed ``-1`` tail masks, and
the dummy row lands on the drafter's own slot.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from dfly_fixtures import (
    CORRECTION_WEIGHT_NAMES,
    correction_config,
)
from max import tree
from max.driver import (
    Accelerator,
    Buffer,
    accelerator_api,
    accelerator_count,
)
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import MLAKVCacheParams
from max.pipelines.architectures.glm5_next.dfly import Glm5NextDFlyCorrection
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.realization_context import GraphRealizationContext
from max.tensor.sharding import DeviceMapping, DeviceMesh
from max.tensor.tensor import realization_context
from test_common.graph_utils import is_b100_b200
from test_common.simple_kv_cache import paged_kv_cache_inputs


@pytest.mark.skipif(
    accelerator_count() == 0
    or not (is_b100_b200() or accelerator_api() == "hip"),
    reason="the sparse MLA decode arm runs on SM100-class or AMD GPUs",
)
def test_fused_context_read_matches_the_float32_formula() -> None:
    """The fused read matches the eager float32 formula in BF16.

    Both reads see the same query, selection and cache; the fused one
    runs the sparse MLA decode kernel over the physical rows. The rows
    carry the kernel's packed ``-1`` tail, so the read must mask them by
    the counts it passes. The read stores its dummy row at the anchor,
    the slot a real step's drafter wrote: the sentinel there proves the
    store landed on it and no live read saw it.
    """
    batch, topk = 2, 8
    heads, kv_lora, nope = 16, 512, 128
    page_size = 128
    kv_params = MLAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=kv_lora,
        num_layers=1,
        page_size=page_size,
        devices=[DeviceRef.GPU()],
        num_q_heads=heads,
    )
    device = Accelerator(0)
    gen = torch.Generator().manual_seed(7)
    # The pool holds one page past the batch's, for the null block.
    blocks = (
        torch.randn((batch + 2, *kv_params.shape_per_block), generator=gen)
        * 0.5
    ).to(torch.bfloat16)
    # In a real step this slot holds the drafter's own latent; the sentinel
    # shows the read's dummy write lands on it.
    store_pos = 64
    blocks[0, 0, 0, store_pos, 0, :] = 7.0
    blocks_np = blocks.float().numpy()
    # Committed context rows only, below the anchor the store lands on,
    # with the sparse kernels' packed -1 tail.
    rows_np = np.array(
        [
            [3, 11, 27, 5, 60, -1, -1, -1],
            [0, 7, 15, 22, 40, 51, 9, 18],
        ],
        np.int32,
    )
    keys_np = blocks_np[rows_np // page_size, 0, 0, rows_np % page_size, 0]
    q_np = (torch.randn((batch, heads, nope), generator=gen) * 0.1).to(
        torch.bfloat16
    )
    offsets_np = np.arange(batch + 1, dtype=np.uint32)

    mesh = DeviceMesh((device,), (1,), ("tp",))
    replicated = DeviceMapping.replicated(mesh)
    with Graph(
        "dfly_fused_context_read",
        input_types=[
            TensorType(DType.bfloat16, [batch, heads, nope], DeviceRef.GPU()),
            TensorType(DType.bfloat16, [batch, topk, kv_lora], DeviceRef.GPU()),
            TensorType(DType.int32, [batch, topk], DeviceRef.GPU()),
            TensorType(DType.uint32, [batch + 1], DeviceRef.GPU()),
            *tree.leaves(kv_params.get_symbolic_inputs()[0]),
        ],
    ) as graph:
        ctx = GraphRealizationContext(graph)
        with (
            realization_context(ctx),
            ctx,
            default_device(device),
            default_dtype(DType.bfloat16),
        ):
            ops.random.set_seed(0)
            correction = Glm5NextDFlyCorrection(
                correction_config(
                    num_heads=16,
                    kv_lora_rank=512,
                    qk_nope_head_dim=128,
                    v_head_dim=128,
                    mla_latent_pad_to=512,
                )
            )
            rng = np.random.default_rng(23)
            for name in CORRECTION_WEIGHT_NAMES:
                shape = tuple(
                    int(d) for d in getattr(correction, name).weight.shape
                )
                drawn = torch.from_numpy(
                    (rng.standard_normal(shape) * 0.02).astype(np.float32)
                ).to(torch.bfloat16)
                getattr(correction, name).weight = Tensor(drawn)
            q_in, k_in, r_in, o_in = (
                Tensor.from_graph_value(value) for value in graph.inputs[:4]
            )
            kv = PagedCacheValues.from_upstream(
                [kv_params.unflatten_kv_inputs(iter(graph.inputs[4:]))[0]],
                replicated,
            )
            freqs = Tensor.from_graph_value(
                ops.constant(
                    0, DType.bfloat16, device=DeviceRef.GPU()
                ).broadcast_to([1, 1])
            )
            fused = correction.read_context_fused(
                q_in,
                kv,
                kv_params,
                Tensor.from_graph_value(
                    ops.constant(0, DType.uint32, device=DeviceRef.CPU())
                ),
                freqs,
                o_in,
                r_in,
            )
            host = correction.read_context_host(q_in, k_in, r_in)
            graph.output(host, fused)
    # The graph compiles before the first device allocation, so the
    # precompiled artifact serves it.
    compiled = InferenceSession(devices=[device]).load(graph)
    kv_inputs = paged_kv_cache_inputs(
        kv_params,
        [1] * batch,
        cache_lengths=[64] * batch,
        total_num_pages=batch + 1,
    )
    kv_blocks = Buffer.from_dlpack(blocks).to(device)
    kv_inputs = replace(kv_inputs, kv_blocks=kv_blocks)
    got_host, got_fused = compiled.execute(
        Buffer.from_dlpack(q_np).to(device),
        Buffer.from_dlpack(torch.from_numpy(keys_np).to(torch.bfloat16)).to(
            device
        ),
        Buffer.from_numpy(rows_np).to(device),
        Buffer.from_numpy(offsets_np).to(device),
        *tree.leaves(kv_inputs),
    )
    np.testing.assert_allclose(
        torch.from_dlpack(got_fused).cpu().float().numpy(),
        torch.from_dlpack(got_host).cpu().float().numpy(),
        rtol=2e-2,
        atol=2e-2,
    )
    # The dummy store landed on the drafter's slot, and the match above
    # shows no live read saw it: the host formula reads committed rows.
    written = torch.from_dlpack(kv_blocks).cpu().float().numpy()
    assert not written[0, 0, 0, store_pos, 0, :].any()
