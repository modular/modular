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
"""Stages a K3.1 target's speculative verify graph at TP8, without a GPU.

Pins the spec adapter's rebuild of the three-child cache tree (MLA latent,
KDA state, indexer K) -- the tower refuses to run without all three -- through
a 1+K-row verify; the runtime half is the GPU oracle in
``test_dsa_spec_verify.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from max import functional as F
from max.driver import (
    Accelerator,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Dim,
    Graph,
    SymbolicDim,
    TensorType,
    TensorValue,
)
from max.nn.common_layers.mesh_axis import TP
from max.nn.kv_cache import (
    MLAKVCacheParams,
    MultiKVCacheParams,
    RecurrentStateParams,
)
from max.pipelines.architectures.deepseekV3_2_modulev3.layers import (
    indexer as ds_indexer,
)
from max.pipelines.architectures.kimi_k3_modulev3.dsa_config import (
    KimiDSAConfig,
)
from max.pipelines.architectures.kimi_k3_modulev3.dspark.spec_adapters import (
    target_kv_inputs,
)
from max.pipelines.architectures.kimi_k3_modulev3.model import (
    KimiK3Model,
    KimiK3ModelConfig,
    tensor_parallel_kimi_k3_model,
)
from max.pipelines.architectures.kimi_k3_modulev3.state_cache import (
    ATTN_CACHE_KEY,
    INDEXER_CACHE_KEY,
    STATE_CACHE_KEY,
    indexer_cache_params,
    kda_state_regions,
    sparse_mla_cache,
)
from max.pipelines.architectures.qwen3_5.state_cache import (
    ring_len_for_window,
)
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMesh

# Production attention geometry, over a shrunken hidden width: the fused MLA
# kernels bind the 576-wide latent, the indexer's head is 128 wide because its
# FP8 quantization blocks on 128, and 96 query heads over 8 ranks is 12 per
# rank -- the split the sparse arm is served at.
_HIDDEN = 256
_VOCAB = 64
_NUM_HEADS = 96
_QK_NOPE_HEAD_DIM = 128
_QK_ROPE_HEAD_DIM = 64
_V_HEAD_DIM = 128
_Q_LORA_RANK = 1536
_KV_LORA_RANK = 512
_INDEX_NUM_HEADS = 32
_INDEX_HEAD_DIM = 128
_INDEX_TOPK = 2048
_PAGE_SIZE = 128
_INTERMEDIATE = 64
_KDA_NUM_HEADS = 8
_KDA_HEAD_DIM = 32
_KDA_CONV_KERNEL = 4
_TP_DEGREE = 8
# K3.1's DSpark draft width: a verify feeds the anchor plus five drafts.
_NUM_DRAFT_TOKENS = 5
_VERIFY_ROWS = _NUM_DRAFT_TOKENS + 1
_BATCH = 2
_STEP_ROWS = _BATCH * _VERIFY_ROWS
_KV_HEAD_DIM = _KV_LORA_RANK + _QK_ROPE_HEAD_DIM
_N_PAGES = 16

SPARSE_OP = "attention.mla.graph.decode.paged.sparse"
INDEXER_OPS = (
    "attention.mla.indexer.ragged.float8.paged",
    "attention.mla.indexer.ragged.float8.paged.remap",
)


def _config() -> KimiK3ModelConfig:
    """A two-layer tower: one KDA layer, then one gated DSA layer."""
    return KimiK3ModelConfig(
        hidden_size=_HIDDEN,
        vocab_size=_VOCAB,
        num_hidden_layers=2,
        kda_layer_indices=[0],
        full_attn_layer_indices=[1],
        kda_num_heads=_KDA_NUM_HEADS,
        kda_head_dim=_KDA_HEAD_DIM,
        kda_conv_kernel_size=_KDA_CONV_KERNEL,
        kda_gate_lower_bound=None,
        num_attention_heads=_NUM_HEADS,
        qk_nope_head_dim=_QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=_QK_ROPE_HEAD_DIM,
        v_head_dim=_V_HEAD_DIM,
        q_lora_rank=_Q_LORA_RANK,
        kv_lora_rank=_KV_LORA_RANK,
        attn_res_block_size=2,
        first_k_dense_replace=2,
        intermediate_size=_INTERMEDIATE,
        routed_expert_hidden_size=32,
        moe_intermediate_size=16,
        num_experts=1,
        num_experts_per_token=1,
        num_shared_experts=1,
        rms_norm_eps=1e-5,
        situ_beta=1.5,
        situ_linear_beta=1.5,
        dsa=_dsa(),
    )


def _dsa() -> KimiDSAConfig:
    """The checkpoint's ``dsa_config`` block, restricted to this tiny tower."""
    parsed = KimiDSAConfig.from_dsa_config(
        {
            # 1-indexed, as the checkpoint states them.
            "dsa_layers": [2],
            "index_topk": _INDEX_TOPK,
            "index_head_dim": _INDEX_HEAD_DIM,
            "index_num_heads": _INDEX_NUM_HEADS,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        },
        text_config={},
        num_hidden_layers=2,
        full_attn_layers=[2],
    )
    assert parsed is not None
    return parsed


def _cache_tree(
    devices: list[DeviceRef], *, kv_dtype: DType = DType.bfloat16
) -> MultiKVCacheParams:
    """The tree a speculative K3.1 build declares, in the config's own order.

    ``KimiK3Config.construct_kv_params`` builds the three children in this
    order -- MLA latent, KDA state, indexer K -- and stamps every attention
    leaf with the draft width the verify window is sized for.
    """
    dsa = _dsa()
    mla = MLAKVCacheParams(
        dtype=kv_dtype,
        head_dim=_KV_HEAD_DIM,
        num_layers=1,
        devices=devices,
        num_q_heads=_NUM_HEADS,
        page_size=_PAGE_SIZE,
        data_parallel_degree=1,
        speculative_method="dspark",
        num_draft_tokens=_NUM_DRAFT_TOKENS,
    )
    attn = sparse_mla_cache(mla, index_topk=dsa.index_topk)
    indexer = indexer_cache_params(
        attn,
        num_layers=dsa.num_dsa_layers,
        index_head_dim=dsa.index_head_dim,
        dtypes=dsa.indexer_cache_dtypes,
    )
    state = RecurrentStateParams(
        regions=kda_state_regions(
            num_kda_layers=1,
            conv_dim=3 * _KDA_NUM_HEADS * _KDA_HEAD_DIM,
            conv_kernel_size=_KDA_CONV_KERNEL,
            num_heads=_KDA_NUM_HEADS,
            head_dim=_KDA_HEAD_DIM,
            conv_dtype=DType.bfloat16,
            recurrent_dtype=DType.float32,
            num_devices=len(devices),
            ring_len=ring_len_for_window(_VERIFY_ROWS),
        ),
        devices=attn.devices,
        data_parallel_degree=attn.data_parallel_degree,
    )
    return MultiKVCacheParams.from_params(
        {
            ATTN_CACHE_KEY: attn,
            STATE_CACHE_KEY: state,
            INDEXER_CACHE_KEY: indexer,
        }
    )


def _resolved(shape: Sequence[Dim]) -> list[int]:
    """Resolves a symbolic cache shape to the small extents this test stages."""
    sym_values = {
        "total_num_pages": _N_PAGES,
        "total_num_scale_pages": _N_PAGES,
        "max_num_pages": _N_PAGES,
        "batch_size": _BATCH,
        "steps_remaining": 2,
        # The state leaves number their pool rows and their [layers, batch]
        # row-id tables; any extent the kernels never index past will do.
        "rows": _BATCH * 8,
    }
    resolved: list[int] = []
    for dim in shape:
        if not isinstance(dim, SymbolicDim):
            resolved.append(int(dim))
            continue
        match = next(
            (key for key in sym_values if dim.name.endswith(key)), None
        )
        assert match is not None, f"unresolved cache dim {dim.name}"
        resolved.append(sym_values[match])
    return resolved


def _staged(values: TensorType | BufferType) -> Tensor:
    """Stages one cache input type as a real zero tensor on its device."""
    return Tensor.zeros(
        _resolved(values.shape),
        dtype=values.dtype,
        device=values.device.to_device(),
    )


def _stage_verify(mesh: DeviceMesh, *, kv_dtype: DType = DType.bfloat16) -> str:
    """Stages the tower's 1+K-row verify through the spec adapter.

    Returns:
        The staged graph's IR, as the tensor API's current graph holds it.
    """
    devices = list(mesh.devices)
    params = _cache_tree(
        [DeviceRef.from_device(d) for d in devices], kv_dtype=kv_dtype
    )
    config = _config()
    with F.lazy(), default_dtype(DType.bfloat16):
        with default_device(mesh):
            model = KimiK3Model(config, kv_params=params)
            tensor_parallel_kimi_k3_model(model, mesh)

        # The tower broadcasts the batch inputs across the mesh itself, so
        # they arrive from one device rather than as a distributed tensor.
        source = devices[0]
        staged = [
            BufferValue(_staged(leaf))
            if isinstance(leaf, BufferType)
            else TensorValue(_staged(leaf))
            for leaf in params.flattened_kv_inputs()
        ]
        kv_tree = params.unflatten_kv_inputs(iter(staged))
        tokens = Tensor.zeros([_STEP_ROWS], dtype=DType.int64, device=source)
        offsets = np.zeros(_BATCH + 1, np.uint32)
        offsets[1:] = np.cumsum([_VERIFY_ROWS] * _BATCH)
        input_row_offsets = Tensor(offsets, dtype=DType.uint32, device=source)
        # The host's verify rows: each request's whole K+1-row window,
        # placed on the mesh the tower gathers against.
        logit_rows = Tensor(np.arange(_STEP_ROWS, dtype=np.int32)).to(mesh)
        # What `KimiK3BlockTarget` hands the tower: the adapter's rebuild of the
        # tree, then the host MLA extent the plan would read.
        batch = SimpleNamespace(
            kv_collections=kv_tree[ATTN_CACHE_KEY],
            passthrough_kv={
                name: kv_tree[name]
                for name in params.children
                if name != ATTN_CACHE_KEY
            },
        )
        leaves = target_kv_inputs(model, cast(Any, batch))
        extent = Tensor.zeros(
            [1], dtype=DType.int32, device=DeviceRef.CPU().to_device()
        )
        outputs = model(tokens, logit_rows, input_row_offsets, *leaves, extent)
        assert list(outputs.logits.shape) == [_STEP_ROWS, _VOCAB]
        return str(Graph.current._mlir_op)


def test_the_verify_graph_carries_the_indexer_beside_the_sparse_attention() -> (
    None
):
    """A K3.1 target's verify stages the sparse attention and the indexer.

    The cache tree has three children and the tower refuses a tree without the
    indexer's, so this fails if the spec adapter rebuilds only the primary and
    the KDA state -- the shape that leaves a K3.1 verify dead before its first
    kernel.
    """
    set_virtual_device_api("hip")
    set_virtual_device_target_arch("gfx950")
    set_virtual_device_count(_TP_DEGREE)
    try:
        devices = [Accelerator(i) for i in range(_TP_DEGREE)]
        mesh = DeviceMesh(tuple(devices), (_TP_DEGREE,), (TP,))

        ir = _stage_verify(mesh)

        assert SPARSE_OP in ir, "the verify did not stage the sparse attention"
        assert any(op in ir for op in INDEXER_OPS), (
            "the verify did not stage the indexer, so it never selected rows"
        )
        # The selection the sparse attention reads: physical cache rows at the
        # checkpoint's width, causal.
        assert "physical_indices = true" in ir
        assert f"indices_stride = {_INDEX_TOPK} : index" in ir
        assert 'mask_str = "causal"' in ir
        # 12 heads per rank at TP8 over the whole 1+K window, and the absorbed
        # weights as that rank's per-head slices.
        heads_per_rank = _NUM_HEADS // _TP_DEGREE
        assert (
            f"!mo.tensor<[{_STEP_ROWS}, {heads_per_rank},"
            f" {_QK_NOPE_HEAD_DIM + _QK_ROPE_HEAD_DIM}]" in ir
        ), "the verify's query is not 12 heads per rank over the window"
        assert (
            f"!mo.tensor<[{heads_per_rank}, {_KV_LORA_RANK},"
            f" {_QK_NOPE_HEAD_DIM}], bf16" in ir
        ), "the absorbed weights are not this rank's 12 heads"
        # The indexer's key tail -- the biased LayerNorm, the per-token UE8M0
        # quantize and both cache stores -- is one launch. The checkpoint's
        # `index_rope_dim` is 0 and its quantization granularity is the whole
        # 128-wide head, which is the shape the fused path is gated on, so a
        # regression that stops taking it leaves the unfused chain's key-scale
        # store and the separate UE8M0 quantize in the graph.
        stored = ir.count('"indexer.k.norm_quant_store.fp8.paged.ragged"')
        assert stored == _TP_DEGREE, (
            f"the verify stages {stored} fused indexer key stores; expected one"
            f" per rank of the {_TP_DEGREE}-rank tower"
        )
        # The unfused chain's own launches: the key-scale store, and a power-of-two
        # scale quantize reading a `[rows, head_dim]` key. The query's quantize is
        # the same op over `rows * num_heads` rows of `[head_dim]`, so the row
        # count is what tells them apart.
        key_rows = f"!mo.tensor<[{_STEP_ROWS}, {_INDEX_HEAD_DIM}], bf16"
        leftovers = [
            line.strip()
            for line in ir.splitlines()
            if '"kv_cache.store_k_scales.paged.ragged"' in line
            or (
                '"quantization.quantize_dynamic_scaled_float8.pow2_scales"'
                in line
                and key_rows in line
            )
        ]
        assert not leftovers, (
            f"the indexer's key tail still stages {leftovers[:3]}"
        )
    finally:
        set_virtual_device_count(0)


QUERY_TAIL_OP = "indexer.q.rope_quantize.fp8"


def test_an_fp8_latent_cache_still_folds_the_indexer_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The served cache dtype costs the indexer's query tail nothing.

    The served build keeps its latent cache in FP8, and the tower builds the
    NoPE rope table it hands its layers in its rows' dtype rather than the
    cache's. K3 is NoPE, so that table is the identity -- exact in bf16 -- and
    it is the table a layer folds its rope and quantize against. A table
    built in the cache dtype instead leaves the query's chain unfolded.
    """
    set_virtual_device_api("hip")
    set_virtual_device_target_arch("gfx950")
    set_virtual_device_count(_TP_DEGREE)
    try:
        devices = [Accelerator(i) for i in range(_TP_DEGREE)]
        mesh = DeviceMesh(tuple(devices), (_TP_DEGREE,), (TP,))
        monkeypatch.setattr(ds_indexer, "_FUSED_INDEXER_Q_ON_AMD", False)
        plain = _stage_verify(mesh, kv_dtype=DType.float8_e4m3fn)
        monkeypatch.setattr(ds_indexer, "_FUSED_INDEXER_Q_ON_AMD", True)
        folded = _stage_verify(mesh, kv_dtype=DType.float8_e4m3fn)
    finally:
        set_virtual_device_count(0)

    assert QUERY_TAIL_OP not in plain, (
        "the fused query tail is opt-in off CUDA and defaults off"
    )
    folded_count = folded.count(QUERY_TAIL_OP)
    assert folded_count == _TP_DEGREE, (
        f"the folded verify stages {folded_count} fused query tails; expected"
        f" one per rank of the {_TP_DEGREE}-rank tower"
    )
