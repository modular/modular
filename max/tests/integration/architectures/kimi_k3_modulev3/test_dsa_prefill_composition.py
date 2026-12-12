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
"""Pins the composition a multi-row K3.1 prefill step takes at 12 heads/rank.

A prefill step has more than one query row per request, and the KDSA layer
sends it down the same sparse call a decode step takes; at bf16 attention
weights that arm has no one-query-per-sequence constraint (the S=1 refusal
lives in the FP8 arm, which only quantized MLA weights instantiate). Staged,
not compiled, per repo policy: the runtime half belongs to the kernel lane's
GPU target at these shapes.
"""

from __future__ import annotations

from collections.abc import Sequence

from max import functional as F
from max import tree
from max.driver import (
    CPU,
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
    Graph,
    Shape,
    SymbolicDim,
    TensorValue,
)
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.mesh_axis import TP
from max.nn.kv_cache import (
    KVCacheParams,
    KVCacheQuantizationConfig,
    MLAKVCacheParams,
)
from max.pipelines.architectures.kimi_k3_modulev3.layers.dsa_attention import (
    KimiK3DSAAttention,
    tensor_parallel_dsa_attention,
)
from max.pipelines.architectures.kimi_k3_modulev3.layers.mla_attention import (
    KimiK3MLAAttention,
    kimi_k3_mla_prefill_plan,
    tensor_parallel_mla_attention,
)
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    NamedMapping,
    Replicated,
)

# K3.1's attention geometry, from the checkpoint's `text_config`.
HIDDEN = 7168
NUM_HEADS = 96
QK_NOPE_HEAD_DIM = 128
QK_ROPE_HEAD_DIM = 64
V_HEAD_DIM = 128
Q_LORA_RANK = 1536
KV_LORA_RANK = 512
INDEX_NUM_HEADS = 32
INDEX_HEAD_DIM = 128
INDEX_TOPK = 2048
TP_DEGREE = 8
PAGE_SIZE = 128
N_PAGES = 8
# A prefill step: four requests of 64 query rows each, so every request has
# many rows and the step is ragged in the way the sparse arm must handle.
BATCH_SIZE = 4
ROWS_PER_REQUEST = 64
STEP_TOKENS = BATCH_SIZE * ROWS_PER_REQUEST
KV_HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM
Q_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM

SPARSE_OP = "attention.mla.graph.decode.paged.sparse"
DENSE_OP = "attention.mla.graph.prefill.decode.paged"
# The op the layer would stage if it passed a QuantConfig, i.e. if the MLA
# weights were FP8 -- the arm whose S=1 refusal this test exists to keep clear
# of.
FP8_SPARSE_OP = "attention.mla.graph.decode.paged.fp8.sparse"


def _mla_kv_params(devices: Sequence[DeviceRef]) -> MLAKVCacheParams:
    """The MLA latent leaf a K3.1 build declares, keyed for sparse decode."""
    return MLAKVCacheParams(
        dtype=DType.float8_e4m3fn,
        head_dim=KV_HEAD_DIM,
        num_layers=1,
        devices=list(devices),
        num_q_heads=NUM_HEADS,
        page_size=PAGE_SIZE,
        data_parallel_degree=1,
        sparse_indices_stride=INDEX_TOPK,
        sparse_physical_indices=True,
    )


def _indexer_kv_params(devices: Sequence[DeviceRef]) -> MLAKVCacheParams:
    """The indexer's K cache: FP8 keys, one fp32 scale per token."""
    return MLAKVCacheParams(
        dtype=DType.float8_e4m3fn,
        head_dim=INDEX_HEAD_DIM,
        num_layers=1,
        devices=list(devices),
        num_q_heads=NUM_HEADS,
        page_size=PAGE_SIZE,
        data_parallel_degree=1,
        kvcache_quant_config=KVCacheQuantizationConfig(
            scale_dtype=DType.float32,
            quantization_granularity=INDEX_HEAD_DIM,
        ),
    )


def _build_kv_collection(
    kv_params: KVCacheParams,
    batch_size: int,
    n_pages: int,
    mesh: DeviceMesh,
) -> PagedCacheValues:
    """Stages a cache leaf's symbolic inputs as tensors."""
    sym_values = {
        "total_num_pages": n_pages,
        "total_num_scale_pages": n_pages,
        "batch_size": batch_size,
        "max_num_pages": n_pages,
        "steps_remaining": 2,
    }

    def resolve(shape: Shape) -> list[int | str]:
        resolved: list[int | str] = []
        for dim in shape:
            if isinstance(dim, SymbolicDim):
                key = next(k for k in sym_values if dim.name.endswith(k))
                resolved.append(sym_values[key])
            else:
                resolved.append(int(dim))
        return resolved

    values: list[BufferValue | TensorValue] = []
    for per_device_types in kv_params.get_symbolic_inputs():
        for field_type in tree.leaves(per_device_types):
            staged = Tensor.zeros(
                resolve(field_type.shape),
                dtype=field_type.dtype,
                device=field_type.device.to_device(),
            )
            values.append(
                BufferValue(staged)
                if isinstance(field_type, BufferType)
                else TensorValue(staged)
            )
    return PagedCacheValues.from_upstream(
        kv_params.unflatten_kv_inputs(iter(values)),
        DeviceMapping(mesh, (Replicated(),)),
    )


def _stage_prefill_step(devices: list[Accelerator], mesh: DeviceMesh) -> str:
    """Stages a multi-row prefill step of the DSA layer; returns its IR."""
    kv_params = _mla_kv_params([DeviceRef.from_device(d) for d in devices])
    indexer_kv = _indexer_kv_params([DeviceRef.from_device(d) for d in devices])
    with F.lazy(), default_dtype(DType.bfloat16):
        with default_device(mesh):
            layer = tensor_parallel_dsa_attention(
                KimiK3DSAAttention(
                    hidden_size=HIDDEN,
                    num_heads=NUM_HEADS,
                    qk_nope_head_dim=QK_NOPE_HEAD_DIM,
                    qk_rope_head_dim=QK_ROPE_HEAD_DIM,
                    v_head_dim=V_HEAD_DIM,
                    q_lora_rank=Q_LORA_RANK,
                    kv_lora_rank=KV_LORA_RANK,
                    kv_params=kv_params,
                    layer_idx=0,
                    index_n_heads=INDEX_NUM_HEADS,
                    index_head_dim=INDEX_HEAD_DIM,
                    index_topk=INDEX_TOPK,
                    index_rope_dim=0,
                    indexer_quant_config=None,
                ),
                mesh,
            )
        replicated = NamedMapping(mesh, (None,))
        x = Tensor.zeros(
            [STEP_TOKENS, HIDDEN], dtype=DType.bfloat16, device=replicated
        )
        freqs_cis = Tensor.zeros(
            [STEP_TOKENS, QK_ROPE_HEAD_DIM], device=replicated
        )
        input_row_offsets = Tensor.zeros(
            [BATCH_SIZE + 1], dtype=DType.uint32, device=replicated
        )
        out = layer.forward_sparse_latent_ragged(
            x,
            _build_kv_collection(kv_params, BATCH_SIZE, N_PAGES, mesh),
            input_row_offsets,
            freqs_cis,
            _build_kv_collection(indexer_kv, BATCH_SIZE, N_PAGES, mesh),
        )
        assert list(out.shape) == [STEP_TOKENS, HIDDEN]
        return str(Graph.current._mlir_op)


def _stage_dense_step(devices: list[Accelerator], mesh: DeviceMesh) -> str:
    """Stages the same-shaped step of a dense K3 layer, as the control."""
    kv_params = MLAKVCacheParams(
        dtype=DType.float8_e4m3fn,
        head_dim=KV_HEAD_DIM,
        num_layers=1,
        devices=[DeviceRef.from_device(d) for d in devices],
        num_q_heads=NUM_HEADS,
        page_size=PAGE_SIZE,
        data_parallel_degree=1,
    )
    with F.lazy(), default_dtype(DType.bfloat16):
        with default_device(mesh):
            layer = tensor_parallel_mla_attention(
                KimiK3MLAAttention(
                    hidden_size=HIDDEN,
                    num_heads=NUM_HEADS,
                    qk_nope_head_dim=QK_NOPE_HEAD_DIM,
                    qk_rope_head_dim=QK_ROPE_HEAD_DIM,
                    v_head_dim=V_HEAD_DIM,
                    q_lora_rank=Q_LORA_RANK,
                    kv_lora_rank=KV_LORA_RANK,
                    kv_params=kv_params,
                    layer_idx=0,
                ),
                mesh,
            )
        replicated = NamedMapping(mesh, (None,))
        x = Tensor.zeros(
            [STEP_TOKENS, HIDDEN], dtype=DType.bfloat16, device=replicated
        )
        freqs_cis = Tensor.zeros(
            [STEP_TOKENS, QK_ROPE_HEAD_DIM], device=replicated
        )
        input_row_offsets = Tensor.zeros(
            [BATCH_SIZE + 1], dtype=DType.uint32, device=replicated
        )
        kv_collection = _build_kv_collection(
            kv_params, BATCH_SIZE, N_PAGES, mesh
        )
        plan = kimi_k3_mla_prefill_plan(
            kv_params=kv_params,
            kv_collection=kv_collection,
            input_row_offsets=input_row_offsets,
            buffer_size=STEP_TOKENS,
            buffer_length=Tensor.zeros([1], dtype=DType.int32, device=CPU()),
        )
        layer.forward_latent_ragged(
            x, kv_collection, input_row_offsets, plan, freqs_cis
        )
        return str(Graph.current._mlir_op)


def test_multi_row_prefill_stages_the_sparse_decode_op() -> None:
    """A prefill-shaped step at 12 heads/rank is sparse, not dense."""
    set_virtual_device_api("hip")
    set_virtual_device_target_arch("gfx950")
    set_virtual_device_count(TP_DEGREE)
    try:
        devices = [Accelerator(i) for i in range(TP_DEGREE)]
        mesh = DeviceMesh(tuple(devices), (TP_DEGREE,), (TP,))

        ir = _stage_prefill_step(devices, mesh)

        assert SPARSE_OP in ir, "the prefill step did not stage the sparse op"
        assert DENSE_OP not in ir, "the prefill step staged the dense op"
        assert FP8_SPARSE_OP not in ir, (
            "the prefill step staged the FP8 sparse arm, whose AMD kernel is"
            " S=1-only"
        )
        # The sparse call's own parameters: physical selection rows, one
        # selection row per token, causal, no sink, and the per-row selection
        # counts the AMD sparse arm requires -- which is the op's default, so
        # the flag only appears in the IR when a caller passes none.
        assert "physical_indices = true" in ir
        assert f"indices_stride = {INDEX_TOPK} : index" in ir
        assert 'mask_str = "causal"' in ir
        assert "has_topk_lengths = false" not in ir
        assert "has_attn_sink = false" in ir
        # 12 heads per rank at TP8: the per-device query is [rows, 12, 192],
        # and the absorbed weights are per-head slices of that rank's rows.
        assert (
            f"!mo.tensor<[{STEP_TOKENS}, {NUM_HEADS // TP_DEGREE}, {Q_HEAD_DIM}]"
            in ir
        )
        # The absorbed per-head weights follow, `[heads/rank, rank, nope]` and
        # `[heads/rank, v, rank]`, i.e. this rank's 12 heads and not all 96.
        assert (
            f"!mo.tensor<[{NUM_HEADS // TP_DEGREE}, {KV_LORA_RANK}, {QK_NOPE_HEAD_DIM}], bf16"
            in ir
        )

        dense_ir = _stage_dense_step(devices, mesh)
        assert DENSE_OP in dense_ir, "the dense control did not stage its op"
        assert SPARSE_OP not in dense_ir, "the dense control staged a sparse op"
    finally:
        set_virtual_device_count(0)
