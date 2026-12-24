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
"""K3.1's gated DSA layer under decode context parallelism.

CPU-only and compile-free, per repo presubmit policy: the graph-staging case
builds the layer on virtual gfx950 devices and reads the staged IR, and every
other case is config or placement resolution. What the numbers are -- that a
DCP group's merged output equals single-rank attention over the same keys --
is a property of `mla_decode_graph_cp` and the packed all-to-all merge, and is
tested at the ops (`max/tests/integration/tensor/distributed/functional/
test_context_parallel_simulated_cpu.py`, `max/tests/tests/nn/module_v3/
quant_layers/test_quant_mla.py`). What this target pins is the wiring a later
edit could quietly undo: that both cache leaves shard positions the same way,
that the layer attends its own share through the context-parallel op, that the
head projections shard by DCP group, and that every DCP configuration this
architecture cannot serve fails loudly at boot instead of ignoring a flag.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from max import functional as F
from max import tree
from max.driver import (
    CPU,
    Accelerator,
    DeviceSpec,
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
    TensorValue,
)
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.common_layers.mesh_axis import DCP, TP
from max.nn.kv_cache import (
    KVCacheContextParallel,
    KVCacheParams,
    KVCacheQuantizationConfig,
    MLAKVCacheParams,
    MultiKVCacheParams,
)
from max.pipelines.architectures.deepseekV3_2_modulev3.layers import (
    indexer as ds_indexer,
)
from max.pipelines.architectures.kimi_k3_modulev3.layers import (
    dsa_attention,
    mla_attention,
)
from max.pipelines.architectures.kimi_k3_modulev3.layers.dsa_attention import (
    KimiK3DSAAttention,
    tensor_parallel_dsa_attention,
)
from max.pipelines.architectures.kimi_k3_modulev3.model_config import (
    KimiK3Config,
    KimiK31Config,
    _decode_context_parallel,
)
from max.pipelines.lib import KVCacheConfig, PipelineRuntimeConfig
from max.pipelines.speculative import SpeculativeConfig
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    NamedMapping,
    Replicated,
    Sharded,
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
PAGE_SIZE = 128
N_PAGES = 8
# A decode step: one row per request.
BATCH_SIZE = 4
KV_HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM

# The context-parallel decode op: the sparse decode with the CP latent store,
# which is the only one a DCP rank may run.
CP_DECODE_OP = "attention.mla.graph.decode.paged.sparse.cp"
# The indexer's own CP arm: scores this rank's keys, then merges the group's.
CP_INDEXER_OP = "attention.mla.indexer.ragged.float8.paged.remap.cp"
# The packed all-to-all the merge of the ranks' partial attention runs on.
ALL_TO_ALL_OP = "mo.distributed.all_to_all"
# The fused pack and merge around that all-to-all: one kernel launch each.
CP_PACK_OP = "attention.mla.cp_pack_partials"
CP_MERGE_OP = "attention.mla.cp_merge_partials"


# A tiny K3.1 tower whose geometry still selects the latent MLA cache, which
# is the only cache a DCP build attends (see `supports_mla_latent_cache`).
_TINY_HIDDEN_SIZE = 1024
_TINY_QK_NOPE_HEAD_DIM = 128
_TINY_QK_ROPE_HEAD_DIM = 64
_TINY_V_HEAD_DIM = 128
_TINY_KV_LORA_RANK = 512
_TINY_NUM_HIDDEN_LAYERS = 4
_TINY_FULL_ATTN_LAYERS = [2, 4]
_TINY_KDA_LAYERS = [1, 3]
_TINY_MAX_LENGTH = 512
_TP_DEGREE = 8


class _FakeTextConfig(SimpleNamespace):
    """Minimal stand-in for the HuggingFace text sub-config; see
    ``test_kimi_k31_config.py``'s identical fixture."""

    def to_dict(self) -> dict[str, Any]:
        return dict(vars(self))


def _pipeline_configs(
    *, dsa: bool = True, num_attention_heads: int = NUM_HEADS
) -> tuple[Any, Any, Any]:
    """Returns ``(huggingface_config, pipeline_config, model_config)``."""
    text_config = _FakeTextConfig(
        hidden_size=_TINY_HIDDEN_SIZE,
        num_attention_heads=num_attention_heads,
        num_hidden_layers=_TINY_NUM_HIDDEN_LAYERS,
        qk_nope_head_dim=_TINY_QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=_TINY_QK_ROPE_HEAD_DIM,
        v_head_dim=_TINY_V_HEAD_DIM,
        q_lora_rank=256,
        kv_lora_rank=_TINY_KV_LORA_RANK,
        linear_attn_config={
            "full_attn_layers": _TINY_FULL_ATTN_LAYERS,
            "kda_layers": _TINY_KDA_LAYERS,
            "num_heads": 8,
            "head_dim": 32,
            "short_conv_kernel_size": 4,
        },
        intermediate_size=2048,
        vocab_size=163840,
        rms_norm_eps=1e-5,
        max_position_embeddings=4096,
        attn_res_block_size=4,
        first_k_dense_replace=1,
        routed_expert_hidden_size=512,
        moe_intermediate_size=256,
        num_experts=8,
        num_experts_per_token=2,
        num_shared_experts=1,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
    )
    if dsa:
        text_config.dsa_config = {
            "dsa_layers": _TINY_FULL_ATTN_LAYERS,
            "index_topk": INDEX_TOPK,
            "index_head_dim": INDEX_HEAD_DIM,
            "index_num_heads": INDEX_NUM_HEADS,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        }
    huggingface_config = SimpleNamespace(text_config=text_config)
    model_config = SimpleNamespace(
        kv_cache=KVCacheConfig(),
        quantization_encoding="bfloat16",
        graph_quantization_encoding=None,
        # The name carries the encoding on purpose; encoding resolution reads
        # the file name and this namespace has no repo path to fall back to.
        weight_path=[Path("model-bfloat16.safetensors")],
        device_specs=[
            DeviceSpec(id=i, device_type="gpu") for i in range(_TP_DEGREE)
        ],
        default_device_spec=DeviceSpec(id=0, device_type="gpu"),
        data_parallel_degree=1,
        huggingface_config=huggingface_config,
        max_length=_TINY_MAX_LENGTH,
        model_path="kimi-k31-modulev3-tiny",
        decode_context_parallel_degree=1,
        decode_context_parallel_interleave=1,
        dcp_q_replicate=None,
        prefill_context_parallel=None,
        deterministic=True,
        pipeline_stage=None,
    )
    pipeline_config = SimpleNamespace(
        model=model_config,
        speculative=None,
        runtime=PipelineRuntimeConfig(
            max_batch_size=BATCH_SIZE,
            max_batch_input_tokens=8192,
            max_batch_total_tokens=None,
            ep_size=1,
            ep_use_allreduce=False,
        ),
    )
    return huggingface_config, pipeline_config, model_config


def _indexer_leaf(config: KimiK3Config) -> MLAKVCacheParams:
    """The DSA indexer's K cache leaf, out of the ``{attn, indexer, state}``
    tree."""
    assert isinstance(config.kv_params, MultiKVCacheParams)
    leaf = config.kv_params.children["indexer"]
    assert isinstance(leaf, MLAKVCacheParams)
    return leaf


def _dcp_config(
    *,
    dcp: int,
    interleave: int = 1,
    dsa: bool = True,
    q_replicate: bool | None = None,
    num_attention_heads: int = NUM_HEADS,
) -> KimiK3Config:
    """Initializes a K3.1 config at ``dcp`` over 8 devices.

    The page is one device's, ``PAGE_SIZE`` positions, as ``--kv-cache-page-size``
    names it for every architecture: the engine derives the scheduler page
    (``PAGE_SIZE * dcp``) from the record and the split.
    """
    _, pipeline_config, model_config = _pipeline_configs(
        dsa=dsa, num_attention_heads=num_attention_heads
    )
    # A degree below one is the degree gate's to refuse, not the page's.
    model_config.kv_cache = model_config.kv_cache.model_copy(
        update={"kv_cache_page_size": PAGE_SIZE}
    )
    model_config.decode_context_parallel_degree = dcp
    model_config.decode_context_parallel_interleave = interleave
    model_config.dcp_q_replicate = q_replicate
    cls = KimiK31Config if dsa else KimiK3Config
    return cls.initialize(
        pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
    )


@pytest.mark.parametrize(("dcp", "interleave"), [(1, 1), (2, 1)])
def test_both_cache_leaves_shard_positions_the_same_way(
    dcp: int, interleave: int
) -> None:
    """Both leaves split positions identically, and by one device page.

    One leaf unsharded under DCP would make every rank store every position
    while attending only its own, which is silently wrong rather than slow.
    The record carries one device's page -- ``PAGE_SIZE`` positions, one slot
    a token -- and the engine derives the scheduler page it schedules in,
    ``PAGE_SIZE * dcp`` positions held across the group's ranks, as it does
    for every other architecture (``engine_kv::artifact``).
    """
    config = _dcp_config(dcp=dcp, interleave=interleave)

    expected = (
        None if dcp == 1 else KVCacheContextParallel(degree=dcp, interleave=1)
    )
    attn = config.attn_kv_params
    indexer = _indexer_leaf(config)
    assert attn.context_parallel == expected
    assert indexer.context_parallel == expected
    assert attn.page_size == PAGE_SIZE
    assert attn.slots_per_page == PAGE_SIZE
    assert indexer.page_size == PAGE_SIZE
    assert indexer.slots_per_page == PAGE_SIZE


def test_the_page_aligned_interleave_reaches_the_caches() -> None:
    """The 128-position interleave stripes whole pages on both leaves."""
    config = _dcp_config(dcp=4, interleave=PAGE_SIZE)

    expected = KVCacheContextParallel(degree=4, interleave=PAGE_SIZE)
    assert config.decode_context_parallel_interleave == PAGE_SIZE
    assert config.attn_kv_params.context_parallel == expected
    assert _indexer_leaf(config).context_parallel == expected


def test_a_degree_that_does_not_tile_the_devices_is_rejected() -> None:
    """The leaf refuses a group that is not a run of whole ranks."""
    with pytest.raises(
        ValueError, match="must be more than 1 and divide the devices"
    ):
        _dcp_config(dcp=3)


def test_a_degree_of_zero_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        _dcp_config(dcp=0)


@pytest.mark.parametrize("interleave", [3])
def test_an_interleave_must_divide_the_page(interleave: int) -> None:
    with pytest.raises(ValueError, match="positive divisor of the page size"):
        _dcp_config(dcp=4, interleave=interleave)


def test_an_interleave_without_a_group_is_rejected() -> None:
    """The flag cannot be dropped on the floor at degree 1."""
    with pytest.raises(ValueError, match="degree above 1"):
        _dcp_config(dcp=1, interleave=PAGE_SIZE)


@pytest.mark.parametrize("dcp", [1, 4])
def test_a_gathered_query_is_refused(dcp: int) -> None:
    """Only the replicated-query arm is built; the flag cannot be ignored.

    At degree 1 the refusal is a plain ``ValueError``: with one rank per
    group the flag asks for nothing, and ignoring it would hide a
    gathered-query pipeline behind a replicated one.
    """
    with pytest.raises((ValueError, NotImplementedError), match="replicat"):
        _dcp_config(dcp=dcp, q_replicate=False)


def test_dcp_refuses_a_dspark_pairing() -> None:
    """A DSpark pairing serves at TP width; DCP serves the target alone.

    The drafter's block attention has no context-parallel arm, so it would
    keep a whole cache on every rank -- more latent per rank than the split
    target holds. The build refuses it before any graph exists rather than
    exporting a cache tree the artifact path cannot serve.
    """
    _, pipeline_config, model_config = _pipeline_configs()
    model_config.decode_context_parallel_degree = 4
    pipeline_config.speculative = SpeculativeConfig(
        speculative_method="dspark", num_speculative_tokens=7
    )

    with pytest.raises(NotImplementedError, match="tensor-parallel width"):
        KimiK31Config.initialize(
            pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
        )


def test_prefill_context_parallelism_is_refused() -> None:
    _, pipeline_config, model_config = _pipeline_configs()
    model_config.decode_context_parallel_degree = 4
    model_config.prefill_context_parallel = True

    with pytest.raises(NotImplementedError, match="prefill"):
        KimiK31Config.initialize(
            pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
        )


def test_expert_parallelism_has_no_axis_to_split() -> None:
    _, pipeline_config, model_config = _pipeline_configs()
    model_config.decode_context_parallel_degree = 4
    pipeline_config.runtime = pipeline_config.runtime.model_copy(
        update={"ep_size": 8}
    )

    with pytest.raises(NotImplementedError, match="expert parallelism"):
        KimiK31Config.initialize(
            pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
        )


def test_a_dense_k3_tower_is_refused() -> None:
    """K3's dense MLA attends the whole context, so it has no DCP arm."""
    assert KimiK3Config.SERVES_DSA is False
    with pytest.raises(NotImplementedError, match="gated-DSA"):
        _dcp_config(dcp=4, dsa=False)


def test_a_decompressed_cache_is_refused() -> None:
    """The sparse arm gathers latent rows a per-head cache does not hold."""
    huggingface_config, pipeline_config, model_config = _pipeline_configs()
    # The 160-wide latent (kv_lora_rank 128 + rope 32) is not the 576-wide
    # one the fused kernels need, so the build falls back to the decompressed
    # cache -- where DCP has no arm.
    model_config.decode_context_parallel_degree = 8
    text_config = huggingface_config.text_config
    text_config.num_attention_heads = 48
    text_config.qk_nope_head_dim = 64
    text_config.qk_rope_head_dim = 32
    text_config.kv_lora_rank = 128

    with pytest.raises(NotImplementedError, match="latent cache only"):
        KimiK31Config.initialize(
            pipeline_config, model_config, max_seq_len=_TINY_MAX_LENGTH
        )


# ---------------------------------------------------------------- the layer


def _mla_kv_params(
    devices: list[DeviceRef], *, context_parallel: KVCacheContextParallel | None
) -> MLAKVCacheParams:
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
        context_parallel=context_parallel,
    )


def _indexer_kv_params(
    devices: list[DeviceRef], *, context_parallel: KVCacheContextParallel | None
) -> MLAKVCacheParams:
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
        context_parallel=context_parallel,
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
            if hasattr(dim, "name") and not isinstance(dim, int):
                key = next(k for k in sym_values if str(dim.name).endswith(k))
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


def _stage_decode_step(
    devices: Sequence[Accelerator | CPU],
    mesh: DeviceMesh,
    *,
    dcp: int,
    freqs_dtype: DType | None = None,
) -> tuple[str, KimiK3DSAAttention]:
    """Stages a decode step of the DSA layer at ``dcp``; returns its IR.

    ``freqs_dtype`` is the rope table's dtype; ``None`` stages the default.
    """
    context_parallel = _decode_context_parallel(dcp, 1)
    device_refs = [DeviceRef.from_device(d) for d in devices]
    kv_params = _mla_kv_params(device_refs, context_parallel=context_parallel)
    indexer_kv = _indexer_kv_params(
        device_refs, context_parallel=context_parallel
    )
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
                    dcp_size=dcp,
                    dcp_interleave=1,
                ),
                mesh,
            )
        replicated = NamedMapping(mesh, (None,))
        step_tokens = BATCH_SIZE
        x = Tensor.zeros(
            [step_tokens, HIDDEN], dtype=DType.bfloat16, device=replicated
        )
        freqs_cis = Tensor.zeros(
            [step_tokens, QK_ROPE_HEAD_DIM],
            device=replicated,
            **({} if freqs_dtype is None else {"dtype": freqs_dtype}),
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
        assert list(out.shape) == [step_tokens, HIDDEN]
        return str(Graph.current._mlir_op), layer


@pytest.fixture
def four_virtual_devices() -> Iterator[list[Accelerator]]:
    set_virtual_device_api("hip")
    set_virtual_device_target_arch("gfx950")
    set_virtual_device_count(4)
    try:
        yield [Accelerator(i) for i in range(4)]
    finally:
        set_virtual_device_count(0)


def test_a_dcp_decode_step_takes_the_context_parallel_ops(
    four_virtual_devices: list[Accelerator],
) -> None:
    """One decode row per request goes through the CP decode and merge.

    At TP4/DCP2 the group is two ranks and each rank attends its group's 48
    heads, so the step is the context-parallel op plus one packed all-to-all.
    """
    dcp = 2
    tp_degree = len(four_virtual_devices)
    mesh = DeviceMesh(tuple(four_virtual_devices), (tp_degree,), (TP,))
    ir, layer = _stage_decode_step(four_virtual_devices, mesh, dcp=dcp)

    assert CP_DECODE_OP in ir, "the DCP step did not stage the CP decode op"
    assert CP_INDEXER_OP in ir, "the indexer did not take its CP top-k arm"
    assert ir.count(ALL_TO_ALL_OP) == 1, "the merge is one all-to-all per layer"
    # The fused pack and merge are per-rank ops, so the whole-mesh graph
    # stages one of each per rank.
    assert ir.count(CP_PACK_OP) == tp_degree, (
        "the pack is one fused op per rank"
    )
    assert ir.count(CP_MERGE_OP) == tp_degree, (
        "the merge is one fused op per rank"
    )
    # Every op that stores the step's latent rows or indexer keys carries the
    # group it splits over, and the decode op carries the selection width the
    # merge reads back: a whole group's top-k rows, ``ceil(topk / degree)``
    # per rank with room for the block the sparse kernel reads past the end.
    assert "dcp_size = 2" in ir, ir
    assert "dcp_interleave = 1" in ir, ir
    # The width is a host-side bound the op reads as an operand, not a
    # parameter, so it lands as a constant.
    assert (
        f"#M.dense_array<{-(-INDEX_TOPK // dcp) + 16}> : tensor<si32>" in ir
    ), ir
    # The sparse path selects physical cache rows and returns the absorbed
    # output, so the merge hands `gate_and_project` a full head width.
    assert "physical_indices = true" in ir, ir
    # Both default to off and the op only names them when set.
    assert "q_absorbed" not in ir, ir
    assert "latent_output" not in ir, ir
    # The head projections shard by DCP group: each group its own heads,
    # replicated within the group, as the replicated query needs.
    for projection in (layer.q_b_proj, layer.kv_b_proj):
        assert projection.weight.mesh.axis_names == (TP, DCP)
        assert projection.weight.placements == (Sharded(0), Replicated())
    # The gate and the output projection keep the plain tensor-parallel split:
    # the merge hands each rank back its own heads.
    assert layer.o_proj.weight.placements == (Sharded(1),)
    assert layer.g_proj.weight.placements == (Sharded(0),)
    assert layer.dcp_size == dcp


def test_the_output_gate_folds_into_the_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fold stages one gated merge instead of the gate's pass.

    The gate is a ``[total_seq_len, heads * v_head_dim]`` elementwise pass
    per layer, one launch on the decode step. Folded, the merge applies it
    in its own store: the op carries the gate and ``has_output_gate``, and
    the step stages no ``sigmoid`` product of its own. It is on by default;
    ``MAX_KIMI_K3_FOLD_CP_OUTPUT_GATE=0`` is the opt-out, which is the arm
    staged first below.
    """
    dcp, tp_degree = 2, 4

    def _stage() -> tuple[str, KimiK3DSAAttention]:
        # `_folds_output_gate` answers once per process, from the accelerator
        # it saw first, so the answer this test reads has to be the one this
        # test's virtual gfx950 devices give: clear it on both sides rather
        # than depend on test order.
        dsa_attention._folds_output_gate.cache_clear()
        set_virtual_device_api("hip")
        set_virtual_device_target_arch("gfx950")
        set_virtual_device_count(tp_degree)
        try:
            devices = [Accelerator(i) for i in range(tp_degree)]
            mesh = DeviceMesh(tuple(devices), (tp_degree,), (TP,))
            return _stage_decode_step(devices, mesh, dcp=dcp)
        finally:
            set_virtual_device_count(0)
            dsa_attention._folds_output_gate.cache_clear()

    monkeypatch.setattr(dsa_attention, "_FOLDS_CP_OUTPUT_GATE", False)
    unfused_ir, _ = _stage()
    assert "has_output_gate = true" not in unfused_ir, (
        "`MAX_KIMI_K3_FOLD_CP_OUTPUT_GATE=0` stages the gate's own pass"
    )
    assert "sigmoid" in unfused_ir, (
        "the unfused step applies the gate in a pass of its own"
    )

    monkeypatch.setattr(dsa_attention, "_FOLDS_CP_OUTPUT_GATE", True)
    fused_ir, _ = _stage()

    assert fused_ir.count("has_output_gate = true") == tp_degree, (
        "the folded merge carries the gate, one op per rank"
    )
    assert fused_ir.count(CP_MERGE_OP) == tp_degree, (
        "the folded step still merges once per rank"
    )
    assert "sigmoid" not in fused_ir, (
        "the folded step leaves the gate to the merge kernel"
    )
    assert unfused_ir.count(CP_MERGE_OP) == fused_ir.count(CP_MERGE_OP)


QUERY_TAIL_OP = "indexer.q.rope_quantize.fp8"
QUANTIZE_OP = "quantization.quantize_dynamic_scaled_float8"


def test_the_query_tail_folds_into_one_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The query fold stages one op where the chain staged two.

    The indexer scores a query it FP8-quantizes per head, which the chain does
    as a reshape and a token quantize. The fused tail op rotates, quantizes
    and scales in one launch; it is on by default off CUDA, where only its
    query half is warp-generic (see `Indexer._fused_tails`), and
    ``MAX_INDEXER_FUSED_Q_ON_AMD=0`` is the opt-out staged first below.
    """
    dcp, tp_degree = 2, 4

    def _stage() -> str:
        set_virtual_device_api("hip")
        set_virtual_device_target_arch("gfx950")
        set_virtual_device_count(tp_degree)
        try:
            devices = [Accelerator(i) for i in range(tp_degree)]
            mesh = DeviceMesh(tuple(devices), (tp_degree,), (TP,))
            return _stage_decode_step(devices, mesh, dcp=dcp)[0]
        finally:
            set_virtual_device_count(0)

    monkeypatch.setattr(ds_indexer, "_FUSED_INDEXER_Q_ON_AMD", False)
    unfused_ir = _stage()
    assert QUERY_TAIL_OP not in unfused_ir, (
        "`MAX_INDEXER_FUSED_Q_ON_AMD=0` stages the rope + quantize chain"
    )
    assert unfused_ir.count(QUANTIZE_OP) == tp_degree, (
        "the unfused step quantizes the query in a pass of its own"
    )

    monkeypatch.setattr(ds_indexer, "_FUSED_INDEXER_Q_ON_AMD", True)
    fused_ir = _stage()

    assert fused_ir.count(QUERY_TAIL_OP) == tp_degree, (
        "the fused query tail is one op per rank"
    )
    assert QUANTIZE_OP not in fused_ir, (
        "the folded step leaves the query's quantize to the fused op"
    )
    # Nothing else about the step changes: same merge, same pack, same decode.
    for op in (CP_MERGE_OP, CP_PACK_OP, CP_DECODE_OP):
        assert fused_ir.count(op) == unfused_ir.count(op), op


def test_the_opt_in_flag_is_the_environment_variable() -> None:
    """``MAX_INDEXER_FUSED_Q_ON_AMD`` is what arms the fold, at import.

    The serving box exports with the flag in the exporter's environment, so
    the constant has to be that variable's read and not a default some later
    edit pins. Staged in a child process, since the constant is read once
    when the module is imported.
    """
    program = (
        "from max.pipelines.architectures.deepseekV3_2_modulev3.layers"
        " import indexer; print(int(indexer._FUSED_INDEXER_Q_ON_AMD))"
    )

    def _flag_with(setting: str) -> str:
        completed = subprocess.run(
            [sys.executable, "-c", program],
            env=dict(os.environ, MAX_INDEXER_FUSED_Q_ON_AMD=setting),
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        return completed.stdout.strip().splitlines()[-1]

    assert _flag_with("0") == "0"
    assert _flag_with("1") == "1"


def test_a_fold_that_cannot_arm_says_why(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The opt-in query fold reports the precondition that refused it.

    A flag that asks for a fold and gets the chain still reads as enabled
    in a run's environment. The warning names the refusal, so a trace that
    shows no fused tail has a log that says which input caused it.
    """
    tp_degree = 4
    set_virtual_device_api("hip")
    set_virtual_device_target_arch("gfx950")
    set_virtual_device_count(tp_degree)
    monkeypatch.setattr(ds_indexer, "_FUSED_INDEXER_Q_ON_AMD", True)
    monkeypatch.setattr(ds_indexer, "_SAID_WHY_THE_QUERY_FOLD_FELL_BACK", False)
    try:
        devices = [Accelerator(i) for i in range(tp_degree)]
        mesh = DeviceMesh(tuple(devices), (tp_degree,), (TP,))
        with caplog.at_level(logging.WARNING, logger=ds_indexer.logger.name):
            ir = _stage_decode_step(
                devices, mesh, dcp=2, freqs_dtype=DType.float8_e4m3fn
            )[0]
    finally:
        set_virtual_device_count(0)

    assert QUERY_TAIL_OP not in ir, "a cache-dtype table cannot arm the fold"
    refused = [r for r in caplog.records if r.name == ds_indexer.logger.name]
    assert refused, "the flag asked for a fold and got the chain silently"
    said = refused[0].getMessage()
    assert "cannot arm" in said, said
    assert f"the rope table is {DType.float8_e4m3fn}" in said, said


def test_the_query_tail_stays_unfused_without_a_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag does not arm the fold where there is no GPU to compile it for.

    The fused query op asserts a GPU target when it compiles, so a process
    that stages for the CPU must keep the rope + quantize chain with the flag
    on. The layer itself stages only on a GPU (its scoring op is GPU-only), so
    the layer is staged on virtual devices and the indexer's decision is then
    asked with no accelerator and with one.
    """
    tp_degree = 4
    set_virtual_device_api("hip")
    set_virtual_device_target_arch("gfx950")
    set_virtual_device_count(tp_degree)
    try:
        devices = [Accelerator(i) for i in range(tp_degree)]
        mesh = DeviceMesh(tuple(devices), (tp_degree,), (TP,))
        layer = _stage_decode_step(devices, mesh, dcp=2)[1]
    finally:
        set_virtual_device_count(0)

    monkeypatch.setattr(ds_indexer, "_FUSED_INDEXER_Q_ON_AMD", True)
    # `_fused_tails` reads only dtypes and the table's width.
    q = SimpleNamespace(dtype=DType.bfloat16)
    k = SimpleNamespace(dtype=DType.bfloat16)
    freqs_cis = SimpleNamespace(
        dtype=DType.bfloat16,
        shape=[1, layer.indexer.rope_head_dim],
    )
    # The test host may have a GPU, so the indexer is told what it sees.
    monkeypatch.setattr(ds_indexer, "accelerator_api", lambda: "cpu")
    fuse_q, fuse_k = layer.indexer._fused_tails(
        cast(Any, q), cast(Any, k), cast(Any, freqs_cis)
    )
    assert not fuse_q, "a process with no GPU armed the GPU-only fused op"
    assert not fuse_k

    monkeypatch.setattr(ds_indexer, "accelerator_api", lambda: "hip")
    fuse_q, _ = layer.indexer._fused_tails(
        cast(Any, q), cast(Any, k), cast(Any, freqs_cis)
    )
    assert fuse_q, "the same inputs fold once a GPU is there"


def test_a_gate_fold_that_cannot_arm_says_why_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The DCP merge's gate fold reports an accelerator it is not enabled on.

    Only gfx950 folds the gate, so a process on another target runs the gate's
    own pass. The warning names the target the process saw, and a process
    stages many layers but says it once.
    """
    tp_degree = 4
    dsa_attention._folds_output_gate.cache_clear()
    set_virtual_device_api("hip")
    set_virtual_device_target_arch("gfx950")
    set_virtual_device_count(tp_degree)
    # The probe reads the architecture the process sees; answer another one.
    monkeypatch.setattr(
        mla_attention, "accelerator_architecture_name", lambda: "gfx942"
    )
    monkeypatch.setattr(dsa_attention, "_FOLDS_CP_OUTPUT_GATE", True)
    monkeypatch.setattr(
        dsa_attention, "_SAID_WHY_THE_GATE_FOLD_FELL_BACK", False
    )
    try:
        devices = [Accelerator(i) for i in range(tp_degree)]
        mesh = DeviceMesh(tuple(devices), (tp_degree,), (TP,))
        with caplog.at_level(logging.WARNING, logger=dsa_attention.logger.name):
            ir = _stage_decode_step(devices, mesh, dcp=2)[0]
    finally:
        set_virtual_device_count(0)
        dsa_attention._folds_output_gate.cache_clear()

    said = [
        r.getMessage()
        for r in caplog.records
        if r.name == dsa_attention.logger.name
    ]
    assert "has_output_gate = true" not in ir, "gfx942 does not fold the gate"
    assert len(said) == 1, f"expected one report, got {said}"
    assert "cannot arm" in said[0], said[0]
    assert "gfx950" in said[0], said[0]


def _build_layer(
    kv_params: MLAKVCacheParams,
    *,
    dcp: int,
    q_replicate: bool = True,
) -> KimiK3DSAAttention:
    """Constructs the DSA layer on ``kv_params``' devices, staging only."""
    with F.lazy(), default_dtype(DType.bfloat16):
        return KimiK3DSAAttention(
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
            dcp_size=dcp,
            dcp_q_replicate=q_replicate,
        )


def test_a_layer_refuses_a_cache_that_shards_positions_differently(
    four_virtual_devices: list[Accelerator],
) -> None:
    """A mismatch would attend every key in another rank's slots."""
    # The layer is asked for DCP2 but the leaf shards by 4.
    kv_params = _mla_kv_params(
        [DeviceRef.from_device(d) for d in four_virtual_devices],
        context_parallel=KVCacheContextParallel(degree=4, interleave=1),
    )
    with pytest.raises(ValueError, match="context_parallel"):
        _build_layer(kv_params, dcp=2)


def test_a_layer_refuses_a_gathered_query(
    four_virtual_devices: list[Accelerator],
) -> None:
    kv_params = _mla_kv_params(
        [DeviceRef.from_device(d) for d in four_virtual_devices],
        context_parallel=KVCacheContextParallel(degree=2, interleave=1),
    )
    with pytest.raises(NotImplementedError, match="replicated-query"):
        _build_layer(kv_params, dcp=2, q_replicate=False)
