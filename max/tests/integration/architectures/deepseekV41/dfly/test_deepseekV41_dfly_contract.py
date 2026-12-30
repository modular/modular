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
"""The DeepSeek-V4.1-Flash DFly2 contract, over the shared cases.

The fixture stages the fused pairing on virtual SM100 devices, the served
graph's own form, and runs the real drafter head and the real acceptance
sampler on CPU over synthetic block states, so the cases read what the
moved code actually drafts and accepts. The shared cases live in
``dfly_contract_cases.py``; the EP2 case is not served, because the
trunk's layout check refuses expert parallelism without data parallelism
for every method.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import fields, replace
from functools import cache, partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import NonCallableMock, patch

import numpy as np
import pytest
from dfly_contract_cases import (
    CONTRACT_CASES,
    PER_ROW_CASES,
    DFlyContractFixture,
    assert_no_cross_device,
    peaked_acceptance,
)
from dfly_test_helpers import (
    FixedPicks,
    RecordingSampler,
    virtual_sm100_devices,
)
from dfly_test_support import cached_leaf, rope
from max import functional as F
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import (
    BufferType,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    Value,
    ops,
)
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.ep_config import EPConfig
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.architectures import register_all_models
from max.pipelines.architectures.deepseekV41.deepseekV41 import DeepseekV41
from max.pipelines.architectures.deepseekV41.dfly import (
    V41DFlyAttentiveCorrection,
    V41DFlyConfig,
    V41DFlyDrafter,
    V41DFlyHiddenCorrection,
    draft_config,
    draft_plan,
)
from max.pipelines.architectures.deepseekV41.dfly_arch import (
    DeepseekV41DFlyDraftArchConfig,
)
from max.pipelines.architectures.deepseekV41.dfly_spec_adapters import (
    DFLY_ADAPTER,
    DeepseekV41DFlyBlockTarget,
    DFlyDeepseekV41Proposer,
    V41DFlyTaps,
)
from max.pipelines.architectures.deepseekV41.interface import (
    PAGE_SIZE,
    V41Config,
    build_kv_params,
    extra_inputs,
)
from max.pipelines.architectures.deepseekV41.layers.block import LayerPlan
from max.pipelines.architectures.deepseekV41.layers.csa2 import (
    MAX_COMPRESSED,
    WINDOW_ENTRIES,
)
from max.pipelines.architectures.deepseekV41.layers.dfly_blocks import (
    JoinedBF16Linear,
)
from max.pipelines.architectures.deepseekV41.layers.dspark_moe import (
    DSparkRoutedExperts,
)
from max.pipelines.architectures.deepseekV41.model_config import (
    DeepseekV41Config,
    RoutedExpertFormat,
)
from max.pipelines.architectures.deepseekV41.selection_tap import paired_layers
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _driver_call,
    _SpecDecodeModule,
)
from max.pipelines.speculative import SpeculativeConfig
from max.pipelines.speculative.block_driver import Accepted, BlockBatch
from max.pipelines.speculative.spec_adapters import verify_for
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.realization_context import GraphRealizationContext
from max.tensor.sharding import DeviceMapping, DeviceMesh
from max.tensor.tensor import realization_context

TARGET_ARCH = "DeepseekV41ForCausalLM"
BATCH = 2
NUM_DRAFTS = 5
WIDTH = NUM_DRAFTS + 1
HIDDEN = 64
HEADS = 2
HEAD_DIM = 512
Q_LORA = 64
O_GROUPS = 2
O_LORA = 32
MOE = 64
EXPERTS = 8
TOP_K = 3
VOCAB = 128
TABLE_COLS = 16
PAIRED_LAYERS = [4, 5, 6]
LAYOUT = dict(
    num_hidden_layers=7,
    compress_ratios=[0, 2, 2, 1, 1, 1, 1],
    kv_source_layer_ids=[1, 3],
    index_source_layer_ids=[1, 3, 4, 5, 6],
    candidate_source_layer_id=3,
)
ROW_WIDTH = MAX_COMPRESSED + WINDOW_ENTRIES


def _speculative(
    *,
    sampled: bool = False,
    per_row: bool = False,
    draft_score_source: Literal["head", "head_free"] | None = None,
) -> SpeculativeConfig:
    return SpeculativeConfig(
        speculative_method="dfly",
        num_speculative_tokens=NUM_DRAFTS,
        draft_proposal="sampled" if sampled else "argmax",
        per_row_verify=per_row,
        draft_score_source=draft_score_source,
    )


def _text() -> SimpleNamespace:
    """The staged layout at the fixture's widths, as the trunk reads it."""
    return SimpleNamespace(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_hidden_layers=LAYOUT["num_hidden_layers"],
        rms_norm_eps=1e-20,
        num_attention_heads=HEADS,
        head_dim=HEAD_DIM,
        q_lora_rank=Q_LORA,
        o_groups=O_GROUPS,
        o_lora_rank=O_LORA,
        hc_mult=2,
        sliding_window=128,
        n_routed_experts=EXPERTS,
        n_shared_experts=1,
        moe_intermediate_size=MOE,
        num_experts_per_tok=TOP_K,
        compress_ratios=LAYOUT["compress_ratios"],
        kv_source_layer_ids=LAYOUT["kv_source_layer_ids"],
        index_source_layer_ids=LAYOUT["index_source_layer_ids"],
        candidate_source_layer_id=LAYOUT["candidate_source_layer_id"],
        candidate_topk_blocks=65,
        candidate_block_size=8,
        engram_layer_ids=[],
        engram_num_embeddings=[2],
        engram_head_dim=256,
        dspark_target_layer_ids=[],
        index_topk=512,
        index_n_heads=4,
        index_head_dim=128,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        qk_rope_head_dim=64,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 16.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 65536,
        },
    )


def _dfly_config() -> V41DFlyConfig:
    """The shipped drafter's block at the fixture's widths."""
    return V41DFlyConfig(
        block_size=WIDTH,
        target_kv_layers=PAIRED_LAYERS,
        target_index_layers=PAIRED_LAYERS,
        index_topk=512,
        mask_token_id=VOCAB - 1,
        hidden_correction=V41DFlyHiddenCorrection(
            intermediate_size=32,
            attentive=V41DFlyAttentiveCorrection(
                max_block_slots=TABLE_COLS,
            ),
        ),
        dense_dtype=DType.bfloat16,
        routed_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
    )


def _drafter() -> V41DFlyDrafter:
    """The drafter on one CPU device, at the step's float32 precision.

    The fused staging keeps the checkpoint's BF16 leaves; the CPU step's
    synthetic float32 inputs need float32 weights to match.
    """
    dfly = replace(_dfly_config(), dense_dtype=DType.float32)
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    with default_device(mesh):
        return V41DFlyDrafter(
            _target_config(),
            dfly,
            draft_plan(dfly, NUM_DRAFTS),
            mesh,
            rope=rope(64),
        )


def _target_config() -> DeepseekV41Config:
    """The target config the drafter narrows, at the fixture's widths."""
    interface = V41Config.from_hf({"text_config": vars(_text())})
    return DeepseekV41Config(
        dtype=DType.bfloat16,
        kv_params=build_kv_params(
            interface,
            KVCacheConfig(kv_cache_page_size=PAGE_SIZE),
            [DeviceRef.CPU()],
        ),
        devices=[DeviceRef.CPU()],
        max_seq_len=256,
        hidden_size=HIDDEN,
        num_hidden_layers=len(PAIRED_LAYERS),
        num_attention_heads=HEADS,
        head_dim=HEAD_DIM,
        q_lora_rank=Q_LORA,
        o_groups=O_GROUPS,
        o_lora_rank=O_LORA,
        hc_mult=2,
        moe_intermediate_size=MOE,
        n_routed_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        dspark_n_routed_experts=EXPERTS,
        dspark_num_experts_per_tok=TOP_K,
        compress_ratios=[1] * len(PAIRED_LAYERS),
        kv_source_layer_ids=PAIRED_LAYERS,
        index_source_layer_ids=PAIRED_LAYERS,
        raw_checkpoint_weights=True,
        index_topk=512,
        compress_rope_theta=160000.0,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 16.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 65536,
        },
    )


def _kv_params(
    devices: list[DeviceRef], *, data_parallel_degree: int = 1
) -> MultiKVCacheParams:
    interface = V41Config.from_hf({"text_config": vars(_text())})
    return build_kv_params(
        interface,
        KVCacheConfig(kv_cache_page_size=PAGE_SIZE),
        devices,
        data_parallel_degree=data_parallel_degree,
        speculative_method="dfly",
        num_draft_tokens=NUM_DRAFTS,
    )


def _config(
    kv_params: MultiKVCacheParams,
    devices: list[DeviceRef],
    *,
    data_parallel_degree: int = 1,
    expert_format: RoutedExpertFormat = RoutedExpertFormat.MXFP4,
) -> DeepseekV41Config:
    """A DeepSeek-V4.1 config small enough to trace the whole graph."""
    return DeepseekV41Config(
        dtype=DType.bfloat16,
        kv_params=kv_params,
        devices=devices,
        max_seq_len=256,
        data_parallel_degree=data_parallel_degree,
        quantization_encoding=(
            "float4_e2m1fnx2"
            if expert_format is RoutedExpertFormat.NVFP4
            else "float8_e4m3fn"
        ),
        routed_expert_format=expert_format,
        raw_checkpoint_weights=True,
        dspark_trailing_inputs=extra_inputs(
            V41Config.from_hf({"text_config": vars(_text())}),
            devices,
            data_parallel_degree,
            verify_rows=True,
            artifact=True,
        ),
        **DeepseekV41Config.resolve_text_fields(_text()),
    )


def _ep_config(config: DeepseekV41Config, n_devices: int) -> EPConfig:
    """The production EP config, as the pipeline model builds it."""
    return EPConfig(
        dispatch_dtype=(
            RoutedExpertFormat.NVFP4.dispatch_dtype
            if config.routed_expert_format is RoutedExpertFormat.NVFP4
            else RoutedExpertFormat.MXFP4.dispatch_dtype
        ),
        dispatch_quant_config=config.routed_expert_format.dispatch_quant_config(
            int(config.num_hidden_layers)
        ),
        combine_dtype=DType.bfloat16,
        hidden_size=config.hidden_size,
        top_k=int(config.num_experts_per_tok),
        n_experts=config.n_routed_experts,
        max_tokens_per_rank=4096,
        n_gpus_per_node=n_devices,
        n_nodes=1,
        moe_dim=int(config.moe_intermediate_size),
        fused_shared_expert=False,
        use_allreduce=False,
    )


def _pipeline_config(
    *,
    data_parallel_degree: int = 1,
    sampled: bool = False,
    per_row: bool = False,
    draft_score_source: Literal["head", "head_free"] | None = None,
) -> PipelineConfig:
    """What the pairing reads of a served config that prefers ModuleV3."""
    return cast(
        "PipelineConfig",
        SimpleNamespace(
            models=SimpleNamespace(main_architecture_name=TARGET_ARCH),
            draft_model=None,
            speculative=_speculative(
                sampled=sampled,
                per_row=per_row,
                draft_score_source=draft_score_source,
            ),
            needs_bitmask_constraints=False,
            artifact_export=False,
            runtime=SimpleNamespace(
                reasoning_parser=None,
                prefer_module_v3=True,
                ep_size=data_parallel_degree,
            ),
            model=SimpleNamespace(
                data_parallel_degree=data_parallel_degree,
                huggingface_config=SimpleNamespace(
                    get_text_config=lambda: _text(),
                    architectures=[TARGET_ARCH],
                ),
                pipeline_stage=None,
                kv_cache=KVCacheConfig(kv_cache_page_size=PAGE_SIZE),
            ),
        ),
    )


def _module(
    devices: int = 1,
    *,
    data_parallel: bool = False,
    expert_format: RoutedExpertFormat = RoutedExpertFormat.MXFP4,
    sampled: bool = False,
    per_row: bool = False,
    draft_score_source: Literal["head", "head_free"] | None = None,
) -> _SpecDecodeModule:
    """The fused module the pairing compiles, on ``devices`` virtual GPUs."""
    register_all_models()
    axis = "dp" if data_parallel else "tp"
    mesh = DeviceMesh(
        tuple(Accelerator(rank) for rank in range(devices)),
        (devices,),
        (axis,),
    )
    device_refs = [DeviceRef.GPU(rank) for rank in range(devices)]
    dp = devices if data_parallel else 1
    kv_params = _kv_params(device_refs, data_parallel_degree=dp)
    config = _config(
        kv_params,
        device_refs,
        data_parallel_degree=dp,
        expert_format=expert_format,
    )
    dfly = _dfly_config()
    narrowed = draft_config(config, dfly, NUM_DRAFTS)
    draft_cfg = DeepseekV41DFlyDraftArchConfig(
        **{
            item.name: getattr(narrowed, item.name)
            for item in fields(narrowed)
            if item.name != "dfly"
        },
        dfly=dfly,
        rope=rope(64),
    )
    ep_config = _ep_config(config, devices) if dp > 1 else None
    with F.lazy(), default_device(mesh), default_dtype(DType.bfloat16):
        target = DeepseekV41(
            config,
            kv_params,
            mesh,
            text_config=_text(),
            token_map=np.arange(VOCAB, dtype=np.int32),
            data_parallel_degree=dp,
            ep_config=ep_config,
        )
        draft = V41DFlyDrafter(
            draft_cfg,
            dfly,
            draft_plan(dfly, NUM_DRAFTS),
            mesh,
            rope=rope(64),
            data_parallel_degree=dp,
        )
    return _SpecDecodeModule(
        target,
        draft,
        partial(
            _driver_call,
            _pipeline_config(
                data_parallel_degree=dp,
                sampled=sampled,
                per_row=per_row,
                draft_score_source=draft_score_source,
            ),
            MultiKVCacheParams.from_params({"target": kv_params}),
            device_refs,
            include_signal_buffers=True,
            target=target,
            target_config=config,
            draft=draft,
            draft_config=draft_cfg,
            tap=TapSpec(
                tuple(PAIRED_LAYERS),
                rows=LogitRows.ALL,
                per_device=True,
            ),
        ),
    )


def _traced(
    devices: int = 1,
    *,
    data_parallel: bool = False,
    sampled: bool = False,
) -> tuple[str, _SpecDecodeModule]:
    """Stages the fused graph on the virtual device; returns its IR."""
    with virtual_sm100_devices(devices):
        module = _module(
            devices,
            data_parallel=data_parallel,
            sampled=sampled,
        )
        call = module.driver_call()
        ir = str(
            module.trace(
                *call.input_types,
                name=(
                    f"dsv41_dfly_contract_{devices}"
                    f"{'_sampled' if sampled else ''}"
                ),
            )
        )
    return ir, module


def _stage(
    devices: int = 1,
    *,
    data_parallel: bool = False,
    sampled: bool = False,
) -> str:
    """Stages the fused graph on the virtual device; returns its IR."""
    return _traced(devices, data_parallel=data_parallel, sampled=sampled)[0]


def test_the_fused_step_stages_no_cross_device_transfer_at_tp2() -> None:
    """A two-rank tensor-parallel build ships nothing between the devices."""
    assert_no_cross_device(_stage(2))


@pytest.mark.parametrize("sampled", [False, True])
def test_the_dp2_step_drafts_and_verifies_per_replica(sampled: bool) -> None:
    """A two-replica build scores and draws each replica's own rows.

    One all-to-all hands each replica its verify rows over the whole
    vocabulary, and one more per drafted slot hands it its corrected rows,
    so each replica's logits and drafts stay on its own device; only the
    picked ids cross devices, by collective.
    """
    ir = _stage(2, data_parallel=True, sampled=sampled)
    assert_no_cross_device(ir)
    assert ir.count("mo.distributed.all_to_all") == WIDTH
    if sampled:
        # Each replica draws with its own rows' sampling parameters.
        for replica in range(2):
            assert f"dfly_draw_rows_{replica}" in ir


class _WeightJoinFixture(Module[..., tuple[tuple[Tensor, Tensor], Tensor]]):
    """The drafter's two weight-join owners, alone."""

    def __init__(self, config: DeepseekV41Config) -> None:
        super().__init__()
        self.query = JoinedBF16Linear(
            config.hidden_size, config.q_lora_rank, config.head_dim
        )
        self.experts = DSparkRoutedExperts(
            config, DeviceMesh((Accelerator(0),), (1,), ("tp",))
        )

    def forward(
        self, x: Tensor, weights: Tensor, indices: Tensor
    ) -> tuple[tuple[Tensor, Tensor], Tensor]:
        return self.query(x), self.experts(x, weights, indices)


def test_the_raw_weight_joins_run_once_at_init(tmp_path: Path) -> None:
    """The rules-only route's weight-only joins hoist into ``$init``.

    The drafter loads checkpoint-spelled leaves, so its graph joins them
    in-graph. ExecInvariantCodeMotionPass hoists weight-only work to
    init; if it stopped, every step would pay the joins and the fused
    graph's capture would race them.
    """
    with virtual_sm100_devices(1):
        gpu = DeviceRef.GPU(0)
        kv_params = _kv_params([gpu])
        config = replace(
            _config(kv_params, [gpu]),
            hidden_size=128,
            q_lora_rank=128,
            moe_intermediate_size=128,
        )
        mesh = DeviceMesh((Accelerator(0),), (1,), ("tp",))
        with F.lazy(), default_device(mesh):
            fixture = _WeightJoinFixture(config)
        rows = TensorType(DType.bfloat16, ["rows", 128], gpu)
        weights = TensorType(DType.float32, ["rows", TOP_K], gpu)
        indices = TensorType(DType.int32, ["rows", TOP_K], gpu)
        staged = fixture.trace(rows, weights, indices)

        zeros: dict[tuple[tuple[int, ...], DType], Buffer] = {}
        weights_registry: dict[str, Buffer] = {}
        for name, parameter in fixture.parameters:
            shape = tuple(int(dim) for dim in parameter.shape)
            key = (shape, parameter.dtype)
            if key not in zeros:
                raw = np.zeros(shape, f"u{parameter.dtype.size_in_bytes}")
                zeros[key] = Buffer.from_numpy(raw).view(
                    parameter.dtype, list(shape)
                )
            weights_registry[name] = zeros[key]
        session = InferenceSession(devices=[CPU(), Accelerator(0)])
        session.debug.ir_output_dir = str(tmp_path)
        session.load(staged.graph, weights_registry=weights_registry)
    (dump,) = tmp_path.glob("*.mgp.mlir")
    ir = dump.read_text()
    chunks: dict[str, list[str]] = {"$init": [], "$exec": []}
    for chunk in re.split(r"(?m)^(?=\s*mef\.callable @)", ir):
        header = re.match(r"\s*mef\.callable @[^(]*?(\$init|\$exec)\(", chunk)
        if header:
            chunks[header.group(1)].append(chunk)
    assert chunks["$init"] and chunks["$exec"], "no init or exec callable"
    init, exec_ = "".join(chunks["$init"]), "".join(chunks["$exec"])
    interleave = "quantization.interleave.block.scales"
    assert interleave in init, "the scale interleave is no longer hoisted"
    assert interleave not in exec_, "a scale interleave runs every execution"


def _step_graph(
    name: str,
    head: Callable[
        [
            list[Value[Any]],
            DeviceMesh,
            PagedCacheValues,
            PagedCacheValues,
            Accepted,
            Callable[[TensorValue], Tensor],
        ],
        TensorValue | tuple[TensorValue, TensorValue],
    ],
) -> Graph:
    """Builds one block step's graph; ``head`` supplies the head call."""
    cpu = DeviceRef.CPU()
    blocks_shape = [1, 1, 1, 8, 1, 1]
    with Graph(
        name,
        input_types=[
            TensorType(DType.float32, [BATCH * WIDTH, HIDDEN], cpu),
            TensorType(DType.int64, [BATCH, 1], cpu),
            TensorType(DType.int32, [BATCH * WIDTH, ROW_WIDTH], cpu),
            TensorType(DType.int32, [BATCH], cpu),
            BufferType(DType.uint8, blocks_shape, cpu),
            BufferType(DType.uint8, blocks_shape, cpu),
            TensorType(DType.int32, [BATCH], cpu),
            TensorType(DType.int64, [BATCH, 1], cpu),
        ],
    ) as graph:
        ctx = GraphRealizationContext(graph)
        with (
            realization_context(ctx),
            ctx,
            default_device(CPU()),
            default_dtype(DType.float32),
            patch(
                "max.pipelines.architectures.deepseekV41.dfly._csa2_attend_op",
                lambda q, *args, **kwargs: q * 0.0,
            ),
        ):
            ops.random.set_seed(0)
            values: list[Value[Any]] = list(graph.inputs)
            mesh = DeviceMesh((CPU(),), (1,), ("tp",))
            replicas = DeviceMapping.replicated(mesh)
            swa = PagedCacheValues.from_upstream(
                [
                    cached_leaf(
                        values[4].buffer,
                        values[6].tensor,
                        values[7].tensor,
                        cpu,
                    )
                ],
                replicas,
            )
            comp = PagedCacheValues.from_upstream(
                [
                    cached_leaf(
                        values[5].buffer,
                        values[6].tensor,
                        values[7].tensor,
                        cpu,
                    )
                ],
                replicas,
            )
            accepted = Accepted(
                num_accepted=ops.constant([1, 1], DType.int32, cpu),
                next_tokens=values[1].tensor,
                commit_lengths=ops.constant([2, 2], DType.int32, cpu),
                is_prefill=ops.constant([0, 0], DType.int32, cpu),
            )

            def embed(ids: TensorValue) -> Tensor:
                return F.zeros(
                    [int(ids.shape[0]), HIDDEN],
                    dtype=DType.float32,
                    device=cpu,
                )

            headed = head(values, mesh, swa, comp, accepted, embed)
            if isinstance(headed, tuple):
                graph.output(*headed)
            else:
                graph.output(headed)
    return graph


def _step(*, seed: int = 0) -> dict[str, object]:
    """One block step on CPU: the real drafter head, the real acceptance."""
    anchors = np.array([7, 11], np.int32)
    rng = np.random.default_rng(seed)
    block_hs = rng.standard_normal((BATCH * WIDTH, HIDDEN)).astype(np.float32)
    next_tokens = np.zeros((BATCH, 1), np.int64)
    corr_rows = rng.integers(0, 500, (BATCH * WIDTH, ROW_WIDTH), dtype=np.int32)
    blocks_shape = [1, 1, 1, 8, 1, 1]
    picks = FixedPicks([0, 1, 2, 3, 4])

    def draw(h: Tensor, step: int) -> TensorValue:
        return picks.sample_next(TensorValue(h.cast(DType.float32)), step)

    def head(
        values: list[Value[Any]],
        mesh: DeviceMesh,
        swa: PagedCacheValues,
        comp: PagedCacheValues,
        accepted: Accepted,
        embed: Callable[[TensorValue], Tensor],
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        return _drafter().head(
            Tensor.from_graph_value(values[0].tensor),
            accepted,
            swa,
            comp,
            Tensor.from_graph_value(values[2].tensor),
            Tensor.from_graph_value(values[3].tensor),
            embed=embed,
            draw=draw,
        )

    compiled = InferenceSession(devices=[CPU()]).load(
        _step_graph("dfly_contract_step", head)
    )
    (out,) = compiled.execute(
        *(
            Buffer.from_numpy(value)
            for value in (
                block_hs,
                next_tokens,
                corr_rows,
                anchors,
                np.zeros(blocks_shape, np.uint8),
                np.zeros(blocks_shape, np.uint8),
                anchors + WIDTH,
                np.zeros((BATCH, 1), np.int64),
            )
        )
    )
    assert isinstance(out, Buffer)
    drafted = out.to_numpy()
    # The target peaks at each drafted token, so greedy and sampled
    # acceptance take every draft.
    accepted_count = peaked_acceptance(
        drafted,
        num_drafts=NUM_DRAFTS,
        vocab=VOCAB,
        block=WIDTH,
        batch=BATCH,
    )
    assert drafted.shape == (BATCH, NUM_DRAFTS)
    assert accepted_count == NUM_DRAFTS
    return {
        "drafts": [int(token) for token in drafted[0]],
        "accepted": accepted_count,
    }


def test_the_head_scores_the_logits_it_draws_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-row: each drafted slot's score reads the very logits the sampler
    read for that slot, so the pick and the score share one vocabulary pass.

    The test drives the proposer's own head; a score built over another
    slot's logits, or none at all, fails here.
    """
    scored: list[TensorValue] = []
    sampler = RecordingSampler(BATCH)

    def score(logits: TensorValue) -> TensorValue:
        scored.append(logits)
        return ops.constant(
            np.zeros(BATCH, np.float32), DType.float32, DeviceRef.CPU()
        )

    monkeypatch.setattr(
        "max.pipelines.architectures.deepseekV41.dfly_spec_adapters.head_free_score",
        score,
    )

    def head(
        values: list[Value[Any]],
        mesh: DeviceMesh,
        swa: PagedCacheValues,
        comp: PagedCacheValues,
        accepted: Accepted,
        embed: Callable[[TensorValue], Tensor],
    ) -> TensorValue | tuple[TensorValue, TensorValue]:
        cpu = DeviceRef.CPU()

        def logits_all_rows(h: Tensor) -> Tensor:
            return F.zeros(
                [int(h.shape[0]), VOCAB],
                dtype=DType.float32,
                device=cpu,
            )

        target = SimpleNamespace(
            mesh=mesh,
            dp=1,
            embed=embed,
            logits_all_rows=logits_all_rows,
        )
        proposer = DFlyDeepseekV41Proposer(
            _drafter(), cast("DeepseekV41", target)
        )
        proposer.confidence_outputs = True
        state = proposer.materialize(
            cast("BlockBatch", None),
            V41DFlyTaps(states=[], selections=[], row_offsets=[], kept=()),
            [],
        )
        state.swa = swa
        state.comp = comp
        state.rows = Tensor.from_graph_value(values[2].tensor)
        headed = proposer.head(
            cast("BlockBatch", None),
            Tensor.from_graph_value(values[0].tensor),
            accepted,
            sampler,
            state=state,
        )
        assert isinstance(headed, tuple)
        return headed

    graph = _step_graph("dfly_contract_scores", head)
    assert len(scored) == len(sampler.read) == NUM_DRAFTS
    assert all(
        scored_value is read_value
        for scored_value, read_value in zip(scored, sampler.read, strict=True)
    )
    drafts_type, scores_type = graph.output_types
    assert isinstance(drafts_type, TensorType)
    assert isinstance(scores_type, TensorType)
    assert drafts_type.dtype == DType.int64
    assert scores_type.dtype == DType.float32
    assert [int(dim) for dim in scores_type.shape] == [BATCH, NUM_DRAFTS]


_LAYOUT_DEVICES = {"tp2": 2, "dp2": 2}
"""The devices each per-row layout case stages the pairing at."""


@cache
def _pairing_signature(
    layout: str, *, per_row: bool
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The declared leaf paths of ``layout``'s pairing, in the arm asked for."""
    devices = _LAYOUT_DEVICES[layout]
    with virtual_sm100_devices(devices):
        module = _module(
            devices, data_parallel=layout == "dp2", per_row=per_row
        )
        call = module.driver_call()
        assert call.input_tree is not None, "the DSV signature is named"
        staged = module.trace(
            call.input_tree,
            name=(
                f"dsv41_dfly_pairing_{layout}{'_per_row' if per_row else ''}"
            ),
        )
    return staged.in_tree.leaf_paths, staged.out_tree.leaf_paths


class _DsvDFlyFixture:
    """The DeepSeek-V4.1 pairing's answers to the shared cases.

    The sampled draft draw is GPU-only, so the sampled case only stages
    the sampled pairing; the capture record comes from a CPU step.
    """

    num_drafts = NUM_DRAFTS
    merged_rows_marker = "dfly" in DFLY_ADAPTER.merged_rows_marker_methods
    """The DFly adapter opts no marker in; the mask pins the merged extent."""

    def pairing_signature(
        self, layout: str, *, per_row: bool
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return _pairing_signature(layout, per_row=per_row)

    def __init__(self) -> None:
        self._staged: dict[int, str] = {}
        self._record: dict[str, object] | None = None

    def layout_error(self, layout: str) -> str | None:
        if layout == "ep2":
            raise AssertionError("EP2 is not a served layout")
        devices = 2
        if devices not in self._staged:
            self._staged[devices] = _stage(
                devices, data_parallel=layout == "dp2"
            )
        assert_no_cross_device(self._staged[devices])
        return None

    def sampled_pairing_error(self) -> str | None:
        _stage(1, sampled=True)
        return None

    def capture_record(self) -> dict[str, object]:
        # Staging the fused graph runs the verify's capture, which asserts
        # one selection per paired layer and clears every sink on exit.
        if 1 not in self._staged:
            ir, module = _traced(1)
            target = module.target
            assert isinstance(target, DeepseekV41)
            assert all(
                layer.selection_capture is None for layer in target.layers
            ), "the capture sinks clear on exit"
            self._staged[1] = ir
        if self._record is None:
            self._record = _step()
        return self._record


_CASES = tuple((name, case) for name, case in CONTRACT_CASES if name != "ep2")
"""The shared cases this model runs; its EP2 layout is not served."""


@pytest.mark.parametrize("name,case", _CASES)
def test_the_shared_dfly_contract(
    name: str, case: Callable[[DFlyContractFixture], None]
) -> None:
    """Each shared case passes on the DeepSeek-V4.1 pairing."""
    case(_DsvDFlyFixture())


@pytest.mark.parametrize("name,case", PER_ROW_CASES)
def test_the_shared_per_row_dfly_contract(
    name: str, case: Callable[[DFlyContractFixture], None]
) -> None:
    """Each shared per-row case passes on the DeepSeek-V4.1 pairing.

    The cases run TP2 and DP2, the layouts this model serves.
    """
    case(_DsvDFlyFixture())


def test_the_factory_refuses_the_head_score_source() -> None:
    """A checkpoint head score source raises instead of scoring head-free."""
    with virtual_sm100_devices(2):
        module = _module(2, per_row=True, draft_score_source="head")
        with pytest.raises(ValueError, match="draft-score-source head"):
            module.driver_call()


def test_paired_layers_refuse_a_bad_pairing() -> None:
    """The verify's pairing refuses a list no draft row can read."""
    with virtual_sm100_devices(1):
        target = _module(1).target
    assert isinstance(target, DeepseekV41)
    layers = target.layers
    with pytest.raises(ValueError, match="no layer 9 in a 7-layer"):
        paired_layers(layers, (9,))
    with pytest.raises(ValueError, match="publishes no top-k selection"):
        paired_layers(layers, (2,))
    with pytest.raises(ValueError, match="ratio 2"):
        paired_layers(layers, (1,))
    with pytest.raises(ValueError, match="paired twice"):
        paired_layers(layers, (4, 4))
    fourth = next(layer for layer in layers if layer.layer_id == 4)
    plan = fourth.plan
    fourth.plan = LayerPlan(
        plan.leaves, {**plan.slots, plan.comp: 1}, plan.comp
    )
    with pytest.raises(ValueError, match="reads compressed slot 1"):
        paired_layers(layers, (4,))


def _verify_target() -> NonCallableMock:
    target = NonCallableMock(spec=DeepseekV41)
    target.layers = [
        SimpleNamespace(
            layer_id=layer,
            group="full_r1_cand",
            compress_ratio=1,
            plan=SimpleNamespace(comp=0, slots=[0]),
        )
        for layer in PAIRED_LAYERS
    ]
    target.decoder_start = 0
    target.dp = 1
    target.kv_params = None
    return target


@pytest.mark.parametrize(
    "dspark_layers, tap_layers",
    [([], tuple(PAIRED_LAYERS)), ([1, 2, 3], (1, 2, 3))],
    ids=["direct", "distinct"],
)
def test_the_dfly_verify_accepts_the_registered_trunk_tap(
    dspark_layers: list[int], tap_layers: tuple[int, ...]
) -> None:
    config = replace(
        _target_config(),
        dfly=_dfly_config(),
        dspark_target_layer_ids=dspark_layers,
    )
    target = _verify_target()
    verify_fn = verify_for(
        "DeepseekV41ForCausalLM",
        target,
        config,
        TapSpec(tap_layers, rows=LogitRows.ALL, per_device=True),
        config,
        "dfly",
    )
    assert isinstance(verify_fn, DeepseekV41DFlyBlockTarget)
