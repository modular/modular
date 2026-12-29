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
"""The GLM-5.3-Flash DFly2 contract, over the shared cases.

The fixture stages the fused pairing on a virtual SM100 device, the
served graph's own form, and runs the real serial head and the real
acceptance sampler on CPU over synthetic block states, so the cases
read what the moved code actually drafts and accepts. The shared cases
live in ``dfly_contract_cases.py``; this file adds no case of its own.
"""

from __future__ import annotations

from functools import cache, partial
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import Mock

import numpy as np
import pytest
from dfly_contract_cases import (
    CONTRACT_CASES,
    PER_ROW_CASES,
    assert_no_cross_device,
    peaked_acceptance,
)
from dfly_fixtures import (
    HID,
    KV_LORA,
    correction_config,
    correction_weights,
)
from dfly_test_helpers import RecordingSampler, virtual_sm100_devices
from max import functional as F
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops
from max.nn import Module
from max.nn.common_layers.mesh_axis import DP
from max.nn.ep_config import EPConfig
from max.nn.kv_cache import MLAKVCacheParams, MultiKVCacheParams
from max.nn.outputs import LogitRows, TapSpec
from max.nn.quant_config import QuantConfig
from max.pipelines.architectures import register_all_models
from max.pipelines.architectures.glm5_next import hybrid_layout
from max.pipelines.architectures.glm5_next.dfly import (
    Glm5NextDFlyCorrection,
    Glm5NextDFlyDrafter,
    draft_config,
)
from max.pipelines.architectures.glm5_next.dfly_spec_adapters import (
    Glm5NextDFlyProposer,
)
from max.pipelines.architectures.glm5_next.glm5_next import (
    Glm5Next,
    Glm5NextTextModel,
)
from max.pipelines.architectures.glm5_next.layers.decoder import (
    Glm5NextDecoderLayer,
)
from max.pipelines.architectures.glm5_next.layers.sparse_mla import (
    Glm5NextLatentAttention,
    Glm5NextSparseMLA,
)
from max.pipelines.architectures.glm5_next.model_config import (
    Glm5NextConfig,
    Glm5NextDFlyConfig,
)
from max.pipelines.architectures.glm5_next.quantization import (
    Glm5NextQuantScheme,
)
from max.pipelines.architectures.glm5_next.spec_adapters import (
    Glm5NextDFlyTaps,
)
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _driver_call,
    _SpecDecodeModule,
)
from max.pipelines.speculative import SpeculativeConfig
from max.pipelines.speculative.block_driver import (
    Accepted,
    ArgmaxDraftSampler,
    BlockBatch,
)
from max.pipelines.speculative.dfly import serial_block_head
from max.pipelines.speculative.spec_adapters import merged_rows_marker
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.realization_context import GraphRealizationContext
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Replicated,
    TensorLayout,
)
from max.tensor.tensor import realization_context

TARGET_ARCH = "Glm5NextForConditionalGeneration_ModuleV3"
NUM_DRAFTS = 5
BLOCK = NUM_DRAFTS + 1
LAYER_TYPES = [
    "linear_attention",
    "deepseek_sparse_attention",
    "deepseek_sparse_attention",
    "deepseek_sparse_attention",
]
NUM_LAYERS = len(LAYER_TYPES)
ALL_LAYERS = frozenset(range(NUM_LAYERS))
SPARSE = frozenset(
    i for i, kind in enumerate(LAYER_TYPES) if kind != "linear_attention"
)
HIDDEN = 256
HEADS = 4
KDA_HEADS = 2
HEAD_DIM = 128
VOCAB = 512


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


def _kv_params(
    devices: list[DeviceRef], data_parallel_degree: int = 1
) -> MultiKVCacheParams:
    pipeline_config = Mock()
    pipeline_config.model.data_parallel_degree = data_parallel_degree
    pipeline_config.speculative = _speculative()
    params = hybrid_layout.construct_kv_params(
        huggingface_config=SimpleNamespace(
            num_hidden_layers=NUM_LAYERS,
            num_attention_heads=HEADS,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            index_head_dim=128,
            index_kpool=4,
            index_topk=64,
            layer_types=LAYER_TYPES,
            linear_attn_config={
                "num_heads": KDA_HEADS,
                "head_dim": HEAD_DIM,
                "short_conv_kernel_size": 4,
            },
        ),
        pipeline_config=pipeline_config,
        devices=devices,
        kv_cache_config=KVCacheConfig(state_pool_dtype="float32"),
        cache_dtype=DType.bfloat16,
    )
    assert isinstance(params, MultiKVCacheParams)
    return params


def _ep_config(devices: int) -> EPConfig:
    """The all-reduce expert exchange the served EP deployment builds."""
    return EPConfig(
        dispatch_dtype=DType.bfloat16,
        combine_dtype=DType.bfloat16,
        hidden_size=HIDDEN,
        top_k=2,
        n_experts=8,
        max_tokens_per_rank=64,
        n_gpus_per_node=devices,
        n_nodes=1,
        use_allreduce=True,
    )


def _config(
    kv_params: MultiKVCacheParams,
    mesh: DeviceMesh,
    *,
    nvfp4: bool = False,
    ep: bool = False,
    data_parallel_degree: int = 1,
) -> Glm5NextConfig:
    """A GLM-5.3-Flash config small enough to trace the whole graph."""
    if nvfp4:
        # The NVFP4 checkpoint's attention is BF16, so its parse builds
        # the attention sets empty; the proof stages the same sets.
        quant = QuantConfig.nvfp4(
            mlp_quantized_layers=ALL_LAYERS,
            attn_quantized_layers=frozenset(),
            embedding_output_dtype=DType.bfloat16,
            shared_experts_weight_dtype=DType.bfloat16,
        )
        attn_layers: frozenset[int] = frozenset()
        dtype = DType.bfloat16
    else:
        quant = QuantConfig.blockscaled_fp8(
            mlp_quantized_layers=ALL_LAYERS,
            attn_quantized_layers=frozenset(SPARSE),
            embedding_output_dtype=DType.bfloat16,
        )
        attn_layers = frozenset(SPARSE)
        dtype = DType.float8_e4m3fn
    return Glm5NextConfig(
        dtype=dtype,
        kv_params=kv_params,
        devices=list(kv_params.devices),
        max_seq_len=256,
        max_position_embeddings=256,
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=256,
        # Two FP8 scale blocks, so the experts shard over the two-device build.
        moe_intermediate_size=256,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS,
        n_shared_experts=1,
        n_routed_experts=8,
        routed_scaling_factor=1.0,
        kv_lora_rank=512,
        q_lora_rank=128,
        qk_rope_head_dim=0,
        qk_nope_head_dim=128,
        v_head_dim=128,
        topk_method="noaux_tc",
        n_group=1,
        topk_group=1,
        num_experts_per_tok=2,
        # A data-parallel replica stages dense layers: the experts'
        # exchange is not part of what this contract checks.
        first_k_dense_replace=NUM_LAYERS if data_parallel_degree > 1 else 1,
        data_parallel_degree=data_parallel_degree,
        # The served target config names its whole decoder as its layers.
        layer_ids=range(NUM_LAYERS),
        correction_bias_dtype=DType.float32,
        graph_mode="decode",
        index_head_dim=128,
        index_n_heads=32,
        index_topk=64,
        indexer_types=["full"] * NUM_LAYERS,
        layer_types=list(LAYER_TYPES),
        linear_num_heads=KDA_HEADS,
        linear_head_dim=HEAD_DIM,
        linear_conv_kernel_dim=4,
        mla_latent_pad_to=576,
        declared_dtype=DType.bfloat16,
        quant_config=quant,
        quant_scheme=Glm5NextQuantScheme(
            config=quant,
            mlp_layers=ALL_LAYERS,
            attn_layers=attn_layers,
            compute_dtype=DType.bfloat16,
            moe_layers=(
                frozenset()
                if data_parallel_degree > 1
                else frozenset(range(1, NUM_LAYERS))
            ),
        ),
        mesh=mesh,
        ep_config=_ep_config(len(kv_params.devices)) if ep else None,
        dfly=Glm5NextDFlyConfig(
            num_hidden_layers=3,
            block_size=BLOCK,
            mask_token_id=511,
            target_index_topk=64,
            target_kv_layers=[1, 2, 3],
            hidden_correction_intermediate_size=64,
            mtp_fusion="slot0",
            causal=True,
        ),
    )


def _pipeline_config(
    *,
    sampled: bool = False,
    data_parallel_degree: int = 1,
    per_row: bool = False,
    draft_score_source: Literal["head", "head_free"] | None = None,
) -> PipelineConfig:
    """What the pairing reads of a served config that prefers ModuleV3."""
    text_config = SimpleNamespace(hidden_size=HIDDEN, vocab_size=VOCAB)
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
                reasoning_parser=None, prefer_module_v3=True
            ),
            model=SimpleNamespace(
                data_parallel_degree=data_parallel_degree,
                huggingface_config=SimpleNamespace(
                    get_text_config=lambda: text_config
                ),
                pipeline_stage=None,
            ),
        ),
    )


def _staged_module(
    devices: int,
    *,
    sampled: bool,
    nvfp4: bool,
    ep: bool,
    data_parallel: bool,
    per_row: bool = False,
    draft_score_source: Literal["head", "head_free"] | None = None,
) -> _SpecDecodeModule:
    """The fused module the pairing compiles, on ``devices`` virtual GPUs.

    With ``data_parallel`` each device is its own replica.
    """
    register_all_models()
    dp = devices if data_parallel else 1
    mesh = DeviceMesh(
        tuple(Accelerator(rank) for rank in range(devices)),
        (devices,),
        (DP if data_parallel else "tp",),
    )
    device_refs = [DeviceRef.GPU(rank) for rank in range(devices)]
    kv_params = _kv_params(device_refs, dp)
    config = _config(
        kv_params, mesh, nvfp4=nvfp4, ep=ep, data_parallel_degree=dp
    )
    draft_cfg = draft_config(config, NUM_DRAFTS)
    with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
        target = Glm5Next(config, kv_params, config.ep_config)

        draft = Glm5NextDFlyDrafter(draft_cfg)
    return _SpecDecodeModule(
        target,
        draft,
        partial(
            _driver_call,
            _pipeline_config(
                sampled=sampled,
                data_parallel_degree=dp,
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
                (-1,), final_norm=True, rows=LogitRows.ALL, per_device=True
            ),
        ),
    )


def _trace(
    devices: int,
    *,
    sampled: bool,
    nvfp4: bool,
    ep: bool,
    data_parallel: bool = False,
) -> str:
    """Stages the fused graph on the virtual device; returns its IR."""
    with virtual_sm100_devices(devices):
        module = _staged_module(
            devices,
            sampled=sampled,
            nvfp4=nvfp4,
            ep=ep,
            data_parallel=data_parallel,
        )
        call = module.driver_call()
        staged = module.trace(
            *call.input_types,
            name=(
                f"glm5_next_dfly_contract_{devices}"
                f"{'_sampled' if sampled else ''}"
                f"{'_nvfp4' if nvfp4 else ''}"
                f"{'_ep' if ep else ''}"
                f"{'_dp' if data_parallel else ''}"
            ),
        )
    return str(staged)


@cache
def _stage(
    devices: int = 1,
    *,
    sampled: bool = False,
    nvfp4: bool = False,
    ep: bool = False,
    data_parallel: bool = False,
) -> str:
    """Stages the fused graph once per configuration the cases share."""
    return _trace(
        devices,
        sampled=sampled,
        nvfp4=nvfp4,
        ep=ep,
        data_parallel=data_parallel,
    )


def test_a_sparse_layer_projects_its_latents_once() -> None:
    """The target's sparse layer runs the ``wqkv`` matmul and the query
    norm once, and hands both results to the attention core.

    A second projection inside the core doubles that matmul on every sparse
    layer of the plain graph.
    """
    # The drafter's own attention shares the base class and projects inside
    # its core; only the target's sparse layers are counted.
    projected: list[object] = []
    core_inputs: list[tuple[object, object]] = []
    project = Glm5NextLatentAttention.project_latents
    attend_core = Glm5NextLatentAttention.attend_core

    def project_spy(self: Glm5NextLatentAttention, x: Tensor) -> Any:
        if isinstance(self, Glm5NextSparseMLA):
            projected.append(self)
        return project(self, x)

    def core_spy(self: Glm5NextLatentAttention, *args: Any, **kw: Any) -> Any:
        if isinstance(self, Glm5NextSparseMLA):
            core_inputs.append((kw.get("q_a_normed"), kw.get("kv")))
        return attend_core(self, *args, **kw)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Glm5NextLatentAttention, "project_latents", project_spy)
        patch.setattr(Glm5NextLatentAttention, "attend_core", core_spy)
        _trace(1, sampled=False, nvfp4=False, ep=False)
    assert len(projected) == len(SPARSE)
    assert len(core_inputs) == len(SPARSE)
    assert all(q is not None and kv is not None for q, kv in core_inputs)


def test_the_tp2_step_ships_nothing_between_devices() -> None:
    """The two-device fused graph stages no gpu-to-gpu transfer.

    Every value the block phase needs arrives by broadcast or as each
    device's own shard; a gpu-to-gpu transfer lowers to a device wait
    CUDA refuses inside a capture.
    """
    assert_no_cross_device(_stage(2))


@pytest.mark.parametrize("sampled", [False, True])
def test_the_dp2_step_drafts_and_verifies_per_replica(sampled: bool) -> None:
    """The two-replica fused graph stages with each replica's own rows.

    Under data parallelism each device drafts its own replica's requests:
    the block rows, the source rows and the sparse rows are cut per
    replica. One all-to-all hands each replica its verify rows over the
    whole vocabulary, and one more per drafted slot hands it its corrected
    rows, so each replica's logits and drafts stay on its own device; only
    the picked ids cross devices, by collective.
    """
    ir = _stage(2, sampled=sampled, data_parallel=True)
    assert_no_cross_device(ir)
    assert ir.count("mo.distributed.all_to_all") == BLOCK
    # Each replica cuts its own block rows, slot-embedding rows and local
    # merged offsets out of the whole batch.
    for replica in range(2):
        for name in ("dfly_embed", "dfly_slot_embed", "dfly_merged_split"):
            assert f"{name}_{replica}" in ir, f"replica {replica}: no {name}"
        if sampled:
            # A sampled draft draws each replica's rows with their own
            # sampling parameters.
            assert f"dfly_draw_rows_{replica}" in ir
    assert "allgather" in ir


@pytest.mark.parametrize("devices", [2, 8])
def test_the_drafter_config_builds_under_dp_and_ep(devices: int) -> None:
    """The drafter narrows a served data-parallel, expert-parallel target.

    The target's config names its whole decoder as its layers; the
    drafter, with fewer layers of its own, must not read as a stage.
    """
    with virtual_sm100_devices(devices):
        mesh = DeviceMesh(
            tuple(Accelerator(rank) for rank in range(devices)),
            (devices,),
            (DP,),
        )
        refs = [DeviceRef.GPU(rank) for rank in range(devices)]
        config = _config(
            _kv_params(refs, devices),
            mesh,
            ep=True,
            data_parallel_degree=devices,
        )
        drafter = draft_config(config, NUM_DRAFTS)
    assert config.dfly is not None
    assert drafter.num_hidden_layers == config.dfly.num_hidden_layers
    assert drafter.data_parallel_degree == devices
    assert drafter.ep_config is not None
    assert drafter.built_layers == range(drafter.num_hidden_layers)


def test_the_nvfp4_dfly_graph_stages() -> None:
    """The NVFP4 target and the dfly drafter fuse into one staged graph.

    The NVFP4 weights drive the block-scaled matmul, the FP8 composite
    is absent, and the drafter's context read stages as the fused
    sparse MLA decode op.
    """
    ir = _stage(1, nvfp4=True)
    assert '"matmul.dynamic.block.scaled"' in ir
    assert "quantize_dynamic_scaled_fp" not in ir
    assert '"attention.mla.graph.decode.paged.sparse"' in ir


_MEGA_HIDDEN = 1024
_MEGA_HC = 4


class _Passthrough(Module[..., Tensor]):
    """A sublayer that returns its input, for the layer's site math."""

    def accepts_input_mapping(self, mapping: DeviceMapping) -> bool:
        return mapping.is_fully_replicated

    def forward(self, x: Tensor, *args: object) -> Tensor:
        return x


class _DelayedLayer(Module[..., Tensor]):
    """One decoder layer whose two sites each follow a pending write back."""

    def __init__(self) -> None:
        devices = [DeviceRef.GPU()]
        leaf = MLAKVCacheParams(
            dtype=DType.bfloat16,
            head_dim=576,
            num_layers=1,
            page_size=128,
            devices=devices,
            num_q_heads=8,
        )
        config = Glm5NextConfig(
            dtype=DType.bfloat16,
            kv_params=MultiKVCacheParams.from_params(
                {"mla": leaf, "indexer": leaf}
            ),
            devices=devices,
            max_seq_len=1024,
            hidden_size=_MEGA_HIDDEN,
            num_hidden_layers=1,
            qk_rope_head_dim=0,
            rms_norm_eps=1e-5,
        )
        self.layer = Glm5NextDecoderLayer(
            config, self_attn=_Passthrough(), mlp=_Passthrough()
        )

    def forward(
        self,
        streams: Tensor,
        y: Tensor,
        post: Tensor,
        comb: Tensor,
        pre_mix: Tensor,
    ) -> Tensor:
        _streams, _pending, pre = self.layer.forward_delayed(
            streams, (), None, (y, post, comb), pre_mix
        )
        return pre


def test_the_delayed_site_stages_the_shifted_step() -> None:
    """The real delayed layer runs ``mega_mhc_shifted`` on SM100.

    Both sites follow a pending write back, so both take the shifted
    fused step; the unfused gates op must be absent.
    """
    with virtual_sm100_devices(1):
        mesh = DeviceMesh((Accelerator(),), (1,), ("tp",))
        with F.lazy(), default_device(mesh), default_dtype(DType.bfloat16):
            layer = _DelayedLayer()
        replicated = DeviceMapping(mesh, (Replicated(),))
        ir = str(
            layer.trace(
                TensorLayout(
                    DType.bfloat16,
                    ["rows", _MEGA_HC, _MEGA_HIDDEN],
                    replicated,
                ),
                TensorLayout(
                    DType.bfloat16, ["rows", _MEGA_HIDDEN], replicated
                ),
                TensorLayout(DType.float32, ["rows", _MEGA_HC], replicated),
                TensorLayout(
                    DType.float32, ["rows", _MEGA_HC, _MEGA_HC], replicated
                ),
                TensorLayout(DType.float32, ["rows", _MEGA_HC], replicated),
            )
        )
    assert ir.count("hyper_connection.mega_mhc") == 2
    assert "shifted = true" in ir
    assert "hyper_connection.gates" not in ir


_LAYOUTS: dict[str, tuple[int, bool, bool]] = {
    "tp2": (2, False, False),
    "dp2": (2, False, True),
    "ep2": (2, True, False),
}
"""The device count, EP flag and data-parallel flag each layout's case names."""


@cache
def _pairing_signature(
    layout: str, *, per_row: bool
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The declared leaf paths of ``layout``'s pairing, in the arm asked for."""
    devices, ep, data_parallel = _LAYOUTS[layout]
    with virtual_sm100_devices(devices):
        module = _staged_module(
            devices,
            sampled=False,
            nvfp4=False,
            ep=ep,
            data_parallel=data_parallel,
            per_row=per_row,
        )
        call = module.driver_call()
        assert call.input_tree is not None, "GLM's signature is named"
        staged = module.trace(
            call.input_tree,
            name=(
                f"glm5_next_dfly_pairing_{layout}"
                f"{'_per_row' if per_row else ''}"
            ),
        )
    return staged.in_tree.leaf_paths, staged.out_tree.leaf_paths


class _GlmDFlyFixture:
    """The GLM pairing's answers to the shared cases.

    The layout and sampled cases stage the fused graph, the served form.
    The capture case runs the real serial head and the real acceptance
    sampler on CPU over one synthetic block, so its numbers come from the
    moved code.
    """

    num_drafts = NUM_DRAFTS
    merged_rows_marker = merged_rows_marker(TARGET_ARCH, "dfly")

    def pairing_signature(
        self, layout: str, *, per_row: bool
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return _pairing_signature(layout, per_row=per_row)

    def layout_error(self, layout: str) -> str | None:
        devices, ep, data_parallel = _LAYOUTS[layout]
        ir = _stage(devices, ep=ep, data_parallel=data_parallel)
        if ep and "ep.dispatch" not in ir:
            return "the staged graph has no expert-parallel dispatch"
        return None

    def sampled_pairing_error(self) -> str | None:
        _stage(1, sampled=True)
        return None

    def capture_record(self) -> dict[str, object]:
        return self._step()

    def _step(self) -> dict[str, object]:
        """One block step on CPU: the real head, the real acceptance."""
        batch = 2
        rng = np.random.default_rng(5)
        block_hs_np = rng.standard_normal((batch * BLOCK, HID)).astype(
            np.float32
        )
        next_tokens_np = np.zeros(batch, np.int64)
        context_np = rng.standard_normal((6, KV_LORA)).astype(np.float32)
        rows_np = np.zeros((batch, 4), np.int32)
        # The keys the proposer's context gather builds: the context
        # rows the selection names, -1 clamped to row zero.
        keys_np = context_np[np.clip(rows_np, 0, None)]
        with Graph(
            "dfly_contract_step",
            input_types=[
                TensorType(
                    DType.float32,
                    [batch * BLOCK, HID],
                    DeviceRef.CPU(),
                ),
                TensorType(DType.int64, [batch], DeviceRef.CPU()),
                TensorType(DType.float32, [batch, 4, KV_LORA], DeviceRef.CPU()),
                TensorType(DType.int32, [batch, 4], DeviceRef.CPU()),
            ],
        ) as graph:
            ctx = GraphRealizationContext(graph)
            # The step runs on CPU; on a GPU host the default device
            # would place the correction's weights on the GPU.
            with (
                realization_context(ctx),
                ctx,
                default_device(CPU()),
            ):
                ops.random.set_seed(0)
                correction = Glm5NextDFlyCorrection(_step_config())
                for name, drawn in correction_weights(
                    rng, _step_config()
                ).items():
                    getattr(correction, name).weight = Tensor(
                        drawn, dtype=DType.float32
                    )
                head_weight = ops.constant(
                    np.eye(VOCAB, HID).tolist(),
                    DType.float32,
                    device=DeviceRef.CPU(),
                )
                embed_table = ops.constant(
                    np.eye(HID).tolist(),
                    DType.float32,
                    device=DeviceRef.CPU(),
                )

                def embed(ids: Any) -> Tensor:
                    flat = ops.gather(
                        embed_table,
                        ops.cast(ids, DType.int64).reshape((-1,)),
                        axis=0,
                    )
                    return Tensor.from_graph_value(flat).reshape([-1, HID])

                def logits(h: Tensor) -> Any:
                    return h @ ops.transpose(head_weight, 0, 1)

                latents: list[Tensor] = []

                def prepare(states: Tensor, accepted: Accepted) -> list[Tensor]:
                    latents.append(
                        correction._block_latent(
                            correction._pair(
                                states[:, 0], embed(accepted.next_tokens)
                            )
                        )
                    )
                    return latents

                def correct(
                    slot_latents: object,
                    hidden: Tensor,
                    embeds: Tensor,
                    slot: int,
                ) -> Tensor:
                    assert isinstance(slot_latents, list)
                    pair = correction._pair(hidden, embeds)
                    slot_latents.append(correction._block_latent(pair))
                    block_latents = F.stack(slot_latents, axis=1).reshape(
                        [-1, correction.kv_lora_rank]
                    )
                    query = correction._query(pair)
                    context_read = correction.read_context_host(
                        query,
                        Tensor.from_graph_value(graph.inputs[2].tensor),
                        Tensor.from_graph_value(graph.inputs[3].tensor),
                    )
                    return correction.correct_slot(
                        hidden,
                        pair,
                        query,
                        context_read,
                        block_latents,
                        slot,
                    )

                accepted = Accepted(
                    num_accepted=graph.inputs[1].tensor,
                    next_tokens=graph.inputs[1].tensor,
                    commit_lengths=graph.inputs[1].tensor,
                    is_prefill=graph.inputs[1].tensor,
                )
                # The sampled draw is GPU-only, so the sampled case
                # runs the same argmax head and acceptance.
                sampler = ArgmaxDraftSampler()
                drafts = serial_block_head(
                    block_hs=Tensor.from_graph_value(graph.inputs[0].tensor),
                    accepted=accepted,
                    prepare=prepare,
                    correct=correct,
                    embed=embed,
                    draw=lambda h, step: sampler.sample_next(logits(h), step),
                    block_size=BLOCK,
                )
                graph.output(drafts)
        compiled = InferenceSession(devices=[CPU()]).load(graph)
        (out,) = compiled.execute(
            *(
                Buffer.from_numpy(value)
                for value in (
                    block_hs_np,
                    next_tokens_np,
                    keys_np,
                    rows_np,
                )
            )
        )
        assert isinstance(out, Buffer)
        drafted = out.to_numpy()
        assert drafted.shape == (batch, NUM_DRAFTS)
        # The target peaks at each drafted token, so the step
        # accepts every draft.
        accepted_count = peaked_acceptance(
            drafted,
            num_drafts=NUM_DRAFTS,
            vocab=VOCAB,
            block=NUM_DRAFTS + 1,
            batch=batch,
        )
        assert accepted_count == NUM_DRAFTS
        return {
            "drafts": [int(token) for token in drafted[0]],
            "accepted": accepted_count,
        }


def _step_config() -> Glm5NextConfig:
    return correction_config(block_size=BLOCK)


def test_the_head_scores_the_logits_it_draws_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-row: each drafted slot's score reads the very logits the sampler
    read for that slot, so the pick and the score share one vocabulary pass.

    The test drives the proposer's own head; a score built over another
    slot's logits, or none at all, fails here.
    """
    batch = 2
    scored: list[TensorValue] = []

    def score(logits: TensorValue) -> TensorValue:
        scored.append(logits)
        return ops.constant(
            np.zeros(batch, np.float32), DType.float32, DeviceRef.CPU()
        )

    monkeypatch.setattr(
        "max.pipelines.architectures.glm5_next.dfly_spec_adapters.head_free_score",
        score,
    )
    rng = np.random.default_rng(5)
    with Graph(
        "glm5_next_dfly_contract_scores",
        input_types=[
            TensorType(DType.float32, [batch * BLOCK, HID], DeviceRef.CPU()),
            TensorType(DType.int64, [batch], DeviceRef.CPU()),
            TensorType(DType.float32, [batch, 4, KV_LORA], DeviceRef.CPU()),
            TensorType(DType.int32, [batch, 4], DeviceRef.CPU()),
        ],
    ) as graph:
        ctx = GraphRealizationContext(graph)
        with realization_context(ctx), ctx, default_device(CPU()):
            ops.random.set_seed(0)
            correction = Glm5NextDFlyCorrection(_step_config())
            for name, drawn in correction_weights(rng, _step_config()).items():
                getattr(correction, name).weight = Tensor(
                    drawn, dtype=DType.float32
                )
            head_weight = ops.constant(
                np.eye(VOCAB, HID).tolist(), DType.float32, DeviceRef.CPU()
            )
            mesh = DeviceMesh((CPU(),), (1,), ("tp",))

            def lm_head(h: Tensor) -> Tensor:
                return h @ Tensor.from_graph_value(
                    ops.transpose(head_weight, 0, 1)
                )

            def embed_tokens(ids: Tensor) -> Tensor:
                del ids
                return Tensor.from_graph_value(
                    ops.constant(
                        np.ones((batch, HID), np.float32),
                        DType.float32,
                        DeviceRef.CPU(),
                    )
                )

            target = SimpleNamespace(
                mesh=mesh,
                config=SimpleNamespace(hidden_size=HID, vocab_size=VOCAB),
                lm_head=lm_head,
                embed_tokens=embed_tokens,
            )
            draft = SimpleNamespace(
                width=BLOCK,
                mask_token_id=VOCAB - 1,
                hidden_correction=correction,
                index_topk=64,
                page_size=4,
            )
            proposer = Glm5NextDFlyProposer(
                cast("Glm5NextDFlyDrafter", draft),
                cast("Glm5NextTextModel", target),
            )
            proposer.confidence_outputs = True
            block_in, tokens_in, keys_in, rows_in = (
                value.tensor for value in graph.inputs
            )
            state = proposer.materialize(
                cast("BlockBatch", None),
                Glm5NextDFlyTaps(hidden=[], selections=[]),
                [],
            )
            state.context = Tensor.from_graph_value(keys_in)
            state.rows = Tensor.from_graph_value(rows_in)
            sampler = RecordingSampler(batch)
            headed = proposer.head(
                cast("BlockBatch", None),
                Tensor.from_graph_value(block_in),
                Accepted(
                    num_accepted=tokens_in,
                    next_tokens=tokens_in,
                    commit_lengths=tokens_in,
                    is_prefill=tokens_in,
                ),
                sampler,
                state=state,
            )
            assert isinstance(headed, tuple)
            drafts, scores = headed
            graph.output()
    assert len(scored) == len(sampler.read) == NUM_DRAFTS
    assert all(
        scored_value is read_value
        for scored_value, read_value in zip(scored, sampler.read, strict=True)
    )
    assert [int(dim) for dim in drafts.shape] == [batch, NUM_DRAFTS]
    assert scores.dtype == DType.float32
    assert [int(dim) for dim in scores.shape] == [batch, NUM_DRAFTS]


@pytest.mark.parametrize("name,case", CONTRACT_CASES + PER_ROW_CASES)
def test_the_shared_dfly_contract(name: str, case: Any) -> None:
    """Each shared case passes on the GLM pairing, per-row included."""
    case(_GlmDFlyFixture())


def test_the_factory_refuses_the_head_score_source() -> None:
    """A checkpoint head score source raises instead of scoring head-free."""
    with virtual_sm100_devices(2):
        module = _staged_module(
            2,
            sampled=False,
            nvfp4=False,
            ep=False,
            data_parallel=False,
            per_row=True,
            draft_score_source="head",
        )
        with pytest.raises(ValueError, match="draft-score-source head"):
            module.driver_call()
