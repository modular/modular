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
"""Checks the proposal returned to the verifier by the paired decoder."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, NonCallableMock, patch

import block_pair_fixtures
import numpy as np
import pytest
import torch
from beam_dflash2_fixtures import fake_weights
from block_pair_fixtures import (
    MAX_LENGTH,
    BlockPair,
    FusedGraph,
    target_hf_config,
    tiny_draft_hf_config,
    write_mlir,
)
from block_proposal_fixtures import fused_pair, raw_checkpoint
from fixture import H, T, V, golden
from max import functional as F
from max import mlir
from max._core import Type as CoreType
from max.driver import CPU, Accelerator, DeviceSpec, DLPackArray
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import BufferType, DeviceRef, Dim, TensorType, TensorValue, Type
from max.graph.weights import SafetensorWeights
from max.nn import Module
from max.pipelines.architectures.dspine_modulev3 import (
    DSpineDraft,
    parse_dspine_config,
)
from max.pipelines.architectures.dspine_modulev3.proposer import DSpineProposer
from max.pipelines.architectures.qwen3_5_modulev3 import (
    Qwen3_5Config,
    Qwen3_5Decoder,
)
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.pipelines.lib.interfaces.batch_processor import (
    BatchProcessorRuntime,
)
from max.pipelines.lib.interfaces.pipeline_model import (
    ReturnHiddenStates,
    ReturnLogits,
)
from max.pipelines.lib.memory_plan import MemoryPlan
from max.pipelines.lib.module_registration import device_mesh
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    SpecDecodeArchConfig,
    _BatchProcessor,
    _SpecDecodeModule,
    _SpecDecodeModuleV3PipelineModel,
)
from max.pipelines.speculative import SpeculativeConfig
from max.pipelines.speculative.block_driver import (
    Accepted,
    BlockBatch,
    BlockDriver,
    SampledDraftSampler,
)
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.compilation import CompiledCallable
from module_fixture import module_config
from safetensors.torch import save_file


@pytest.fixture
def checkpoint(tmp_path: Path) -> SafetensorWeights:
    path = tmp_path / "draft.safetensors"
    save_file(raw_checkpoint(), path)
    return SafetensorWeights([path])


def _pair(speculative: SpeculativeConfig) -> BlockPair:
    return fused_pair(speculative)


def _outputs(
    graph: FusedGraph | CompiledCallable[..., Any],
) -> dict[str, tuple[DType, tuple[Dim, ...]]]:
    return {
        name: (layout.dtype, tuple(layout.shape))
        for name, layout in zip(
            graph.out_tree.leaf_paths, graph.out_layouts, strict=True
        )
    }


def _defining_op(value: mlir.Value[mlir.Type]) -> mlir.Operation:
    owner = value.owner
    # Typed dialect ops come back as OpView wrappers, not Operation.
    if isinstance(owner, mlir.OpView):
        owner = owner.operation
    assert isinstance(owner, mlir.Operation)
    return owner


def _producer_value(value: mlir.Value[mlir.Type]) -> mlir.Value[mlir.Type]:
    while True:
        owner = _defining_op(value)
        if owner.name not in {"rmo.rebind_tensor_shape", "rmo.reshape"}:
            return value
        value = owner.operands[0]


def _proposal_steps(graph: FusedGraph, field: str) -> list[mlir.Operation]:
    output = graph.graph._mlir_op.regions[0].blocks[0].operations[-1]
    slot = graph.out_tree.leaf_paths.index(field)
    stack = _defining_op(_producer_value(output.operands[slot]))
    assert stack.name in {"mo.concat", "rmo.concat"}
    return [_defining_op(_producer_value(step)) for step in stack.operands]


def _assert_sampled_sender_edges(graph: FusedGraph) -> None:
    tokens_by_step = _proposal_steps(graph, "spec.next_draft_tokens")
    probs_by_step = _proposal_steps(graph, "spec.next_draft_probs")
    previous_draw = None
    for token, scatter in zip(tokens_by_step, probs_by_step, strict=True):
        assert token.name == "mo.gather_nd"
        assert scatter.name == "mo.scatter"
        draw = _producer_value(token.operands[1])
        draw_op = _defining_op(draw)
        assert mlir.StringAttr(draw_op.attributes["symbol"]).value == (
            "sampler.gumbel_argmax_from_probs"
        )
        mass = _producer_value(scatter.operands[1])
        assert mass == _producer_value(draw_op.operands[1])
        if previous_draw is not None:
            softmax = _defining_op(mass)
            tempered = _defining_op(_producer_value(softmax.operands[0]))
            row = _defining_op(_producer_value(tempered.operands[0]))
            assert row.name == "mo.gather_nd"
            assert _producer_value(row.operands[1]) == previous_draw
        previous_draw = draw


def test_narrow_proposals_keep_full_block_writes(
    checkpoint: SafetensorWeights,
) -> None:
    width = 2
    pair = _pair(
        SpeculativeConfig(
            speculative_method="dspine", num_speculative_tokens=width
        )
    )
    module = pair.build_module(checkpoint=checkpoint)
    assert isinstance(module.draft, DSpineDraft)
    assert isinstance(module.target, Qwen3_5Decoder)
    assert module.draft.embed_tokens is module.target.model.embed_tokens
    assert module.draft.lm_head is module.target.model.lm_head
    block_size = module.draft.config.dspine.block_size
    graph, text = pair.stage(module)
    write_mlir("dspine_fused_graph.mlir", text)
    # The fused module visits the target before the draft, so a shared
    # weight's external name is its target path; a reorder would move it.
    assert 'name = "target.embed_tokens.weight"' in text
    assert 'name = "draft.embed_tokens.weight"' not in text
    batch = Dim("batch_size")
    assert _outputs(graph) == {
        "spec.num_accepted": (DType.int64, (batch,)),
        "spec.next_tokens": (DType.int64, (batch,)),
        "spec.next_draft_tokens": (DType.int64, (batch, Dim(width))),
    }
    steps = _proposal_steps(graph, "spec.next_draft_tokens")
    assert [step.name for step in steps] == ["mo.gather_nd"] * width
    store_rows = []
    attention_masks = []
    for op in graph.graph._mlir_op.regions[0].blocks[0].operations:
        if op.name != "mo.custom":
            continue
        symbol = mlir.StringAttr(op.attributes["symbol"]).value
        if symbol == "kv_cache.rope_split_store.ragged.paged":
            pool = op.operands[3]
        elif symbol == "attention.mha.ragged.paged":
            pool = op.operands[2]
        else:
            continue
        cache = Type.from_mlir(CoreType._from_cmlir(pool.type))
        assert isinstance(cache, BufferType), (
            f"{symbol} must take a cache buffer"
        )
        if cache.shape[0] != Dim("draft_total_num_pages"):
            continue
        if symbol == "kv_cache.rope_split_store.ragged.paged":
            qkv = Type.from_mlir(CoreType._from_cmlir(op.operands[0].type))
            assert isinstance(qkv, TensorType), (
                "The cache store must take QKV rows"
            )
            store_rows.append(qkv.shape[0])
        else:
            parameters = mlir.DictAttr(op.attributes["parameters"])
            attention_masks.append(
                mlir.StringAttr(parameters["mask_str"]).value
            )
    assert Dim("merged_seq_len") in store_rows, (
        f"Missing context store in {store_rows}"
    )
    assert Dim("dflash_anchors") * block_size in store_rows, (
        f"Missing full block store in {store_rows}"
    )
    assert "sliding_window_causal" in attention_masks, (
        f"Missing sliding mask in {attention_masks}"
    )


class _SampledHead(Module[..., tuple[Tensor, Tensor]]):
    def __init__(self, pair: _SpecDecodeModule, layer: int) -> None:
        self.pair = pair
        self.layer = layer

    def forward(
        self,
        raw: Tensor,
        anchors: Tensor,
        seeds: Tensor,
        temperatures: Tensor,
    ) -> tuple[Tensor, Tensor]:
        driver = self.pair.driver_call().driver
        assert isinstance(driver, BlockDriver)
        proposer = driver._proposer
        assert isinstance(proposer, DSpineProposer)
        draft = proposer.drafter
        # The driver passes top-k and top-p through, but draft draws use neither.
        sampler = SampledDraftSampler(
            seed=TensorValue(seeds),
            temperature=TensorValue(temperatures),
            top_k=TensorValue(F.ones_like(anchors)),
            top_p=TensorValue(F.ones_like(temperatures)),
            vocab_size=draft.config.vocab_size,
            rows=anchors.shape[0],
        )
        hidden, packed, rms = draft.selected_prefix_bridge.write(
            raw, anchors, self.layer
        )
        tokens = proposer.head(
            Mock(spec=BlockBatch, num_draft_seqs=anchors.shape[0]),
            [draft.norm(hidden), raw, rms, packed],
            Mock(spec=Accepted, next_tokens=anchors),
            sampler,
        )
        return tokens, Tensor.from_graph_value(sampler.distributions())


def _assert_sampled_walk(
    emitted: torch.Tensor,
    actual: torch.Tensor,
    candidates: torch.Tensor,
    scores: torch.Tensor,
    temperature: float,
) -> None:
    mass = torch.softmax(scores / temperature, dim=-1)
    blocks = torch.arange(emitted.shape[0])
    greedy = scores[:, 0, 0].argmax(dim=-1)
    assert greedy[0] != greedy[1], (
        "The two first-step greedy senders must differ"
    )
    assert torch.equal(candidates[0, 0], candidates[1, 0])
    assert torch.equal(mass[0, 0, 0], mass[1, 0, 0]), (
        "Both draws need the same distribution"
    )
    greedy_next = torch.zeros_like(actual[:, 1]).scatter_(
        1, candidates[:, 1], mass[blocks, 1, greedy]
    )
    assert not torch.allclose(
        greedy_next[0], greedy_next[1], rtol=4e-4, atol=4e-5
    ), (
        "The two greedy senders must give distinguishable successor distributions"
    )
    assert torch.equal(actual[0, 0], actual[1, 0]), (
        "The sampled rows must start with equal probabilities"
    )
    assert emitted[0, 0] == emitted[1, 0], (
        "Equal first-step draws must pick the same sender"
    )
    assert not torch.allclose(
        actual[:, 1], greedy_next, rtol=1e-4, atol=1e-5
    ), (
        "At least one successor must follow the sampled sender instead of the greedy sender"
    )

    sender = torch.zeros_like(blocks)
    for step in range(emitted.shape[1]):
        ids = candidates[:, step]
        expected = torch.zeros_like(actual[:, step]).scatter_(
            1, ids, mass[blocks, step, sender]
        )
        torch.testing.assert_close(
            actual[:, step], expected, rtol=1e-4, atol=1e-5
        )
        chosen = ids == emitted[:, step, None]
        assert torch.all(chosen.sum(dim=1) == 1)
        sender = chosen.long().argmax(dim=1)


def test_sampled_proposals_follow_the_emitted_sender(
    checkpoint: SafetensorWeights,
) -> None:
    device = Accelerator()
    ref = DeviceRef.from_device(device)
    width = T - 1
    pair = _pair(
        SpeculativeConfig(
            speculative_method="dspine",
            draft_proposal="sampled",
            num_speculative_tokens=width,
        )
    )
    pair.config.model.device_specs[:] = [DeviceSpec.accelerator()]
    # The shared staging fixture normally constructs its mesh on the CPU.
    with patch.object(block_pair_fixtures, "CPU", return_value=device):
        module = pair.build_module(checkpoint=checkpoint)
        graph, _ = pair.stage(module)
    outputs = _outputs(graph)
    batch = Dim("batch_size")
    assert outputs["spec.next_draft_tokens"] == (
        DType.int64,
        (batch, Dim(width)),
    )
    assert outputs["spec.next_draft_probs"] == (
        DType.float32,
        (batch, Dim(width), Dim(V)),
    )

    _assert_sampled_sender_edges(graph)

    assert isinstance(module.draft, DSpineDraft)
    geometry = module.draft.config.dspine
    k = geometry.head_topk
    first_candidate = V - k
    weights: dict[str, DLPackArray] = {}
    weights.update(fake_weights(module))
    bridge_state = {
        name.removeprefix("draft."): torch.from_dlpack(value)
        for name, value in weights.items()
        if name.startswith("draft.selected_prefix_bridge.")
    }
    bridge_state["selected_prefix_bridge.codebook"][first_candidate, 0] = -1
    bridge_state["selected_prefix_bridge.codebook"][-1, 0] = 1
    bridge_state["selected_prefix_bridge.prev.weight"][0, 0] = 1
    bridge_state["selected_prefix_bridge.feature_write_weights"][-1, 1, 0] = 1
    norm = torch.ones(H, dtype=torch.bfloat16)
    head = torch.zeros(V, H, dtype=torch.bfloat16)
    head[:first_candidate, 0] = -1
    head[first_candidate:, 1] = torch.arange(k)
    weights["draft.norm.weight"] = norm
    weights["target.lm_head.weight"] = weights["draft.lm_head.weight"] = head
    rows = TensorType(DType.bfloat16, ["rows", H], ref)
    layer = geometry.num_hidden_layers - 1
    run = _SampledHead(module, layer).compile(
        rows,
        TensorType(DType.int64, [batch], ref),
        TensorType(DType.uint64, [batch], ref),
        TensorType(DType.float32, [batch], ref),
        weights={f"pair.{key}": value for key, value in weights.items()},
        session=InferenceSession(devices=[device]),
    )
    raw = torch.zeros(2, T, H, dtype=torch.bfloat16)
    raw[:, :, 0] = 1
    # Opposite slopes separate greedy winners while their FP32 softmaxes agree.
    raw[0, 1, 1] = torch.finfo(torch.float32).eps ** 2
    raw[1, 1, 1] = -raw[0, 1, 1]
    anchor = 0
    anchors = torch.full((len(raw),), anchor, dtype=torch.int64)
    temperature = 2.5
    inputs = (
        raw.flatten(0, 1),
        anchors,
        torch.full_like(anchors, 19).to(torch.uint64),
        torch.full((len(raw),), temperature),
    )
    tokens, probs = run(
        *(Tensor.from_dlpack(value).to(device) for value in inputs)
    )
    emitted = torch.from_dlpack(tokens.to(CPU()))
    actual = torch.from_dlpack(probs.to(CPU()))
    assert emitted.shape == (len(raw), width)
    assert actual.shape == (len(raw), width, V)
    assert emitted.dtype == torch.int64
    assert actual.dtype == torch.float32

    candidate_rows = [
        golden(f"fused_graph/sampled/{i}")["ids"] for i in range(len(raw))
    ]
    score_tables = [
        golden(f"fused_graph/sampled/{i}")["table"] for i in range(len(raw))
    ]
    _assert_sampled_walk(
        emitted,
        actual,
        torch.stack(candidate_rows),
        torch.stack(score_tables),
        temperature,
    )


@pytest.fixture
def gpu_pair(
    checkpoint: SafetensorWeights,
) -> tuple[Accelerator, BlockPair, _SpecDecodeModule]:
    device = Accelerator()
    pair = _pair(
        SpeculativeConfig(speculative_method="dspine", num_speculative_tokens=2)
    )
    pair.config.model.device_specs[:] = [DeviceSpec.accelerator()]
    # The shared staging fixture normally constructs its mesh on the CPU.
    with patch.object(block_pair_fixtures, "CPU", return_value=device):
        module = pair.build_module(checkpoint=checkpoint)
    return device, pair, module


def test_the_pairing_compiles_on_gpu(
    gpu_pair: tuple[Accelerator, BlockPair, _SpecDecodeModule],
) -> None:
    """The real pairing builds and compiles on a GPU device.

    The gated-delta kernels are GPU-only, so this compile is the step
    the CPU coverage cannot make.
    """
    device, pair, module = gpu_pair
    assert isinstance(module.draft, DSpineDraft)
    assert isinstance(module.target, Qwen3_5Decoder)
    assert module.draft.embed_tokens is module.target.model.embed_tokens
    assert module.draft.lm_head is module.target.model.lm_head
    call = module.driver_call()
    run = module.compile(
        *call.arguments,
        weights=fake_weights(module),
        name=pair.graph_name(),
        session=InferenceSession(devices=[device]),
    )
    batch = Dim("batch_size")
    assert _outputs(run) == {
        "spec.num_accepted": (DType.int64, (batch,)),
        "spec.next_tokens": (DType.int64, (batch,)),
        "spec.next_draft_tokens": (DType.int64, (batch, Dim(2))),
    }


def test_load_model_builds_the_fused_pair(tmp_path: Path) -> None:
    """The production loader builds, binds and compiles the fused module."""
    device = Accelerator()
    target_ckpt = tmp_path / "target.safetensors"
    draft_ckpt = tmp_path / "draft.safetensors"
    save_file(_target_checkpoint(), target_ckpt)
    save_file(_draft_checkpoint(), draft_ckpt)
    config = _load_model_config(target_ckpt, draft_ckpt)
    session = InferenceSession(devices=[device])
    model = object.__new__(_SpecDecodeModuleV3PipelineModel)
    model.pipeline_config = config
    model.devices = [device]
    model.device_refs = [DeviceRef.from_device(device)]
    model.weights = SafetensorWeights([target_ckpt])
    model.adapter = None
    model.memory_plan = MemoryPlan(
        planned_max_batch_size=1,
        footprint=0,
        planned_max_length=MAX_LENGTH,
    )
    model.return_logits = ReturnLogits.VARIABLE
    model.return_hidden_states = ReturnHiddenStates.SELECTED_LAYERS
    model.compiled_modules = {}
    model.weight_naming = {}
    model._weight_loads = []
    arch_config = SpecDecodeArchConfig.initialize(
        config, max_seq_len=MAX_LENGTH
    )
    model.arch_config = arch_config
    model._batch_processor = _BatchProcessor(
        arch_config,
        BatchProcessorRuntime(
            pipeline_config=config,
            devices=[device],
            return_logits=ReturnLogits.VARIABLE,
            max_batch_size=1,
            max_seq_len=MAX_LENGTH,
            max_batch_input_tokens=MAX_LENGTH,
            return_hidden_states=ReturnHiddenStates.SELECTED_LAYERS,
        ),
    )
    fused = model.load_model(session)
    assert isinstance(fused, Model)
    spec = model.arch_config_as(SpecDecodeArchConfig).input_spec
    assert spec is not None and spec.distributed
    assert len(fused.output_metadata) == 3
    assert model.export_acceptance_mode == "stochastic"


def _load_model_config(target_ckpt: Path, draft_ckpt: Path) -> PipelineConfig:
    """The pipeline fields the loader reads, on a GPU device."""
    hf = tiny_draft_hf_config()
    config = NonCallableMock(
        spec=PipelineConfig,
        models=SimpleNamespace(main_architecture_name="Qwen3_5ForCausalLM"),
        model=SimpleNamespace(
            huggingface_config=target_hf_config(hidden_size=H, vocab_size=V),
            quantization_encoding="bfloat16",
            weight_path=[target_ckpt],
            resolved_weight_paths=lambda: [target_ckpt],
            force_download=False,
            header_only_weights=False,
            huggingface_weight_repo=SimpleNamespace(
                supported_encodings={"bfloat16"}
            ),
            data_parallel_degree=1,
            device_specs=[DeviceSpec.accelerator()],
            kv_cache=KVCacheConfig(kv_cache_page_size=128),
            pipeline_stage=None,
            use_subgraphs=False,
        ),
        draft_model=SimpleNamespace(
            huggingface_config=hf,
            max_length=MAX_LENGTH,
            header_only_weights=False,
            force_download=False,
            weight_path=[draft_ckpt],
            resolved_weight_paths=lambda: [draft_ckpt],
        ),
        speculative=SpeculativeConfig(
            speculative_method="dspine", num_speculative_tokens=2
        ),
        needs_bitmask_constraints=True,
        artifact_export=False,
        runtime=SimpleNamespace(
            reasoning_parser=None,
            prefer_module_v3=True,
            eager=False,
            enable_chunked_prefill=True,
            max_batch_input_tokens=MAX_LENGTH,
            ep_size=1,
            ep_use_allreduce=False,
            # Main reads these two once expert-parallel backends are
            # configurable; the values are the real config's defaults.
            ep_backend="nvshmem",
            ep_node_id=-1,
        ),
    )
    return config


def _target_checkpoint() -> dict[str, torch.Tensor]:
    """The tiny target's checkpoint, zero-filled at its declared shapes."""
    target = Qwen3_5Config.initialize(
        _load_model_config(Path(), Path()), max_seq_len=MAX_LENGTH
    )
    with (
        F.lazy(),
        default_dtype(DType.bfloat16),
        default_device(device_mesh([Accelerator()], 1)),
    ):
        probe = Qwen3_5Decoder(target)
    raw = {}
    for name, param in probe.parameters:
        shape = [int(dim) for dim in param.shape]
        dtype = (
            torch.bfloat16
            if param.dtype == DType.bfloat16
            else (
                torch.float32 if param.dtype == DType.float32 else torch.int64
            )
        )
        raw[name] = torch.zeros(shape, dtype=dtype)
    return raw


def _draft_checkpoint() -> dict[str, torch.Tensor]:
    """Every owned draft tensor at its declared shape, plus the markers."""
    config = module_config(parse_dspine_config(tiny_draft_hf_config()))
    with F.lazy(), default_device(CPU()):
        probe = DSpineDraft(config)
    raw = raw_checkpoint()
    for index, (name, param) in enumerate(probe.parameters):
        if name in ("embed_tokens.weight", "lm_head.weight"):
            continue
        shape = [int(dim) for dim in param.shape]
        values = np.arange(int(np.prod(shape))) + index + 1
        if param.dtype == DType.bfloat16:
            raw[name] = torch.from_numpy(
                values.astype(np.float32).reshape(shape)
            ).to(torch.bfloat16)
        else:
            raw[name] = torch.from_numpy(values.astype(np.int64).reshape(shape))
    return raw
