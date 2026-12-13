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
"""Checks the exported block decoder contract on a tiny hybrid target."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from block_pair_fixtures import (
    HIDDEN,
    VOCAB,
    BlockPair,
    FusedGraph,
    pipeline_config,
    tiny_dflash2_checkpoint,
    write_mlir,
)
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.pipelines.architectures.dflash2_qwen3_5_modulev3 import (
    DFlash2Qwen3_5,
    dflash2_draft_registration,
    dflash2_qwen3_5_modulev3_draft_arch,
)
from max.pipelines.architectures.dflash2_qwen3_5_modulev3.proposer import (
    DFlash2Qwen3_5Proposer,
)
from max.pipelines.architectures.qwen3_5_modulev3 import Qwen3_5Decoder
from max.pipelines.lib.pipeline_variants.spec_decode_pipeline_model import (
    _SpecDecodeModule,
)
from max.pipelines.lib.registration_draft import (
    method_has_separate_checkpoint_drafter,
)
from max.pipelines.lib.registry import PIPELINE_REGISTRY
from max.pipelines.speculative import SpeculativeConfig
from max.pipelines.speculative.block_driver import (
    Accepted,
    ArgmaxDraftSampler,
    BlockBatch,
)
from max.pipelines.speculative.draft_scores import top_token_logit
from max.tensor import Tensor


@pytest.fixture(scope="module")
def staged() -> tuple[FusedGraph, set[str], _SpecDecodeModule]:
    checkpoint = tiny_dflash2_checkpoint()
    config = pipeline_config(
        "DFlash2DraftModel",
        checkpoint,
        SpeculativeConfig(
            speculative_method="dflash2", num_speculative_tokens=3
        ),
    )
    pair = BlockPair(config)
    module = pair.build_module()
    graph, text = pair.stage(module)
    write_mlir("qwen3_5_dflash2_fused.mlir", text)
    return graph, {name for name, _ in module.parameters}, module


def test_graph_name(
    staged: tuple[FusedGraph, set[str], _SpecDecodeModule],
) -> None:
    graph, _, _ = staged
    assert graph.graph.name == "qwen3_5_with_dflash2_graph"


def test_block_inputs(
    staged: tuple[FusedGraph, set[str], _SpecDecodeModule],
) -> None:
    graph, _, module = staged
    paged = {
        "kv_blocks": DType.bfloat16,
        "cache_lengths": DType.uint32,
        "lookup_table": DType.uint32,
        "max_prompt_length": DType.uint32,
        "max_cache_length": DType.uint32,
        "page_stride": DType.int64,
        "attention_dispatch_metadata": DType.int64,
        "mixed_step_split": DType.uint32,
    }
    pools = (DType.bfloat16, DType.bfloat16, DType.float32)
    expected = {
        "tokens": DType.int64,
        "input_row_offsets": DType.uint32,
        "host_input_row_offsets": DType.uint32,
        "return_n_logits": DType.int64,
        "data_parallel_splits": DType.int64,
        "signals.signal.0": DType.uint8,
        **{f"kv.target.attn.0.{name}": dtype for name, dtype in paged.items()},
        **{
            f"kv.target.state.0.leaves.{i}.{name}": dtype
            for i, pool in enumerate(pools)
            for name, dtype in (("pool", pool), ("live_row_ids", DType.uint32))
        },
        **{f"kv.draft.0.{name}": dtype for name, dtype in paged.items()},
        "batch_context_lengths.length.0": DType.int32,
        "spec.draft_tokens": DType.int64,
        "spec.seed": DType.uint64,
        "spec.temperature": DType.float32,
        "spec.top_k": DType.int64,
        "spec.max_k": DType.int64,
        "spec.top_p": DType.float32,
        "spec.min_top_p": DType.float32,
        "bitmask.pinned_bitmask": DType.int32,
        "bitmask.wait_payload": DType.int64,
        "bitmask.device_bitmask_scratch": DType.int32,
    }
    (decoder,) = graph.in_tree.children[0].children
    assert decoder.leaf_paths == tuple(expected)
    dtypes = [getattr(arg.type, "dtype", None) for arg in graph.graph.inputs]
    assert dtypes == list(expected.values())
    # Without per-row verify the head returns one tensor and the staged
    # graph's outputs stay the three flag-off fields.
    driver = module.driver_call().driver
    assert not getattr(driver._proposer, "confidence_outputs", False)
    assert _graph_outputs(graph) == {
        "spec.num_accepted": DType.int64,
        "spec.next_tokens": DType.int64,
        "spec.next_draft_tokens": DType.int64,
    }


def test_checkpoint_and_shared_slots(
    staged: tuple[FusedGraph, set[str], _SpecDecodeModule],
) -> None:
    _, names, _ = staged
    assert dflash2_draft_registration.shared_modules == ()
    assert {"target.embed_tokens.weight", "target.lm_head.weight"} <= names
    expected = {
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
        "candidate_selector.hidden_projection.weight",
    }
    expected.update(
        f"layers.0.{name}"
        for name in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "attention_conv.base_kernel",
            "attention_conv.kernel_projection.weight",
            "mlp_conv.base_kernel",
            "mlp_conv.kernel_projection.weight",
        )
    )
    assert {
        name.removeprefix("draft.")
        for name in names
        if name.startswith("draft.")
    } == expected


def test_the_export_demands_the_drafter_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The DFlash2 drafter ships as its own checkpoint, so an export's
    sidecar makes the engine refuse a boot without it."""
    arch = dflash2_qwen3_5_modulev3_draft_arch
    monkeypatch.setitem(PIPELINE_REGISTRY.architectures, arch.name, arch)
    assert method_has_separate_checkpoint_drafter("dflash2")


def _pair(
    speculative: SpeculativeConfig,
) -> BlockPair:
    return BlockPair(
        pipeline_config(
            "DFlash2DraftModel", tiny_dflash2_checkpoint(), speculative
        )
    )


def _graph_outputs(graph: FusedGraph) -> dict[str, DType]:
    """The staged graph's outputs, pinned by name and dtype."""
    return {
        name: layout.dtype
        for name, layout in zip(
            graph.out_tree.leaf_paths, graph.out_layouts, strict=True
        )
    }


class _HeadScores(Module[[Tensor, Tensor], tuple[Tensor, Tensor]]):
    """Returns the head's scores beside its own logits over the drafts."""

    def __init__(self, proposer: DFlash2Qwen3_5Proposer) -> None:
        self.proposer = proposer

    def forward(self, hs: Tensor, anchors: Tensor) -> tuple[Tensor, Tensor]:
        batch = Mock(spec=BlockBatch, num_draft_seqs=anchors.shape[0])
        drafted = self.proposer._drafted_slots(batch, hs)
        logits = self.proposer._logits(batch, drafted)
        headed = self.proposer.head(
            batch,
            [hs],
            Mock(spec=Accepted, next_tokens=anchors),
            ArgmaxDraftSampler(),
        )
        assert isinstance(headed, tuple)
        _, scores = headed
        return scores, logits


def test_per_row_head_returns_scores() -> None:
    """With confidence_outputs the head returns the drafts beside one
    float32 score per draft slot, the top-token log-odds of the same
    head logits the candidates came from. The per-row pairing
    constructs: the block driver's refusal of a proposer without
    confidence_outputs no longer fires."""
    pair = _pair(
        SpeculativeConfig(
            speculative_method="dflash2",
            num_speculative_tokens="1,2,3",
            per_row_verify=True,
            adaptive_speculative_min_batch_size=12,
        )
    )
    module = pair.build_module()
    driver = module.driver_call().driver
    assert getattr(driver._proposer, "confidence_outputs", False)
    assert driver.input_spec.include_per_row_verify
    assert driver.input_spec.include_merged_rows_marker is True
    drafter = module.draft
    target = module.target
    assert isinstance(drafter, DFlash2Qwen3_5)
    assert isinstance(target, Qwen3_5Decoder)
    # The factory passes the verify state's inner text model, whose head
    # and embedding the proposer reads.
    proposer = DFlash2Qwen3_5Proposer(drafter, target.model, drafter.config)
    proposer.confidence_outputs = True
    run = _HeadScores(proposer).compile(
        TensorType(DType.bfloat16, ["rows", HIDDEN], DeviceRef.CPU()),
        TensorType(DType.int64, ["batch_size"], DeviceRef.CPU()),
    )
    rows = 4
    block = drafter.config.block_size
    hs = torch.randn(rows * block, HIDDEN, dtype=torch.bfloat16)
    anchors = torch.randint(0, VOCAB, (rows,), dtype=torch.int64)
    scores, logits = run(Tensor.from_dlpack(hs), Tensor.from_dlpack(anchors))
    assert isinstance(scores, Tensor) and isinstance(logits, Tensor)
    assert scores.dtype == DType.float32
    assert tuple(scores.shape) == (rows, drafter.config.block_size - 1)
    expected = top_token_logit(logits)
    np.testing.assert_allclose(
        np.from_dlpack(scores), np.from_dlpack(expected), rtol=1e-5, atol=1e-5
    )
