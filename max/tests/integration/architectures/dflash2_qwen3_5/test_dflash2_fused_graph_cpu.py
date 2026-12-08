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

import pytest
from block_pair_fixtures import (
    HIDDEN,
    VOCAB,
    BlockPair,
    FusedGraph,
    pipeline_config,
    write_mlir,
)
from max.dtype import DType
from max.pipelines.architectures.dflash2_qwen3_5_modulev3 import (
    dflash2_draft_registration,
    dflash2_qwen3_5_modulev3_draft_arch,
)
from max.pipelines.lib.registration_draft import (
    method_has_separate_checkpoint_drafter,
)
from max.pipelines.lib.registry import PIPELINE_REGISTRY
from max.pipelines.speculative import SpeculativeConfig
from transformers import PretrainedConfig


@pytest.fixture(scope="module")
def staged() -> tuple[FusedGraph, set[str]]:
    checkpoint = PretrainedConfig(
        hidden_size=HIDDEN,
        vocab_size=VOCAB,
        num_hidden_layers=1,
        num_target_layers=2,
        head_dim=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=512,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        sliding_window=2048,
        dflash_config={
            "block_size": 4,
            "target_layer_ids": [0, 1],
            "mask_token_id": VOCAB - 1,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 4,
        },
    )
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
    return graph, {name for name, _ in module.parameters}


def test_graph_name(staged: tuple[FusedGraph, set[str]]) -> None:
    graph, _ = staged
    assert graph.graph.name == "qwen3_5_with_dflash2_graph"


def test_block_inputs(staged: tuple[FusedGraph, set[str]]) -> None:
    graph, _ = staged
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


def test_checkpoint_and_shared_slots(
    staged: tuple[FusedGraph, set[str]],
) -> None:
    _, names = staged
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
