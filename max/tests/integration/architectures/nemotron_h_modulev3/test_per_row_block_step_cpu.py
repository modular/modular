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
"""The per-row DSpark block step traces at one, two and four CPU devices.

The served layouts are TP1 and TP2, so a wider TP degree only ever has to
build. A CPU mesh holds no signal buffers the collectives could run on, so
the graph is staged and never executed.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any
from unittest.mock import NonCallableMock

import pytest
from _tiny_config import TINY, TINY_LAYERS, WIDE, hf_config
from block_pair_fixtures import BlockPair
from max import functional as F
from max.driver import DeviceSpec
from max.pipelines.architectures import register_all_models
from max.pipelines.architectures.nemotron_h_modulev3 import spec_adapters
from max.pipelines.architectures.nemotron_h_modulev3.model_config import (
    NemotronHConfig,
)
from max.pipelines.architectures.nemotron_h_modulev3.nemotron_h import (
    NemotronH,
)
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext
from max.pipelines.speculative import SpeculativeConfig, block_driver
from transformers import PretrainedConfig

HIDDEN = TINY["hidden_size"]
"""The tiny target's hidden size, which the draft shares."""
VOCAB = 64
"""The tiny target's vocabulary, which the draft's Markov head shares."""
BLOCK = 8
"""The draft's block: one anchor and ``K = 7`` drafts."""
MAX_LENGTH = 128
"""The trace's sequence bound."""

_CASES = [(1, False), (1, True), (2, True), (4, True)]
"""The flag-off graph is the base block step, unchanged by this feature;
only the factory assign differs, so it builds once. The multi-device
dispatch stays on the on arm."""


def _same_value_per_device(
    value: object, signal_buffers: Sequence[object], n_devs: int
) -> list[object]:
    """A CPU mesh is one device, so every rank reads the same value.

    The graph has no signal buffers a real broadcast could run on, and its
    per-device tensors all name ``cpu:0``.
    """
    del signal_buffers
    return [value] * n_devs


def _traced_names(paths: Sequence[str]) -> set[str]:
    """A staged module's leaf names without the container indices its
    arguments add: ``spec.draft_scores``, not ``0.0.spec.draft_scores``."""
    names = set()
    for path in paths:
        parts = path.split(".")
        while parts[0].isdigit():
            parts.pop(0)
        names.add(".".join(parts))
    return names


def _draft_hf_config() -> PretrainedConfig:
    """The published draft's config at the tiny target's widths.

    Four attention and four KV heads, so a TP4 build divides them; the
    registration's own KV params replicate no head.
    """
    return PretrainedConfig(
        architectures=["Qwen3DSparkModel"],
        hidden_size=HIDDEN,
        intermediate_size=HIDDEN * 2,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=HIDDEN // 4,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        rope_theta=10000.0,
        sliding_window=16,
        max_position_embeddings=64,
        markov_rank=2,
        attention_bias=False,
        layer_types=["sliding_attention"],
        dflash_config={
            "block_size": BLOCK,
            "mask_token_id": VOCAB - 1,
            "target_layer_ids": [0, 1],
            "attention_sink_bias": True,
            "causal": True,
        },
    )


def _pipeline_config(
    speculative: SpeculativeConfig, n_devices: int
) -> PipelineConfig:
    register_all_models()
    return NonCallableMock(
        spec=PipelineConfig,
        models=SimpleNamespace(main_architecture_name="NemotronHForCausalLM"),
        model=SimpleNamespace(
            huggingface_config=hf_config(TINY_LAYERS, WIDE),
            quantization_encoding="bfloat16",
            weight_path=[],
            huggingface_weight_repo=SimpleNamespace(
                supported_encodings={"bfloat16"}
            ),
            data_parallel_degree=1,
            device_specs=[DeviceSpec.cpu() for _ in range(n_devices)],
            kv_cache=KVCacheConfig(kv_cache_page_size=128),
            pipeline_stage=None,
            use_subgraphs=False,
        ),
        draft_model=SimpleNamespace(
            huggingface_config=_draft_hf_config(),
            max_length=MAX_LENGTH + 2 * (speculative.draft_width + 1),
            header_only_weights=False,
        ),
        speculative=speculative,
        needs_bitmask_constraints=False,
        runtime=SimpleNamespace(reasoning_parser=None, prefer_module_v3=True),
        artifact_export=False,
    )


def _capture_mamba_replay(
    target: NemotronHConfig, pc: PipelineConfig
) -> NemotronHConfig:
    # The Mamba layers capture the rows a verify consumes, so a rejected
    # draft can be folded back out of the live state pools.
    return target.apply_model_load_context(
        NonCallableMock(spec=ModelLoadContext, pipeline_config=pc)
    )


def _pair(speculative: SpeculativeConfig, n_devices: int) -> BlockPair:
    """The shared staging fixture over the tiny Nemotron-H target."""
    return BlockPair(_pipeline_config(speculative, n_devices))


@pytest.mark.parametrize(
    ["n_devices", "per_row_verify"],
    _CASES,
    ids=["off-1", "on-1", "on-2", "on-4"],
)
def test_per_row_block_step_builds(
    monkeypatch: pytest.MonkeyPatch, n_devices: int, per_row_verify: bool
) -> None:
    """The block step stages at every CPU device count, and a per-row
    export declares the score inputs and the verify-length outputs the
    flag-off one does not."""
    # A CPU mesh is one device: every rank reads the same value, and the
    # graph has no signal buffers to broadcast with.
    monkeypatch.setattr(
        F, "distributed_broadcast", lambda value, mesh: value.to(mesh)
    )
    monkeypatch.setattr(
        block_driver, "broadcast_per_device", _same_value_per_device
    )
    monkeypatch.setattr(
        spec_adapters, "broadcast_per_device", _same_value_per_device
    )
    speculative = SpeculativeConfig(
        speculative_method="dspark",
        num_speculative_tokens="3,5,7",
        per_row_verify=per_row_verify,
        adaptive_speculative_min_batch_size=12,
    )
    pair = _pair(speculative, n_devices)
    module = pair.build_module(
        target_config_builder=NemotronHConfig.initialize,
        target_decoder_builder=NemotronH,
        load_context_hook=_capture_mamba_replay,
        n_devices=n_devices,
    )
    verify_lengths: list[object] = []
    original = NemotronH.verify

    def record(*args: Any, **kwargs: Any) -> Any:
        # The per-row verify reaches the target only through its
        # verify_lengths argument, the batch's own merged draft counts.
        verify_lengths.append(kwargs.get("verify_lengths"))
        return original(*args, **kwargs)

    monkeypatch.setattr(NemotronH, "verify", record)
    graph, _ = pair.stage(module)
    driver = module.driver_call().driver
    assert driver.input_spec.include_per_row_verify is per_row_verify
    assert driver.input_spec.include_merged_rows_marker is per_row_verify
    if per_row_verify:
        # The on arm must reach the target: an empty record would satisfy
        # the old `any(v is None) is not per_row_verify` form vacuously.
        assert verify_lengths
        assert all(value is not None for value in verify_lengths)
    else:
        assert any(value is None for value in verify_lengths)

    inputs = _traced_names(graph.in_tree.leaf_paths)
    assert ("spec.draft_scores" in inputs) is per_row_verify
    assert ("spec.draft_score_coeffs" in inputs) is per_row_verify
    assert ("batch_context_merged_rows.merged_rows" in inputs) is per_row_verify

    outputs = _traced_names(graph.out_tree.leaf_paths)
    assert {"spec.num_accepted", "spec.next_tokens"} <= outputs
    assert ("spec.next_draft_scores" in outputs) is per_row_verify
    assert ("spec.verify_lengths" in outputs) is per_row_verify
