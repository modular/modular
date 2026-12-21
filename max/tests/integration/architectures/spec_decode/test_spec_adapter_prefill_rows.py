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
"""Which spec pairings declare a prefill row or a successor-replay head.

An engine mixes a prompt row into a verify step only on an export whose
record carries the prefill-row declaration, and replays a cached prompt
row's boundary token only on one whose record carries the replay
declaration, so a pairing that declares either without its graph keeping
the promise corrupts that row's state.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from max.dtype import DType
from max.nn._graph_ops.state_space import kimi_delta
from max.pipelines.architectures import register_all_models
from max.pipelines.lib import PIPELINE_REGISTRY
from max.pipelines.speculative import proposers, spec_adapters

# The pairings whose verify commits a prefill row riding a verify step.
PREFILL_ROW_PAIRS = {
    ("BeamForCausalLM_ModuleV3", "dflash2"),
    ("Gemma4ForConditionalGeneration", "mtp"),
    ("Gemma4ForConditionalGeneration_ModuleV3", "mtp"),
    ("Gemma4UnifiedForConditionalGeneration", "mtp"),
    ("Gemma4UnifiedForConditionalGeneration_ModuleV3", "mtp"),
    ("Qwen3_5ForCausalLM", "dflash2"),
    ("Qwen3_5ForConditionalGeneration", "dflash2"),
    ("Qwen3_5ForCausalLM_ModuleV3", "mtp"),
    ("Qwen3_5ForCausalLM_ModuleV3", "dflash2"),
    ("Qwen3_5ForConditionalGeneration_ModuleV3", "mtp"),
    ("Qwen3_5ForConditionalGeneration_ModuleV3", "dflash2"),
    ("DeepseekV41ForCausalLM", "dspark"),
    ("DeepseekV41ForCausalLM", "dfly"),
    ("Glm5NextForConditionalGeneration_ModuleV3", "mtp"),
    ("GlmMoeDsaForCausalLM", "mtp"),
    ("MistralLarge4ForConditionalGeneration_ModuleV3", "dspark"),
    ("NemotronHForCausalLM_ModuleV3", "dspark"),
    ("MiMoV2ForCausalLM", "dflash"),
    ("LagunaForCausalLM_ModuleV3", "dflash"),
    ("HYV4VLForConditionalGeneration_ModuleV3", "dfly"),
    ("HYV4FlashForConditionalGeneration_ModuleV3", "dfly"),
    ("LlamaForCausalLM", "eagle"),
    ("KimiK25ForConditionalGeneration", "dflash"),
    ("InklingForConditionalGeneration", "mtp"),
    ("Inkling2ForConditionalGeneration_ModuleV3", "dspark"),
    ("KimiK3ForConditionalGeneration_ModuleV3", "dspark"),
    ("KimiK31ForConditionalGeneration_ModuleV3", "dspark"),
}

# The pairings whose engine replays a cached prompt row's boundary token,
# as the engine registry's fused-NextN drafter list holds them.
SUCCESSOR_REPLAY_PAIRS = {
    ("GlmMoeDsaForCausalLM", "mtp"),
}


def _target_config() -> Any:
    """Returns a config an adapter's condition reads its answer off."""
    return SimpleNamespace(
        decode_context_parallel_degree=1,
        data_parallel_degree=4,
        # GLM-5.3-Flash's KDA layers, all heads on each device of a replica.
        devices_per_replica=1,
        linear_num_heads=64,
        linear_head_dim=128,
        linear_lower_bound=-5.0,
        state_pool_dtype=DType.float32,
        # Kimi K3's KDA layers.
        model=SimpleNamespace(kda_head_dim=128, kda_gate_lower_bound=-5.0),
        recurrent_state_dtype=DType.float32,
    )


@pytest.fixture
def on_gfx950(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pins the accelerator to gfx950, where Kimi K3's KDA layers commit a
    prompt row on the chunk pipeline."""
    monkeypatch.setattr(kimi_delta, "accelerator_api", lambda: "hip")
    monkeypatch.setattr(
        kimi_delta, "accelerator_architecture_name", lambda: "gfx950"
    )


@pytest.mark.usefixtures("on_gfx950")
def test_the_declared_pairings_take_prefill_rows() -> None:
    for arch, method in sorted(PREFILL_ROW_PAIRS):
        assert spec_adapters.verify_takes_prefill_rows(
            arch, method, _target_config()
        ), f"{arch} {method} declares no prefill row"


def test_the_declared_pairings_replay_a_successor() -> None:
    for arch, method in sorted(SUCCESSOR_REPLAY_PAIRS):
        assert spec_adapters.successor_replay(arch, method), (
            f"{arch} {method} declares no successor replay"
        )


@pytest.mark.usefixtures("on_gfx950")
def test_the_engine_registry_pairs_all_declare_prefill_rows() -> None:
    """Every mixed-verify pairing the registry serves declares a prefill
    row."""
    register_all_models()
    for arch in PIPELINE_REGISTRY.all_architectures():
        if not arch.supports_spec_decode_mixed_batches:
            continue
        methods = {
            method
            for method in set(arch.checkpoint_drafts)
            | set(arch.draft_architectures)
            | set(arch.spec_decode_graph_names)
            if method in proposers.BLOCK_METHODS
        }
        for method in methods:
            assert spec_adapters.verify_takes_prefill_rows(
                arch.name, method, _target_config()
            ), (
                f"{arch.name} serves mixed batches under {method}, but its"
                " verify declares no prefill row"
            )


@pytest.mark.usefixtures("on_gfx950")
def test_every_other_pairing_leaves_prefill_rows_out() -> None:
    """No pairing outside the table declares a prefill row."""
    register_all_models()
    declared = {
        (arch, method)
        for arch, method in _registered_pairs()
        if spec_adapters.verify_takes_prefill_rows(
            arch, method, _target_config()
        )
    }
    assert declared == PREFILL_ROW_PAIRS


def test_every_other_pairing_leaves_successor_replay_out() -> None:
    """No pairing outside the table declares a successor-replay head."""
    register_all_models()
    declared = {
        (arch, method)
        for arch, method in _registered_pairs()
        if spec_adapters.successor_replay(arch, method)
    }
    assert declared == SUCCESSOR_REPLAY_PAIRS


def _registered_pairs() -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for arch in PIPELINE_REGISTRY.all_architectures():
        if not spec_adapters.has_adapter(arch.name):
            continue
        for method in (
            set(arch.checkpoint_drafts)
            | set(arch.draft_architectures)
            | set(arch.spec_decode_graph_names)
            | set(spec_adapters.served_spec_methods(arch.name))
        ):
            if method in proposers.SEQUENTIAL_METHODS | proposers.BLOCK_METHODS:
                pairs.add((arch.name, method))
    assert pairs, "no registered pairing found at this base"
    return pairs


@pytest.mark.parametrize("dp", [1, 4, 8])
@pytest.mark.parametrize("method", ["dspark", "dfly"])
def test_deepseek_v41_takes_prefill_rows_at_every_layout(
    dp: int, method: str
) -> None:
    """Both of its methods commit a prompt row on the trunk verify."""
    config = SimpleNamespace(
        decode_context_parallel_degree=1, data_parallel_degree=dp
    )
    assert (
        spec_adapters.verify_takes_prefill_rows(
            "DeepseekV41ForCausalLM", method, config
        )
        is True
    )


@pytest.mark.parametrize("dp", [1, 4])
@pytest.mark.parametrize("dcp", [1, 2, 4, 8])
def test_a_glm_dcp_target_takes_prefill_rows(dcp: int, dp: int) -> None:
    """GLM's `.cp` ops commit a prompt row on either route, at every degree."""
    config = SimpleNamespace(
        decode_context_parallel_degree=dcp, data_parallel_degree=dp
    )
    assert spec_adapters.verify_takes_prefill_rows(
        "GlmMoeDsaForCausalLM", "mtp", config
    )


@pytest.mark.parametrize(
    ("devices_per_replica", "lower_bound", "pool_dtype", "tcgen05", "takes"),
    [
        (8, -5.0, DType.float32, True, True),
        (4, -5.0, DType.float32, True, True),
        (2, -5.0, DType.float32, True, True),
        # Data parallelism: every head on one device.
        (1, -5.0, DType.float32, True, True),
        (8, -5.0, DType.float32, False, False),
        # The K-group verify, the only one with a mixed branch, serves the
        # bounded gate over a float32 pool only.
        (8, None, DType.float32, True, False),
        (8, -5.0, DType.bfloat16, True, False),
    ],
)
def test_glm_5_3_flash_takes_prefill_rows_where_the_sm100_prefill_runs(
    monkeypatch: pytest.MonkeyPatch,
    devices_per_replica: int,
    lower_bound: float | None,
    pool_dtype: DType,
    tcgen05: bool,
    takes: bool,
) -> None:
    """Its KDA layers commit a prompt row on the SM100 prefill at every head
    count a device runs: TP8, TP4, TP2 and DP of 64 heads, on tcgen05."""
    monkeypatch.setattr(kimi_delta, "accelerator_api", lambda: "cuda")
    monkeypatch.setattr(kimi_delta, "has_blackwell_tcgen05", lambda: tcgen05)
    config = SimpleNamespace(
        devices_per_replica=devices_per_replica,
        linear_num_heads=64,
        linear_head_dim=128,
        linear_lower_bound=lower_bound,
        state_pool_dtype=pool_dtype,
    )
    assert (
        spec_adapters.verify_takes_prefill_rows(
            "Glm5NextForConditionalGeneration_ModuleV3", "mtp", config
        )
        is takes
    )


@pytest.mark.parametrize(
    "arch",
    [
        "KimiK3ForConditionalGeneration_ModuleV3",
        "KimiK31ForConditionalGeneration_ModuleV3",
    ],
)
@pytest.mark.parametrize(
    ("api", "gpu", "lower_bound", "pool_dtype", "takes"),
    [
        ("hip", "gfx950", -5.0, DType.float32, True),
        # The chunk pipeline takes a float32 pool and the bounded gate only.
        ("hip", "gfx950", -5.0, DType.bfloat16, False),
        ("hip", "gfx950", None, DType.float32, False),
        ("hip", "gfx942", -5.0, DType.float32, False),
        ("cuda", "sm_100a", -5.0, DType.float32, False),
    ],
)
def test_kimi_k3_takes_prefill_rows_where_the_gfx950_chunk_pipeline_runs(
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
    api: str,
    gpu: str,
    lower_bound: float | None,
    pool_dtype: DType,
    takes: bool,
) -> None:
    """Its KDA layers commit a prompt row on the gfx950 chunk pipeline alone;
    elsewhere a mixed step raises, so the export declares no prompt rows."""
    monkeypatch.setattr(kimi_delta, "accelerator_api", lambda: api)
    monkeypatch.setattr(
        kimi_delta, "accelerator_architecture_name", lambda: gpu
    )
    config = SimpleNamespace(
        model=SimpleNamespace(
            kda_head_dim=128, kda_gate_lower_bound=lower_bound
        ),
        recurrent_state_dtype=pool_dtype,
    )
    assert (
        spec_adapters.verify_takes_prefill_rows(arch, "dspark", config) is takes
    )


@pytest.mark.parametrize(
    ("api", "gpu", "lower_bound", "pool_dtype", "takes"),
    [
        # Every layout: the answer reads no head count.
        ("hip", "gfx950", -5.0, DType.float32, True),
        # The chunk pipeline takes a float32 pool and the bounded gate only.
        ("hip", "gfx950", -5.0, DType.bfloat16, False),
        ("hip", "gfx950", None, DType.float32, False),
        ("hip", "gfx942", -5.0, DType.float32, False),
        ("cuda", "sm_90a", -5.0, DType.float32, False),
    ],
)
def test_glm_5_3_flash_takes_prefill_rows_where_the_gfx950_chunk_pipeline_runs(
    monkeypatch: pytest.MonkeyPatch,
    api: str,
    gpu: str,
    lower_bound: float | None,
    pool_dtype: DType,
    takes: bool,
) -> None:
    """Its KDA layers commit a prompt row on the gfx950 chunk pipeline too.

    The MTP adapter declares both prompt-row facts there; DFly's target never
    does, so its mixed step verifies nothing.
    """
    monkeypatch.setattr(kimi_delta, "accelerator_api", lambda: api)
    monkeypatch.setattr(
        kimi_delta, "accelerator_architecture_name", lambda: gpu
    )
    config = SimpleNamespace(
        linear_head_dim=128,
        linear_lower_bound=lower_bound,
        state_pool_dtype=pool_dtype,
    )
    arch = "Glm5NextForConditionalGeneration_ModuleV3"
    assert spec_adapters.verify_takes_prefill_rows(arch, "mtp", config) is takes
    assert spec_adapters.verify_commits_long_rows(arch, "mtp")
    assert not spec_adapters.verify_takes_prefill_rows(arch, "dfly", config)
    assert not spec_adapters.verify_commits_long_rows(arch, "dfly")
