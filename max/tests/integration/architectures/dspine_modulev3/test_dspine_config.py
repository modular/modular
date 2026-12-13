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
"""Checks which checkpoint features the drafter can serve."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from max.driver import get_virtual_device_count, set_virtual_device_count
from max.dtype import DType
from max.graph import DeviceRef
from max.pipelines.architectures.dspine_modulev3 import model_config
from max.pipelines.architectures.dspine_modulev3.model import (
    DSpineDraftArchConfig,
)
from max.pipelines.architectures.dspine_modulev3.model_config import (
    DSpineConfig,
    parse_dspine_config,
)
from max.pipelines.lib import KVCacheConfig, PipelineConfig
from max.pipelines.speculative.config import SpeculativeConfig
from transformers import AutoConfig, PretrainedConfig

TESTDATA = Path(__file__).parent / "testdata"
CONFIG_8B = TESTDATA / "dspine_qwen3_8b_config.json"
CONFIG_27B = TESTDATA / "dspine_qwen3_8_27b_config.json"


def _hf_config(
    path: Path,
    dflash_overrides: dict[str, object] | None = None,
    top_overrides: dict[str, object] | None = None,
) -> SimpleNamespace:
    """Builds an offline config for exercising parser refusals."""
    raw = json.loads(path.read_text())
    dflash = dict(raw["dflash_config"])
    dflash.update(dflash_overrides or {})
    raw.update(top_overrides or {})
    raw["dflash_config"] = dflash
    return SimpleNamespace(**raw)


def _assert_8b_geometry(parsed: DSpineConfig) -> None:
    assert isinstance(parsed, DSpineConfig)
    assert parsed.block_size == 16
    assert parsed.mask_token_id == 151669
    assert parsed.target_layer_ids == (1, 9, 17, 25, 33)
    assert parsed.code_size == 1024
    assert parsed.rank == 512
    assert parsed.head_topk == 16
    assert parsed.num_hidden_layers == 5
    assert parsed.concat_size == 20480
    assert parsed.sliding_window is None
    assert parsed.feature_layers == (0, 1, 2, 3, 4)
    assert parsed.bridge_eps == 1e-06
    assert parsed.num_target_layers == 36
    assert parsed.vocab_size == 151936


def test_the_8b_config_parses_to_the_drafters_geometry() -> None:
    _assert_8b_geometry(parse_dspine_config(_hf_config(CONFIG_8B)))


def test_the_27b_config_parses_with_its_own_taps_and_window() -> None:
    parsed = parse_dspine_config(_hf_config(CONFIG_27B))
    assert parsed.target_layer_ids == (1, 16, 31, 46, 61)
    assert parsed.sliding_window == 8192
    assert parsed.num_target_layers == 64
    assert parsed.vocab_size == 248320
    assert parsed.mask_token_id == 248070
    assert parsed.head_topk == 16


def _transformers_config(
    path: Path, top_overrides: dict[str, object] | None = None
) -> PretrainedConfig:
    """Builds the config class the pipeline's AutoConfig load returns."""
    raw = json.loads(path.read_text())
    raw.update(top_overrides or {})
    return AutoConfig.for_model(**raw)


def test_the_8b_transformers_config_parses_to_the_drafters_geometry() -> None:
    # AutoConfig aliases rope_scaling to rope_parameters, so the parse
    # must accept the alias carrying a default RoPE.
    config = _transformers_config(CONFIG_8B)
    assert config.rope_scaling == config.rope_parameters
    _assert_8b_geometry(parse_dspine_config(config))


def test_a_linear_rope_in_the_transformers_config_is_refused() -> None:
    config = _transformers_config(
        CONFIG_8B,
        {
            "rope_parameters": {
                "rope_theta": 1000000,
                "rope_type": "linear",
                "factor": 4.0,
            }
        },
    )
    with pytest.raises(ValueError, match="default RoPE"):
        parse_dspine_config(config)


def test_a_foreign_model_type_is_refused() -> None:
    with pytest.raises(ValueError, match="unsupported draft model_type"):
        parse_dspine_config(
            _hf_config(CONFIG_8B, top_overrides={"model_type": "llama"})
        )


@pytest.mark.parametrize(
    ("dflash_overrides", "top_overrides", "message"),
    [
        # A non-causal block mask has no served semantics.
        ({"draft_block_causal": False}, {}, "draft_block_causal"),
        ({"selected_prefix_terminal": True}, {}, "terminal"),
        (
            {"selected_prefix_feature_write_mode": "shared"},
            {},
            "write_mode",
        ),
        ({"selected_prefix_decode_mode": "parallel"}, {}, "decode_mode"),
        ({}, {"attention_bias": True}, "attention_bias"),
        ({}, {"hidden_act": "gelu"}, "hidden_act"),
        ({}, {"rope_scaling": {"rope_type": "linear"}}, "default RoPE"),
        ({}, {"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({}, {"draft_vocab_size": 1000}, "draft_vocab_size"),
        # Every requested tap must exist in the target, or the draft's
        # projection input is missing a layer.
        ({"target_layer_ids": [1, 9, 17, 25, 36]}, {}, "outside"),
        # The target captures taps in ascending layer order, so a permuted
        # or repeated list misaligns the trained projection inputs.
        (
            {"target_layer_ids": [1, 17, 9, 25, 33]},
            {},
            "ascending layer order",
        ),
        (
            {"target_layer_ids": [1, 9, 9, 25, 33]},
            {},
            "ascending layer order",
        ),
        ({}, {"block_size": 1}, "block_size must be >= 2"),
        (
            {
                "selected_prefix_last_write_refine": {
                    "kind": "exact_sender",
                    "version": 1,
                    "weight": 1.0,
                    "head_topk": 24,
                }
            },
            {},
            "head_topk must be a power of two",
        ),
        (
            {
                "selected_prefix_last_write_refine": {
                    "kind": "exact_sender",
                    "version": 1,
                    "weight": 1.0,
                    "head_topk": 128,
                }
            },
            {},
            "head_topk must be a power of two",
        ),
        ({"mask_token_id": 151936}, {}, "outside vocab"),
        ({"mask_token_id": -1}, {}, "outside vocab"),
        ({}, {"num_target_layers": 0}, "num_target_layers must be positive"),
        (
            {
                "selected_prefix_last_write_refine": {
                    "kind": "exact_sender",
                    "version": 1,
                    "weight": 0.5,
                    "head_topk": 16,
                }
            },
            {},
            "weight must be 1.0",
        ),
        (
            {
                "selected_prefix_last_write_refine": {
                    "kind": "exact_sender",
                    "version": 1,
                    "weight": -1.0,
                    "head_topk": 16,
                }
            },
            {},
            "weight must be 1.0",
        ),
    ],
)
def test_a_refused_checkpoint_key_fails_the_parse(
    dflash_overrides: dict[str, object],
    top_overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        parse_dspine_config(
            _hf_config(CONFIG_8B, dflash_overrides, top_overrides)
        )


@pytest.mark.parametrize("null", [False, True])
def test_a_missing_target_depth_names_the_field(null: bool) -> None:
    raw = json.loads(CONFIG_8B.read_text())
    if null:
        raw["num_target_layers"] = None
    else:
        del raw["num_target_layers"]
    with pytest.raises(ValueError, match=r"missing ``num_target_layers``"):
        parse_dspine_config(SimpleNamespace(**raw))


def test_a_missing_dflash_config_is_refused() -> None:
    raw = json.loads(CONFIG_8B.read_text())
    del raw["dflash_config"]
    with pytest.raises(ValueError, match="dflash_config"):
        parse_dspine_config(SimpleNamespace(**raw))


@pytest.mark.parametrize("null", [False, True])
@pytest.mark.parametrize(
    "path",
    [
        ("dflash_config", "selected_prefix_code_bridge", "rank"),
        ("code_bridge_second_pass", "first_exact"),
        ("code_bridge_second_pass", "head_topk"),
    ],
)
def test_missing_nested_key_names_the_full_key(
    path: tuple[str, ...], null: bool
) -> None:
    raw = json.loads(CONFIG_27B.read_text())
    parent = raw
    for key in path[:-1]:
        parent = parent[key]
    if null:
        parent[path[-1]] = None
    else:
        del parent[path[-1]]
    with pytest.raises(ValueError, match=re.escape(".".join(path))):
        parse_dspine_config(raw)


@pytest.mark.parametrize("width", [None, 2, 15])
def test_virtual_mode_resolves_narrow_widths(width: int | None) -> None:
    """A compile-only run keeps the requested width, narrow ones included.

    Virtual mode is the precompile record run's device, not an export
    signal: the artifact refusal reads ``artifact_export`` instead, so a
    width-2 record run resolves and compiles.
    """
    previous = get_virtual_device_count()
    set_virtual_device_count(1)
    try:
        draft = json.loads(CONFIG_27B.read_text())
        speculative = SpeculativeConfig(
            speculative_method="dspine", num_speculative_tokens=width
        )
        assert model_config.dspine_draft_width(speculative, draft, draft) == (
            15 if width is None else width
        )
    finally:
        set_virtual_device_count(previous)


def test_an_artifact_export_refuses_a_narrow_width() -> None:
    """The export signal is ``artifact_export``, not the device mode."""
    draft = _transformers_config(CONFIG_27B)
    pipeline = cast(
        PipelineConfig,
        SimpleNamespace(
            artifact_export=True,
            model=SimpleNamespace(data_parallel_degree=1),
            speculative=SpeculativeConfig(
                speculative_method="dspine", num_speculative_tokens=2
            ),
        ),
    )
    with pytest.raises(
        ValueError, match=r"width 2.*15 drafted slots.*without an artifact"
    ):
        DSpineDraftArchConfig.construct_kv_params(
            draft, pipeline, [DeviceRef.CPU()], KVCacheConfig(), DType.bfloat16
        )


def test_a_dflash2_head_key_is_refused() -> None:
    with pytest.raises(ValueError, match="selector_rank"):
        parse_dspine_config(_hf_config(CONFIG_8B, {"selector_rank": 256}))


def test_disagreeing_refinement_widths_are_refused() -> None:
    raw = json.loads(CONFIG_8B.read_text())
    raw["code_bridge_second_pass"] = {
        "mode": "serial_table",
        "first_exact": 4,
        "head_topk": 8,
    }
    with pytest.raises(ValueError, match="refinement widths disagree"):
        parse_dspine_config(SimpleNamespace(**raw))


def test_a_second_pass_without_head_topk_is_refused() -> None:
    raw = json.loads(CONFIG_8B.read_text())
    raw["code_bridge_second_pass"] = {"mode": "serial_table", "first_exact": 4}
    with pytest.raises(ValueError, match=r"code_bridge_second_pass\.head_topk"):
        parse_dspine_config(SimpleNamespace(**raw))


def test_one_token_sliding_window_is_refused() -> None:
    with pytest.raises(ValueError, match="sliding_window must exceed 1"):
        parse_dspine_config(
            _hf_config(CONFIG_27B, top_overrides={"sliding_window": 1})
        )


def test_zero_token_sliding_window_is_refused() -> None:
    with pytest.raises(ValueError, match="sliding_window must exceed 1"):
        parse_dspine_config(
            _hf_config(CONFIG_27B, top_overrides={"sliding_window": 0})
        )


def test_the_window_flag_alone_is_refused() -> None:
    # The flag declares a window the all-full layout never carries.
    with pytest.raises(
        ValueError, match="only one sliding window on every draft layer"
    ):
        parse_dspine_config(
            _hf_config(CONFIG_8B, top_overrides={"use_sliding_window": True})
        )


def test_a_window_short_of_every_layer_is_refused() -> None:
    with pytest.raises(
        ValueError, match="only one sliding window on every draft layer"
    ):
        parse_dspine_config(
            _hf_config(CONFIG_27B, top_overrides={"max_window_layers": 3})
        )


def test_two_token_sliding_window_is_accepted() -> None:
    parsed = parse_dspine_config(
        _hf_config(CONFIG_27B, top_overrides={"sliding_window": 2})
    )
    assert parsed.sliding_window == 2


def test_all_sliding_layers_parse_without_the_window_flag() -> None:
    # transformers reads an all-sliding layer_types as authoritative.
    parsed = parse_dspine_config(
        _hf_config(CONFIG_27B, top_overrides={"use_sliding_window": False})
    )
    assert parsed.sliding_window == 8192


def test_a_string_max_window_layers_is_coerced_to_the_layer_count() -> None:
    # The parser int()-coerces max_window_layers; the reference compares it
    # raw, so only the parser accepts a string-typed field.
    parsed = parse_dspine_config(
        _hf_config(CONFIG_27B, top_overrides={"max_window_layers": "5"})
    )
    assert parsed.sliding_window == 8192


def test_mixed_sliding_layers_are_refused() -> None:
    with pytest.raises(
        ValueError, match="only one sliding window on every draft layer"
    ):
        parse_dspine_config(
            _hf_config(
                CONFIG_27B,
                top_overrides={
                    "layer_types": ["full_attention"]
                    + ["sliding_attention"] * 4,
                },
            )
        )
