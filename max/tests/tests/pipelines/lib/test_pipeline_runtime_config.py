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
"""Tests for PipelineRuntimeConfig."""

import pytest
from max.pipelines.lib.pipeline_runtime_config import PipelineRuntimeConfig
from max.pipelines.modeling.config_enums import EagerValidatorMode
from max.pipelines.modeling.eager_validation import (
    Phase,
    eager_usage_validator,
)
from pydantic import ValidationError


@pytest.mark.parametrize(
    ("field", "env_var"),
    [
        ("disable_overlap", "MAX_DISABLE_OVERLAP"),
        ("disable_vendor_blas_fallback", "MODULAR_DISABLE_VENDOR_FALLBACK"),
    ],
)
@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        (None, False),
        ("1", True),
        ("true", True),
        ("0", False),
        ("off", False),
    ],
)
def test_debug_flag_defaults_from_env(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    env_var: str,
    env_value: str | None,
    expected: bool,
) -> None:
    monkeypatch.delenv(env_var, raising=False)
    if env_value is not None:
        monkeypatch.setenv(env_var, env_value)
    assert getattr(PipelineRuntimeConfig(), field) is expected


@pytest.mark.parametrize(
    ("field", "env_var"),
    [
        ("disable_overlap", "MAX_DISABLE_OVERLAP"),
        ("disable_vendor_blas_fallback", "MODULAR_DISABLE_VENDOR_FALLBACK"),
    ],
)
def test_debug_flag_explicit_value_beats_env(
    monkeypatch: pytest.MonkeyPatch, field: str, env_var: str
) -> None:
    monkeypatch.setenv(env_var, "1")
    assert (
        getattr(PipelineRuntimeConfig.model_validate({field: False}), field)
        is False
    )


def test_emit_reasoning_content_defaults_false() -> None:
    assert PipelineRuntimeConfig().emit_reasoning_content is False


def test_emit_reasoning_content_can_be_enabled() -> None:
    assert (
        PipelineRuntimeConfig(
            emit_reasoning_content=True
        ).emit_reasoning_content
        is True
    )


@pytest.mark.parametrize("utilization", [0, 0.05, 1])
def test_vision_cache_utilization_accepts_in_range_values(
    utilization: float,
) -> None:
    assert (
        PipelineRuntimeConfig(
            vision_cache_utilization=utilization
        ).vision_cache_utilization
        == utilization
    )


def test_max_num_input_tokens_follows_chunked_prefill() -> None:
    runtime = PipelineRuntimeConfig(
        enable_chunked_prefill=True,
        max_batch_input_tokens=1024,
    )
    assert runtime.max_num_input_tokens == 1024


@pytest.mark.parametrize("utilization", [-0.01, -1, 1.01, 2, 100])
def test_vision_cache_utilization_rejects_out_of_range_values(
    utilization: float,
) -> None:
    """Out-of-range values must fail at config validation with a message
    naming the field, not surface later as a confusing allocation failure
    (a negative or over-100% byte budget) deep in memory estimation."""
    with pytest.raises(ValidationError, match="vision_cache_utilization"):
        PipelineRuntimeConfig(vision_cache_utilization=utilization)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("enabled", EagerValidatorMode.ENABLED),
        ("disabled", EagerValidatorMode.DISABLED),
        ("init-only", EagerValidatorMode.INIT_ONLY),
    ],
)
def test_eager_usage_validator_accepts_every_mode(
    value: str, expected: EagerValidatorMode
) -> None:
    config = PipelineRuntimeConfig.model_validate(
        {"eager_usage_validator": value}
    )
    assert config.eager_usage_validator is expected


def test_eager_usage_validator_defaults_to_init_only() -> None:
    assert (
        PipelineRuntimeConfig().eager_usage_validator
        is EagerValidatorMode.INIT_ONLY
    )


def test_eager_usage_validator_rejects_unknown_mode() -> None:
    with pytest.raises(ValidationError):
        PipelineRuntimeConfig.model_validate(
            {"eager_usage_validator": "sometimes"}
        )


@pytest.mark.parametrize(
    ("mode", "phase", "expected"),
    [
        (EagerValidatorMode.ENABLED, "initialization", True),
        (EagerValidatorMode.ENABLED, "execution", True),
        (EagerValidatorMode.INIT_ONLY, "initialization", True),
        (EagerValidatorMode.INIT_ONLY, "execution", False),
        (EagerValidatorMode.DISABLED, "initialization", False),
        (EagerValidatorMode.DISABLED, "execution", False),
    ],
)
def test_eager_usage_validator_enables_the_configured_phases(
    mode: EagerValidatorMode, phase: Phase, expected: bool
) -> None:
    assert eager_usage_validator(mode, phase).enabled is expected


def test_shape_bucketing_defaults_off() -> None:
    config = PipelineRuntimeConfig()
    assert config.enable_shape_bucketing is False
    assert config.prefill_seq_len_buckets == []
    assert config.decode_batch_buckets == []


def test_shape_bucketing_accepts_irregular_buckets() -> None:
    config = PipelineRuntimeConfig(
        enable_shape_bucketing=True,
        prefill_seq_len_buckets=[3, 100, 4096],
        decode_batch_buckets=[1, 4, 64, 128],
        max_batch_input_tokens=4096,
        max_batch_size=128,
    )
    assert config.prefill_seq_len_buckets == [3, 100, 4096]
    assert config.decode_batch_buckets == [1, 4, 64, 128]


def test_only_decode_buckets_need_not_cover_the_batch() -> None:
    config = PipelineRuntimeConfig(
        enable_shape_bucketing=True,
        decode_batch_buckets=[1, 2],
        max_batch_size=4,
    )
    assert config.prefill_seq_len_buckets == []


def test_decode_buckets_may_be_left_to_the_model() -> None:
    config = PipelineRuntimeConfig(enable_shape_bucketing=True)
    assert config.decode_batch_buckets == []


def test_shape_buckets_are_unchecked_when_bucketing_is_off() -> None:
    config = PipelineRuntimeConfig(
        prefill_seq_len_buckets=[64], decode_batch_buckets=[2, 1]
    )
    assert config.enable_shape_bucketing is False


@pytest.mark.parametrize(
    ("prefill", "decode", "match"),
    [
        ([128], [], "decode_batch_buckets must list at least one"),
        ([128, 64], [1], "prefill_seq_len_buckets must be strictly increasing"),
        ([128], [2, 2], "decode_batch_buckets must be strictly increasing"),
        ([0, 128], [1], "prefill_seq_len_buckets must contain positive"),
        ([128], [-1, 2], "decode_batch_buckets must contain positive"),
        ([64], [1], r"largest prefill bucket \(64\)"),
        ([128], [1, 2], r"largest decode bucket \(2\)"),
    ],
)
def test_shape_bucketing_rejects_invalid_buckets(
    prefill: list[int], decode: list[int], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        PipelineRuntimeConfig(
            enable_shape_bucketing=True,
            prefill_seq_len_buckets=prefill,
            decode_batch_buckets=decode,
            max_batch_input_tokens=128,
            max_batch_size=4,
        )
