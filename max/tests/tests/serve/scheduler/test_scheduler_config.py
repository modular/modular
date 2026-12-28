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

from unittest.mock import MagicMock

import pytest
from max.pipelines.lib import MemoryPlan
from max.pipelines.speculative import SpeculativeConfig, SpeculativeMethod
from max.serve.scheduler import TokenGenerationSchedulerConfig
from max.serve.scheduler import config as scheduler_config


def test_scheduler_max_batch_size_less_than_target_tokens_per_batch_ce() -> (
    None
):
    # ok
    TokenGenerationSchedulerConfig(
        max_batch_size=100,
        target_tokens_per_batch_ce=100,
    )

    # not ok because max_batch_size > target_tokens_per_batch_ce
    with pytest.raises(
        ValueError,
        match=r"`max_batch_size` must be less than or equal to `target_tokens_per_batch_ce`, found 101 > 100",
    ):
        TokenGenerationSchedulerConfig(
            max_batch_size=101,
            target_tokens_per_batch_ce=100,
        )


def test_scheduler_max_request_input_tokens_non_negative() -> None:
    with pytest.raises(
        ValueError,
        match=r"`max_request_input_tokens` must be non-negative, found -1",
    ):
        TokenGenerationSchedulerConfig(
            max_batch_size=100,
            target_tokens_per_batch_ce=100,
            max_request_input_tokens=-1,
        )


def test_scheduler_min_chunk_size_fits_under_max_request_input_tokens() -> None:
    # ok
    TokenGenerationSchedulerConfig(
        max_batch_size=100,
        target_tokens_per_batch_ce=100,
        chunked_prefill_min_chunk_size=64,
        max_request_input_tokens=128,
    )

    # not ok because the floor forbids every split the cap would make
    with pytest.raises(
        ValueError,
        match=r"`chunked_prefill_min_chunk_size` must not exceed `max_request_input_tokens`, found 129 > 128",
    ):
        TokenGenerationSchedulerConfig(
            max_batch_size=100,
            target_tokens_per_batch_ce=100,
            chunked_prefill_min_chunk_size=129,
            max_request_input_tokens=128,
        )


def test_from_pipeline_config_reads_the_memory_plan() -> None:
    """The planned sequence length and batch token budget come from the
    memory plan, not from the (possibly divergent) config fields."""
    pipeline_config = MagicMock()
    pipeline_config.runtime.max_batch_input_tokens = 8192
    pipeline_config.runtime.max_batch_total_tokens = 1
    pipeline_config.runtime.enable_chunked_prefill = True
    pipeline_config.runtime.chunked_prefill_min_chunk_size = 0
    pipeline_config.runtime.max_request_input_tokens = 0
    pipeline_config.runtime.enable_in_flight_batching = False
    pipeline_config.runtime.prefill_coalesce_min_pending = 0
    pipeline_config.runtime.prefill_coalesce_max_held_steps = 0
    pipeline_config.runtime.prefill_schedule_interval = 1
    pipeline_config.runtime.dp_ce_balance_threshold = 0.8
    pipeline_config.model.max_length = 1
    pipeline_config.model.data_parallel_degree = 1
    pipeline_config.speculative = None
    memory_plan = MemoryPlan(
        planned_max_batch_size=1,
        footprint=0,
        planned_max_length=2048,
        planned_max_batch_total_tokens=8192,
    )

    config = TokenGenerationSchedulerConfig.from_pipeline_config(
        pipeline_config, max_batch_size=1, memory_plan=memory_plan
    )

    assert config.max_seq_len == 2048
    assert config.max_batch_total_tokens == 8192


def test_from_pipeline_config_without_a_memory_plan() -> None:
    """``None`` (pipelines sized without a plan) leaves both bounds unset."""
    pipeline_config = MagicMock()
    pipeline_config.runtime.max_batch_input_tokens = 8192
    pipeline_config.runtime.enable_chunked_prefill = True
    pipeline_config.runtime.chunked_prefill_min_chunk_size = 0
    pipeline_config.runtime.max_request_input_tokens = 0
    pipeline_config.runtime.enable_in_flight_batching = False
    pipeline_config.runtime.prefill_coalesce_min_pending = 0
    pipeline_config.runtime.prefill_coalesce_max_held_steps = 0
    pipeline_config.runtime.prefill_schedule_interval = 1
    pipeline_config.runtime.dp_ce_balance_threshold = 0.8
    pipeline_config.model.data_parallel_degree = 1
    pipeline_config.speculative = None

    config = TokenGenerationSchedulerConfig.from_pipeline_config(
        pipeline_config, max_batch_size=1, memory_plan=None
    )

    assert config.max_seq_len is None
    assert config.max_batch_total_tokens is None


def _stub_architecture(
    monkeypatch: pytest.MonkeyPatch, supports_mixed_batches: bool
) -> None:
    arch = MagicMock()
    arch.name = "test-arch"
    arch.supports_spec_decode_mixed_batches = supports_mixed_batches
    monkeypatch.setattr(
        scheduler_config.PIPELINE_REGISTRY,
        "architecture_for_config",
        lambda _: arch,
    )


@pytest.mark.parametrize(
    ("in_flight", "mixed_width", "expected"),
    [(False, None, 0), (False, 1, 0), (True, None, 3), (True, 1, 1)],
)
def test_from_pipeline_config_resolves_the_mixed_verify_width(
    monkeypatch: pytest.MonkeyPatch,
    in_flight: bool,
    mixed_width: int | None,
    expected: int,
) -> None:
    """The batch constructor reserves this many tokens per decode row on a
    mixed step, so it must match what the pipeline verifies."""
    _stub_architecture(monkeypatch, supports_mixed_batches=True)
    pipeline_config = MagicMock()
    pipeline_config.runtime.max_batch_input_tokens = 8192
    pipeline_config.runtime.enable_chunked_prefill = True
    pipeline_config.runtime.chunked_prefill_min_chunk_size = 0
    pipeline_config.runtime.max_request_input_tokens = 0
    pipeline_config.runtime.enable_in_flight_batching = in_flight
    pipeline_config.runtime.prefill_coalesce_min_pending = 0
    pipeline_config.runtime.prefill_coalesce_max_held_steps = 0
    pipeline_config.runtime.prefill_schedule_interval = 1
    pipeline_config.runtime.dp_ce_balance_threshold = 0.8
    pipeline_config.model.data_parallel_degree = 1
    pipeline_config.speculative = SpeculativeConfig(
        speculative_method="eagle",
        num_speculative_tokens=3,
        num_speculative_tokens_mixed_batch=mixed_width,
    )

    config = TokenGenerationSchedulerConfig.from_pipeline_config(
        pipeline_config, max_batch_size=1, memory_plan=None
    )

    assert config.num_speculative_tokens == 3
    assert config.spec_decode_mixed_verify_width == expected


def test_from_pipeline_config_refuses_mixed_batches_it_cannot_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every scheduler built from a pipeline config runs the check, including
    the offline engine benchmark's, which skips the model worker."""
    _stub_architecture(monkeypatch, supports_mixed_batches=False)
    pipeline_config = MagicMock()
    pipeline_config.runtime.enable_in_flight_batching = True
    pipeline_config.speculative = SpeculativeConfig(
        speculative_method="eagle", num_speculative_tokens=3
    )

    with pytest.raises(ValueError, match="'test-arch'"):
        TokenGenerationSchedulerConfig.from_pipeline_config(
            pipeline_config, max_batch_size=1, memory_plan=None
        )


@pytest.mark.parametrize(
    ("in_flight", "method", "supported", "refused"),
    [
        (True, "dflash", True, False),
        (True, "eagle", False, True),
        (True, None, False, False),
        (False, "eagle", False, False),
    ],
)
def test_python_engine_refuses_mixed_batches_it_cannot_verify(
    monkeypatch: pytest.MonkeyPatch,
    in_flight: bool,
    method: SpeculativeMethod | None,
    supported: bool,
    refused: bool,
) -> None:
    """In-flight batching makes speculative decoding verify mixed steps, so
    the Python engine refuses an architecture that can't, rather than serve
    those steps without verification."""
    pipeline_config = MagicMock()
    pipeline_config.runtime.enable_in_flight_batching = in_flight
    pipeline_config.speculative = SpeculativeConfig.model_construct(
        speculative_method=method
    )
    _stub_architecture(monkeypatch, supports_mixed_batches=supported)

    if refused:
        with pytest.raises(ValueError, match="'test-arch'"):
            scheduler_config.check_spec_decode_mixed_batches(pipeline_config)
    else:
        scheduler_config.check_spec_decode_mixed_batches(pipeline_config)


def test_prefill_schedule_interval_must_be_at_least_one() -> None:
    # ok: 1 is the default, admitting prefill every step
    TokenGenerationSchedulerConfig(
        max_batch_size=100,
        target_tokens_per_batch_ce=100,
        prefill_schedule_interval=1,
    )

    with pytest.raises(
        ValueError,
        match=r"`prefill_schedule_interval` must be at least 1, found 0",
    ):
        TokenGenerationSchedulerConfig(
            max_batch_size=100,
            target_tokens_per_batch_ce=100,
            prefill_schedule_interval=0,
        )


def test_prefill_coalesce_max_held_steps_must_be_non_negative() -> None:
    # ok: 0 is the default, falling back to prefill_coalesce_min_pending
    TokenGenerationSchedulerConfig(
        max_batch_size=100,
        target_tokens_per_batch_ce=100,
        prefill_coalesce_max_held_steps=0,
    )

    with pytest.raises(
        ValueError,
        match=r"`prefill_coalesce_max_held_steps` must be non-negative, found -1",
    ):
        TokenGenerationSchedulerConfig(
            max_batch_size=100,
            target_tokens_per_batch_ce=100,
            prefill_coalesce_max_held_steps=-1,
        )
