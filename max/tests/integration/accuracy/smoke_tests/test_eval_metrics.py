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
"""Checks smoke evaluation timeouts and serving metrics."""

from unittest.mock import Mock, patch

import pytest
from smoke_tests.eval_runner import (
    _spec_decode_acceptance_length_delta,
    call_eval,
    get_num_tokens_generated,
    get_spec_decode_acceptance_totals,
)
from smoke_tests.lm_eval_wrapper import time_to_fraction_done


@pytest.mark.parametrize(
    ("model", "disable_timeouts", "expected_timeout"),
    [
        ("moonshotai/Kimi-K3", False, 1800),
        ("org/model", False, 600),
        ("moonshotai/Kimi-K3", True, None),
    ],
)
def test_eval_timeout_keeps_the_request_timeout_separate(
    model: str, disable_timeouts: bool, expected_timeout: int | None
) -> None:
    with (
        patch("smoke_tests.eval_runner.check_call") as run,
        patch(
            "smoke_tests.eval_runner.parse_eval_results", return_value=({}, [])
        ),
    ):
        call_eval(
            "http://localhost/v1/chat/completions",
            model,
            "gsm8k_cot_llama",
            max_concurrent=64,
            num_questions=320,
            disable_timeouts=disable_timeouts,
        )

    assert run.call_args.kwargs["timeout"] == expected_timeout
    args = run.call_args.args[0]
    model_args = next(arg for arg in args if arg.startswith("--model_args="))
    request_timeout = "86400" if disable_timeouts else "600"
    assert f",timeout={request_timeout}" in model_args
    assert "--limit=320" in args


@pytest.mark.parametrize(
    "metric",
    [
        "max_num_output_tokens_total",
        "max_request_output_tokens_total",
    ],
)
def test_generated_tokens(metric: str) -> None:
    response = Mock(text=f'{metric}{{model="a"}} 10\n{metric}{{model="b"}} 5\n')
    with patch("smoke_tests.eval_runner.requests.get", return_value=response):
        assert get_num_tokens_generated("http://engine/metrics") == 15


@pytest.mark.parametrize(
    "metric",
    [
        "max_spec_decode_avg_acceptance_length",
        "max_spec_decode_avg_acceptance_length_tokens",
    ],
)
def test_acceptance_reads_the_engines_histogram_totals(metric: str) -> None:
    response = Mock(text=f"{metric}_sum 12\n{metric}_count 3\n")
    with patch("smoke_tests.eval_runner.requests.get", return_value=response):
        assert get_spec_decode_acceptance_totals("http://engine/metrics") == (
            12,
            3,
        )


def test_acceptance_length_delta_adds_bonus_token() -> None:
    """The histogram observes accepted drafts per verification, so a delta
    mean of 3.0 drafts is 4.0 tokens committed per verify step."""
    assert _spec_decode_acceptance_length_delta(
        (3.0, 1.0), (12.0, 4.0)
    ) == pytest.approx(4.0)


def test_acceptance_length_delta_guards_missing_and_flat_counts() -> None:
    assert _spec_decode_acceptance_length_delta(None, (12.0, 4.0)) is None
    assert _spec_decode_acceptance_length_delta((3.0, 1.0), (3.0, 1.0)) is None


def test_eval_time_p90_is_the_288th_of_320_completions() -> None:
    finish_times = [100.0 + i for i in range(1, 321)]
    assert time_to_fraction_done(100.0, finish_times, 0.9) == 288.0


def test_eval_time_p90_ignores_stragglers() -> None:
    """A tail of looping responses moves wall time but not this metric."""
    finish_times = [float(i) for i in range(1, 91)] + [500.0] * 10
    assert time_to_fraction_done(0.0, finish_times[::-1], 0.9) == 90.0


def test_eval_time_p100_is_the_last_completion() -> None:
    finish_times = [float(i) for i in range(1, 91)] + [500.0] * 10
    assert time_to_fraction_done(0.0, finish_times[::-1], 1.0) == 500.0


def test_time_to_fraction_done_rejects_no_completions() -> None:
    with pytest.raises(ValueError):
        time_to_fraction_done(0.0, [], 0.9)
