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
"""Tests for the tau3-bench banking_knowledge report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import tau3_banking_report


def _turn(
    finish_reason: str,
    completion_tokens: int,
    reasoning_tokens: int | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    usage: dict[str, Any] = {"completion_tokens": completion_tokens}
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {
            "reasoning_tokens": reasoning_tokens
        }
    return {
        "role": "assistant",
        "content": "" if tool_calls else "ok",
        "tool_calls": tool_calls,
        "usage": {"completion_tokens": completion_tokens, "prompt_tokens": 1},
        "raw_data": {
            "choices": [{"finish_reason": finish_reason, "message": {}}],
            "usage": usage,
        },
    }


def _greeting() -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "Hi! How can I help you today?",
        "raw_data": None,
    }


def _search(query: str) -> dict[str, Any]:
    return {"name": "KB_search", "arguments": {"query": query}}


def _sim(
    task_id: str,
    reward: float | None,
    termination: str = "user_stop",
    messages: list[dict[str, Any]] | None = None,
    trial: int = 0,
    info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "trial": trial,
        "termination_reason": termination,
        "reward_info": None if reward is None else {"reward": reward},
        "messages": messages or [_greeting()],
        "info": info,
    }


def _results(simulations: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "info": {
            "num_trials": 1,
            "max_steps": 200,
            "seed": 300,
            "retrieval_config": "bm25",
            "environment_info": {"domain_name": "banking_knowledge"},
            "agent_info": {
                "llm": "openai/served-model",
                "llm_args": {
                    "temperature": 0.0,
                    "api_base": "http://localhost:8000/v1",
                },
            },
            "user_info": {
                "llm": "openai/google/gemma-4-31b-it",
                "llm_args": {
                    "temperature": 0.0,
                    "api_base": "https://api.modular.com/v1",
                    "api_key_env": "EXACTO_USER_API_KEY",
                    "api_key": "must-not-leak",
                },
            },
        },
        "tasks": [{"id": s["task_id"]} for s in simulations],
        "simulations": simulations,
        "exacto": {
            "harness_repo": "https://github.com/sierra-research/tau2-bench",
            "harness_pin": "fc0055dc4e0a316c3f83133267fbd6faaa770992",
            "reasoning_passback": "off",
            "grader_llm": "openai/google/gemma-4-31b-it",
            "grader_llm_args": {"temperature": 0.0},
        },
    }


def test_pass_rate_counts_only_full_rewards() -> None:
    score = tau3_banking_report.summarize(
        _results([_sim("a", 1.0), _sim("b", 0.0), _sim("c", 1.0)])
    )
    assert score["passed"] == 2
    assert score["total"] == 3
    assert score["accuracy"] == pytest.approx(2 / 3)
    # One trial per task: the binomial error with n - 1, sqrt(p(1-p)/(n-1)).
    assert score["stderr"] == pytest.approx(((2 / 3) * (1 / 3) / 2) ** 0.5)
    assert score["pass_hat_k"] == {}


def test_stderr_is_over_task_means_when_trials_repeat() -> None:
    rewards = {"a": [1.0, 1.0, 1.0], "b": [0.0, 0.0, 0.0], "c": [1.0, 0.0, 1.0]}
    sims = [
        _sim(task, reward, trial=trial)
        for task, values in rewards.items()
        for trial, reward in enumerate(values)
    ]
    score = tau3_banking_report.summarize(_results(sims))
    means = [1.0, 0.0, 2 / 3]
    mean = sum(means) / 3
    stdev = (sum((m - mean) ** 2 for m in means) / 2) ** 0.5
    assert score["stderr"] == pytest.approx(stdev / 3**0.5)
    # Treating the 9 correlated simulations as independent understates it.
    p = score["accuracy"]
    assert p is not None
    assert score["stderr"] > (p * (1 - p) / 9) ** 0.5


def test_pass_hat_k_needs_every_trial_to_pass_at_k_equals_n() -> None:
    sims = [
        _sim("a", 1.0, trial=0),
        _sim("a", 1.0, trial=1),
        _sim("b", 1.0, trial=0),
        _sim("b", 0.0, trial=1),
    ]
    score = tau3_banking_report.summarize(_results(sims))
    assert score["trials_per_task"] == 2
    assert score["pass_hat_k"]["1"] == pytest.approx(0.75)
    assert score["pass_hat_k"]["2"] == pytest.approx(0.5)
    assert "**pass^k:** k=1: 0.7500, k=2: 0.5000" in (
        tau3_banking_report.render(score)
    )


def test_a_repeated_search_that_hits_the_step_cap_is_a_loop() -> None:
    looping = [_greeting()] + [
        _turn("tool_calls", 10, tool_calls=[_search("fee waiver")])
        for _ in range(tau3_banking_report.SEARCH_LOOP_REPEATS)
    ]
    varied = [_greeting()] + [
        _turn("tool_calls", 10, tool_calls=[_search(f"q{i}")])
        for i in range(tau3_banking_report.SEARCH_LOOP_REPEATS)
    ]
    score = tau3_banking_report.summarize(
        _results(
            [
                _sim("task_017", 0.0, "max_steps", looping),
                _sim("task_001", 0.0, "user_stop", varied),
            ]
        )
    )
    assert score["hit_step_cap"] == 1
    assert score["search_loops"] == 1
    assert score["search_loop_tasks"] == ["task_017"]
    assert score["search_loop_details"][0]["repeats"] == 10


def test_infrastructure_errors_score_zero_and_are_told_apart() -> None:
    sims = [
        _sim("a", 1.0),
        _sim(
            "b",
            None,
            "infrastructure_error",
            info={"error": "litellm.BadRequestError: 400"},
        ),
        _sim(
            "c",
            None,
            "infrastructure_error",
            info={
                "error": "AssistantMessage must have either content or "
                "tool_calls. Got ..."
            },
        ),
    ]
    score = tau3_banking_report.summarize(_results(sims))
    assert score["accuracy"] == pytest.approx(1 / 3)
    assert score["accuracy_excluding_infrastructure_errors"] == 1.0
    assert score["infrastructure_errors"] == 2
    assert score["infrastructure_error_kinds"] == {
        "request_error": 1,
        "empty_agent_turn": 1,
    }
    assert score["termination_reasons"] == {
        "user_stop": 1,
        "infrastructure_error": 2,
    }
    problem = tau3_banking_report.error_budget_exceeded(score)
    # Only the request error counts against the endpoint budget.
    assert problem is not None and problem.startswith("1/3 ")
    summary = tau3_banking_report.render(score)
    assert "Excluding the 2 simulations tau2 gave up on" in summary
    assert "empty_agent_turn 1, request_error 1" in summary


def _empty_turn(task_id: str, kind: str) -> dict[str, Any]:
    return _sim(
        task_id,
        None,
        "infrastructure_error",
        info={"error": f"{kind} must have either content or tool_calls."},
    )


def test_empty_agent_turns_do_not_spend_the_endpoint_budget() -> None:
    score = tau3_banking_report.summarize(
        _results(
            [
                _sim("a", 1.0),
                _empty_turn("b", "AssistantMessage"),
                _empty_turn("c", "AssistantMessage"),
            ]
        )
    )
    assert score["infrastructure_error_kinds"] == {"empty_agent_turn": 2}
    assert tau3_banking_report.error_budget_exceeded(score) is None


def test_empty_customer_turns_spend_the_endpoint_budget() -> None:
    score = tau3_banking_report.summarize(
        _results([_sim("a", 1.0), _empty_turn("b", "UserMessage")])
    )
    assert score["infrastructure_error_kinds"] == {"empty_customer_turn": 1}
    assert tau3_banking_report.error_budget_exceeded(score)


def test_a_grader_reply_without_verdicts_is_a_grader_error() -> None:
    error = (
        "ValueError: NL-assertion grader gave no valid verdict for each of "
        "the 1 assertions: '{\"results\": []}'"
    )
    score = tau3_banking_report.summarize(
        _results(
            [
                _sim("a", 1.0),
                _sim(
                    "task_102",
                    None,
                    "infrastructure_error",
                    info={"error": error},
                ),
            ]
        )
    )
    assert score["infrastructure_error_kinds"] == {"grader_error": 1}
    assert score["accuracy"] == pytest.approx(0.5)
    assert tau3_banking_report.error_budget_exceeded(score)


def test_eval_max_error_rate_sets_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1 endpoint error in 20 simulations: within the 0.10 default.
    error = _sim(
        "a",
        None,
        "infrastructure_error",
        info={"error": "litellm.BadRequestError: 400"},
    )
    answered = [_sim(f"t{i}", 1.0) for i in range(19)]
    score = tau3_banking_report.summarize(_results([error, *answered]))
    monkeypatch.delenv("EVAL_MAX_ERROR_RATE", raising=False)
    assert tau3_banking_report.error_budget_exceeded(score) is None
    monkeypatch.setenv("EVAL_MAX_ERROR_RATE", "0")
    assert tau3_banking_report.error_budget_exceeded(score)
    monkeypatch.setenv("EVAL_MAX_ERROR_RATE", "1")
    assert tau3_banking_report.error_budget_exceeded(score) is None
    all_errors = tau3_banking_report.summarize(_results([error]))
    assert tau3_banking_report.error_budget_exceeded(all_errors) is None
    monkeypatch.setenv("EVAL_MAX_ERROR_RATE", "-1")
    with pytest.raises(ValueError, match="between 0 and 1"):
        tau3_banking_report.error_budget_exceeded(score)


def test_turn_stats_skip_messages_without_a_response() -> None:
    messages = [
        _greeting(),
        _turn("tool_calls", 100, 40, tool_calls=[_search("x")]),
        _turn("stop", 300, 200),
        _turn("length", 800),
        _turn("content_filter", 20, 0),
    ]
    score = tau3_banking_report.summarize(
        _results([_sim("a", 1.0, messages=messages)])
    )
    assert score["agent_turns"] == 4
    assert score["agent_messages_without_raw_data"] == 1
    assert score["finish_reasons"] == {
        "tool_calls": 1,
        "stop": 1,
        "length": 1,
        "content_filter": 1,
    }
    assert score["finish_reason_ratios"]["other"] == pytest.approx(0.25)
    out = score["output_tokens_per_turn"]
    assert out["mean"] == pytest.approx(305)
    assert out["p50"] == 200
    assert out["max"] == 800
    # The turn without completion_tokens_details reports no reasoning count.
    reasoning = score["reasoning_tokens_per_turn"]
    assert reasoning["n"] == 3
    assert reasoning["p50"] == 40


def test_transfers_and_agent_tool_errors_are_counted() -> None:
    messages = [
        _greeting(),
        _turn(
            "tool_calls",
            5,
            tool_calls=[{"name": "transfer_to_human_agents", "arguments": {}}],
        ),
        {"role": "tool", "requestor": "assistant", "content": "Error: no"},
        {
            "role": "tool",
            "requestor": "assistant",
            "content": "x",
            "error": True,
        },
        {"role": "tool", "requestor": "user", "content": "Error: user side"},
    ]
    score = tau3_banking_report.summarize(
        _results([_sim("a", 0.0, messages=messages)])
    )
    assert score["transfer_calls"] == 1
    assert score["transfer_simulations"] == 1
    assert score["tool_errors"] == 2
    assert score["tool_error_simulations"] == 1


def test_config_is_recorded_without_keys() -> None:
    score = tau3_banking_report.summarize(
        _results([_sim("a", 1.0)]), serve_config='{"engine": "mach"}'
    )
    assert score["model"] == "served-model"
    assert score["url_host"] == "localhost:8000"
    user_args = score["user_llm_args"]
    assert user_args is not None
    assert "api_key" not in user_args
    assert user_args["api_key_env"] == "EXACTO_USER_API_KEY"
    assert score["grader_llm"] == "openai/google/gemma-4-31b-it"
    assert (score["harness_pin"] or "").startswith("fc0055dc")
    assert score["retrieval_config"] == "bm25"
    assert score["serve_config"] == {"engine": "mach"}
    assert score["self_simulated"] is False
    assert "must-not-leak" not in tau3_banking_report.render(score)


def test_a_customer_on_the_agent_endpoint_is_self_simulated() -> None:
    results = _results([_sim("a", 1.0)])
    agent = results["info"]["agent_info"]
    results["info"]["user_info"] = {
        "llm": agent["llm"],
        "llm_args": dict(agent["llm_args"]),
    }
    score = tau3_banking_report.summarize(results)
    assert score["self_simulated"] is True
    assert "`openai/served-model` (self-simulated)" in (
        tau3_banking_report.render(score)
    )


def test_main_writes_outputs_and_step_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = tmp_path / "results.json"
    results.write_text(json.dumps(_results([_sim("a", 1.0), _sim("b", 0.0)])))
    step_summary = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step_summary))
    out_dir = tmp_path / "out"

    rc = tau3_banking_report.main(
        ["--results", str(results), "--out-dir", str(out_dir)]
    )

    assert rc == 0
    score = json.loads((out_dir / "score.json").read_text())
    assert score["accuracy"] == 0.5
    summary = (out_dir / "summary.md").read_text()
    assert "1/2 simulations" in summary
    assert step_summary.read_text() == summary


def test_main_fails_an_empty_run(tmp_path: Path) -> None:
    results = tmp_path / "results.json"
    results.write_text(json.dumps(_results([])))
    rc = tau3_banking_report.main(
        ["--results", str(results), "--out-dir", str(tmp_path / "out")]
    )
    assert rc == 1
