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
"""Scores a tau3-bench banking_knowledge run and says why tasks failed.

Reads the results JSON ``tau2 run`` writes (tau2-bench v1.0.1) and writes
``score.json`` and ``summary.md``. Beyond the pass rate it reports what a
failed simulation looked like: how it ended, the knowledge-base search loops
that run into the step cap, transfers to a human, tool errors, and per agent
turn the finish reason and token counts. Simulations tau2 gave up on after its
retries (``infrastructure_error``) are counted apart from model failures.

Stdlib only: the runner executes it with the harness venv's interpreter.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics
import sys
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict
from urllib.parse import urlparse

#: Identical ``KB_search`` calls in one simulation that count as a loop.
SEARCH_LOOP_REPEATS = 10

#: The tool the agent hands a conversation to a person with.
TRANSFER_TOOL = "transfer_to_human_agents"

#: The error budget when ``EVAL_MAX_ERROR_RATE`` is unset. This eval runs its
#: own harness, with its own error rules, so it keeps a looser default than
#: eval_common's 0.
DEFAULT_MAX_ERROR_RATE = 0.10

INFRASTRUCTURE_ERROR = "infrastructure_error"

#: Message.validate() text, by the class of the empty message.
EMPTY_TURN_ERRORS = {
    "AssistantMessage must have either content or tool_calls": "empty_agent_turn",
    "UserMessage must have either content or tool_calls": "empty_customer_turn",
}


#: The runner's grader patch raises this when a reply lacks a verdict per
#: assertion.
GRADER_ERROR = "NL-assertion grader gave no valid verdict"

#: Infrastructure-error kinds that a failed endpoint causes. An empty agent
#: turn is the model's output, so the error budget leaves it out.
ENDPOINT_ERROR_KINDS = ("request_error", "empty_customer_turn", "grader_error")


class AgentTurn(TypedDict):
    """One agent model turn, as the response reported it."""

    finish_reason: object
    output_tokens: object
    reasoning_tokens: object


class SearchLoop(TypedDict):
    """A simulation that repeated one ``KB_search`` argument set."""

    task_id: str
    trial: object
    repeats: int
    arguments: str | None
    termination_reason: object


class Distribution(TypedDict):
    """Summary statistics of a per-turn token count."""

    n: int
    mean: float | None
    p50: float | None
    p90: float | None
    max: int | None


class Score(TypedDict):
    """The ``score.json`` schema."""

    dataset: str
    metric: str
    accuracy: float | None
    stderr: float | None
    passed: int
    total: int
    accuracy_excluding_infrastructure_errors: float | None
    graded: int
    pass_hat_k: dict[str, float]
    trials_per_task: int
    termination_reasons: dict[str, int]
    infrastructure_errors: int
    infrastructure_error_kinds: dict[str, int]
    infrastructure_error_tasks: list[str]
    hit_step_cap: int
    search_loops: int
    search_loop_tasks: list[str]
    search_loop_details: list[SearchLoop]
    transfer_calls: int
    transfer_simulations: int
    tool_errors: int
    tool_error_simulations: int
    agent_turns: int
    agent_messages_without_raw_data: int
    finish_reasons: dict[str, int]
    finish_reason_ratios: dict[str, float | None]
    output_tokens_per_turn: Distribution
    reasoning_tokens_per_turn: Distribution
    harness_repo: str | None
    harness_pin: str | None
    domain: object
    retrieval_config: object
    num_tasks: int
    num_trials: object
    max_steps: object
    seed: object
    model: object
    url_host: str | None
    agent_llm: object
    agent_llm_args: dict[str, object] | None
    user_llm: object
    user_llm_args: dict[str, object] | None
    self_simulated: bool
    grader_llm: object
    grader_llm_args: dict[str, object] | None
    reasoning_passback: object
    serve_config: object


def pass_hat_k(trials: int, successes: int, k: int) -> float:
    """Returns the chance that ``k`` trials drawn from ``trials`` all pass.

    The unbiased estimator from the tau-bench paper; tau2 computes the same.
    With ``k == trials`` it is 1 when every trial passed and 0 otherwise.
    """
    if k > trials:
        raise ValueError(f"k={k} exceeds the {trials} trials")
    return math.comb(successes, k) / math.comb(trials, k)


def _reward(sim: Mapping[str, Any]) -> float:
    """Returns a simulation's reward; tau2 leaves none on a failed run."""
    reward = (sim.get("reward_info") or {}).get("reward")
    return float(reward) if isinstance(reward, (int, float)) else 0.0


def _passed(sim: Mapping[str, Any]) -> bool:
    return _reward(sim) >= 1.0 - 1e-6


def infra_error_kind(sim: Mapping[str, Any]) -> str | None:
    """Classifies a simulation tau2 gave up on, or returns ``None``.

    tau2 retries a simulation that raised and then records the exception. An
    empty model turn raises from message validation, so it is told apart
    from a failed request: the former is the model's output.
    """
    if sim.get("termination_reason") != INFRASTRUCTURE_ERROR:
        return None
    error = str((sim.get("info") or {}).get("error") or "")
    for text, kind in EMPTY_TURN_ERRORS.items():
        if text in error:
            return kind
    if GRADER_ERROR in error:
        return "grader_error"
    return "request_error"


def agent_turns(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[AgentTurn], int]:
    """Returns the agent's model turns and how many assistant messages had none.

    A model turn is an assistant message with ``raw_data``, the whole
    response. tau2's fixed opening greeting has none and is skipped.
    """
    turns: list[AgentTurn] = []
    skipped = 0
    for message in messages:
        if message.get("role") != "assistant":
            continue
        raw = message.get("raw_data")
        if not isinstance(raw, dict) or not raw:
            skipped += 1
            continue
        choices = raw.get("choices") or [{}]
        usage = raw.get("usage") or message.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        turns.append(
            AgentTurn(
                finish_reason=choices[0].get("finish_reason"),
                output_tokens=usage.get("completion_tokens"),
                reasoning_tokens=details.get("reasoning_tokens"),
            )
        )
    return turns, skipped


def search_loop(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[int, str | None]:
    """Returns the most repeats of one ``KB_search`` argument set, and its query."""
    calls: collections.Counter[str] = collections.Counter()
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if call.get("name") == "KB_search":
                calls[json.dumps(call.get("arguments"), sort_keys=True)] += 1
    if not calls:
        return 0, None
    arguments, repeats = calls.most_common(1)[0]
    return repeats, arguments


def _tool_error(message: Mapping[str, Any]) -> bool:
    # tau2 sets `error` only when a tool raised; banking tools also return
    # "Error: ..." text for a refused call.
    return bool(message.get("error")) or str(
        message.get("content") or ""
    ).startswith("Error")


def _distribution(values: Sequence[int]) -> Distribution:
    if not values:
        return Distribution(n=0, mean=None, p50=None, p90=None, max=None)
    p90 = (
        statistics.quantiles(values, n=10, method="inclusive")[8]
        if len(values) > 1
        else values[0]
    )
    return Distribution(
        n=len(values),
        mean=statistics.fmean(values),
        p50=statistics.median(values),
        p90=p90,
        max=max(values),
    )


def _public_args(args: object) -> dict[str, object] | None:
    """Drops a literal key, should a hand-run results file carry one."""
    if not isinstance(args, dict):
        return None
    return {str(k): v for k, v in args.items() if k != "api_key"}


def _model_name(llm: object) -> object:
    return llm.removeprefix("openai/") if isinstance(llm, str) else llm


def summarize(
    results: Mapping[str, Any], serve_config: str | None = None
) -> Score:
    """Builds ``score.json`` from a tau2 results file.

    Args:
        results: Parsed tau2 results JSON, optionally with the runner's
            ``exacto`` block.
        serve_config: Free text or JSON describing the deployment under test.

    Returns:
        The score, the failure breakdown and the run's configuration.
    """
    info = results.get("info") or {}
    exacto = results.get("exacto") or {}
    simulations = results.get("simulations") or []
    agent_info = info.get("agent_info") or {}
    user_info = info.get("user_info") or {}
    agent_args = agent_info.get("llm_args") or {}
    user_args = user_info.get("llm_args") or {}

    rewards = [_reward(sim) for sim in simulations]
    total = len(simulations)
    passed = sum(_passed(sim) for sim in simulations)
    accuracy = statistics.fmean(rewards) if rewards else None

    terminations = collections.Counter(
        str(sim.get("termination_reason")) for sim in simulations
    )
    infra_kinds: collections.Counter[str] = collections.Counter()
    infra_tasks: list[str] = []
    graded: list[float] = []
    loops: list[SearchLoop] = []
    transfer_calls = 0
    transfer_sims = 0
    tool_errors = 0
    tool_error_sims = 0
    finish_reasons: collections.Counter[str] = collections.Counter()
    output_tokens: list[int] = []
    reasoning_tokens: list[int] = []
    model_turns = 0
    skipped_messages = 0
    by_task: dict[str, list[bool]] = collections.defaultdict(list)
    task_rewards: dict[str, list[float]] = collections.defaultdict(list)

    for sim in simulations:
        task_id = str(sim.get("task_id"))
        messages = sim.get("messages") or []
        by_task[task_id].append(_passed(sim))
        task_rewards[task_id].append(_reward(sim))
        kind = infra_error_kind(sim)
        if kind:
            infra_kinds[kind] += 1
            infra_tasks.append(task_id)
        else:
            graded.append(_reward(sim))

        repeats, arguments = search_loop(messages)
        if repeats >= SEARCH_LOOP_REPEATS:
            loops.append(
                SearchLoop(
                    task_id=task_id,
                    trial=sim.get("trial"),
                    repeats=repeats,
                    arguments=arguments,
                    termination_reason=sim.get("termination_reason"),
                )
            )

        transfers = sum(
            call.get("name") == TRANSFER_TOOL
            for message in messages
            if message.get("role") == "assistant"
            for call in message.get("tool_calls") or []
        )
        transfer_calls += transfers
        transfer_sims += bool(transfers)

        errors = sum(
            _tool_error(message)
            for message in messages
            if message.get("role") == "tool"
            and message.get("requestor") != "user"
        )
        tool_errors += errors
        tool_error_sims += bool(errors)

        turns, skipped = agent_turns(messages)
        model_turns += len(turns)
        skipped_messages += skipped
        for turn in turns:
            finish_reasons[str(turn["finish_reason"])] += 1
            if isinstance(turn["output_tokens"], int):
                output_tokens.append(turn["output_tokens"])
            if isinstance(turn["reasoning_tokens"], int):
                reasoning_tokens.append(turn["reasoning_tokens"])

    # Trials of one task are correlated (a task mostly always passes or always
    # fails), so the error is over per-task means, not over simulations. With
    # one trial per task it is the binomial error with n - 1.
    task_means = [statistics.fmean(v) for v in task_rewards.values()]
    stderr = (
        statistics.stdev(task_means) / math.sqrt(len(task_means))
        if len(task_means) > 1
        else None
    )
    trials_per_task = min((len(v) for v in by_task.values()), default=0)
    pass_hat = (
        {
            str(k): statistics.fmean(
                pass_hat_k(len(v), sum(v), k) for v in by_task.values()
            )
            for k in range(1, trials_per_task + 1)
        }
        if trials_per_task > 1
        else {}
    )

    known = ("stop", "tool_calls", "length")
    finish_ratios: dict[str, float | None] = {
        reason: finish_reasons[reason] / model_turns if model_turns else None
        for reason in known
    }
    other = sum(n for r, n in finish_reasons.items() if r not in known)
    finish_ratios["other"] = other / model_turns if model_turns else None

    api_base = agent_args.get("api_base")
    try:
        serve_config_value: object = (
            json.loads(serve_config) if serve_config else None
        )
    except json.JSONDecodeError:
        serve_config_value = serve_config

    self_simulated = bool(
        api_base
        and user_args.get("api_base") == api_base
        and user_info.get("llm") == agent_info.get("llm")
    )
    return {
        "dataset": "tau3_banking_knowledge",
        "metric": "mean reward",
        "accuracy": accuracy,
        "stderr": stderr,
        "passed": passed,
        "total": total,
        # tau2's own average leaves out the simulations it gave up on.
        "accuracy_excluding_infrastructure_errors": (
            statistics.fmean(graded) if graded else None
        ),
        "graded": len(graded),
        "pass_hat_k": pass_hat,
        "trials_per_task": trials_per_task,
        "termination_reasons": dict(terminations),
        "infrastructure_errors": sum(infra_kinds.values()),
        "infrastructure_error_kinds": dict(infra_kinds),
        "infrastructure_error_tasks": sorted(infra_tasks),
        "hit_step_cap": terminations.get("max_steps", 0),
        "search_loops": len(loops),
        "search_loop_tasks": sorted({loop["task_id"] for loop in loops}),
        "search_loop_details": loops,
        "transfer_calls": transfer_calls,
        "transfer_simulations": transfer_sims,
        "tool_errors": tool_errors,
        "tool_error_simulations": tool_error_sims,
        "agent_turns": model_turns,
        "agent_messages_without_raw_data": skipped_messages,
        "finish_reasons": dict(finish_reasons),
        "finish_reason_ratios": finish_ratios,
        "output_tokens_per_turn": _distribution(output_tokens),
        "reasoning_tokens_per_turn": _distribution(reasoning_tokens),
        "harness_repo": exacto.get("harness_repo"),
        "harness_pin": exacto.get("harness_pin"),
        "domain": (info.get("environment_info") or {}).get("domain_name"),
        "retrieval_config": info.get("retrieval_config"),
        "num_tasks": len(results.get("tasks") or []) or len(by_task),
        "num_trials": info.get("num_trials"),
        "max_steps": info.get("max_steps"),
        "seed": info.get("seed"),
        "model": _model_name(agent_info.get("llm")),
        "url_host": urlparse(api_base).netloc
        if isinstance(api_base, str)
        else None,
        "agent_llm": agent_info.get("llm"),
        "agent_llm_args": _public_args(agent_args),
        "user_llm": user_info.get("llm"),
        "user_llm_args": _public_args(user_args),
        "self_simulated": self_simulated,
        "grader_llm": exacto.get("grader_llm"),
        "grader_llm_args": _public_args(exacto.get("grader_llm_args")),
        "reasoning_passback": exacto.get("reasoning_passback"),
        "serve_config": serve_config_value,
    }


def _fmt(value: object, digits: int = 1) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: object) -> str:
    return f"{value:.1%}" if isinstance(value, float) else "-"


def render(score: Score) -> str:
    """Returns the Markdown summary of a :func:`summarize` result."""
    lines = ["## tau3-bench banking_knowledge", ""]
    accuracy = score.get("accuracy")
    stderr = score.get("stderr")
    lines.append(
        f"**Pass rate:** {_fmt(accuracy, 4)} ± {_fmt(stderr, 4)} "
        f"({score.get('passed')}/{score.get('total')} simulations, "
        f"{score.get('num_tasks')} tasks x {score.get('num_trials')} trials)"
    )
    if score.get("infrastructure_errors"):
        lines.append(
            f"\nExcluding the {score['infrastructure_errors']} simulations tau2 "
            "gave up on, as tau2's own metric does: "
            f"{_fmt(score.get('accuracy_excluding_infrastructure_errors'), 4)} "
            f"over {score.get('graded')}."
        )
    pass_hat = score.get("pass_hat_k") or {}
    if pass_hat:
        # score.json keeps every k; the summary shows the small ones and k = n.
        shown = {
            k: v
            for k, v in pass_hat.items()
            if int(k) <= 4 or int(k) == score.get("trials_per_task")
        }
        lines.append(
            "\n**pass^k:** "
            + ", ".join(f"k={k}: {v:.4f}" for k, v in shown.items())
        )
    lines += ["", "### How simulations ended", ""]
    lines += ["| termination_reason | simulations |", "|---|---|"]
    for reason, count in sorted(
        (score.get("termination_reasons") or {}).items(),
        key=lambda item: -item[1],
    ):
        lines.append(f"| {reason} | {count} |")
    kinds = score.get("infrastructure_error_kinds") or {}
    if kinds:
        lines.append(
            "\nInfrastructure errors, scored 0 above: "
            + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
            + f" (tasks: {', '.join(score.get('infrastructure_error_tasks') or [])})."
            " An empty turn is the model's output; a request error is not."
        )
    lines += [
        "",
        f"- Search loops (one KB_search argument set >= {SEARCH_LOOP_REPEATS}"
        f" times): {score.get('search_loops')}"
        + (
            f" ({', '.join(score.get('search_loop_tasks') or [])})"
            if score.get("search_loops")
            else ""
        ),
        f"- Transfers to a human: {score.get('transfer_calls')} calls in "
        f"{score.get('transfer_simulations')} simulations",
        f"- Agent tool results that are errors: {score.get('tool_errors')} in "
        f"{score.get('tool_error_simulations')} simulations",
        "",
        "### Agent turns",
        "",
    ]
    ratios = score.get("finish_reason_ratios") or {}
    out = score.get("output_tokens_per_turn") or {}
    reasoning = score.get("reasoning_tokens_per_turn") or {}
    lines += [
        f"{score.get('agent_turns')} model turns; "
        f"{score.get('agent_messages_without_raw_data')} assistant messages "
        "without a response (the opening greeting) skipped.",
        "",
        "| finish_reason | stop | tool_calls | length | other |",
        "|---|---|---|---|---|",
        "| share | "
        + " | ".join(
            _pct(ratios.get(r))
            for r in ("stop", "tool_calls", "length", "other")
        )
        + " |",
        "",
        "| tokens per turn | mean | P50 | P90 | max |",
        "|---|---|---|---|---|",
        f"| output | {_fmt(out.get('mean'))} | {_fmt(out.get('p50'))} | "
        f"{_fmt(out.get('p90'))} | {_fmt(out.get('max'))} |",
        f"| reasoning | {_fmt(reasoning.get('mean'))} | "
        f"{_fmt(reasoning.get('p50'))} | - | - |",
        "",
        "### Configuration",
        "",
        f"- Harness: {score.get('harness_repo') or '-'} @ "
        f"`{score.get('harness_pin') or '-'}`, retrieval "
        f"`{score.get('retrieval_config')}`, seed {score.get('seed')}, "
        f"max_steps {score.get('max_steps')}",
        f"- Agent: `{score.get('agent_llm')}` at {score.get('url_host') or '-'}"
        f", args `{json.dumps(score.get('agent_llm_args'))}`, reasoning "
        f"passback {score.get('reasoning_passback') or '-'}",
        f"- Customer: `{score.get('user_llm')}`"
        + (" (self-simulated)" if score.get("self_simulated") else "")
        + f", args `{json.dumps(score.get('user_llm_args'))}`",
        f"- NL-assertion grader: `{score.get('grader_llm') or 'not recorded'}`"
        f", args `{json.dumps(score.get('grader_llm_args'))}`. tau2 grades "
        "with gpt-4.1-2025-04-14; with another grader the one task that needs "
        "it is not directly comparable to Sierra's leaderboard.",
    ]
    if score.get("serve_config") is not None:
        lines.append(f"- Serve config: `{json.dumps(score['serve_config'])}`")
    return "\n".join(lines) + "\n"


def error_budget_exceeded(score: Score) -> str | None:
    """Returns why the run says nothing about the model, or ``None``.

    Mirrors ``eval_common.enforce_error_budget``, including the
    ``EVAL_MAX_ERROR_RATE`` override (0 fails on one error, 1 turns the check
    off), so a run where most requests failed cannot report a low score that
    reads as a model result. Only endpoint failures count: an empty agent
    turn is the model's output.
    """
    total = score.get("total") or 0
    if total == 0:
        return "the results file holds no simulations"
    budget = float(
        os.environ.get("EVAL_MAX_ERROR_RATE") or DEFAULT_MAX_ERROR_RATE
    )
    if not 0 <= budget <= 1:
        raise ValueError(
            f"EVAL_MAX_ERROR_RATE must be between 0 and 1, not {budget}."
        )
    kinds = score.get("infrastructure_error_kinds") or {}
    errors = sum(kinds.get(kind, 0) for kind in ENDPOINT_ERROR_KINDS)
    if errors / total > budget:
        return (
            f"{errors}/{total} simulations ended on an endpoint error "
            f"({errors / total:.1%}), above the {budget:.0%} budget, so the "
            "score reflects the endpoints rather than the model"
        )
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """Writes ``score.json`` and ``summary.md`` and prints the summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", required=True, help="tau2 results JSON to score."
    )
    parser.add_argument(
        "--out-dir", required=True, help="Directory for the outputs."
    )
    parser.add_argument(
        "--serve-config",
        help="Describes the deployment under test; free text or JSON.",
    )
    args = parser.parse_args(argv)

    with open(args.results) as f:
        results = json.load(f)
    score = summarize(results, args.serve_config)
    summary = render(score)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "score.json"), "w") as f:
        json.dump(score, f, indent=2)
    with open(os.path.join(args.out_dir, "summary.md"), "w") as f:
        f.write(summary)
    sys.stdout.write(summary)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a") as f:
            f.write(summary)

    problem = error_budget_exceeded(score)
    if problem:
        print(f"::error::{problem}.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
