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
"""Tests for the shared eval scaffolding."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import eval_common
import httpx
import pytest
from openai import BadRequestError, RateLimitError
from openai.types.chat import ChatCompletion

# An endpoint that rejects every request: the score is 0.0 not because the model
# was wrong but because nothing was measured.
ALL_ERRORED = {"accuracy": 0.0, "correct": 0, "total": 120, "errors": 120}

# A real AIME25 run whose only failures were gateway timeouts on the two
# longest-generating problems. Its score is still too low to be valid.
GATEWAY_TIMEOUTS = {
    "accuracy": 0.9021,
    "correct": 433,
    "total": 480,
    "errors": 3,
}


@pytest.fixture(autouse=True)
def _default_error_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs each test with the default retry rounds and error budget."""
    monkeypatch.setattr(eval_common, "MAX_ERROR_RATE", 0.0)
    monkeypatch.delenv("EVAL_RETRY_ROUNDS", raising=False)


def test_error_budget_rejects_an_all_errored_run() -> None:
    with pytest.raises(SystemExit):
        eval_common.enforce_error_budget(ALL_ERRORED)


def test_error_budget_rejects_one_error_by_default() -> None:
    with pytest.raises(SystemExit):
        eval_common.enforce_error_budget({"total": 1000, "errors": 1})
    with pytest.raises(SystemExit):
        eval_common.enforce_error_budget(GATEWAY_TIMEOUTS)


def test_error_budget_allows_an_error_free_run() -> None:
    eval_common.enforce_error_budget({"total": 1000, "errors": 0})


def test_error_budget_of_one_turns_the_check_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eval_common, "MAX_ERROR_RATE", 1.0)
    eval_common.enforce_error_budget(GATEWAY_TIMEOUTS)
    eval_common.enforce_error_budget(ALL_ERRORED)


def _import_budget(value: str | None) -> subprocess.CompletedProcess[str]:
    """Imports eval_common in a new process and prints its MAX_ERROR_RATE."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    env.pop("EVAL_MAX_ERROR_RATE", None)
    if value is not None:
        env["EVAL_MAX_ERROR_RATE"] = value
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import eval_common; print(eval_common.MAX_ERROR_RATE)",
        ],
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("value", "budget"), [(None, 0.0), ("", 0.0), ("0.25", 0.25), ("1", 1.0)]
)
def test_eval_max_error_rate_sets_the_budget(
    value: str | None, budget: float
) -> None:
    proc = _import_budget(value)
    assert proc.returncode == 0, proc.stderr
    assert float(proc.stdout) == budget


@pytest.mark.parametrize("value", ["-1", "1.5", "nan"])
def test_an_error_rate_outside_zero_to_one_fails_at_import(value: str) -> None:
    proc = _import_budget(value)
    assert proc.returncode != 0
    assert "EVAL_MAX_ERROR_RATE must be between 0 and 1" in proc.stderr


@pytest.mark.parametrize(
    ("errors", "rejected"),
    [(9, False), (10, False), (11, True)],
)
def test_error_budget_boundary(
    monkeypatch: pytest.MonkeyPatch, errors: int, rejected: bool
) -> None:
    monkeypatch.setattr(eval_common, "MAX_ERROR_RATE", 0.1)
    summary = {"total": 100, "errors": errors}
    if rejected:
        with pytest.raises(SystemExit):
            eval_common.enforce_error_budget(summary)
    else:
        eval_common.enforce_error_budget(summary)


def test_error_budget_reads_the_judged_eval_key() -> None:
    """AA-Omniscience names its error count ``errored``, not ``errors``."""
    with pytest.raises(SystemExit):
        eval_common.enforce_error_budget({"total": 600, "errored": 600})


@pytest.mark.parametrize(
    "summary",
    [
        {"total": 600},  # no error count reported
        {"accuracy": 0.4},  # no total either
        {"total": 0, "errors": 0},  # nothing submitted
    ],
)
def test_error_budget_skips_summaries_it_cannot_judge(
    summary: dict[str, Any],
) -> None:
    eval_common.enforce_error_budget(summary)


def test_dump_score_writes_before_rejecting(tmp_path: Path) -> None:
    """A rejected run still leaves score.json behind to diagnose from."""
    out = tmp_path / "results"
    with pytest.raises(SystemExit):
        eval_common.dump_score(str(out), ALL_ERRORED)
    written = json.loads((out / "score.json").read_text())
    assert written == ALL_ERRORED


def test_gated_dataset_denial_fails_the_step() -> None:
    """A lane that cannot load its dataset must not report success."""

    def denied() -> list[dict[str, Any]]:
        raise RuntimeError("403 Client Error: gated repo, enable access")

    with pytest.raises(SystemExit) as excinfo:
        eval_common.load_gated(denied, label="GPQA", dataset_id="some/dataset")
    assert excinfo.value.code != 0


def test_gated_loader_passes_rows_through() -> None:
    rows = [{"q": 1}]
    assert (
        eval_common.load_gated(
            lambda: rows, label="GPQA", dataset_id="some/dataset"
        )
        is rows
    )


def test_gated_loader_propagates_unrelated_errors() -> None:
    """Only access denials are translated; real bugs keep their traceback."""

    def broken() -> list[dict[str, Any]]:
        raise ValueError("malformed row")

    with pytest.raises(ValueError):
        eval_common.load_gated(broken, label="GPQA", dataset_id="some/dataset")


# A run where a quarter of completed responses hit the token cap. Below any
# reasonable floor, but must pass while the gate is off (the default).
LOW_STOP = {
    "total": 100,
    "errors": 0,
    "finish_stop": 75,
    "finish_length": 25,
    "stop_ratio": 0.75,
}


def test_finish_stats_counts_and_ratio() -> None:
    rows = (
        [{"finish_reason": "stop"}] * 3
        + [{"finish_reason": "length"}]
        + [{"error": "boom"}]  # errored rows carry no finish reason
    )
    s = eval_common.finish_stats(rows)
    # These rows carry no ``correct`` key, so nothing counts as correct.
    assert s == {
        "finish_stop": 3,
        "finish_length": 1,
        "stop_ratio": 0.75,
        "correct_given_stop": 0,
        "accuracy_given_stop": 0.0,
        "correct_given_length": 0,
        "accuracy_given_length": 0.0,
    }


def test_finish_stats_with_nothing_completed() -> None:
    assert eval_common.finish_stats([{"error": "x"}])["stop_ratio"] is None


def test_stop_ratio_gate_is_off_by_default() -> None:
    eval_common.enforce_stop_ratio(LOW_STOP)


def test_stop_ratio_gate_rejects_below_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eval_common, "MIN_STOP_RATIO", 0.9)
    with pytest.raises(SystemExit):
        eval_common.enforce_stop_ratio(LOW_STOP)


def test_stop_ratio_gate_passes_at_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eval_common, "MIN_STOP_RATIO", 0.75)
    eval_common.enforce_stop_ratio(LOW_STOP)


def test_stop_ratio_gate_skips_summaries_without_the_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(eval_common, "MIN_STOP_RATIO", 0.9)
    eval_common.enforce_stop_ratio({"total": 100, "errors": 0})
    eval_common.enforce_stop_ratio({"stop_ratio": None})


def test_exact_match_score_reports_stop_ratio() -> None:
    rows = [
        {"correct": True, "finish_reason": "stop", "completion_tokens": 10},
        {"correct": False, "finish_reason": "length", "completion_tokens": 99},
    ]
    s = eval_common.exact_match_score(rows, total=2, errors=0)
    assert (s["finish_stop"], s["finish_length"], s["stop_ratio"]) == (
        1,
        1,
        0.5,
    )


def _completed_accuracy(stats: dict[str, object]) -> float:
    """Recombines the two conditional accuracies into completed-row accuracy."""
    stop_ratio = stats["stop_ratio"]
    assert isinstance(stop_ratio, float)
    given_stop = stats["accuracy_given_stop"] or 0.0
    given_length = stats["accuracy_given_length"] or 0.0
    assert isinstance(given_stop, float) and isinstance(given_length, float)
    return given_stop * stop_ratio + given_length * (1 - stop_ratio)


def test_finish_stats_reports_the_accuracy_decomposition() -> None:
    """Completed-row accuracy splits by finish reason, weighted by stop_ratio.

    Reporting the factors rather than their sum keeps a shift in how often the
    model fails to terminate from reading as a change in answer quality.
    """
    results = [
        {"finish_reason": "stop", "correct": True},
        {"finish_reason": "stop", "correct": True},
        {"finish_reason": "stop", "correct": True},
        {"finish_reason": "stop", "correct": False},
        {"finish_reason": "length", "correct": False},
    ]
    stats = eval_common.finish_stats(results)
    assert stats["finish_stop"] == 4
    assert stats["finish_length"] == 1
    assert stats["stop_ratio"] == 0.8
    assert stats["correct_given_stop"] == 3
    assert stats["accuracy_given_stop"] == 0.75
    assert stats["correct_given_length"] == 0
    assert stats["accuracy_given_length"] == 0.0

    # Every row here completed, so completed-row accuracy is overall accuracy.
    overall = sum(1 for r in results if r["correct"]) / len(results)
    assert overall == pytest.approx(_completed_accuracy(stats))


def test_finish_stats_decomposition_excludes_errored_rows() -> None:
    """The product is completed-row accuracy, above accuracy over everything.

    :func:`eval_common.exact_match_score` keeps errored rows in the denominator
    of the headline ``accuracy`` so dropping the hardest problems cannot inflate
    it. Those rows carry no finish reason, so they are outside this product --
    the two agree only when nothing errored.
    """
    results = [
        {"finish_reason": "stop", "correct": True},
        {"finish_reason": "length", "correct": False},
        {"error": "boom", "correct": False},  # no finish reason
    ]
    stats = eval_common.finish_stats(results)
    # 1 correct of the 2 completed.
    assert _completed_accuracy(stats) == pytest.approx(0.5)

    summary = eval_common.exact_match_score(results, total=3, errors=1)
    assert summary["accuracy"] == pytest.approx(1 / 3)
    # The gap is exactly the completion factor the summary already reports.
    completion = summary["answered"] / summary["total"]
    assert summary["accuracy"] == pytest.approx(
        _completed_accuracy(stats) * completion
    )


def test_finish_stats_decomposition_survives_a_correct_truncated_row() -> None:
    """A ``length`` row that grades correct keeps the identity exact.

    Nothing makes truncation imply a wrong grade: the graders parse whatever
    content came back without consulting ``finish_reason``, and ``strip_think``
    only removes a ``<think>`` span that was actually closed. A response cut off
    mid-reasoning therefore reaches the parser as raw reasoning text, out of
    which ``gpqa_eval`` can read a standalone option letter and ``aime_eval``
    the last integer. Weighting both conditional accuracies keeps the
    decomposition exact when that happens, where a stop-only product would
    silently drop the row.
    """
    results = [
        {"finish_reason": "stop", "correct": True},
        {"finish_reason": "stop", "correct": False},
        {"finish_reason": "length", "correct": True},  # lucky parse
        {"finish_reason": "length", "correct": False},
    ]
    stats = eval_common.finish_stats(results)
    assert stats["accuracy_given_stop"] == 0.5
    assert stats["correct_given_length"] == 1
    assert stats["accuracy_given_length"] == 0.5

    overall = sum(1 for r in results if r["correct"]) / len(results)
    assert overall == pytest.approx(_completed_accuracy(stats))
    # The stop-side factor alone would have understated it by the dropped row.
    assert stats["accuracy_given_stop"] * stats["stop_ratio"] == pytest.approx(
        0.25
    )


def test_finish_stats_counts_recombine_exactly_despite_rounding() -> None:
    """The counts, unlike the reported ratios, carry no rounding error.

    ``accuracy_given_stop`` and ``stop_ratio`` are each rounded to four places,
    so a caller needing the identity to the last bit adds the counts instead.
    """
    results = [
        {"finish_reason": "stop", "correct": i % 3 == 0} for i in range(7)
    ]
    results += [{"finish_reason": "length", "correct": False}] * 2
    stats = eval_common.finish_stats(results)

    assert stats["accuracy_given_stop"] == 0.4286  # 3/7, rounded
    correct_completed = (
        stats["correct_given_stop"] + stats["correct_given_length"]
    )
    completed = stats["finish_stop"] + stats["finish_length"]
    assert correct_completed / completed == pytest.approx(3 / 9)
    # The rounded ratios only reconstruct it approximately.
    assert _completed_accuracy(stats) == pytest.approx(3 / 9, abs=1e-4)


def test_finish_stats_takes_an_eval_specific_correctness_reader() -> None:
    """Evals that grade into another field pass their own reader.

    AA-Omniscience grades into a four-way ``verdict`` and never sets
    ``correct``; without this its stopped-row metrics would read a missing key
    and report 0 on every run.
    """
    results = [
        {"finish_reason": "stop", "verdict": "CORRECT"},
        {"finish_reason": "stop", "verdict": "INCORRECT"},
        {"finish_reason": "stop", "verdict": "NOT_ATTEMPTED"},
        {"finish_reason": "length", "verdict": "NOT_ATTEMPTED"},
    ]
    stats = eval_common.finish_stats(
        results, is_correct=lambda r: r["verdict"] == "CORRECT"
    )
    assert stats["correct_given_stop"] == 1
    assert stats["accuracy_given_stop"] == 0.3333  # 1 of 3 stopped, rounded

    # The default reader finds no ``correct`` key on these rows at all.
    assert eval_common.finish_stats(results)["correct_given_stop"] == 0


def test_finish_stats_accuracy_given_stop_is_none_without_stopped_rows() -> (
    None
):
    """No stopped rows means the ratio has no denominator, not a zero."""
    stats = eval_common.finish_stats(
        [{"finish_reason": "length", "correct": False}]
    )
    assert stats["accuracy_given_stop"] is None
    assert stats["stop_ratio"] == 0.0


def _run(
    items: list[Any],
    out_dir: Path,
    resume: bool,
    fail: frozenset[tuple[int, int]] = frozenset(),
    fail_first: frozenset[tuple[int, int]] = frozenset(),
    sleeps: list[float] | None = None,
) -> tuple[list[dict[str, Any]], int, list[tuple[int, int]]]:
    """Runs ``run_parallel``, recording each ``(repeat, prompt)`` it asks for.

    Items whose ``(repeat, prompt)`` is in ``fail`` always raise; those in
    ``fail_first`` raise the first time this call sends them. The waits
    between retry rounds are recorded in ``sleeps`` instead of slept.
    """
    called: list[tuple[int, int]] = []

    def fn(item: tuple[int, int, dict[str, Any]]) -> dict[str, Any]:
        rep, idx, _ = item
        called.append((rep, idx))
        if (rep, idx) in fail or (
            (rep, idx) in fail_first and called.count((rep, idx)) == 1
        ):
            raise RuntimeError("timeout")
        return {"repeat_index": rep, "prompt_index": idx, "correct": True}

    def on_error(
        item: tuple[int, int, dict[str, Any]], exc: Exception
    ) -> dict[str, Any]:
        rep, idx, _ = item
        return {"repeat_index": rep, "prompt_index": idx, "error": str(exc)}

    results, errors = eval_common.run_parallel(
        items,
        fn,
        on_error,
        2,
        "test",
        out_dir=str(out_dir),
        resume=resume,
        sleep=(sleeps if sleeps is not None else []).append,
    )
    return results, errors, called


def _lines(out_dir: Path) -> list[dict[str, Any]]:
    text = (out_dir / "results.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines()]


ITEMS = eval_common.expand_repeats(
    [(0, {"q": "a"}), (1, {"q": "b"}), (2, {"q": "c"})], 2
)


def _keys(rows: list[dict[str, Any]]) -> list[tuple[int, int]]:
    return sorted((r["repeat_index"], r["prompt_index"]) for r in rows)


ITEM_KEYS = sorted((rep, idx) for rep, idx, _ in ITEMS)


def test_retry_round_clears_a_transient_error(tmp_path: Path) -> None:
    sleeps: list[float] = []
    results, errors, called = _run(
        ITEMS,
        tmp_path,
        resume=False,
        fail_first=frozenset({(1, 2), (0, 1)}),
        sleeps=sleeps,
    )

    assert errors == 0
    assert sleeps == [eval_common.RETRY_FIRST_WAIT_S]
    assert called.count((1, 2)) == 2
    attempts = {
        (r["repeat_index"], r["prompt_index"]): r["attempts"] for r in results
    }
    assert attempts == {k: 2 if k in {(1, 2), (0, 1)} else 1 for k in ITEM_KEYS}
    assert not any("error" in r for r in results)
    # The file holds one row per item: the retry replaced the errored rows.
    assert _keys(_lines(tmp_path)) == ITEM_KEYS
    assert not any("error" in r for r in _lines(tmp_path))
    summary = eval_common.exact_match_score(results, len(ITEMS), errors)
    assert summary["errors"] == 0
    assert summary["retried"] == 2


def test_a_persistent_error_stays_an_error_row_and_fails_the_run(
    tmp_path: Path,
) -> None:
    sleeps: list[float] = []
    results, errors, called = _run(
        ITEMS, tmp_path, resume=False, fail=frozenset({(1, 2)}), sleeps=sleeps
    )

    rounds = eval_common.DEFAULT_RETRY_ROUNDS
    first = eval_common.RETRY_FIRST_WAIT_S
    assert sleeps == [first * 2**n for n in range(rounds)]
    assert called.count((1, 2)) == rounds + 1
    assert errors == 1
    (failed,) = [r for r in results if "error" in r]
    assert (failed["repeat_index"], failed["prompt_index"]) == (1, 2)
    assert failed["attempts"] == rounds + 1
    assert _keys(_lines(tmp_path)) == ITEM_KEYS
    assert sum("error" in r for r in _lines(tmp_path)) == 1
    summary = eval_common.exact_match_score(results, len(ITEMS), errors)
    assert summary["accuracy"] == (len(ITEMS) - 1) / len(ITEMS)
    with pytest.raises(SystemExit):
        eval_common.dump_score(str(tmp_path), summary)


def test_no_retry_rounds_keeps_a_single_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVAL_RETRY_ROUNDS", "0")
    sleeps: list[float] = []
    results, errors, called = _run(
        ITEMS,
        tmp_path,
        resume=False,
        fail_first=frozenset({(1, 2)}),
        sleeps=sleeps,
    )

    assert errors == 1
    assert sleeps == []
    assert sorted(called) == ITEM_KEYS
    assert all(r["attempts"] == 1 for r in results)
    assert _keys(_lines(tmp_path)) == ITEM_KEYS


def test_negative_retry_rounds_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVAL_RETRY_ROUNDS", "-1")
    with pytest.raises(ValueError, match="EVAL_RETRY_ROUNDS"):
        _run(ITEMS, tmp_path, resume=False)


def test_resume_skips_finished_rows_and_retries_errored_ones(
    tmp_path: Path,
) -> None:
    _, errors, _ = _run(ITEMS, tmp_path, resume=False, fail=frozenset({(1, 2)}))
    assert errors == 1
    # A kill can leave the last line half-written.
    with open(tmp_path / "results.jsonl", "a") as f:
        f.write('{"repeat_index": 1, "prompt_')

    results, errors, called = _run(ITEMS, tmp_path, resume=True)

    assert called == [(1, 2)]
    assert errors == 0
    assert len(results) == len(ITEMS)
    assert not any("error" in r for r in results)
    assert len(_lines(tmp_path)) == len(ITEMS)
    # The resumed run's try counts on from the errored run's.
    rounds = eval_common.DEFAULT_RETRY_ROUNDS
    by_key = {(r["repeat_index"], r["prompt_index"]): r for r in results}
    assert by_key[1, 2]["attempts"] == rounds + 2
    assert by_key[0, 0]["attempts"] == 1


class _Killed(BaseException):
    """Stands in for a kill: ``run_parallel`` catches only ``Exception``."""


def test_a_kill_during_a_retry_round_keeps_the_attempt_count(
    tmp_path: Path,
) -> None:
    sent: list[tuple[int, int]] = []

    def fn(item: tuple[int, int, dict[str, Any]]) -> dict[str, Any]:
        rep, idx, _ = item
        sent.append((rep, idx))
        if (rep, idx) == (1, 2):
            if sent.count((1, 2)) == 1:
                raise RuntimeError("timeout")
            raise _Killed
        return {"repeat_index": rep, "prompt_index": idx, "correct": True}

    with pytest.raises(_Killed):
        eval_common.run_parallel(
            ITEMS,
            fn,
            lambda item, exc: {
                "repeat_index": item[0],
                "prompt_index": item[1],
                "error": str(exc),
            },
            2,
            "test",
            out_dir=str(tmp_path),
            sleep=lambda s: None,
        )
    # The errored row stays until its retry writes a row of its own.
    assert _keys(_lines(tmp_path)) == ITEM_KEYS

    results, errors, _ = _run(ITEMS, tmp_path, resume=True)

    assert errors == 0
    by_key = {(r["repeat_index"], r["prompt_index"]): r for r in results}
    assert by_key[1, 2]["attempts"] == 2
    assert eval_common.count_retried(results) == 1


def test_resume_with_retries_writes_one_row_per_item(tmp_path: Path) -> None:
    _run(ITEMS, tmp_path, resume=False, fail=frozenset({(0, 1), (1, 2)}))

    sleeps: list[float] = []
    results, errors, called = _run(
        ITEMS,
        tmp_path,
        resume=True,
        fail_first=frozenset({(1, 2)}),
        sleeps=sleeps,
    )

    assert sorted(called) == [(0, 1), (1, 2), (1, 2)]
    assert errors == 0
    assert len(sleeps) == 1
    assert _keys(results) == ITEM_KEYS
    assert _keys(_lines(tmp_path)) == ITEM_KEYS
    assert not any("error" in r for r in _lines(tmp_path))
    assert eval_common.count_retried(results) == 2


def test_every_row_records_when_its_request_was_sent(tmp_path: Path) -> None:
    before = datetime.now(timezone.utc)
    results, _, _ = _run(
        ITEMS, tmp_path, resume=False, fail=frozenset({(1, 2)})
    )
    after = datetime.now(timezone.utc)

    for row in results:
        sent = datetime.fromisoformat(row["timestamp"])
        assert sent.tzinfo == timezone.utc
        assert before <= sent <= after
    assert {r["timestamp"] for r in _lines(tmp_path)} == {
        r["timestamp"] for r in results
    }

    resumed, _, _ = _run(ITEMS, tmp_path, resume=True)
    # Finished rows keep the time they were first sent.
    kept = {r["timestamp"] for r in results if "error" not in r}
    assert kept <= {r["timestamp"] for r in resumed}


def test_resume_counts_duplicate_rows(tmp_path: Path) -> None:
    # --row-ids may repeat an index; each copy is its own sample.
    items = eval_common.expand_repeats([(4, {"q": "x"}), (4, {"q": "x"})], 1)
    _run(items, tmp_path, resume=False, fail=frozenset({(0, 4)}))

    rows = _lines(tmp_path)
    assert sum("error" in r for r in rows) == 2

    (tmp_path / "results.jsonl").write_text(
        json.dumps({"repeat_index": 0, "prompt_index": 4, "correct": True})
        + "\n"
    )
    results, _, called = _run(items, tmp_path, resume=True)

    assert called == [(0, 4)]
    assert len(results) == 2


def test_resume_drops_rows_no_item_asks_for(tmp_path: Path) -> None:
    _run(ITEMS, tmp_path, resume=False)

    results, _, called = _run(ITEMS[:2], tmp_path, resume=True)

    assert called == []
    assert len(results) == 2
    assert len(_lines(tmp_path)) == 2


def test_resume_matches_rows_without_a_repeat_index(tmp_path: Path) -> None:
    # Single-pass evals (HLE, AA-Omniscience) pass (prompt_index, sample) items
    # and write rows without a repeat_index.
    (tmp_path / "results.jsonl").write_text(
        json.dumps({"prompt_index": 0, "correct": True}) + "\n"
    )
    called: list[Any] = []

    def fn(item: tuple[int, str]) -> dict[str, Any]:
        called.append(item)
        return {"prompt_index": item[0], "correct": True}

    results, _ = eval_common.run_parallel(
        [(0, "a"), (1, "b")],
        fn,
        lambda item, exc: {"prompt_index": item[0], "error": str(exc)},
        1,
        "test",
        out_dir=str(tmp_path),
        resume=True,
    )

    assert called == [(1, "b")]
    assert len(results) == 2


def test_without_resume_a_rerun_starts_over(tmp_path: Path) -> None:
    _run(ITEMS, tmp_path, resume=False)

    _, _, called = _run(ITEMS, tmp_path, resume=False)

    assert len(called) == len(ITEMS)
    assert len(_lines(tmp_path)) == len(ITEMS)


def test_resume_needs_an_out_dir() -> None:
    with pytest.raises(ValueError, match="out_dir"):
        eval_common.run_parallel(
            [], lambda item: {}, lambda item, exc: {}, 1, "test", resume=True
        )


CONFIG = {"model": "m", "seed": 7, "temperature": 1.0, "row_ids": None}


def test_prepare_out_dir_accepts_the_same_config(tmp_path: Path) -> None:
    eval_common.prepare_out_dir(str(tmp_path), CONFIG, resume=False)
    (tmp_path / "results.jsonl").write_text("")

    eval_common.prepare_out_dir(str(tmp_path), dict(CONFIG), resume=True)


def test_prepare_out_dir_rejects_a_different_config(tmp_path: Path) -> None:
    eval_common.prepare_out_dir(str(tmp_path), CONFIG, resume=False)
    (tmp_path / "results.jsonl").write_text("")

    with pytest.raises(ValueError, match="seed"):
        eval_common.prepare_out_dir(
            str(tmp_path), {**CONFIG, "seed": 8}, resume=True
        )


def test_prepare_out_dir_rejects_results_without_a_config(
    tmp_path: Path,
) -> None:
    (tmp_path / "results.jsonl").write_text("")

    with pytest.raises(ValueError, match=r"no run_config\.json"):
        eval_common.prepare_out_dir(str(tmp_path), CONFIG, resume=True)


def test_prepare_out_dir_resume_on_a_fresh_dir_records_the_config(
    tmp_path: Path,
) -> None:
    eval_common.prepare_out_dir(str(tmp_path / "new"), CONFIG, resume=True)

    recorded = json.loads((tmp_path / "new" / "run_config.json").read_text())
    assert recorded == CONFIG


def test_resumable_config_ignores_operational_options() -> None:
    params = {
        **CONFIG,
        "base_url": "http://a",
        "workers": 16,
        "out_dir": "/tmp/x",
        "resume": True,
        "metric_prefix": "GPQA",
    }

    assert eval_common.resumable_config(params) == CONFIG


def test_build_chat_kwargs_omits_extra_body_when_nothing_rides_it() -> None:
    """No ``chat_template_kwargs`` or token IDs must not add an empty one."""
    kwargs = eval_common.build_chat_kwargs(
        "m",
        [{"role": "user", "content": "hi"}],
        eval_common.GenParams(return_token_ids=False),
    )
    assert "extra_body" not in kwargs


def test_build_chat_kwargs_forwards_chat_template_kwargs_via_extra_body() -> (
    None
):
    """``chat_template_kwargs`` rides ``extra_body``"""
    params = eval_common.GenParams(
        chat_template_kwargs={"reasoning_effort": "low"},
        return_token_ids=False,
    )
    kwargs = eval_common.build_chat_kwargs(
        "m", [{"role": "user", "content": "hi"}], params
    )
    assert kwargs["extra_body"] == {
        "chat_template_kwargs": {"reasoning_effort": "low"}
    }


def test_build_chat_kwargs_requests_token_ids_via_extra_body() -> None:
    params = eval_common.GenParams(
        chat_template_kwargs={"reasoning_effort": "low"},
        return_token_ids=True,
    )
    kwargs = eval_common.build_chat_kwargs(
        "m", [{"role": "user", "content": "hi"}], params
    )
    assert kwargs["extra_body"] == {
        "chat_template_kwargs": {"reasoning_effort": "low"},
        "return_token_ids": True,
    }


def test_response_fields_reads_token_ids_off_the_choice() -> None:
    """MAX returns ``token_ids`` beside the message, an extra SDK field."""
    completion = ChatCompletion.model_validate(
        {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "Answer: A",
                        "reasoning": "hmm",
                    },
                    "token_ids": [151644, 0, 7],
                }
            ],
        }
    )
    assert eval_common.response_fields(completion.choices[0]) == {
        "response": "Answer: A",
        "reasoning": "hmm",
        "completion_token_ids": [151644, 0, 7],
    }


def test_response_fields_without_token_ids() -> None:
    choice = SimpleNamespace(message=SimpleNamespace(content="Answer: A"))
    assert eval_common.response_fields(choice) == {
        "response": "Answer: A",
        "reasoning": None,
        "completion_token_ids": None,
    }


def test_judge_does_not_request_token_ids() -> None:
    sent: dict[str, Any] = {}

    def create(**kwargs: Any) -> SimpleNamespace:
        sent.update(kwargs)
        message = SimpleNamespace(content="correct: yes")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    assert eval_common.self_judge(client, "m", "prompt")
    assert "extra_body" not in sent


def _bad_request(message: str) -> BadRequestError:
    request = httpx.Request("POST", "http://host/v1/chat/completions")
    return BadRequestError(
        message, response=httpx.Response(400, request=request), body=None
    )


class _RejectingCompletions:
    """Fails requests that ask for token IDs with ``error``, like a strict server."""

    def __init__(self, error: BadRequestError) -> None:
        self.error = error
        self.sent: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> str:
        self.sent.append(kwargs)
        if "return_token_ids" in kwargs.get("extra_body", {}):
            raise self.error
        return "response"


def test_chat_completion_drops_token_ids_a_server_rejects() -> None:
    client = _RejectingCompletions(
        _bad_request(
            "Error code: 400 - Unrecognized argument: return_token_ids"
        )
    )
    params = eval_common.GenParams(return_token_ids=True)
    messages = [{"role": "user", "content": "hi"}]

    assert eval_common.chat_completion(client, "m", messages, params) == (
        "response"
    )
    assert "extra_body" not in client.sent[1]
    # Later requests of the run share params and no longer ask.
    assert not params.return_token_ids
    eval_common.chat_completion(client, "m", messages, params)
    assert len(client.sent) == 3


def test_chat_completion_raises_other_rejections() -> None:
    client = _RejectingCompletions(_bad_request("Error code: 400 - bad model"))
    params = eval_common.GenParams(return_token_ids=True)
    with pytest.raises(BadRequestError):
        eval_common.chat_completion(
            client, "m", [{"role": "user", "content": "hi"}], params
        )
    assert params.return_token_ids
    assert len(client.sent) == 1


def _rate_limited() -> RateLimitError:
    request = httpx.Request("POST", "http://host/v1/chat/completions")
    return RateLimitError(
        "Error code: 429 - Server is at capacity",
        response=httpx.Response(429, request=request),
        body=None,
    )


class _RateLimitedCompletions:
    """Refuses the first ``refusals`` requests with HTTP 429."""

    def __init__(self, refusals: int) -> None:
        self.refusals = refusals
        self.calls = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> str:
        self.calls += 1
        if self.calls <= self.refusals:
            raise _rate_limited()
        return "response"


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def __call__(self) -> float:
        return self.now


def test_429_is_resent_with_backoff_until_it_succeeds() -> None:
    client = _RateLimitedCompletions(refusals=3)
    clock = _FakeClock()
    params = eval_common.GenParams(rate_limit_retry_s=600)
    result = eval_common._create_retrying_429(
        client, "m", [], params, sleep=clock.sleep, clock=clock
    )
    assert result == "response"
    assert clock.sleeps == [5.0, 10.0, 20.0]


def test_429_retry_gives_up_at_the_deadline() -> None:
    client = _RateLimitedCompletions(refusals=100)
    clock = _FakeClock()
    params = eval_common.GenParams(rate_limit_retry_s=100)
    with pytest.raises(RateLimitError):
        eval_common._create_retrying_429(
            client, "m", [], params, sleep=clock.sleep, clock=clock
        )
    assert clock.now == 100
    assert max(clock.sleeps) <= 60


def test_429_is_not_retried_by_default() -> None:
    client = _RateLimitedCompletions(refusals=1)
    with pytest.raises(RateLimitError):
        eval_common.chat_completion(client, "m", [], eval_common.GenParams())
    assert client.calls == 1


def test_config_json_leaves_out_the_retry_setting(tmp_path: Path) -> None:
    params = eval_common.GenParams(rate_limit_retry_s=1800)
    eval_common.dump_config(str(tmp_path), "http://host", params, [1], [1])
    config = json.loads((tmp_path / "config.json").read_text())
    assert "rate_limit_retry_s" not in config


def _rows(correct_by_question: list[list[bool]]) -> list[dict[str, Any]]:
    return [
        {"prompt_index": q, "repeat_index": r, "correct": c}
        for q, repeats in enumerate(correct_by_question)
        for r, c in enumerate(repeats)
    ]


def test_clustered_stderr_measures_spread_between_questions() -> None:
    # Two questions always right, two always wrong: repeats add no
    # information, so the SE is that of 4 independent questions.
    rows = _rows([[True] * 8, [True] * 8, [False] * 8, [False] * 8])
    summary = eval_common.exact_match_score(rows, total=32, errors=0)
    assert summary["accuracy"] == 0.5
    assert summary["stderr_binomial"] == pytest.approx(
        (0.25 / 32) ** 0.5, abs=1e-6
    )
    assert summary["stderr_clustered"] == pytest.approx(
        (0.25 / 3) ** 0.5, abs=1e-6
    )


def test_clustered_stderr_is_zero_when_every_question_scores_the_same() -> None:
    rows = _rows([[True, False]] * 5)
    assert eval_common.clustered_stderr(rows, 10) == 0.0


def test_clustered_stderr_needs_every_row_and_question_index() -> None:
    rows = _rows([[True], [False]])
    assert eval_common.clustered_stderr(rows, 3) is None
    del rows[0]["prompt_index"]
    assert eval_common.clustered_stderr(rows, 2) is None
    assert eval_common.clustered_stderr(_rows([[True, False]]), 2) is None


def test_p90_output_tokens_skips_errored_rows() -> None:
    rows: list[dict[str, Any]] = [
        {"completion_tokens": t} for t in range(1, 11)
    ]
    rows.append({"completion_tokens": 10_000, "error": "boom"})
    assert eval_common.p90_output_tokens(rows) == pytest.approx(9.1)
    assert eval_common.p90_output_tokens([]) == 0.0


def test_items_need_no_key_without_resume() -> None:
    def fn(item: dict[str, int]) -> dict[str, Any]:
        return {"value": item["value"]}

    def on_error(item: dict[str, int], exc: Exception) -> dict[str, Any]:
        return {"error": str(exc)}

    results, errors = eval_common.run_parallel(
        [{"value": 1}, {"value": 2}], fn, on_error, 2, "test"
    )
    assert errors == 0
    assert sorted(r["value"] for r in results) == [1, 2]
    assert [r["attempts"] for r in results] == [1, 1]
