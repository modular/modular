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
"""Tests for gpqa_eval's per-sample driver."""

import csv
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import eval_common
import gpqa_eval
import pytest
from eval_common import GenParams

SAMPLE = {
    "Question": "What is 2+2?",
    "Correct Answer": "four",
    "Incorrect Answer 1": "three",
    "Incorrect Answer 2": "five",
    "Incorrect Answer 3": "six",
}


class _FakeCompletions:
    def __init__(self, message: SimpleNamespace) -> None:
        self._response = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(completion_tokens=7),
        )

    def create(self, **_: Any) -> SimpleNamespace:
        return self._response


class _FakeClient:
    """Returns one canned completion for every request."""

    def __init__(self, message: SimpleNamespace) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(message))


def _infer(message: SimpleNamespace) -> dict[str, Any]:
    return gpqa_eval.infer(
        _FakeClient(message),
        "model",
        (0, 3, SAMPLE),
        GenParams(),
        root_preamble="",
        system_prompt="sys",
    )


def test_rows_keep_content_and_reasoning() -> None:
    row = _infer(SimpleNamespace(content="Answer: A", reasoning="hmm"))
    assert row["response"] == "Answer: A"
    assert row["reasoning"] == "hmm"
    assert row["prompt_index"] == 3
    assert row["completion_tokens"] == 7


def test_rows_read_reasoning_content() -> None:
    row = _infer(SimpleNamespace(content="Answer: A", reasoning_content="hmm"))
    assert row["reasoning"] == "hmm"


def test_rows_without_separate_reasoning() -> None:
    row = _infer(SimpleNamespace(content="<think>hmm</think>Answer: A"))
    assert row["response"] == "<think>hmm</think>Answer: A"
    assert row["reasoning"] is None


def test_loads_local_dataset_file(tmp_path: Path) -> None:
    # GPQA questions span lines and contain commas, so the CSV quotes them.
    row = {**SAMPLE, "Question": "Given x, y:\nwhat is x + y?"}
    path = tmp_path / "gpqa_diamond.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    assert gpqa_eval.load_gpqa_dataset(str(path)) == [row]


class _FlakyClient:
    """Answers "Answer: A", but raises for some questions.

    A question in ``fail_once`` fails its first request; one in
    ``fail_always`` fails every request.
    """

    def __init__(
        self, fail_once: set[str], fail_always: frozenset[str] = frozenset()
    ) -> None:
        self.chat = SimpleNamespace(completions=self)
        self._fail_once = set(fail_once)
        self._fail_always = fail_always

    def create(self, **kwargs: Any) -> SimpleNamespace:
        prompt = kwargs["messages"][-1]["content"]
        for question in self._fail_always:
            if question in prompt:
                raise RuntimeError("HTTP 500")
        for question in list(self._fail_once):
            if question in prompt:
                self._fail_once.discard(question)
                raise RuntimeError("HTTP 503")
        message = SimpleNamespace(content="Answer: A", reasoning=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(completion_tokens=5),
        )


QUESTIONS = [(i, {**SAMPLE, "Question": f"Question {i}?"}) for i in range(6)]


def _run_gpqa(client: _FlakyClient, out_dir: Path) -> dict[str, Any]:
    results, summary = gpqa_eval.run_eval(
        client,
        QUESTIONS,
        "model",
        repeats=1,
        workers=2,
        params=GenParams(seed=1),
        root_preamble="",
        system_prompt="sys",
        out_dir=str(out_dir),
    )
    eval_common.write_outputs(str(out_dir), results, summary, "GPQA")
    return summary


@pytest.fixture
def default_error_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eval_common, "RETRY_FIRST_WAIT_S", 0.0)
    monkeypatch.delenv("EVAL_RETRY_ROUNDS", raising=False)
    monkeypatch.setattr(eval_common, "MAX_ERROR_RATE", 0.0)
    monkeypatch.delenv("GITHUB_ENV", raising=False)


@pytest.mark.usefixtures("default_error_policy")
def test_transient_endpoint_errors_are_retried_into_a_valid_run(
    tmp_path: Path,
) -> None:
    client = _FlakyClient(fail_once={"Question 1?", "Question 4?"})

    summary = _run_gpqa(client, tmp_path)

    assert summary["errors"] == 0
    assert summary["retried"] == 2
    assert summary["total"] == len(QUESTIONS)


@pytest.mark.usefixtures("default_error_policy")
def test_an_item_that_always_fails_fails_the_run(tmp_path: Path) -> None:
    client = _FlakyClient(
        fail_once={"Question 1?"}, fail_always=frozenset({"Question 4?"})
    )

    with pytest.raises(SystemExit):
        _run_gpqa(client, tmp_path)

    # The failed run still leaves its score and every row behind.
    written = (tmp_path / "score.json").read_text()
    assert '"errors": 1' in written
    assert '"retried": 2' in written
