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
"""Runs specimen suites with the plugin and checks what each run leaves.

A specimen suite is written with the plugin and runs in its own pytest
session, against a stub endpoint that this process serves. The tests here
are plain pytest tests: they read the results file, the exit code and the
output of that session. The plugin never judges its own tests.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest
from test_common.endpoint_behavior.plugin import EXIT_INCOMPLETE
from test_common.endpoint_behavior.results import (
    LINE_LIMIT,
    first_line,
    read_results,
)
from test_common.endpoint_behavior.specimens import (
    specimen_dies,
    specimen_helpers,
    specimen_outage,
    specimen_outage_in_fixture,
    specimen_pass,
    specimen_profile,
    specimen_rows,
)
from test_common.endpoint_behavior.specimens.endpoint_script import (
    OUTAGE,
    EndpointScript,
    message_text,
)
from test_common.endpoint_behavior.specimens.expectations import declared_rows
from test_common.endpoint_client.stub_server import JsonReply, StubServer

AUTO_MODE = ("--asyncio-mode=auto",)
FIXTURE_SCOPE = ("-o", "asyncio_default_fixture_loop_scope=session")
TEST_SCOPE = ("-o", "asyncio_default_test_loop_scope=session")
ONE_LOOP = (*AUTO_MODE, *FIXTURE_SCOPE, *TEST_SCOPE)
USAGE_ERROR = 4
# A session that takes longer than this hangs.
SESSION_LIMIT_SECONDS = 120

PREAMBLE = """
import asyncio

import pytest
from test_common.endpoint_behavior.gate import ResultType
from test_common.endpoint_behavior.markers import behavior_test, group
"""


@dataclass
class SpecimenRun:
    """One pytest session with the plugin, and what it left behind."""

    returncode: int
    output: str
    records: list[dict[str, object]]

    @property
    def rows(self) -> dict[str, dict[str, object]]:
        """The result rows by test id, in file order."""
        ids = [
            str(record["test_id"])
            for record in self.records
            if record["record"] == "result"
        ]
        # A dictionary would hide a second row of one test.
        assert len(ids) == len(set(ids)), f"a test has two rows: {ids}"
        return {
            str(record["test_id"]): record
            for record in self.records
            if record["record"] == "result"
        }

    @property
    def conclusion(self) -> dict[str, object]:
        """The last line of the file, which must be the conclusion."""
        assert self.records[-1]["record"] == "conclusion", self.output
        return self.records[-1]

    def field(self, name: str) -> list[object]:
        """One field of every row, in file order."""
        return [row[name] for row in self.rows.values()]


def _text(output: str | bytes | None) -> str:
    """The output of a session that was stopped, which can be bytes."""
    if output is None:
        return ""
    return (
        output if isinstance(output, str) else output.decode(errors="replace")
    )


def specimen_path(suite: ModuleType | Path) -> Path:
    return suite if isinstance(suite, Path) else Path(str(suite.__file__))


def run_specimen(
    suite: ModuleType | Path,
    scratch: Path,
    *arguments: str,
    url: str | None,
    one_loop: tuple[str, ...] = ONE_LOOP,
    only: str | None = None,
    model: str | None = "stub-model",
) -> SpecimenRun:
    """Runs a specimen suite in its own pytest session.

    Args:
        suite: The specimen module, or the path of a test file.
        scratch: A directory for the results file and pytest's root.
        *arguments: More pytest arguments.
        url: The endpoint URL, or ``None`` to leave the flags out.
        one_loop: The arguments that give the session one event loop.
        only: The name of one test function, to give pytest its node id in
            place of the file.
        model: The model name, or ``None`` to leave the flag out, as a run
            with a profile does.

    Returns:
        What the session returned and wrote.
    """
    path = specimen_path(suite)
    results = scratch / "results.jsonl"
    results.unlink(missing_ok=True)
    endpoint = [] if url is None else ["--url", url]
    if url is not None and model is not None:
        endpoint += ["--model", model]
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(path) if only is None else f"{path}::{only}",
                "-p",
                "test_common.endpoint_behavior.plugin",
                "-p",
                "no:cacheprovider",
                # The session must not read the configuration or a conftest of
                # the directory that holds the specimen.
                f"--rootdir={scratch}",
                "--noconftest",
                f"--results-file={results}",
                "--recovery-wait=0.3",
                *endpoint,
                *one_loop,
                *arguments,
            ],
            capture_output=True,
            text=True,
            cwd=scratch,
            timeout=SESSION_LIMIT_SECONDS,
            # The session imports what this test imports, and a plugin that a
            # test wrote to the scratch directory.
            env=os.environ
            | {"PYTHONPATH": os.pathsep.join([str(scratch), *sys.path])},
        )
    except subprocess.TimeoutExpired as hung:
        pytest.fail(
            f"The session of {path.name} did not end within"
            f" {SESSION_LIMIT_SECONDS} s. Its output until then:\n"
            f"{_text(hung.stdout)}{_text(hung.stderr)}"
        )
    return SpecimenRun(
        returncode=completed.returncode,
        output=completed.stdout + completed.stderr,
        records=read_results(results) if results.exists() else [],
    )


def assert_rows_as_declared(run: SpecimenRun, suite: ModuleType) -> None:
    declared = declared_rows(suite)
    assert sorted(run.rows) == sorted(declared), run.output
    for test_id, fields in declared.items():
        row = run.rows[test_id]
        for name, expected in fields.items():
            if name == "error" and isinstance(expected, str):
                assert expected in str(row[name]), (test_id, row)
            else:
                assert row[name] == expected, (test_id, name, row)


@pytest.fixture
def server() -> Iterator[StubServer]:
    with StubServer() as stub:
        stub.responder = EndpointScript()
        yield stub


@pytest.fixture(scope="module")
def rows_run(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SpecimenRun]:
    with StubServer() as stub:
        stub.responder = EndpointScript()
        yield run_specimen(
            specimen_rows, tmp_path_factory.mktemp("rows"), url=stub.url
        )


def test_every_row_is_as_its_test_declares(rows_run: SpecimenRun) -> None:
    assert_rows_as_declared(rows_run, specimen_rows)


def line_of(module: ModuleType, text: str) -> int:
    """Finds the one line of a specimen module that holds a text."""
    assert module.__file__ is not None
    lines = Path(module.__file__).read_text().splitlines()
    (number,) = [
        number for number, line in enumerate(lines, start=1) if text in line
    ]
    return number


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ("", ""),
        ("one\ntwo", "one"),
        ("x" * LINE_LIMIT, "x" * LINE_LIMIT),
        ("x" * (LINE_LIMIT + 1), "x" * (LINE_LIMIT - 3) + "..."),
    ],
)
def test_first_line_is_cut_at_the_limit(text: str, line: str) -> None:
    assert first_line(text) == line


def test_error_of_a_row_is_one_line_within_the_limit(
    rows_run: SpecimenRun,
) -> None:
    errors = [
        str(row["error"]) for row in rows_run.rows.values() if row["error"]
    ]

    assert errors
    assert all(first_line(error) == error for error in errors)
    # pytest adds the values of this assert on further lines.
    failed_assert = rows_run.rows["specimen_rows/failed_assert"]
    assert str(failed_assert["error"]).startswith("AssertionError: assert ")


def test_row_of_an_exception_names_the_line_in_the_test_file(
    rows_run: SpecimenRun,
) -> None:
    rows = rows_run.rows
    line = line_of(specimen_rows, 'assert response.content == "something else"')

    assert str(rows["specimen_rows/failed_assert"]["location"]).endswith(
        f"specimen_rows.py:{line}"
    )
    # An error that is not an exception has no line.
    assert rows["specimen_rows/no_report"]["location"] is None
    assert all(
        row["location"] is None
        for row in rows.values()
        if row["status"] != "error"
    )


def test_rows_carry_the_fields_that_every_test_has(
    rows_run: SpecimenRun,
) -> None:
    rows = list(rows_run.rows.values())

    assert rows_run.field("position") == list(range(1, len(rows) + 1))
    for row in rows:
        group, _, name = str(row["test_id"]).partition("/")
        assert (group, bool(name)) == (row["group"], True)
        assert row["description"]
        assert (row["status"] == "ok") == (row["value"] is not None)
        assert (row["status"] == "error") == (row["error"] is not None)
        # Without a profile, the default in the marker is the baseline.
        assert row["baseline"] == row["default"]
        assert (row["reason"], row["deadline"]) == (None, None)
        reached_call = row["phase"] != "setup"
        assert isinstance(row["duration_s"], float) == reached_call


def test_file_starts_with_the_run_and_ends_with_the_conclusion(
    rows_run: SpecimenRun,
) -> None:
    kinds = [record["record"] for record in rows_run.records]
    run_record = rows_run.records[0]
    outcomes = rows_run.field("outcome")

    assert kinds == ["run", *["result"] * (len(kinds) - 2), "conclusion"]
    assert str(run_record["url"]).startswith("http://127.0.0.1:")
    assert (run_record["model"], run_record["profile"]) == ("stub-model", None)
    assert run_record["parameters"] == {
        "model": "stub-model",
        "max_context_length": None,
        "max_output_tokens": None,
    }
    assert isinstance(run_record["seed"], int)
    assert f"\nseed: {run_record['seed']}\n" in rows_run.output
    assert (run_record["selection"], run_record["partial"]) == ([], False)
    assert run_record["arguments"] == [str(specimen_path(specimen_rows))]
    assert run_record["keyword_filter"] is None
    assert run_record["marker_filter"] is None
    assert run_record["groups"] == {
        "specimen_rows": None,
        "streaming": "One streamed request that two tests observe",
        "tool_calling": "Tool calling through the chat completions API",
        "exchanges": "The client's list of exchanges is the history of the run",
        "json_output": None,
    }
    assert rows_run.conclusion["conclusion"] == "fail"
    assert rows_run.conclusion["counts"] == {
        outcome: outcomes.count(outcome) for outcome in set(outcomes)
    }


def test_mismatch_and_error_show_as_failed_tests(rows_run: SpecimenRun) -> None:
    assert rows_run.returncode == 1
    assert (
        "specimen_rows/verdict_that_differs: the result False does not"
        " match the baseline True" in rows_run.output
    )
    assert (
        "specimen_rows/number_below_its_interval: the result 0.5 does not"
        " match the baseline '[0.8, 1]' (below)" in rows_run.output
    )
    assert (
        "specimen_rows/no_report: the test returned without a report"
        in rows_run.output
    )
    assert "conclusion: fail" in rows_run.output


def test_run_that_matches_everywhere_passes(
    server: StubServer, tmp_path: Path
) -> None:
    run = run_specimen(specimen_pass, tmp_path, url=server.url)

    assert run.returncode == 0, run.output
    assert_rows_as_declared(run, specimen_pass)
    assert run.conclusion["conclusion"] == "pass"
    # One health check before the first test and one after each test.
    assert len(server.requests) == 3 + 1 + 3


def test_api_key_comes_from_the_environment(
    server: StubServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ENDPOINT_API_KEY", "specimen-key")

    run = run_specimen(specimen_pass, tmp_path, url=server.url)

    assert run.returncode == 0, run.output
    assert {
        request.headers.get("authorization") for request in server.requests
    } == {"Bearer specimen-key"}


def test_loop_counts_attempts_and_not_faults_of_the_endpoint_or_the_test(
    server: StubServer, tmp_path: Path
) -> None:
    run = run_specimen(specimen_helpers, tmp_path, url=server.url)

    assert_rows_as_declared(run, specimen_helpers)
    # The loop of five attempts stopped at the attempt that the endpoint
    # failed, and the health check after the test let the run go on.
    sent = [message_text(request) for request in server.requests]
    assert sent.count("answer with status 500") == 1
    # The loop of three attempts stopped at the attempt with the mistake.
    assert sent.count("hello") == 2 + 1 + 2
    # The location is the line of the attempt and not the line of the loop.
    mistake = run.rows["specimen_helpers/mistake_in_a_loop"]
    line = line_of(specimen_helpers, "raise ValueError(")
    assert str(mistake["location"]).endswith(f"specimen_helpers.py:{line}")
    # The row cuts the long text of the exception, and keeps the counts
    # that come before it.
    error = str(mistake["error"])
    assert (len(error), error[-6:]) == (LINE_LIMIT, "xxx...")
    assert run.conclusion["counts"] == {"match": 3, "error": 2}


def test_seed_gives_a_test_the_same_inputs_in_every_run(
    server: StubServer, tmp_path: Path
) -> None:
    first = "specimen_helpers/random_input"
    second = "specimen_helpers/other_random_input"

    def values(*arguments: str) -> dict[str, object]:
        run = run_specimen(
            specimen_helpers, tmp_path, *arguments, url=server.url
        )
        return {
            test_id: row["value"]
            for test_id, row in run.rows.items()
            if test_id in (first, second)
        }

    seeded = values("--seed", "7")

    assert seeded[first] != seeded[second]
    assert values("--seed", "7") == seeded
    # The inputs of a test do not depend on the tests that ran before it.
    assert values("--seed", "7", "--tests", second) == {second: seeded[second]}
    assert values("--seed", "8")[first] != seeded[first]


def test_run_without_a_seed_picks_one_that_repeats_it(
    server: StubServer, tmp_path: Path
) -> None:
    picked = run_specimen(specimen_helpers, tmp_path, url=server.url)
    seed = picked.records[0]["seed"]
    again = run_specimen(
        specimen_helpers, tmp_path, "--seed", str(seed), url=server.url
    )

    assert isinstance(seed, int)
    assert again.records[0]["seed"] == seed
    assert again.field("value") == picked.field("value")


@pytest.mark.parametrize("seed", ["-1", str(2**32)])
def test_seed_outside_the_range_is_refused(
    server: StubServer, tmp_path: Path, seed: str
) -> None:
    run = run_specimen(
        specimen_helpers, tmp_path, "--seed", seed, url=server.url
    )

    assert run.returncode == USAGE_ERROR, run.output
    assert f"--seed is {seed} and not from 0 to 4294967295." in run.output
    assert not server.requests


def test_largest_seed_is_accepted(server: StubServer, tmp_path: Path) -> None:
    run = run_specimen(
        specimen_helpers, tmp_path, "--seed", str(2**32 - 1), url=server.url
    )

    assert run.records[0]["seed"] == 2**32 - 1


@pytest.mark.parametrize(
    ("names", "ids"),
    [
        (["tool_calling"], ["tool_calling/required_produces_call"]),
        (["chat/finish_reason"], ["chat/finish_reason"]),
        (
            ["tool_calling", "chat/answers"],
            ["chat/answers", "tool_calling/required_produces_call"],
        ),
    ],
)
def test_selection_runs_the_named_tests_and_groups(
    server: StubServer, tmp_path: Path, names: list[str], ids: list[str]
) -> None:
    flags = [flag for name in names for flag in ("--tests", name)]

    run = run_specimen(specimen_pass, tmp_path, *flags, url=server.url)

    assert run.returncode == 0, run.output
    assert list(run.rows) == ids
    assert run.records[0]["selection"] == names
    assert run.records[0]["partial"] is True


def test_keyword_filter_marks_the_run_as_partial(
    server: StubServer, tmp_path: Path
) -> None:
    run = run_specimen(specimen_pass, tmp_path, "-k", "answers", url=server.url)

    assert list(run.rows) == ["chat/answers"]
    assert run.records[0]["partial"] is True
    assert run.records[0]["keyword_filter"] == "answers"


def test_marker_filter_marks_the_run_as_partial(
    server: StubServer, tmp_path: Path
) -> None:
    suite = tmp_path / "test_marked.py"
    suite.write_text(
        PREAMBLE
        + textwrap.dedent(
            """
            @behavior_test(
                description="A test without the mark",
                result=ResultType.VERDICT,
                default=True,
            )
            async def test_first(report):
                report.verdict(True)


            @pytest.mark.filterwarnings("ignore")
            @behavior_test(
                description="A test with the mark",
                result=ResultType.VERDICT,
                default=True,
            )
            async def test_second(report):
                report.verdict(True)
            """
        )
    )

    run = run_specimen(
        suite, tmp_path, "-m", "not filterwarnings", url=server.url
    )

    assert list(run.rows) == ["marked/first"]
    assert run.records[0]["partial"] is True
    assert run.records[0]["marker_filter"] == "not filterwarnings"


def test_filter_that_leaves_no_test_writes_no_results_file(
    server: StubServer, tmp_path: Path
) -> None:
    run = run_specimen(
        specimen_pass, tmp_path, "-k", "no_such_test", url=server.url
    )

    assert run.returncode == pytest.ExitCode.NO_TESTS_COLLECTED
    assert (run.records, server.requests) == ([], [])


def test_run_does_not_go_on_after_a_file_that_fails_to_import(
    server: StubServer, tmp_path: Path
) -> None:
    (tmp_path / "test_broken.py").write_text("import no_such_module\n")

    run = run_specimen(
        specimen_pass,
        tmp_path,
        str(tmp_path / "test_broken.py"),
        "--continue-on-collection-errors",
        url=server.url,
    )

    assert run.returncode == USAGE_ERROR, run.output
    assert "A test file failed to import" in run.output
    assert (run.records, server.requests) == ([], [])


def test_node_id_marks_the_run_as_partial(
    server: StubServer, tmp_path: Path
) -> None:
    run = run_specimen(
        specimen_pass, tmp_path, url=server.url, only="test_answers"
    )

    assert run.returncode == 0, run.output
    assert list(run.rows) == ["chat/answers"]
    assert run.records[0]["partial"] is True
    assert run.records[0]["arguments"] == [
        f"{specimen_path(specimen_pass)}::test_answers"
    ]


def test_plugin_that_drops_tests_marks_the_run_as_partial(
    server: StubServer, tmp_path: Path
) -> None:
    # The plugin that splits a target into shards drops tests in this way.
    (tmp_path / "keep_one.py").write_text(
        "def pytest_collection_modifyitems(items):\n    del items[1:]\n"
    )

    run = run_specimen(
        specimen_pass, tmp_path, "-p", "keep_one", url=server.url
    )

    assert run.returncode == 0, run.output
    assert list(run.rows) == ["chat/answers"]
    assert run.records[0]["partial"] is True


def test_arguments_are_relative_to_the_root_directory(
    server: StubServer, tmp_path: Path
) -> None:
    suite = tmp_path / "test_case.py"
    suite.write_text(
        PREAMBLE
        + textwrap.dedent(
            """
            @behavior_test(description="A test", result=ResultType.VERDICT, default=True)
            async def test_answers(report):
                report.verdict(True)
            """
        )
    )

    run = run_specimen(suite, tmp_path, url=server.url, only="test_answers")

    assert run.returncode == 0, run.output
    assert run.records[0]["arguments"] == ["test_case.py::test_answers"]


def test_id_without_its_parameter_selects_every_parameter(
    server: StubServer, tmp_path: Path
) -> None:
    name = "specimen_rows/number_of_each_parameter"

    run = run_specimen(specimen_rows, tmp_path, "--tests", name, url=server.url)

    assert list(run.rows) == [f"{name}[1]", f"{name}[2]"]
    assert run.field("outcome") == ["match", "mismatch"]
    assert run.records[0]["partial"] is True


def test_selection_that_names_nothing_stops_the_run(
    server: StubServer, tmp_path: Path
) -> None:
    run = run_specimen(
        specimen_pass, tmp_path, "--tests", "chat/missing", url=server.url
    )

    assert run.returncode == USAGE_ERROR
    assert "--tests names no test id and no group: chat/missing" in run.output
    assert (run.records, server.requests) == ([], [])


def test_endpoint_that_stays_down_stops_the_run(
    server: StubServer, tmp_path: Path
) -> None:
    run = run_specimen(specimen_outage, tmp_path, url=server.url)
    texts = [message_text(request) for request in server.requests]

    assert run.returncode == 1, run.output
    assert_rows_as_declared(run, specimen_outage)
    assert run.conclusion["conclusion"] == "fail"
    assert run.conclusion["counts"] == {"match": 1, "error": 1, "not_run": 2}
    # After the outage the endpoint only gets health checks.
    assert set(texts[texts.index(OUTAGE) + 1 :]) == {"ping"}


def test_endpoint_that_recovers_lets_the_run_go_on(
    server: StubServer, tmp_path: Path
) -> None:
    server.responder = EndpointScript(failures=2)

    run = run_specimen(specimen_outage, tmp_path, url=server.url)

    assert run.returncode == 1, run.output
    assert run.field("status") == ["ok", "error", "ok", "ok"]
    assert run.field("position") == [1, 2, 3, 4]
    assert run.conclusion["conclusion"] == "fail"


def test_error_of_a_failed_health_check_is_one_line_within_the_limit(
    server: StubServer, tmp_path: Path
) -> None:
    # With status 200 and an error body, the detail of the health check is
    # the message of the server.
    message = f"the first line {'x' * 300}\nthe second line"
    server.responder = EndpointScript(
        failures=2,
        down_reply=JsonReply({"error": {"message": message}}, status=200),
    )

    run = run_specimen(specimen_outage, tmp_path, url=server.url)

    error = str(run.rows["specimen_outage/breaks_the_endpoint"]["error"])
    assert error.startswith(
        "the endpoint failed the health check after the test:"
    )
    assert "the first line xxx" in error
    assert (len(error), error[-6:]) == (LINE_LIMIT, "xxx...")
    # pytest's output has the whole text of the endpoint.
    assert "the second line" in run.output


def test_endpoint_that_is_down_before_the_run_is_incomplete(
    server: StubServer, tmp_path: Path
) -> None:
    server.responder = EndpointScript(down=True)

    run = run_specimen(specimen_pass, tmp_path, url=server.url)

    assert run.returncode == EXIT_INCOMPLETE, run.output
    assert run.field("status") == ["not_run"] * 3
    assert run.field("position") == [None] * 3
    assert run.conclusion["conclusion"] == "incomplete"
    assert "failed the health check before the first test" in run.output
    assert len(server.requests) == 1


def test_outage_inside_a_fixture_is_checked_before_the_next_test(
    server: StubServer, tmp_path: Path
) -> None:
    run = run_specimen(specimen_outage_in_fixture, tmp_path, url=server.url)

    assert run.returncode == 1, run.output
    assert_rows_as_declared(run, specimen_outage_in_fixture)


def test_run_that_dies_keeps_the_rows_it_wrote(
    server: StubServer, tmp_path: Path
) -> None:
    run = run_specimen(specimen_dies, tmp_path, url=server.url)

    assert run.returncode == 3
    assert [record["record"] for record in run.records] == ["run", "result"]
    assert list(run.rows) == ["specimen_dies/finishes"]


COLLECTION_PROBLEMS = {
    "it has no @behavior_test marker": """
        async def test_plain(report):
            report.verdict(True)
    """,
    "it has no description": """
        @behavior_test(description=" ", result=ResultType.VERDICT, default=True)
        async def test_blank(report):
            report.verdict(True)
    """,
    "its result type 'verdict' is not a ResultType": """
        @behavior_test(description="A test", result="verdict", default=True)
        async def test_untyped(report):
            report.verdict(True)
    """,
    "its default is not a verdict: 'yes' is not True or False": """
        @behavior_test(description="A test", result=ResultType.VERDICT, default="yes")
        async def test_default(report):
            report.verdict(True)
    """,
    "its default is not a number: [0.9, 1] is not an interval as a quoted": """
        @behavior_test(description="A test", result=ResultType.NUMBER, default=[0.9, 1])
        async def test_default(report):
            report.number(1)
    """,
    "its default is not a category: 'rejected' is not a list of labels": """
        @behavior_test(description="A test", result=ResultType.CATEGORY, default="rejected")
        async def test_default(report):
            report.category("rejected")
    """,
    "its id chat/answers is also the id of": """
        @group(description="One group", name="chat")
        class TestFirst:
            @behavior_test(description="A test", result=ResultType.VERDICT, default=True)
            async def test_answers(self, report):
                report.verdict(True)

        @group(description="One group", name="chat")
        class TestSecond:
            @behavior_test(description="A test", result=ResultType.VERDICT, default=True)
            async def test_answers(self, report):
                report.verdict(True)
    """,
    "its group chat has another description at": """
        @group(description="One group", name="chat")
        class TestFirst:
            @behavior_test(description="A test", result=ResultType.VERDICT, default=True)
            async def test_answers(self, report):
                report.verdict(True)

        @group(description="Another group", name="chat")
        class TestSecond:
            @behavior_test(description="A test", result=ResultType.VERDICT, default=True)
            async def test_stops(self, report):
                report.verdict(True)
    """,
    "its name 'Answers' has characters other than": """
        @behavior_test(description="A test", result=ResultType.VERDICT, default=True)
        async def test_Answers(report):
            report.verdict(True)
    """,
    "its parameter id '0.5' has characters other than": """
        @pytest.mark.parametrize("rate", [0.5])
        @behavior_test(description="A test", result=ResultType.NUMBER, default="any")
        async def test_rate(rate, report):
            report.number(rate)
    """,
    "its group has no description": """
        @group(description="")
        class TestGroup:
            @behavior_test(description="A test", result=ResultType.VERDICT, default=True)
            async def test_answers(self, report):
                report.verdict(True)
    """,
    "its group name 'Tool Calling' has characters other than": """
        @group(description="A group", name="Tool Calling")
        class TestGroup:
            @behavior_test(description="A test", result=ResultType.VERDICT, default=True)
            async def test_answers(self, report):
                report.verdict(True)
    """,
    "its pending flag 'yes' is not True or False": """
        @behavior_test(description="A test", result=ResultType.VERDICT, default=True, pending="yes")
        async def test_flag(report):
            report.verdict(True)
    """,
    "it has a deadline and is not marked pending": """
        @behavior_test(description="A test", result=ResultType.VERDICT, default=True, deadline="2027-01-15")
        async def test_deadline(report):
            report.verdict(True)
    """,
    "its deadline 'soon' is not a date such as 2027-01-15": """
        @behavior_test(description="A test", result=ResultType.VERDICT, default=True, pending=True, deadline="soon")
        async def test_deadline(report):
            report.verdict(True)
    """,
    "it is not an async def": """
        @behavior_test(description="A test", result=ResultType.VERDICT, default=True)
        def test_sync(client, report):
            report.verdict(asyncio.run(client.chat([])).ok)
    """,
    "its asyncio marker asks for the function loop": """
        @pytest.mark.asyncio(loop_scope="function")
        @behavior_test(description="A test", result=ResultType.VERDICT, default=True)
        async def test_own_loop(client, report):
            report.verdict((await client.chat([])).ok)
    """,
}


@pytest.mark.parametrize("message", COLLECTION_PROBLEMS)
def test_test_that_breaks_a_rule_stops_the_run_at_collection(
    server: StubServer, tmp_path: Path, message: str
) -> None:
    suite = tmp_path / "test_case.py"
    suite.write_text(PREAMBLE + textwrap.dedent(COLLECTION_PROBLEMS[message]))

    run = run_specimen(suite, tmp_path, url=server.url)

    assert run.returncode == USAGE_ERROR, run.output
    assert "These tests cannot run as endpoint behavior tests" in run.output
    assert message in run.output
    assert (run.records, server.requests) == ([], [])


@pytest.mark.parametrize(
    ("one_loop", "message"),
    [
        (
            AUTO_MODE,
            "asyncio_default_fixture_loop_scope is None and not 'session'",
        ),
        (
            (*AUTO_MODE, *FIXTURE_SCOPE),
            "asyncio_default_test_loop_scope is 'function' and not 'session'",
        ),
        (
            ("--asyncio-mode=strict", *FIXTURE_SCOPE, *TEST_SCOPE),
            "The asyncio mode is not auto",
        ),
        (
            (
                "--asyncio-mode=strict",
                "-o",
                "asyncio_mode=auto",
                *FIXTURE_SCOPE,
                *TEST_SCOPE,
            ),
            "The asyncio mode is not auto",
        ),
        (("-p", "no:asyncio"), "pytest-asyncio is not active"),
    ],
)
def test_session_without_one_event_loop_does_not_start(
    server: StubServer, tmp_path: Path, one_loop: tuple[str, ...], message: str
) -> None:
    run = run_specimen(
        specimen_pass, tmp_path, url=server.url, one_loop=one_loop
    )

    assert run.returncode == USAGE_ERROR, run.output
    assert message in run.output
    assert "pytest-asyncio 0.26 or newer" in run.output
    assert (run.records, server.requests) == ([], [])


PASS_PROFILE = """\
profile: pass-profile
description: A profile whose rows the passing specimen matches
parameters:
  model: specimen-model
  max_context_length: 4096
  max_output_tokens: 512
baselines:
  chat/answers:
    expect: true
  chat/finish_reason:
    expect: {one_of: [stop]}
  tool_calling/required_produces_call:
    expect: true
"""


def profile_flags(
    scratch: Path,
    text: str = specimen_profile.PROFILE,
    name: str = specimen_profile.PROFILE_NAME,
) -> tuple[str, ...]:
    """Writes a profile file and returns the flags that name it."""
    directory = scratch / "profiles"
    directory.mkdir(exist_ok=True)
    (directory / f"{name}.yaml").write_text(text)
    return ("--profile", name, "--profiles-dir", str(directory))


@pytest.fixture(scope="module")
def profile_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[SpecimenRun]:
    scratch = tmp_path_factory.mktemp("profile")
    with StubServer() as stub:
        stub.responder = EndpointScript()
        yield run_specimen(
            specimen_profile,
            scratch,
            *profile_flags(scratch),
            url=stub.url,
            model=None,
        )


def test_profile_judges_every_row_as_its_test_declares(
    profile_run: SpecimenRun,
) -> None:
    assert_rows_as_declared(profile_run, specimen_profile)


def test_run_record_names_the_profile_and_its_parameters(
    profile_run: SpecimenRun,
) -> None:
    run_record = profile_run.records[0]

    assert run_record["profile"] == specimen_profile.PROFILE_NAME
    assert run_record["model"] == specimen_profile.MODEL
    assert run_record["parameters"] == {
        "model": specimen_profile.MODEL,
        "max_context_length": 4096,
        "max_output_tokens": 512,
    }
    # Every row of the profile has a test in the run.
    assert run_record["partial"] is False


def test_overdue_result_fails_the_run_and_shows_as_a_failed_test(
    profile_run: SpecimenRun,
) -> None:
    outcomes = profile_run.field("outcome")

    assert profile_run.returncode == 1
    assert profile_run.conclusion["conclusion"] == "fail"
    assert profile_run.conclusion["counts"] == {
        outcome: outcomes.count(outcome) for outcome in set(outcomes)
    }
    assert {"pending", "overdue"} <= set(outcomes)
    assert (
        "specimen_profile/pending_row_after_its_deadline: the result True is"
        " pending, and its deadline 2000-01-01 has passed" in profile_run.output
    )
    assert "profile: specimen-profile" in profile_run.output


def test_row_without_a_reason_is_named_and_does_not_fail(
    profile_run: SpecimenRun,
) -> None:
    row = profile_run.rows["specimen_profile/row_that_differs_without_a_reason"]

    assert (row["outcome"], row["baseline"], row["default"]) == (
        "match",
        False,
        True,
    )
    assert (
        "note: 1 row(s) of the profile expect another value than the default"
        " and give no reason:"
        " specimen_profile/row_that_differs_without_a_reason"
        in profile_run.output
    )


def test_test_without_a_baseline_does_not_run(profile_run: SpecimenRun) -> None:
    row = profile_run.rows["specimen_profile/no_row"]

    assert (row["status"], row["phase"]) == ("error", "setup")
    assert (row["value"], row["duration_s"]) == (None, None)
    assert (
        "the profile specimen-profile has no row for this test"
        in profile_run.output
    )


def test_profile_gives_the_model_name_of_every_request(
    server: StubServer, tmp_path: Path
) -> None:
    flags = profile_flags(tmp_path, PASS_PROFILE, "pass-profile")

    run = run_specimen(
        specimen_pass, tmp_path, *flags, url=server.url, model=None
    )
    bodies = [request.json() for request in server.requests]

    assert run.returncode == 0, run.output
    assert run.conclusion["counts"] == {"match": 3}
    assert all(
        isinstance(body, dict) and body["model"] == "specimen-model"
        for body in bodies
    )


def test_profile_with_every_row_pending_passes(
    server: StubServer, tmp_path: Path
) -> None:
    text = PASS_PROFILE.replace("expect: true", "expect: pending").replace(
        "expect: {one_of: [stop]}", "expect: pending"
    )
    flags = profile_flags(tmp_path, text, "pass-profile")

    run = run_specimen(
        specimen_pass, tmp_path, *flags, url=server.url, model=None
    )

    assert run.returncode == 0, run.output
    assert run.field("status") == ["ok"] * 3
    assert run.conclusion["conclusion"] == "pass"
    assert run.conclusion["counts"] == {"pending": 3}


def test_row_without_a_test_marks_the_run_as_partial(
    server: StubServer, tmp_path: Path
) -> None:
    # A run that was given one file of a suite has rows without a test.
    text = PASS_PROFILE + "  vision/image_input_accepted:\n    expect: true\n"
    flags = profile_flags(tmp_path, text, "pass-profile")

    run = run_specimen(
        specimen_pass, tmp_path, *flags, url=server.url, model=None
    )

    assert run.returncode == 0, run.output
    assert list(run.rows) == [
        "chat/answers",
        "chat/finish_reason",
        "tool_calling/required_produces_call",
    ]
    assert run.records[0]["partial"] is True
    assert (
        "partial: the profile has 1 row(s) without a test in the collected"
        " files: vision/image_input_accepted" in run.output
    )


@pytest.mark.parametrize(
    "filter_flags",
    [("--tests", "chat/answers"), ("-k", "answers")],
    ids=["selection", "keyword"],
)
def test_row_of_a_deselected_test_is_not_a_row_without_a_test(
    server: StubServer, tmp_path: Path, filter_flags: tuple[str, ...]
) -> None:
    text = PASS_PROFILE + "  vision/image_input_accepted:\n    expect: true\n"
    flags = profile_flags(tmp_path, text, "pass-profile")

    run = run_specimen(
        specimen_pass,
        tmp_path,
        *flags,
        *filter_flags,
        url=server.url,
        model=None,
    )

    assert run.returncode == 0, run.output
    assert list(run.rows) == ["chat/answers"]
    assert run.records[0]["partial"] is True
    # The rows of the two tests that the filter left out are not named.
    assert (
        "partial: the profile has 1 row(s) without a test in the collected"
        " files: vision/image_input_accepted\n" in run.output
    )


def test_run_with_a_node_id_names_no_row_without_a_test(
    server: StubServer, tmp_path: Path
) -> None:
    # pytest collects only the named test, so the rows of the other tests
    # of the file would all look like rows without a test.
    flags = profile_flags(tmp_path, PASS_PROFILE, "pass-profile")

    run = run_specimen(
        specimen_pass,
        tmp_path,
        *flags,
        url=server.url,
        model=None,
        only="test_answers",
    )

    assert run.returncode == 0, run.output
    assert list(run.rows) == ["chat/answers"]
    assert run.records[0]["partial"] is True
    assert "without a test" not in run.output


@pytest.mark.parametrize(
    "test_id", ["chat/answers", "chat/finish_reason"], ids=["first", "second"]
)
def test_endpoint_that_is_down_runs_no_test_wherever_a_row_is_invalid(
    server: StubServer, tmp_path: Path, test_id: str
) -> None:
    # The row has the form of another result type, so its test has no
    # baseline. Such a test must not get its error before the first check.
    lines = PASS_PROFILE.splitlines(keepends=True)
    lines[lines.index(f"  {test_id}:\n") + 1] = '    expect: "[0, 1]"\n'
    flags = profile_flags(tmp_path, "".join(lines), "pass-profile")
    server.responder = EndpointScript(down=True)

    run = run_specimen(
        specimen_pass, tmp_path, *flags, url=server.url, model=None
    )

    assert run.returncode == EXIT_INCOMPLETE, run.output
    assert run.field("status") == ["not_run"] * 3
    assert run.field("error") == [None] * 3
    assert run.conclusion["conclusion"] == "incomplete"
    assert len(server.requests) == 1


def test_run_in_which_no_test_has_a_baseline_still_checks_the_endpoint(
    server: StubServer, tmp_path: Path
) -> None:
    text = PASS_PROFILE.partition("baselines:")[0] + "baselines: {}\n"
    flags = profile_flags(tmp_path, text, "pass-profile")

    run = run_specimen(
        specimen_pass, tmp_path, *flags, url=server.url, model=None
    )

    assert run.returncode == 1, run.output
    assert run.field("status") == ["error"] * 3
    assert run.field("phase") == ["setup"] * 3
    # The check before the first test, and one before each later test in
    # place of the check that the test before it did not reach.
    assert len(server.requests) == 3


def test_run_without_a_profile_takes_the_parameters_from_flags(
    server: StubServer, tmp_path: Path
) -> None:
    run = run_specimen(
        specimen_profile,
        tmp_path,
        "--max-context-length=4096",
        "--max-output-tokens=512",
        url=server.url,
    )
    outcomes = {
        test_id.partition("/")[2]: row["outcome"]
        for test_id, row in run.rows.items()
    }

    assert run.records[0]["profile"] is None
    assert run.records[0]["parameters"] == {
        "model": "stub-model",
        "max_context_length": 4096,
        "max_output_tokens": 512,
    }
    assert outcomes["context_length_of_the_profile"] == "match"
    # Without a profile there is no row, so the marker decides.
    assert outcomes["no_row"] == "match"
    assert outcomes["pending_row"] == "mismatch"
    assert outcomes["pending_test_without_a_row"] == "pending"
    assert outcomes["pending_test_with_a_row"] == "pending"
    assert outcomes["overdue_test_without_a_row"] == "overdue"
    assert "profile: none" in run.output


def test_parameter_flags_are_needed_only_by_the_tests_that_stay(
    server: StubServer, tmp_path: Path
) -> None:
    reader = "specimen_profile/context_length_of_the_profile"

    run = run_specimen(
        specimen_profile,
        tmp_path,
        "-k",
        "not context_length_of_the_profile",
        url=server.url,
    )

    assert run.returncode == 1, run.output
    assert reader not in run.rows
    assert len(run.rows) == len(declared_rows(specimen_profile)) - 1
    assert run.records[0]["parameters"] == {
        "model": "stub-model",
        "max_context_length": None,
        "max_output_tokens": None,
    }


BROKEN_PROFILE = specimen_profile.PROFILE.replace(
    "max_output_tokens: 512", "max_output_tokens: many"
).replace('expect: "[4096, 4096]"', "expect: [4096, 4096]")


@pytest.mark.parametrize(
    ("arguments", "model", "text", "messages"),
    [
        (
            ("--profile", "specimen-profile"),
            None,
            None,
            ["--profile needs --profiles-dir"],
        ),
        (
            (),
            "stub-model",
            specimen_profile.PROFILE,
            ["--model cannot go with --profile"],
        ),
        (
            ("--max-context-length=10",),
            None,
            specimen_profile.PROFILE,
            ["--max-context-length cannot go with --profile"],
        ),
        (
            ("--profile", "other-profile"),
            None,
            specimen_profile.PROFILE,
            [
                "No profile has the name other-profile. The known profiles"
                " are: specimen-profile."
            ],
        ),
        (
            (),
            None,
            BROKEN_PROFILE,
            [
                "specimen-profile.yaml breaks these rules",
                "the parameter max_output_tokens is 'many' and not a whole",
                "specimen_profile/context_length_of_the_profile: `expect` is"
                " the list [4096, 4096]",
            ],
        ),
        ((), None, None, ["--model or --profile is required"]),
        (
            ("--max-context-length=0", "--max-output-tokens=512"),
            "stub-model",
            None,
            ["the parameter max_context_length is 0 and not a whole number"],
        ),
        (
            ("--max-output-tokens=512",),
            "stub-model",
            None,
            [
                "--max-context-length or --profile is required, because"
                " these tests read the profile fixture",
                "::test_context_length_of_the_profile",
            ],
        ),
    ],
    ids=[
        "no_directory",
        "model_with_profile",
        "parameter_with_profile",
        "unknown_name",
        "broken_file",
        "no_model",
        "parameter_value",
        "parameter_missing",
    ],
)
def test_run_with_wrong_profile_settings_does_not_start(
    server: StubServer,
    tmp_path: Path,
    arguments: tuple[str, ...],
    model: str | None,
    text: str | None,
    messages: list[str],
) -> None:
    flags = () if text is None else profile_flags(tmp_path, text)

    run = run_specimen(
        specimen_profile,
        tmp_path,
        *flags,
        *arguments,
        url=server.url,
        model=model,
    )

    assert run.returncode == USAGE_ERROR, run.output
    for message in messages:
        assert message in run.output
    assert (run.records, server.requests) == ([], [])


def test_run_without_an_endpoint_does_not_start(tmp_path: Path) -> None:
    run = run_specimen(specimen_pass, tmp_path, url=None)

    assert run.returncode == USAGE_ERROR, run.output
    assert "--url is required to run endpoint behavior tests" in run.output
    assert run.records == []


def test_collection_alone_needs_no_endpoint(tmp_path: Path) -> None:
    run = run_specimen(
        specimen_pass, tmp_path, "--collect-only", "-q", url=None, one_loop=()
    )

    assert run.returncode == 0, run.output
    assert "test_required_produces_call" in run.output
    assert run.records == []
