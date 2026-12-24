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
"""Tests for the program that runs and checks one suite.

The program runs in a process of its own, as a binary of a suite starts it,
against a stub endpoint that this process serves.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from test_common.endpoint_behavior import suite as suite_program
from test_common.endpoint_behavior.plugin import EXIT_INCOMPLETE
from test_common.endpoint_behavior.profiles import load_profile
from test_common.endpoint_behavior.results import completed_run, read_results
from test_common.endpoint_behavior.specimens import specimen_pass
from test_common.endpoint_behavior.specimens.endpoint_script import (
    EndpointScript,
)
from test_common.endpoint_behavior.suite import (
    EXIT_USAGE,
    NO_CONFIGURATION,
    ONE_LOOP,
    PLUGIN,
    Suite,
    SuiteError,
    locate,
    paths_of_the_caller,
    pytest_arguments,
)
from test_common.endpoint_client.stub_server import StubServer

PASS = Path(str(specimen_pass.__file__))
PROFILE = """\
profile: {name}
description: A profile for the passing specimen
parameters:
  model: specimen-model
  max_context_length: 4096
  max_output_tokens: 512
baselines:
  chat/answers:
    expect: true
  chat/finish_reason:
    expect: {{one_of: [stop]}}
  tool_calling/required_produces_call:
    expect: pending
"""


@dataclass
class Started:
    """One start of the program, and what it left behind."""

    returncode: int
    output: str


def start(caller: Path, *arguments: str) -> Started:
    """Starts the program as a binary does, for a caller in a directory."""
    completed = subprocess.run(
        [sys.executable, "-m", suite_program.__name__, *arguments],
        capture_output=True,
        text=True,
        cwd=caller,
        env=os.environ
        | {
            "PYTHONPATH": os.pathsep.join(sys.path),
            "BUILD_WORKING_DIRECTORY": str(caller),
        },
        check=False,
    )
    return Started(completed.returncode, completed.stdout + completed.stderr)


def write_profile(directory: Path, name: str, text: str = PROFILE) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.yaml"
    path.write_text(text.format(name=name))
    return path


@pytest.fixture
def server() -> Iterator[StubServer]:
    with StubServer() as stub:
        stub.responder = EndpointScript()
        yield stub


def test_relative_directories_are_from_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "tests").mkdir()
    monkeypatch.chdir(tmp_path)

    found = locate("tests", ["profiles", "/elsewhere/profiles"])

    assert found == Suite(
        tmp_path / "tests",
        (tmp_path / "profiles", Path("/elsewhere/profiles")),
    )


def test_absolute_directories_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path / "other")

    found = locate(str(tmp_path / "tests"), [str(tmp_path / "profiles")])

    assert found == Suite(tmp_path / "tests", (tmp_path / "profiles",))


@pytest.mark.parametrize("tests", ["no/such/tests", "/no/such/tests"])
def test_tests_that_do_not_exist_are_an_error(
    tests: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SuiteError, match="no/such/tests"):
        locate(tests, [])


def test_paths_of_the_caller_are_from_its_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUILD_WORKING_DIRECTORY", str(tmp_path))

    arguments = paths_of_the_caller(
        [
            "--url=http://localhost:1",
            "--profiles-dir",
            "mine",
            "--profiles-dir=/elsewhere",
            "--results-file=out/results.jsonl",
        ]
    )

    assert arguments == [
        f"--results-file={tmp_path / 'out/results.jsonl'}",
        f"--profiles-dir={tmp_path / 'mine'}",
        "--profiles-dir=/elsewhere",
        "--url=http://localhost:1",
    ]


def test_results_file_has_a_default_in_the_directory_of_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUILD_WORKING_DIRECTORY", str(tmp_path))

    assert paths_of_the_caller([]) == [
        f"--results-file={tmp_path / 'endpoint_behavior_results.jsonl'}"
    ]


def test_session_gets_the_settings_and_then_the_arguments_of_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUILD_WORKING_DIRECTORY", str(tmp_path))
    tests, profiles = tmp_path / "tests", tmp_path / "profiles"
    tests.mkdir()

    arguments = pytest_arguments(Suite(tests, (profiles,)), ["--seed=7"])

    assert arguments[0] == str(tests)
    assert arguments[1:3] == ["-p", PLUGIN]
    assert f"--rootdir={tests}" in arguments
    assert f"--confcutdir={tests}" in arguments
    assert ["-c", str(NO_CONFIGURATION)] == [
        arguments[arguments.index("-c")],
        arguments[arguments.index("-c") + 1],
    ]
    assert NO_CONFIGURATION.is_file()
    assert set(ONE_LOOP) <= set(arguments)
    # The directory of the suite comes before one of the caller, and the
    # arguments of the caller are last, so that they count.
    assert arguments[-3:] == [
        f"--profiles-dir={profiles}",
        f"--results-file={tmp_path / 'endpoint_behavior_results.jsonl'}",
        "--seed=7",
    ]


def test_run_writes_its_results_for_the_caller(
    server: StubServer, tmp_path: Path
) -> None:
    write_profile(tmp_path / "profiles", "first-model")

    started = start(
        tmp_path,
        f"--suite-tests={PASS}",
        f"--suite-profiles={tmp_path / 'profiles'}",
        f"--url={server.url}",
        "--profile=first-model",
        "--results-file=results.jsonl",
    )

    assert started.returncode == 0, started.output
    records = read_results(tmp_path / "results.jsonl")
    assert records[0]["profile"] == "first-model"
    assert records[-1]["conclusion"] == "pass"


def test_run_without_an_endpoint_is_incomplete(tmp_path: Path) -> None:
    started = start(
        tmp_path,
        f"--suite-tests={PASS}",
        "--url=http://127.0.0.1:1",
        "--model=stub-model",
    )

    assert started.returncode == EXIT_INCOMPLETE, started.output
    assert (tmp_path / "endpoint_behavior_results.jsonl").exists()


def suite_below_files_that_stop_a_session(scratch: Path) -> Path:
    """Makes a suite in a directory whose parent no session may read.

    The parent has a ``conftest.py`` that raises and a ``pyproject.toml``
    with a flag that pytest does not have. Each one stops a session that
    reads it.

    Args:
        scratch: An empty directory.

    Returns:
        The directory of the tests of the suite.
    """
    above = scratch / "above"
    tests = above / "suite" / "tests"
    tests.mkdir(parents=True)
    (tests / "test_pass.py").write_text(PASS.read_text())
    (above / "conftest.py").write_text(
        'raise RuntimeError("a conftest.py above the suite was loaded")\n'
    )
    (above / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\naddopts = "--not-a-flag-of-pytest"\n'
    )
    return tests


def test_run_takes_nothing_from_a_directory_above_the_suite(
    server: StubServer, tmp_path: Path
) -> None:
    tests = suite_below_files_that_stop_a_session(tmp_path)

    started = start(
        tmp_path,
        f"--suite-tests={tests}",
        f"--url={server.url}",
        "--model=stub-model",
    )

    assert started.returncode == 0, started.output


@pytest.mark.parametrize("check", ["profiles", "run"])
def test_check_takes_nothing_from_a_directory_above_the_suite(
    check: str, tmp_path: Path
) -> None:
    # A check must collect the tests as a run does.
    tests = suite_below_files_that_stop_a_session(tmp_path)
    write_profile(tmp_path / "profiles", "first-model")

    started = start(
        tmp_path,
        f"--suite-tests={tests}",
        f"--suite-profiles={tmp_path / 'profiles'}",
        f"--check={check}",
    )

    assert started.returncode == 0, started.output


@pytest.mark.parametrize(
    "arguments",
    [
        ("--suite-tests=/no/such/tests", "--url=x"),
        ("--url=x",),
        ("--suite-tests=/no/such/tests", "--check=profiles"),
        (f"--suite-tests={PASS}", "--url=x", "--results-file"),
        (f"--suite-tests={PASS}", "--url=x", "--profiles-dir"),
        (f"--suite-tests={PASS}", "--check=run", "--results-file"),
    ],
    ids=[
        "tests_do_not_exist",
        "no_tests_named",
        "check_of_no_tests",
        "results_file_without_a_value",
        "profiles_dir_without_a_value",
        "check_with_a_flag_without_a_value",
    ],
)
def test_arguments_that_are_not_usable_end_the_program_with_4(
    arguments: tuple[str, ...], tmp_path: Path
) -> None:
    started = start(tmp_path, *arguments)

    assert started.returncode == EXIT_USAGE == 4, started.output
    assert "suite-tests" in started.output


def test_check_of_profile_files_that_fit_passes(tmp_path: Path) -> None:
    write_profile(tmp_path / "profiles", "first-model")

    started = start(
        tmp_path,
        f"--suite-tests={PASS}",
        f"--suite-profiles={tmp_path / 'profiles'}",
        f"--suite-profiles={tmp_path / 'absent'}",
        "--check=profiles",
    )

    assert started.returncode == 0, started.output
    assert "The profile files fit the tests." in started.output


def test_check_of_profile_files_names_a_row_without_a_test(
    tmp_path: Path,
) -> None:
    write_profile(
        tmp_path / "profiles",
        "first-model",
        PROFILE + "  chat/removed:\n    expect: true\n",
    )

    started = start(
        tmp_path,
        f"--suite-tests={PASS}",
        f"--suite-profiles={tmp_path / 'profiles'}",
        "--check=profiles",
    )

    assert started.returncode == 1, started.output
    assert "chat/removed: the profile first-model has a row" in started.output


def test_check_of_a_run_passes_for_a_suite_that_starts(tmp_path: Path) -> None:
    write_profile(tmp_path / "profiles", "first-model")

    started = start(
        tmp_path,
        f"--suite-tests={PASS}",
        f"--suite-profiles={tmp_path / 'profiles'}",
        "--check=run",
    )

    assert started.returncode == 0, started.output
    assert "The suite starts a run." in started.output


def test_check_of_a_run_reads_the_profile_as_data(tmp_path: Path) -> None:
    # The name is quoted and a comment follows it.
    write_profile(
        tmp_path / "profiles",
        "first-model",
        PROFILE.replace(
            "profile: {name}\n", 'profile: "{name}"  # the first one\n'
        ),
    )

    started = start(
        tmp_path,
        f"--suite-tests={PASS}",
        f"--suite-profiles={tmp_path / 'profiles'}",
        "--check=run",
    )

    assert started.returncode == 0, started.output


def test_check_of_a_run_fails_for_a_suite_without_a_profile(
    tmp_path: Path,
) -> None:
    started = start(
        tmp_path,
        f"--suite-tests={PASS}",
        f"--suite-profiles={tmp_path / 'profiles'}",
        "--check=run",
    )

    assert started.returncode == 1, started.output
    assert "The suite holds no profile file" in started.output


def test_check_of_a_run_fails_when_an_argument_stops_the_run(
    tmp_path: Path,
) -> None:
    write_profile(tmp_path / "profiles", "first-model")

    started = start(
        tmp_path,
        f"--suite-tests={PASS}",
        f"--suite-profiles={tmp_path / 'profiles'}",
        "--check=run",
        "--no-such-flag",
    )

    assert started.returncode == 1, started.output
    assert "A run with the profile first-model: the exit code is" in (
        started.output
    )


@pytest.fixture
def sparse_suite(tmp_path: Path) -> Suite:
    tests = suite_below_files_that_stop_a_session(tmp_path)
    directory = tmp_path / "profiles"
    write_profile(
        directory,
        "first-model",
        PROFILE.split("baselines:")[0] + "baselines: {{}}\n",
    )
    return Suite(tests, (directory,))


def assert_checks_refuse(tmp_path: Path, suite: Suite, reason: str) -> None:
    for flags in (
        ["--check=profiles"],
        ["--baseline=sync"],
        [
            "--check=export",
            "--target=demo",
            "--revision=rev",
            "--output=review.json",
        ],
    ):
        refused = start(tmp_path, *suite.flags, *flags)
        assert refused.returncode != 0, refused.output
        assert reason in refused.output
    assert not (tmp_path / "review.json").exists()


def test_skipped_module_fails_collection(
    tmp_path: Path, server: StubServer, sparse_suite: Suite
) -> None:
    (sparse_suite.tests / "test_missing.py").write_text(
        "import pytest\n"
        "from test_common.endpoint_behavior.markers import behavior\n"
        'pytest.importorskip("missing_endpoint_dependency")\n'
        "@behavior.verdict(default=True)\n"
        "async def test_missing(report):\n"
        '    "Requires the missing dependency."\n'
        "    report(False)\n"
    )
    result = start(
        tmp_path,
        *sparse_suite.flags,
        "--profile=first-model",
        "--url",
        server.url,
    )
    assert result.returncode == pytest.ExitCode.INTERRUPTED, result.output
    assert "test_missing.py" in result.output
    assert "missing_endpoint_dependency" in result.output
    assert not server.requests
    assert not (tmp_path / "endpoint_behavior_results.jsonl").exists()
    assert_checks_refuse(tmp_path, sparse_suite, "missing_endpoint_dependency")


def test_early_filters_cannot_certify_a_sparse_profile(
    tmp_path: Path,
    server: StubServer,
    monkeypatch: pytest.MonkeyPatch,
    sparse_suite: Suite,
) -> None:
    failing = sparse_suite.tests / "test_failure.py"
    failing.write_text(
        "from test_common.endpoint_behavior.markers import behavior\n"
        "@behavior.verdict(default=True)\n"
        "async def test_fails(report):\n"
        '    "A failing observation"\n'
        "    report(False)\n"
    )
    run = [
        *sparse_suite.flags,
        "--profile=first-model",
        "--run-id=filtered",
        "--url",
        server.url,
    ]
    assert start(tmp_path, *run).returncode == 1
    result = start(tmp_path, *run, "--ignore", str(failing))
    assert result.returncode == 0, result.output
    assert "PARTIAL 3/?" in result.output
    path = tmp_path / "endpoint_behavior_results.jsonl"
    with pytest.raises(ValueError, match="full run"):
        completed_run(path, "filtered", "first-model", full=True)

    check = [*sparse_suite.flags, "--check=profiles"]
    assert (
        "unfiltered collection"
        in start(tmp_path, *check, "--ignore", str(failing)).output
    )
    monkeypatch.setenv("PYTEST_ADDOPTS", "--ignore-glob=*failure.py")
    assert "PARTIAL 3/?" in start(tmp_path, *run).output
    assert_checks_refuse(tmp_path, sparse_suite, "unfiltered collection")


def test_maintenance_and_hand_edits_export_the_same_rules(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "profiles"
    path = write_profile(directory, "first-model", "# License\n" + PROFILE)
    original = path.read_text()
    suite = [f"--suite-tests={PASS}", f"--suite-profiles={directory}"]

    def snapshot(label: str) -> dict[str, object]:
        file = tmp_path / f"{label}.json"
        result = start(
            tmp_path,
            *suite,
            "--check=export",
            "--target=demo",
            "--revision=revision",
            f"--output={file}",
        )
        assert result.returncode == 0, result.output
        return json.loads(file.read_text())["profiles"]["first-model"]

    def edit(op: str, *args: str) -> None:
        command = [*suite, "--baseline", op, "--profile=first-model", *args]
        old = path.read_text()
        preview = start(tmp_path, *command)
        assert preview.returncode == 0, preview.output
        assert path.read_text() == old
        token = preview.output.split("--apply ")[1].split()[0]
        result = start(tmp_path, *command, "--apply", token)
        assert result.returncode == 0, result.output

    path.write_text(
        original.replace(
            "    expect: true", "    expect: false\n    reason: Text only.", 1
        )
    )
    hand = snapshot("hand")
    path.write_text(original)
    edit("pin", "--tests=chat/answers", "--expect=false", "--reason=Text only.")
    assert path.read_text().startswith("# License")
    assert snapshot("pin") == hand
    edit(
        "defer", "--tests=chat/answers", "--deadline=2030-01-01", "--reason=on"
    )
    assert load_profile(path).rows["chat/answers"].reason == "on"
    assert "deadline: 2030-01-01" in path.read_text()
    edit("inherit", "--tests=chat/answers")
    without = path.read_text()
    assert "chat/answers:" not in without
    assert start(tmp_path, *suite, "--baseline=sync").returncode == 0
    assert path.read_text() == without
    edit("pin", "--tests=chat/answers", "--expect=true")
    assert "chat/answers:" in path.read_text()
    labels = ["yes", "no", "on", "off"]
    for operator in ("one_of", "none_of"):
        expected = {operator: labels}
        edit(
            "pin",
            "--tests=chat/finish_reason",
            "--expect=" + json.dumps(expected),
        )
        assert load_profile(path).rows["chat/finish_reason"].expect == expected


def test_accept_uses_only_current_selected_evidence(
    tmp_path: Path, server: StubServer
) -> None:
    directory = tmp_path / "profiles"
    path = write_profile(
        directory,
        "first-model",
        PROFILE.replace("expect: true", "expect: false").replace(
            "[stop]", "[length]"
        ),
    )
    original = path.read_text()
    tests = suite_below_files_that_stop_a_session(tmp_path)
    (tests / "test_score.py").write_text(
        "from test_common.endpoint_behavior.markers import behavior\n"
        '@behavior.number(default="[0.8, 1]")\n'
        "async def test_rate(report):\n"
        '    "A score below the interval."\n'
        "    report(0.5)\n"
        '@behavior.number(default="[0, 1]")\n'
        "async def test_count(report):\n"
        '    "A count that cannot round-trip through a float."\n'
        "    report(9007199254740993)\n"
    )
    limit = tmp_path / "limit.txt"
    limit.write_text("8")
    suite = [
        f"--suite-tests={tests}",
        f"--suite-profiles={directory}",
        f"--suite-input={limit}",
    ]
    flags = ["--profile=first-model", "--results-file=evidence.jsonl"]
    selected = [
        "--tests=chat/answers",
        "--tests=chat/finish_reason",
        "--tests=score/rate",
        "--tests=score/count",
    ]
    result = start(
        tmp_path,
        *suite,
        *flags,
        "--url",
        server.url,
        *selected,
        "--run-id=one",
    )
    assert result.returncode == 1, result.output
    evidence = tmp_path / "evidence.jsonl"
    with pytest.raises(ValueError, match="full run"):
        completed_run(evidence, "one", "first-model", full=True)
    with pytest.raises(ValueError, match="profile"):
        completed_run(evidence, "one", "second-model")
    with pytest.raises(ValueError, match="run id"):
        completed_run(evidence, "stale", "first-model")
    command = [*suite, "--baseline=accept", *flags, "--run-id=one"]
    assert (
        "Run did not select"
        in start(
            tmp_path, *command, "--tests=tool_calling/required_produces_call"
        ).output
    )
    command.extend(selected)
    preview = start(tmp_path, *command)
    assert preview.returncode == 0, preview.output
    assert "recorded False, current False" in preview.output
    token = preview.output.split("--apply ")[1].split()[0]
    pin = [
        *suite,
        "--baseline=pin",
        "--profile=first-model",
        "--tests=chat/answers",
        "--expect=true",
    ]
    pin_token = start(tmp_path, *pin).output.split("--apply ")[1].split()[0]
    limit.write_text("2048")
    assert "Stale definition" in start(tmp_path, *command).output
    assert "Stale preview" in start(tmp_path, *pin, "--apply", pin_token).output
    limit.write_text("8")
    for name in ("conftest.py", "helpers.py"):
        source = tests / name
        source.write_text("LIMIT = 2048\n")
        assert (
            "Stale definition"
            in start(tmp_path, *command, "--apply", token).output
        )
        source.unlink()
    assert path.read_text() == original
    path.write_text("# concurrent edit\n" + original)
    assert "Stale preview" in start(tmp_path, *command, "--apply", token).output
    path.write_text(original.replace("expect: false", "expect: true"))
    assert "Stale definition" in start(tmp_path, *command).output
    path.write_text(original.replace("4096", "8192"))
    assert "Stale deployment" in start(tmp_path, *command).output
    path.write_text(original)
    applied = start(tmp_path, *command, "--apply", token)
    assert applied.returncode == 0, applied.output
    rows = load_profile(path).rows
    assert rows["chat/answers"].expect is True
    assert rows["chat/finish_reason"].expect == {"one_of": ["stop"]}
    assert rows["score/rate"].expect == "[0.5, 0.5]"
    assert rows["score/count"].expect == "[9007199254740993, 9007199254740993]"
    rerun = start(
        tmp_path,
        *suite,
        "--url",
        server.url,
        "--profile=first-model",
        "--tests=score/rate",
        "--tests=score/count",
    )
    assert rerun.returncode == 0, rerun.output
    checked = start(tmp_path, *suite, "--check=profiles")
    assert checked.returncode == 0, checked.output
    evidence.write_text(evidence.read_text().splitlines()[0])
    with pytest.raises(ValueError, match="Missing"):
        completed_run(evidence, "one", "first-model")


@pytest.mark.parametrize("defer", [False, True])
def test_new_profile_inherits_unless_explicitly_deferred(
    tmp_path: Path, defer: bool
) -> None:
    directory = tmp_path / "profiles"
    command = [
        f"--suite-tests={PASS}",
        f"--suite-profiles={directory}",
        "--baseline=new-profile",
        "--profile=on",
        "--description=off",
        "--model=yes",
        "--max-context-length=2048",
        "--max-output-tokens=128",
    ]
    if defer:
        command.append("--defer-all")
    preview = start(tmp_path, *command)
    assert preview.returncode == 0, preview.output
    token = preview.output.split("--apply ")[1].split()[0]
    result = start(tmp_path, *command, "--apply", token)
    assert result.returncode == 0, result.output
    profile = load_profile(directory / "on.yaml")
    assert profile.name == "on"
    assert profile.description == "off"
    assert profile.parameters.model == "yes"
    assert len(profile.rows) == (3 if defer else 0)
    assert all(row.pending for row in profile.rows.values())
