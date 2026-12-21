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

import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from test_common.endpoint_behavior import suite as suite_program
from test_common.endpoint_behavior.plugin import EXIT_INCOMPLETE
from test_common.endpoint_behavior.results import read_results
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
