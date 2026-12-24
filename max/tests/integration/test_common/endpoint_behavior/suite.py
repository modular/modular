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
"""Runs one suite of endpoint behavior tests in one pytest session.

A suite is a directory of behavior tests and the directories that hold its
profile files. This program gives pytest the settings that every run of a
suite needs, and then the arguments of the caller:

.. code-block:: bash

    python -m test_common.endpoint_behavior.suite \
        --suite-tests my_suite/tests --suite-profiles my_suite/profiles \
        --url http://localhost:8000 --profile my-profile

A relative directory is relative to the working directory. The build macro
``endpoint_behavior_suite`` makes a binary that starts this program with
the directories of its suite, as absolute paths in its runfiles.

The exit code is the conclusion of the run: 0 for pass, 1 for fail and 10
for incomplete. It is 4, which is the code of a usage error in pytest, when
the arguments or the directories of the suite are not usable.

``--check`` runs a check of the suite that needs no endpoint, in place of a
run. See ``suite_check.py``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

import pytest

# A name and not an import: pytest must import the plugin itself to rewrite
# its assert statements. For the same reason this module imports no module
# that imports the plugin, and a check runs in a process of its own.
PLUGIN = "test_common.endpoint_behavior.plugin"
CHECK = "test_common.endpoint_behavior.suite_check"

RESULTS_FILE = "endpoint_behavior_results.jsonl"

# An empty configuration file. Not resolved, so that it is the file that the
# build gave the program.
NO_CONFIGURATION = Path(__file__).absolute().parent / "suite.ini"

ONE_LOOP = (
    "--asyncio-mode=auto",
    "-o",
    "asyncio_default_fixture_loop_scope=session",
    "-o",
    "asyncio_default_test_loop_scope=session",
)


# The code of a usage error in pytest. Not 2, which is the code of argparse
# and also of a pytest session that was interrupted.
EXIT_USAGE = int(pytest.ExitCode.USAGE_ERROR)


class SuiteError(Exception):
    """The arguments or the directories of the suite are not usable."""


class _Parser(argparse.ArgumentParser):
    """A parser that raises where argparse ends the program with code 2."""

    def error(self, message: str) -> NoReturn:
        raise SuiteError(message)


def suite_parser() -> argparse.ArgumentParser:
    """Makes the parser of the arguments that name a suite.

    Returns:
        A parser that raises ``SuiteError`` for arguments it cannot use.
    """
    parser = _Parser(add_help=False, allow_abbrev=False)
    parser.add_argument("--suite-tests", required=True)
    parser.add_argument("--suite-profiles", action="append", default=[])
    return parser


@dataclass(frozen=True)
class Suite:
    """Where the files of one suite are, as absolute paths.

    A directory of profiles that does not exist holds no profile, so a
    suite can name a directory that only some trees have.
    """

    tests: Path
    profiles: tuple[Path, ...]

    @property
    def flags(self) -> list[str]:
        """The arguments that give this suite to the program again."""
        return [
            f"--suite-tests={self.tests}",
            *(f"--suite-profiles={path}" for path in self.profiles),
        ]


def locate(tests: str, profiles: Sequence[str]) -> Suite:
    """Makes the paths of a suite absolute.

    A relative path is relative to the working directory, and no link is
    resolved. A binary of a suite gives absolute paths in its runfiles, so
    its run reads only the files that its build gave it.

    Args:
        tests: The directory of the test files, or one test file.
        profiles: The directories of the profile files.

    Returns:
        The suite, with absolute paths.

    Raises:
        SuiteError: If the tests do not exist.
    """
    path = Path(tests).absolute()
    if not path.exists():
        raise SuiteError(f"The tests of the suite are not at {path}.")
    return Suite(path, tuple(Path(each).absolute() for each in profiles))


def paths_of_the_caller(arguments: Sequence[str]) -> list[str]:
    """Makes the paths in the caller's arguments absolute.

    ``bazel run`` starts a program in its runfiles directory and gives the
    directory of the caller in ``BUILD_WORKING_DIRECTORY``. A caller means a
    relative path from its own directory. The program does not change to
    that directory, because pytest then prints the path of each test file
    from there, through Bazel's output tree.

    Args:
        arguments: The arguments of the caller.

    Returns:
        The results file and the caller's directories of profiles as
        absolute paths, and then the other arguments.

    Raises:
        SuiteError: If one of the two flags has no value.
    """
    parser = _Parser(add_help=False, allow_abbrev=False)
    parser.add_argument("--results-file", default=RESULTS_FILE)
    parser.add_argument("--profiles-dir", action="append", default=[])
    known, rest = parser.parse_known_args(arguments)
    caller = Path(os.environ.get("BUILD_WORKING_DIRECTORY", ".")).absolute()
    return [
        f"--results-file={caller / known.results_file}",
        *(f"--profiles-dir={caller / path}" for path in known.profiles_dir),
        *rest,
    ]


def isolation_arguments(suite: Suite) -> list[str]:
    """Gives the arguments that keep a session apart from the tree above.

    A session must not take the configuration or a ``conftest.py`` of a
    directory above the suite, which differ between the trees that hold it.
    The root directory alone keeps out neither: pytest still reads a
    configuration file above it and loads each ``conftest.py`` above the
    tests. A run and each check of a suite use these arguments, so that a
    check collects the tests as a run does.

    Args:
        suite: The suite of the session.

    Returns:
        The arguments for pytest.
    """
    root = suite.tests if suite.tests.is_dir() else suite.tests.parent
    return [
        f"--rootdir={root}",
        f"--confcutdir={root}",
        "-c",
        str(NO_CONFIGURATION),
    ]


def pytest_arguments(suite: Suite, arguments: Sequence[str]) -> list[str]:
    """Builds the arguments of the one pytest session of a run.

    Args:
        suite: The suite to run.
        arguments: The arguments of the caller, such as the URL and the
            profile.

    Returns:
        The settings of the suite, and then the caller's arguments.
    """
    return [
        str(suite.tests),
        "-p",
        PLUGIN,
        "-p",
        "no:cacheprovider",
        *isolation_arguments(suite),
        *ONE_LOOP,
        *(f"--profiles-dir={path}" for path in suite.profiles),
        *paths_of_the_caller(arguments),
    ]


def main(arguments: Sequence[str], *, run_args: Sequence[str] = ()) -> int:
    """Runs a suite, checks it or maintains its baselines.

    Args:
        arguments: ``--suite-tests``, ``--suite-profiles`` for each
            directory of profiles, and then what pytest and the plugin get.
            ``--check`` with the name of a check runs that check instead.
        run_args: Pytest defaults from the suite macro. The baseline parser
            accepts only maintenance options and the suite inputs.

    Returns:
        The exit code of the pytest session or of the check, and 4 for
        arguments or directories that are not usable.
    """
    parser = suite_parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check")
    mode.add_argument("--baseline")
    try:
        known, rest = parser.parse_known_args(arguments)
        suite = locate(known.suite_tests, known.suite_profiles)
        if known.baseline is None:
            rest = [*run_args, *rest]
        # Also before a check, so that an argument that no run can use
        # stops the program here.
        session = pytest_arguments(suite, rest)
    except SuiteError as error:
        print(f"{error}\n{parser.format_usage()}", file=sys.stderr)
        return EXIT_USAGE
    if known.check is None and known.baseline is None:
        return int(pytest.main(session))
    # A module of its own, so that the program that is started with -m here
    # and in a check is this one and not a second copy named __main__.
    module = CHECK
    if known.baseline:
        module = "test_common.endpoint_behavior.baseline"
    elif known.check == "export":
        module = "test_common.endpoint_behavior.export"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            module,
            known.baseline or known.check,
            *suite.flags,
            *rest,
        ],
        env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)},
        check=False,
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
