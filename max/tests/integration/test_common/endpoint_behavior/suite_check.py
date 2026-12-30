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
"""Checks one suite of endpoint behavior tests without an endpoint.

There are two checks, and a build target runs each one in presubmit:

- ``profiles`` compares every profile file with the tests. See
  ``consistency.py``.
- ``run`` starts a run of the suite against a port that refuses
  connections. No test sends a request in such a run, so every test gets a
  row with status ``not_run`` and the exit code is 10. It shows that the
  program of the suite starts the one pytest session with the plugin, the
  tests, the profile files and the paths of the caller.

Both read the files that the program of the suite itself has, so a suite
whose build target lost its profile files fails here.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import yaml
from test_common.endpoint_behavior.consistency import check_suite
from test_common.endpoint_behavior.plugin import (
    EXIT_INCOMPLETE,
    collect_tests,
)
from test_common.endpoint_behavior.profiles import load_profile, profile_files
from test_common.endpoint_behavior.results import read_results
from test_common.endpoint_behavior.suite import (
    EXIT_USAGE,
    Suite,
    SuiteError,
    isolation_arguments,
    locate,
    suite_parser,
)

SUITE = "test_common.endpoint_behavior.suite"


def _collection(suite: Suite) -> list[str]:
    """What pytest gets to collect the tests of a suite as a run does."""
    return [str(suite.tests), *isolation_arguments(suite)]


def check_profiles(suite: Suite, arguments: Sequence[str] = ()) -> list[str]:
    """Compares every profile file of the suite with its tests.

    Args:
        suite: The suite to check.
        arguments: Additional arguments for collection.

    Returns:
        The problems. The notes go to the output.
    """
    found = check_suite([*_collection(suite), *arguments], list(suite.profiles))
    print(found.report())
    return list(found.problems)


@contextmanager
def refused_url() -> Iterator[str]:
    """Gives a URL whose port refuses every connection."""
    # A bound socket that does not listen refuses each connection, and no
    # other process can take its port in the meantime.
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        yield f"http://127.0.0.1:{bound.getsockname()[1]}"


def _run(suite: Suite, caller: Path, *arguments: str) -> list[str]:
    """Starts a run for a caller in a directory and says what is wrong.

    The run must find no endpoint, give each test of the suite a row with
    status ``not_run``, and write its results to ``results.jsonl`` in the
    directory of the caller.
    """
    with refused_url() as url:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                SUITE,
                *suite.flags,
                f"--url={url}",
                "--results-file=results.jsonl",
                *arguments,
            ],
            capture_output=True,
            text=True,
            env=os.environ
            | {
                "PYTHONPATH": os.pathsep.join(sys.path),
                "BUILD_WORKING_DIRECTORY": str(caller),
            },
            check=False,
        )
    output = completed.stdout + completed.stderr
    if completed.returncode != EXIT_INCOMPLETE:
        return [
            f"the exit code is {completed.returncode} and not"
            f" {EXIT_INCOMPLETE}:\n{output}"
        ]
    results = caller / "results.jsonl"
    if not results.exists():
        return [f"the run wrote no results file to {results}:\n{output}"]
    records = read_results(results)
    rows = [record for record in records if record["record"] == "result"]
    found = []
    if records[0].get("partial") is not False:
        found.append("the run record says that the run is partial")
    # A sparse profile cannot tell us how many tests should run.
    expected = sorted(
        test.test_id for test in collect_tests(_collection(suite))
    )
    got = sorted(str(row["test_id"]) for row in rows)
    if got != expected:
        found.append(f"the rows are for {got} and the tests are {expected}")
    statuses = sorted({str(row["status"]) for row in rows})
    if statuses != ["not_run"]:
        found.append(f"the rows have the statuses {statuses}")
    if records[-1].get("conclusion") != "incomplete":
        found.append(f"the last record is {records[-1]}")
    return found


def check_run(suite: Suite, arguments: Sequence[str]) -> list[str]:
    """Starts the suite twice against a port that refuses connections.

    One profile is enough, and it keeps the time of the check the same when
    the suite gets more profiles: the check of the profile files reads each
    one.

    Args:
        suite: The suite to check.
        arguments: More arguments for each run, which a suite gives to
            every run of its binary.

    Returns:
        The problems.
    """
    files = profile_files(suite.profiles)
    if not files:
        return [
            "The suite holds no profile file, so no run can start with a"
            " profile. Looked in: " + ", ".join(map(str, suite.profiles))
        ]
    profile = load_profile(files[0])
    found = []
    with tempfile.TemporaryDirectory() as scratch:
        first, second = Path(scratch, "first"), Path(scratch, "second")
        first.mkdir()
        found += [
            f"A run with the profile {profile.name}: {problem}"
            for problem in _run(
                suite, first, f"--profile={profile.name}", *arguments
            )
        ]
        # The second run takes its profile from a relative directory of the
        # caller, under a name that the suite does not have. The copy is
        # written from the data of the file and not from its text, so the
        # way in which the file writes its name does not matter.
        copy = yaml.safe_load(files[0].read_text())
        copy["profile"] = "local-copy"
        (second / "my-profiles").mkdir(parents=True)
        (second / "my-profiles" / "local-copy.yaml").write_text(
            yaml.safe_dump(copy)
        )
        found += [
            f"A run with a profile from the directory of the caller: {problem}"
            for problem in _run(
                suite,
                second,
                "--profiles-dir=my-profiles",
                "--profile=local-copy",
                *arguments,
            )
        ]
    return found


def main(arguments: Sequence[str]) -> int:
    """Runs one check.

    Args:
        arguments: The name of the check, the directories of the suite as
            ``suite.py`` takes them, and for ``run`` the other arguments of
            each run.

    Returns:
        0 when the check found no problem, 1 when it found one, and 4 for
        arguments or directories that are not usable.
    """
    parser = suite_parser()
    parser.add_argument("check", choices=("profiles", "run"))
    try:
        known, rest = parser.parse_known_args(arguments)
        suite = locate(known.suite_tests, known.suite_profiles)
    except SuiteError as error:
        print(f"{error}\n{parser.format_usage()}", file=sys.stderr)
        return EXIT_USAGE
    if known.check == "profiles":
        problems = check_profiles(suite, rest)
    else:
        problems = check_run(suite, rest)
        print("\n".join(problems) or "The suite starts a run.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
