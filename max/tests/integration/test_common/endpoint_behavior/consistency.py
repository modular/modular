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
"""Checks that the profile files of a suite fit its tests, without a run.

A run finds a row that does not fit only when it reaches an endpoint, which
is after the change that caused it has merged. A suite calls ``check_suite``
from an ordinary test, so the same problems fail in presubmit on CPU:

.. code-block:: python

    def test_profile_files_fit_the_tests() -> None:
        check = check_suite([str(SUITE / "tests")], [SUITE / "profiles"])
        print(check.report())
        assert not check.problems

That test is not an endpoint behavior test, so it belongs to a build target
that does not load the plugin, in a directory that is not above the tests of
the suite. Each session collects every test file below its directory: the
session of this test must not collect the behavior tests, and the collection
that ``check_suite`` starts must not collect this test.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

from test_common.endpoint_behavior.gate import BaselineError, Pending
from test_common.endpoint_behavior.plugin import CollectedTest, collect_tests
from test_common.endpoint_behavior.profiles import (
    SUFFIX,
    Profile,
    ProfileError,
    baseline_of,
    lacks_reason,
    load_profile,
    profile_files,
)


@dataclass
class Consistency:
    """What a check found.

    A problem fails the check. A note does not: it names something that a
    person must do at some time, such as a pending result that is overdue.
    """

    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def report(self) -> str:
        """Writes the problems and the notes for a person to read."""
        lines: list[str] = []
        if self.problems:
            lines.append("The profile files do not fit the tests:")
            lines.extend(f"  {problem}" for problem in self.problems)
        if self.notes:
            lines.append("Notes, which do not fail the check:")
            lines.extend(f"  {note}" for note in self.notes)
        return "\n".join(lines) or "The profile files fit the tests."


def check_profile(
    profile: Profile, tests: Sequence[CollectedTest], today: date
) -> Consistency:
    """Checks the rows of one profile against the tests of the suite.

    A problem is a test that a run with the profile would give no baseline,
    or a row that no test has. An overdue pending result is a note and not a
    problem: a check that fails on a date blocks changes that did not cause
    it, and its result does not fit a build cache.

    Args:
        profile: The profile.
        tests: Every test of the suite.
        today: The date that decides whether a pending result is overdue.

    Returns:
        The problems and the notes of this profile.
    """
    found = Consistency()
    ids = {test.test_id for test in tests}
    for test in tests:
        test_id = test.test_id
        try:
            baseline = baseline_of(profile, test_id, test.default, test.pending)
        except BaselineError as error:
            found.problems.append(f"{test_id}: {error}")
            continue
        if isinstance(baseline, Pending) and baseline.overdue(today):
            found.notes.append(
                f"{test_id}: its pending result in the profile"
                f" {profile.name} is overdue since {baseline.deadline}"
            )
        if lacks_reason(profile, test_id, baseline, test.default):
            found.notes.append(
                f"{test_id}: its row in the profile {profile.name} expects"
                f" {baseline.written!r}, which is not the default"
                f" {test.default.written!r}, and has no reason"
            )
    found.problems.extend(
        f"{test_id}: the profile {profile.name} has a row for this id, and"
        " no test has it"
        for test_id in sorted(set(profile.rows) - ids)
    )
    return found


def check_suite(
    arguments: Sequence[str],
    directories: Sequence[Path],
    today: date | None = None,
) -> Consistency:
    """Checks every profile file of a suite against the tests of the suite.

    Args:
        arguments: What pytest gets to collect the tests: the files or
            directories of the whole suite, and any option that the
            collection needs. A part of the suite makes the rows of the
            other tests look like rows without a test.
        directories: The directories that hold the profile files.
        today: The date that decides whether a pending result is overdue.
            The default is the date in UTC, as in a run.

    Returns:
        The problems and the notes of all the files.

    Raises:
        CollectionError: If pytest cannot collect the tests.
    """
    tests = collect_tests(arguments)
    today = today or datetime.now(timezone.utc).date()
    found = Consistency()
    paths = profile_files(directories)
    if not paths:
        found.problems.append(
            "The profile directories hold no profile: "
            + ", ".join(map(str, directories))
        )
    every_file_read = True
    # A run refuses a name that two directories have.
    counts = Counter(path.name for path in paths)
    found.problems.extend(
        f"The profile {name.removesuffix(SUFFIX)} has more than one file: "
        + ", ".join(str(path) for path in paths if path.name == name)
        for name, count in counts.items()
        if count > 1
    )

    profiles: list[Profile] = []
    for path in paths:
        try:
            profile = load_profile(path)
        except ProfileError as error:
            found.problems.append(str(error))
            every_file_read = False
            continue
        profiles.append(profile)
        checked = check_profile(profile, tests, today)
        found.problems.extend(checked.problems)
        found.notes.extend(checked.notes)

    # The pending flag of a test is temporary. It can go when every profile
    # has a row for the test, and a file that was not read can lack the row.
    for test in tests:
        if test.pending is None or not profiles:
            continue
        without = [
            profile.name
            for profile in profiles
            if test.test_id not in profile.rows
        ]
        marked = f"{test.test_id}: the test is marked pending. "
        if without:
            found.notes.append(
                marked
                + "These profiles have no row for it: "
                + ", ".join(without)
            )
        elif every_file_read:
            found.notes.append(
                marked + "Every profile has a row for it, so the flag can go"
            )
    return found
