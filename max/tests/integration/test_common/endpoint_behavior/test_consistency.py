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
"""Tests for the check of profile files against the tests of a suite."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from test_common.endpoint_behavior.consistency import (
    Consistency,
    check_profile,
    check_suite,
)
from test_common.endpoint_behavior.gate import (
    Pending,
    ResultType,
    parse_expect,
)
from test_common.endpoint_behavior.plugin import (
    CollectedTest,
    CollectionError,
)
from test_common.endpoint_behavior.profiles import Parameters, Profile, Row
from test_common.endpoint_behavior.specimens import (
    specimen_pass,
    specimen_profile,
)
from test_common.endpoint_behavior.specimens.expectations import declared_rows

NAME = "example-model"
TODAY = date(2026, 12, 3)
PAST = date(2026, 12, 2)

VERDICT = "vision/image_input_accepted"
NUMBER = "structured_output/json_schema_subset"
DEFAULTS: dict[str, tuple[ResultType, object]] = {
    VERDICT: (ResultType.VERDICT, True),
    NUMBER: (ResultType.NUMBER, "[0.95, 1]"),
}


def collected(test_id: str, pending: Pending | None = None) -> CollectedTest:
    result_type, default = DEFAULTS[test_id]
    return CollectedTest(test_id, parse_expect(result_type, default), pending)


def profile_with(rows: dict[str, Row]) -> Profile:
    parameters = Parameters("example-org/example-model", 4096, 512)
    return Profile(NAME, "An example", parameters, rows)


def test_profile_that_fits_has_no_problem_and_no_note() -> None:
    profile = profile_with(
        {
            VERDICT: Row(False, "Text-only deployment."),
            NUMBER: Row("pending", deadline=TODAY),
        }
    )

    found = check_profile(
        profile, [collected(VERDICT), collected(NUMBER)], TODAY
    )

    assert found == Consistency()


def test_test_without_a_row_is_a_problem_unless_it_is_marked_pending() -> None:
    tests = [collected(VERDICT), collected(NUMBER, Pending())]

    found = check_profile(profile_with({}), tests, TODAY)

    assert found.problems == [
        f"{VERDICT}: the profile {NAME} has no row for this test, and the"
        " test is not marked pending"
    ]
    assert found.notes == []


def test_row_without_a_test_is_a_problem() -> None:
    profile = profile_with({VERDICT: Row(True), "chat/removed": Row(True)})

    found = check_profile(profile, [collected(VERDICT)], TODAY)

    assert found.problems == [
        f"chat/removed: the profile {NAME} has a row for this id, and no"
        " test has it"
    ]


def test_row_of_another_result_type_is_a_problem() -> None:
    found = check_profile(
        profile_with({NUMBER: Row(True)}), [collected(NUMBER)], TODAY
    )

    assert len(found.problems) == 1
    assert found.problems[0].startswith(
        f"{NUMBER}: the row of this test in the profile {NAME} is not a"
        " number baseline"
    )


@pytest.mark.parametrize(
    ("rows", "marked"),
    [
        ({VERDICT: Row("pending", deadline=PAST)}, None),
        ({}, Pending(PAST)),
    ],
    ids=["row", "marker"],
)
def test_overdue_pending_result_is_a_note_and_not_a_problem(
    rows: dict[str, Row], marked: Pending | None
) -> None:
    found = check_profile(
        profile_with(rows), [collected(VERDICT, marked)], TODAY
    )

    assert found.problems == []
    assert found.notes == [
        f"{VERDICT}: its pending result in the profile {NAME} is overdue"
        " since 2026-12-02"
    ]


def test_deadline_of_a_marker_does_not_count_where_a_profile_has_a_row() -> (
    None
):
    profile = profile_with({VERDICT: Row("pending")})

    found = check_profile(profile, [collected(VERDICT, Pending(PAST))], TODAY)

    assert found == Consistency()


def test_row_that_differs_from_the_default_without_a_reason_is_a_note() -> None:
    found = check_profile(
        profile_with({VERDICT: Row(False)}), [collected(VERDICT)], TODAY
    )

    assert found.problems == []
    assert found.notes == [
        f"{VERDICT}: its row in the profile {NAME} expects False, which is"
        " not the default True, and has no reason"
    ]


PASS = str(Path(str(specimen_pass.__file__)))
PASS_PROFILE = """\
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


def write(directory: Path, text: str, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.yaml"
    path.write_text(text)
    return path


def collection(scratch: Path, suite: str) -> list[str]:
    """The arguments that keep the collection apart from this repository."""
    return [suite, "--noconftest", f"--rootdir={scratch}"]


def test_suite_whose_profile_files_fit_has_no_problem(tmp_path: Path) -> None:
    for name in ("first-model", "second-model"):
        write(tmp_path / "profiles", PASS_PROFILE.format(name=name), name)

    found = check_suite(collection(tmp_path, PASS), [tmp_path / "profiles"])

    assert found == Consistency()
    assert found.report() == "The profile files fit the tests."


def test_suite_check_reads_every_file_and_names_every_problem(
    tmp_path: Path,
) -> None:
    profiles, internal = tmp_path / "profiles", tmp_path / "internal"
    fits = PASS_PROFILE.format(name="first-model")
    first = write(profiles, fits, "first-model")
    second = write(internal, fits, "first-model")
    broken = write(profiles, "profile: [unclosed\n", "broken-model")
    write(
        internal,
        PASS_PROFILE.format(name="short-model").replace(
            "  chat/answers:\n    expect: true\n",
            "  chat/removed:\n    expect: true\n",
        ),
        "short-model",
    )

    found = check_suite(collection(tmp_path, PASS), [profiles, internal])

    assert len(found.problems) == 4
    assert found.problems[0] == (
        f"The profile first-model has more than one file: {second}, {first}"
    )
    # A file that cannot be read does not stop the check of the others.
    assert found.problems[1].startswith(
        f"The profile file {broken} cannot be read: "
    )
    assert found.problems[2:] == [
        "chat/answers: the profile short-model has no row for this test,"
        " and the test is not marked pending",
        "chat/removed: the profile short-model has a row for this id, and"
        " no test has it",
    ]
    assert found.report().startswith(
        "The profile files do not fit the tests:\n  The profile first-model"
    )


def test_suite_check_without_a_profile_file_is_a_problem(
    tmp_path: Path,
) -> None:
    found = check_suite(collection(tmp_path, PASS), [tmp_path / "profiles"])

    assert found.problems == [
        f"The profile directories hold no profile: {tmp_path / 'profiles'}"
    ]


def test_suite_check_judges_the_specimen_profile_as_a_run_does(
    tmp_path: Path,
) -> None:
    # Each specimen test declares the row that a run with the profile must
    # produce, and the plugin's tests hold a run to those declarations. The
    # check must name the tests that a run refuses and the results that a
    # run finds overdue.
    declared = declared_rows(specimen_profile)
    refused = [
        test_id
        for test_id, row in declared.items()
        if row.get("status") == "error" and row.get("phase") == "setup"
    ]
    overdue = [
        test_id
        for test_id, row in declared.items()
        if row.get("outcome") == "overdue"
    ]
    assert refused and overdue
    suite = str(Path(str(specimen_profile.__file__)))
    name = specimen_profile.PROFILE_NAME
    write(tmp_path / "profiles", specimen_profile.PROFILE, name)

    found = check_suite(
        collection(tmp_path, suite), [tmp_path / "profiles"], TODAY
    )
    report = found.report()

    assert [problem.partition(":")[0] for problem in found.problems] == refused
    assert [
        note.partition(":")[0] for note in found.notes if "is overdue" in note
    ] == overdue
    assert found.notes == [
        "specimen_profile/row_that_differs_without_a_reason: its row in the"
        f" profile {name} expects False, which is not the default True, and"
        " has no reason",
        "specimen_profile/pending_row_after_its_deadline: its pending"
        f" result in the profile {name} is overdue since 2000-01-01",
        "specimen_profile/overdue_test_without_a_row: its pending result in"
        f" the profile {name} is overdue since 2000-01-01",
        "specimen_profile/pending_test_without_a_row: the test is marked"
        f" pending. These profiles have no row for it: {name}",
        "specimen_profile/pending_test_with_a_row: the test is marked"
        " pending. Every profile has a row for it, so the flag can go",
        "specimen_profile/overdue_test_without_a_row: the test is marked"
        f" pending. These profiles have no row for it: {name}",
        "specimen_profile/overdue_test_with_a_pending_row: the test is"
        " marked pending. Every profile has a row for it, so the flag can go",
    ]
    assert (
        "\nNotes, which do not fail the check:\n  specimen_profile/" in report
    )


def test_flag_of_a_pending_test_stays_while_a_profile_file_is_not_read(
    tmp_path: Path,
) -> None:
    suite = str(Path(str(specimen_profile.__file__)))
    profiles = tmp_path / "profiles"
    write(profiles, specimen_profile.PROFILE, specimen_profile.PROFILE_NAME)
    can_go = "Every profile has a row for it, so the flag can go"
    assert (
        can_go in check_suite(collection(tmp_path, suite), [profiles]).report()
    )

    # The file that is not read can be the one without the row.
    write(profiles, "profile: [unclosed\n", "broken-model")
    found = check_suite(collection(tmp_path, suite), [profiles])

    assert can_go not in found.report()
    assert any("These profiles have no row for it" in n for n in found.notes)


def test_suite_check_needs_tests_that_pytest_can_collect(
    tmp_path: Path,
) -> None:
    write(tmp_path / "profiles", PASS_PROFILE.format(name=NAME), NAME)
    suite = tmp_path / "test_plain.py"
    suite.write_text("async def test_plain():\n    pass\n")

    with pytest.raises(CollectionError, match="it has no @behavior_test"):
        check_suite(collection(tmp_path, str(suite)), [tmp_path / "profiles"])
    with pytest.raises(CollectionError):
        check_suite(
            collection(tmp_path, str(tmp_path / "missing.py")),
            [tmp_path / "profiles"],
        )
