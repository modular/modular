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
"""The results file of one run of endpoint behavior tests.

The file is JSON Lines. The first line is the run record, then comes one
line per test, and the last line is the conclusion. Each line is written
when its test finishes, so a run that dies keeps the rows it produced, and a
file without a conclusion is a run that did not end.
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from test_common.endpoint_behavior.gate import (
    Conclusion,
    Outcome,
    ResultType,
    Status,
    Value,
    check_value,
)

RUN = "run"
RESULT = "result"
CONCLUSION = "conclusion"

# Raise this number when a field changes its meaning or goes away.
VERSION = 2

# The text of an exception or of the endpoint can hold a whole response, and
# a row is not the place for one.
LINE_LIMIT = 200
_CUT = "..."


def first_line(text: str) -> str:
    """Returns the first line of a text, cut at ``LINE_LIMIT`` characters.

    Args:
        text: A text that goes into a row.

    Returns:
        The line, which ends with three dots if it was cut.
    """
    lines = text.splitlines()
    line = lines[0] if lines else ""
    if len(line) > LINE_LIMIT:
        return line[: LINE_LIMIT - len(_CUT)] + _CUT
    return line


@dataclass(frozen=True)
class RunRecord:
    """What a run was asked to do.

    ``profile`` is the name of the model profile, or ``None`` for a run
    that was judged against the defaults in the markers. ``parameters``
    holds the profile's parameters, or the ones given as flags, with
    ``None`` for one that was not given. ``seed`` is the seed of the random
    inputs, which ``--seed`` gives to a run that repeats them.
    ``selection`` holds the names given to ``--tests``. ``arguments`` holds
    the files, directories and node ids that pytest was given, relative to
    its root directory where they are inside it. The two filters hold the
    expressions of ``-k`` and ``-m``. ``partial`` says that
    the run left tests out, so its conclusion is not the conclusion for a
    profile. ``groups`` holds the description of each group in the run, or
    ``None`` for a group that has no marker.
    """

    run_id: str
    selected_count: int
    total_count: int | None
    source: str
    suite_revision: str | None
    server_revision: str | None
    deployment: str | None
    profile_description: str | None
    dirty: bool | None
    ci_url: str | None
    url: str
    model: str
    profile: str | None
    parameters: dict[str, object]
    seed: int
    selection: tuple[str, ...]
    arguments: tuple[str, ...]
    keyword_filter: str | None
    marker_filter: str | None
    partial: bool
    groups: dict[str, str | None]
    started_at: str
    version: int = VERSION


@dataclass(frozen=True)
class ResultRow:
    """The one row of a test.

    ``value`` is ``None`` unless the status is ``ok``. ``error`` and
    ``phase`` say why and where a test with status ``error`` failed.
    ``error`` is the first line of the reason, cut at ``LINE_LIMIT``
    characters. For an exception, ``location`` is the last line of the
    test's file that the exception passed.
    ``baseline`` is the baseline that the result was judged against, in the
    form it was written, or ``None`` for an invalid override.
    ``default`` is the default from the test's marker. ``reason`` is the reason on the profile's row.
    ``deadline`` is the deadline of a pending result. ``position`` counts
    the tests that started, from 1, and is ``None`` for a test that did not
    run.
    """

    run_id: str
    test_id: str
    test_location: str
    definition: str
    baseline_source: str
    rule_location: str
    group: str
    description: str
    result_type: ResultType
    value: Value | None
    unit: str | None
    message: str
    status: Status
    error: str | None
    phase: str | None
    location: str | None
    outcome: Outcome
    direction: str | None
    baseline: object
    default: object
    reason: str | None
    deadline: str | None
    duration_s: float | None
    position: int | None


@dataclass(frozen=True)
class ConclusionRecord:
    """How a run ended, with the number of results per outcome."""

    run_id: str
    conclusion: Conclusion
    exit_code: int
    execution: dict[str, int]
    counts: dict[str, int]
    finished_at: str


_KIND: dict[type, str] = {
    RunRecord: RUN,
    ResultRow: RESULT,
    ConclusionRecord: CONCLUSION,
}


class ResultsWriter:
    """Writes the lines of a results file, each one as soon as it is known.

    Args:
        path: The file to write. A file that exists is replaced.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", encoding="utf-8")

    def write(self, record: RunRecord | ResultRow | ConclusionRecord) -> None:
        """Adds one line and hands it to the operating system.

        Args:
            record: The record to write.
        """
        line = {"record": _KIND[type(record)], **dataclasses.asdict(record)}
        self._file.write(json.dumps(line) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Closes the file."""
        self._file.close()


def read_results(path: Path) -> list[dict[str, object]]:
    """Reads the lines of a results file.

    Args:
        path: The results file.

    Returns:
        One dictionary per line, in file order. The ``record`` field of
        each says what the line is.
    """
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def completed_run(
    path: Path, run_id: str, profile: str, *, full: bool = False
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    """Validates a completed results file without judging observations again.

    Args:
        path: The JSON Lines file written by the suite.
        run_id: The expected ID of every record in the file.
        profile: The expected deployment profile name.
        full: Requires a passing run covering the whole collection. By
            default, a completed partial or failing run can supply evidence
            for individual tests.

    Returns:
        The run header and the result rows indexed by test ID.

    Raises:
        ValueError: If the version or identity is wrong, records are missing
            or inconsistent, or the requested coverage is absent.
    """
    records = read_results(path)
    if len(records) < 3:
        raise ValueError("Missing results or conclusion")
    header, *rows, end = records
    if header.get("version") != VERSION:
        raise ValueError(f"Unsupported results version {header.get('version')}")
    if not run_id or any(record.get("run_id") != run_id for record in records):
        raise ValueError("Wrong run id")
    if header.get("profile") != profile:
        raise ValueError("Wrong profile")
    indexed = {str(row.get("test_id")): row for row in rows}
    if (
        header.get("record") != RUN
        or end.get("record") != CONCLUSION
        or any(
            row.get("record") != RESULT or not row.get("test_id")
            for row in rows
        )
        or len(rows) != len(indexed)
        or len(rows) != header.get("selected_count")
        or end.get("counts") != Counter(row.get("outcome") for row in rows)
        or end.get("execution") != Counter(row.get("status") for row in rows)
        or (end.get("conclusion"), end.get("exit_code"))
        not in (("pass", 0), ("fail", 1))
    ):
        raise ValueError("Incomplete or inconsistent results")
    for row in rows:
        status = Status(row["status"])
        outcome = Outcome(row["outcome"])
        if status is Status.OK:
            problem = check_value(
                ResultType(row["result_type"]), row.get("value")
            )
            if problem or outcome in (Outcome.NOT_RUN, Outcome.ERROR):
                raise ValueError(problem or "Missing observation")
        elif row.get("value") is not None or status.value != outcome.value:
            raise ValueError(
                "An unsuccessful test cannot have a value or comparison"
            )
    if full and (
        header.get("partial") is not False
        or header.get("total_count") != len(rows)
        or end["exit_code"] != 0
        or any(
            r["status"] != "ok"
            or r["outcome"] not in ("match", "observe_only", "pending")
            for r in rows
        )
    ):
        raise ValueError("Expected a passing full run")
    return header, indexed
