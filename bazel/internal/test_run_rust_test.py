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
"""Runs run_rust_test.sh on a libtest binary and parses the test.xml it writes.

BuildBuddy drops a test.xml that doesn't parse, so a test that only checks
the runner's exit code would miss a failure's output breaking the file.
"""

import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

RUNNER = os.environ["RUN_RUST_TEST"]
FIXTURE = os.environ["RUN_RUST_TEST_FIXTURE"]
TARGET = "//fixture:test"
MARKUP = 'a < b && "c" > d'


def run(
    tmp_path: Path, *args: str, prefix: str = "", exclude_prefix: str = ""
) -> tuple[int, ET.Element]:
    xml = tmp_path / "test.xml"
    result = subprocess.run(
        ["bash", RUNNER, *args],
        env={
            "PATH": os.environ["PATH"],
            "TEST_TARGET": TARGET,
            "TEST_TMPDIR": str(tmp_path),
            "XML_OUTPUT_FILE": str(xml),
            "RUST_TEST_PER_PROCESS_PREFIX": prefix,
            "RUST_TEST_PER_PROCESS_EXCLUDE_PREFIX": exclude_prefix,
        },
        capture_output=True,
    )
    return result.returncode, ET.parse(xml).getroot()


def failures_by_name(root: ET.Element) -> dict[str, str | None]:
    """Maps each test case's name to its failure's text, or None if it passed."""
    cases: dict[str, str | None] = {}
    for case in root.iter("testcase"):
        failure = case.find("failure")
        cases[case.get("name", "")] = (
            None if failure is None else (failure.text or "")
        )
    return cases


def suite_counts(root: ET.Element) -> tuple[str | None, str | None]:
    suite = root.find("testsuite")
    assert suite is not None
    return suite.get("tests"), suite.get("failures")


def test_passing_run(tmp_path: Path) -> None:
    code, root = run(tmp_path, FIXTURE, "--exact", "passes")
    assert code == 0
    assert failures_by_name(root) == {TARGET: None}
    assert suite_counts(root) == ("1", "0")


def test_failure_is_libtest_report(tmp_path: Path) -> None:
    code, root = run(tmp_path, FIXTURE, "--exact", "fails_with_markup")
    assert code == 101
    text = failures_by_name(root)[TARGET]
    assert text is not None
    assert text.startswith("failures:")
    assert MARKUP in text
    assert "failed on purpose" in text
    assert "\x01" not in text
    assert "\x1b" not in text
    assert suite_counts(root) == ("1", "1")


def test_binary_that_dies_reports_its_whole_log(tmp_path: Path) -> None:
    code, root = run(tmp_path, FIXTURE, "--exact", "aborts_after_invalid_utf8")
    assert code == 134
    text = failures_by_name(root)[TARGET]
    assert text is not None
    assert "running 1 test" in text
    assert "raw  bytes" in text


def test_per_process(tmp_path: Path) -> None:
    code, root = run(tmp_path, "--per-process", FIXTURE)
    assert code == 1
    cases = failures_by_name(root)
    assert cases.keys() == {
        "passes",
        "fails_with_markup",
        "aborts_after_invalid_utf8",
    }
    assert cases["passes"] is None
    assert MARKUP in (cases["fails_with_markup"] or "")
    assert "raw  bytes" in (cases["aborts_after_invalid_utf8"] or "")
    assert suite_counts(root) == ("3", "2")


def test_per_process_intersects_prefix_and_user_filter(tmp_path: Path) -> None:
    # Both "passes" and "fails_with_markup" contain "s".
    code, root = run(tmp_path, "--per-process", FIXTURE, "s", prefix="pass")
    assert code == 0
    assert failures_by_name(root) == {"passes": None}

    code, root = run(
        tmp_path, "--per-process", FIXTURE, "markup", prefix="pass"
    )
    assert code == 0
    assert suite_counts(root) == ("0", "0")


def test_per_process_keeps_exact_names_isolated(tmp_path: Path) -> None:
    args = ("--per-process", FIXTURE, "passes", "fails_with_markup")
    code, root = run(tmp_path, *args, prefix="pass")
    assert code == 0
    assert failures_by_name(root) == {"passes": None}

    code, root = run(tmp_path, *args, "--exact", exclude_prefix="fails")
    assert code == 0
    assert failures_by_name(root) == {"passes": None}


def test_per_process_listing_failure(tmp_path: Path) -> None:
    code, root = run(tmp_path, "--per-process", FIXTURE, "--no-such-flag")
    assert code == 101
    text = failures_by_name(root)[TARGET]
    assert text is not None
    assert "no-such-flag" in text
    assert suite_counts(root) == ("1", "1")
