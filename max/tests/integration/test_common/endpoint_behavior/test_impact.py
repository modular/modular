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
"""Tests review of inherited rules, pins and lost comparisons."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from test_common.endpoint_behavior.export import rule
from test_common.endpoint_behavior.gate import ResultType, parse_expect
from test_common.endpoint_behavior.impact import (
    Key,
    Rule,
    compare,
    main,
    read_snapshot,
)
from test_common.endpoint_behavior.plugin import CollectedTest
from test_common.endpoint_behavior.profiles import Parameters, Profile, Row


def test_default_moves_only_inheritors_and_unpin_changes_source() -> None:
    key = "chat/answer"
    parameters = Parameters("model", 100, 50)
    profiles = [
        Profile(name, name, parameters, {key: row} if row else {})
        for name, row in [
            ("first", None),
            ("second", None),
            ("pinned", Row(True)),
            ("deferred", Row("pending")),
        ]
    ]

    def snapshot(default: bool) -> dict[Key, Rule]:
        test = CollectedTest(
            key, parse_expect(ResultType.VERDICT, default), "test"
        )
        return {("suite", p.name, key): rule(p, test) for p in profiles}

    old, new = snapshot(True), snapshot(False)
    diff = compare(old, new)
    assert diff.count("gate changed") == 1
    assert "Profiles: first, second" in diff
    assert diff.count("default changed behind override") == 2
    assert "pinned" in diff and "deferred" in diff
    pinned = ("suite", "pinned", key)
    new = snapshot(True)
    new[pinned]["baseline_source"] = "default"
    assert "source changed" in compare(old, new)
    new[pinned]["baseline"] = "pending"
    del new["suite", "second", key]
    assert "lost 2" in compare(old, new)
    assert "gained 2" in compare(new, old)
    assert "(removed)" in compare(old, new)
    assert "(added)" in compare(new, old)
    new = snapshot(True)
    new["suite", "deferred", key]["deadline"] = "2027-01-15"
    assert "gate changed" in compare(old, new)
    assert "2027-01-15" in compare(old, new)


def test_unpin_inherits_the_merged_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The PR removes a true pin while the base independently changes the default.
    key = "chat/answer"
    parameters = Parameters("model", 100, 50)
    for side, default, rows in (
        ("base", False, {key: Row(True)}),
        ("head", True, {}),
        ("merge", False, {}),
    ):
        directory = tmp_path / side
        directory.mkdir()
        (directory / "targets").write_text("suite\n")
        test = CollectedTest(
            key, parse_expect(ResultType.VERDICT, default), "test"
        )
        profile = Profile("profile", "model", parameters, rows)
        (directory / "0.json").write_text(
            json.dumps(
                {
                    "revision": side + "-sha",
                    "target": "suite",
                    "profiles": {"profile": {key: rule(profile, test)}},
                }
            )
        )
    monkeypatch.setattr(
        sys, "argv", ["impact", str(tmp_path), "base-sha", "merge-sha"]
    )
    main()
    report = (tmp_path / "impact.txt").read_text()
    assert report.startswith("base-sha -> merge-sha\n")
    assert "gate changed" in report
    assert '"baseline": false, "baseline_source": "default"' in report


def test_missing_or_stale_snapshot_blocks_review(tmp_path: Path) -> None:
    (tmp_path / "targets").write_text("suite\n")
    with pytest.raises(FileNotFoundError):
        read_snapshot(tmp_path, "new")
    (tmp_path / "0.json").write_text(
        json.dumps({"target": "suite", "revision": "old"})
    )
    with pytest.raises(ValueError, match="Stale"):
        read_snapshot(tmp_path, "new")
