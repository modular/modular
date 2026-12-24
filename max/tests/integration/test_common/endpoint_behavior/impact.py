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
"""Compares fresh rule exports. No endpoint, Git access or history required."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

Key = tuple[str, str, str]
Rule = dict[str, object]


def read_snapshot(directory: Path, revision: str) -> dict[Key, Rule]:
    """Requires an export for each target discovered on this revision."""
    targets = (directory / "targets").read_text().splitlines()
    result = {}
    for index, target in enumerate(targets):
        data = json.loads((directory / f"{index}.json").read_text())
        if data["revision"] != revision or data["target"] != target:
            raise ValueError(f"Stale export for {target} at {revision}")
        if not data["profiles"]:
            raise ValueError(f"No profiles for {target}")
        for name, tests in data["profiles"].items():
            if not tests:
                raise ValueError(f"Empty collection for {name}")
            for test_id, rule in tests.items():
                result[target, name, test_id] = rule
    return result


def _established(rule: Rule | None) -> bool:
    return rule is not None and rule["baseline"] not in ("any", "pending")


def compare(before: dict[Key, Rule], after: dict[Key, Rule]) -> str:
    """Groups identical changes while retaining each affected profile."""
    groups: dict[tuple[str, str, str, str, str], list[str]] = defaultdict(list)
    gained = lost = 0
    for key in sorted(before.keys() | after.keys()):
        target, profile, test_id = key
        old, new = before.get(key), after.get(key)
        if old == new:
            continue
        gained += int(_established(new) and not _established(old))
        lost += int(_established(old) and not _established(new))
        if old is None:
            kind = "added"
        elif new is None:
            kind = "removed"
        elif any(
            old[k] != new[k] for k in ("result_type", "baseline", "deadline")
        ):
            kind = "gate changed"
        elif old["baseline_source"] != new["baseline_source"]:
            kind = "source changed"
        elif old["default"] != new["default"]:
            kind = "default changed behind override"
        else:
            kind = "reason changed"
        groups[
            target,
            test_id,
            kind,
            json.dumps(old, sort_keys=True),
            json.dumps(new, sort_keys=True),
        ].append(profile)
    lines = [
        f"{sum(map(len, groups.values()))} changed rules. Established comparisons gained {gained}, lost {lost}."
    ]
    for (target, test, kind, old_text, new_text), profiles in groups.items():
        lines.extend(
            [
                f"{target} {test} ({kind})",
                f"Profiles: {', '.join(profiles)}",
                f"- {old_text}",
                f"+ {new_text}",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    """Writes one revision-bound report to a new path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("base")
    parser.add_argument("merge")
    args = parser.parse_args()
    base = read_snapshot(args.directory / "base", args.base)
    merged = read_snapshot(args.directory / "merge", args.merge)
    if not base and not merged:
        raise ValueError("Both collections are empty")
    diff = compare(base, merged)
    with (args.directory / "impact.txt").open("x") as output:
        output.write(f"{args.base} -> {args.merge}\n{diff}\n")
    print(diff.splitlines()[0])


if __name__ == "__main__":
    main()
