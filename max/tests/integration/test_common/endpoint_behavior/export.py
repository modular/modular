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
"""Exports one complete collection for review without starting an endpoint."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

from test_common.endpoint_behavior.plugin import CollectedTest, collect_tests
from test_common.endpoint_behavior.profiles import (
    Profile,
    baseline_of,
    load_profile,
    profile_files,
)
from test_common.endpoint_behavior.suite import (
    Suite,
    isolation_arguments,
    locate,
    suite_parser,
)


def rule(profile: Profile, test: CollectedTest) -> dict[str, object]:
    """Records the decision, including what future default edits can change."""
    # TODO(CENG-1622): Remove the pending argument and marker source once
    # the base has export.py. For the first comparison CI copies this module
    # into the base, where the resolver still takes the marker's deferral.
    args = (test.pending,) if hasattr(test, "pending") else ()
    baseline = baseline_of(profile, test.test_id, test.default, *args)
    row = profile.rows.get(test.test_id)
    deadline = getattr(baseline, "deadline", None)
    return {
        "result_type": test.default.result_type.value,
        "default": test.default.written,
        "baseline": baseline.written,
        "baseline_source": "profile"
        if row
        else ("marker" if args and args[0] else "default"),
        "reason": row.reason if row else None,
        "deadline": deadline.isoformat() if deadline else None,
    }


def export(
    suite: Suite, arguments: Sequence[str] = ()
) -> dict[str, dict[str, dict[str, object]]]:
    """Exports every profile or fails the comparison."""
    tests = collect_tests(
        [str(suite.tests), *isolation_arguments(suite), *arguments]
    )
    profiles = {}
    for path in profile_files(suite.profiles):
        profile = load_profile(path)
        if profile.name in profiles:
            raise ValueError(f"Duplicate profile {profile.name}")
        stale = profile.rows.keys() - {t.test_id for t in tests}
        if stale:
            raise ValueError(f"{path} has unknown tests {sorted(stale)}")
        profiles[profile.name] = {t.test_id: rule(profile, t) for t in tests}
    if not profiles or not tests:
        raise ValueError("The comparison needs tests and profiles")
    return profiles


def main(arguments: Sequence[str]) -> None:
    """Writes a fresh snapshot tied to the requested revision and target."""
    parser = suite_parser()
    parser.add_argument("mode", choices=["export"])
    parser.add_argument("--revision", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", type=Path, required=True)
    options, rest = parser.parse_known_args(arguments)
    profiles = export(locate(options.suite_tests, options.suite_profiles), rest)
    with options.output.open("x") as output:
        json.dump(
            {
                "revision": options.revision,
                "target": options.target,
                "profiles": profiles,
            },
            output,
            sort_keys=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
