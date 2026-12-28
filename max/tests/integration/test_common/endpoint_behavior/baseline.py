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
"""Previews and applies explicit profile edits to a complete suite."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import os
import sys
import tempfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import yaml
from ruamel.yaml import YAML
from ruamel.yaml.resolver import VersionedResolver
from test_common.endpoint_behavior.consistency import (
    check_profile,
    check_profiles,
)
from test_common.endpoint_behavior.export import rule
from test_common.endpoint_behavior.gate import (
    PENDING,
    ResultType,
    parse_deadline,
)
from test_common.endpoint_behavior.plugin import (
    CollectedTest,
    CollectionError,
    collect_tests,
)
from test_common.endpoint_behavior.profiles import (
    Profile,
    find_profile,
    parameter_types,
    parse_profile,
    profile_files,
)
from test_common.endpoint_behavior.results import completed_run
from test_common.endpoint_behavior.suite import (
    SuiteError,
    isolation_arguments,
    locate,
    suite_parser,
)

_HEADER = """##===----------------------------------------------------------------------===##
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
##===----------------------------------------------------------------------===##
"""


def _options(argv: Sequence[str]) -> argparse.Namespace:
    parser = suite_parser()
    parser.add_argument(
        "operation",
        choices=["sync", "new-profile", "inherit", "pin", "defer", "accept"],
    )
    parser.add_argument("--apply", metavar="PREVIEW")
    parser.add_argument("--suite-input", action="append", default=[])
    parser.add_argument("--profile", action="append", default=[])
    parser.add_argument("--tests", action="append", default=[])
    parser.add_argument("--reason")
    parser.add_argument("--deadline", type=parse_deadline)
    parser.add_argument("--expect")
    parser.add_argument("--description")
    parser.add_argument("--defer-all", action="store_true")
    parser.add_argument("--inherit", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--results-file", type=Path)
    parser.add_argument("--directory", type=Path)
    for name, kind in parameter_types().items():
        parser.add_argument("--" + name.replace("_", "-"), type=kind)
    args = parser.parse_args(argv)
    caller = Path(os.environ.get("BUILD_WORKING_DIRECTORY", "."))
    if args.results_file:
        args.results_file = (caller / args.results_file).absolute()
    if args.directory:
        args.directory = (caller / args.directory).resolve()
    op = args.operation
    creating = op == "new-profile"
    if op == "sync":
        if args.tests or args.profile or args.apply:
            raise ValueError("sync checks the complete suite and never writes")
        return args
    if not args.profile or (
        op in ("new-profile", "accept") and len(args.profile) != 1
    ):
        raise ValueError(
            "Name a profile with --profile (exactly one for new-profile or accept)"
        )
    if creating == bool(args.tests):
        raise ValueError(
            "Name the exact --tests to change, except with new-profile"
        )
    if (op == "pin") != (args.expect is not None):
        raise ValueError("Only pin takes and requires --expect")
    if not creating and (
        args.defer_all
        or args.description
        or args.directory
        or any(getattr(args, k) is not None for k in parameter_types())
    ):
        raise ValueError("Only new-profile takes deployment options")
    if args.deadline and not (op == "defer" or args.defer_all):
        raise ValueError("Only a deferral takes a deadline")
    if op == "accept":
        if not args.run_id or not args.results_file:
            raise ValueError("accept requires --results-file and --run-id")
    elif args.inherit or args.results_file or args.run_id:
        raise ValueError("Only accept takes evidence or --inherit")
    return args


def _accepted(
    test: CollectedTest,
    profile: Profile,
    recorded: dict[str, object],
    inherit: bool,
) -> object:
    current = rule(profile, test)
    print(
        f"{test.test_id} recorded {recorded.get('baseline')!r}, current {current['baseline']!r}"
    )
    value = recorded.get("value")
    if recorded.get("status") != "ok":
        raise ValueError(f"No valid observation for {test.test_id}")
    if recorded.get("definition") != test.definition or any(
        key not in recorded or recorded[key] != expected
        for key, expected in current.items()
    ):
        raise ValueError(f"Stale definition or rule for {test.test_id}")
    if inherit:
        if current["baseline"] != PENDING:
            raise ValueError("--inherit requires a pending decision")
        return None
    if recorded["outcome"] == "match":
        return current["baseline"]
    if test.default.result_type is ResultType.NUMBER:
        return f"[{value}, {value}]"
    if test.default.result_type is ResultType.CATEGORY:
        return {"one_of": [value]}
    return value


def _source(directory: Path) -> Path:
    # A suite binary reads runfiles. Edits belong to its source package.
    root = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    if root and directory.is_relative_to(Path.cwd()):
        return Path(root) / directory.relative_to(Path.cwd())
    return directory


class _ProfileResolver(VersionedResolver):
    """Quotes plain scalars according to the same rules as the profile reader."""

    versioned_resolver = yaml.SafeLoader.yaml_implicit_resolvers


def _propose(
    args: argparse.Namespace,
    tests: dict[str, CollectedTest],
    directories: list[Path],
    name: str,
) -> tuple[Path, str, str]:
    codec = YAML()
    codec.Resolver = _ProfileResolver
    codec.preserve_quotes = True
    creating = args.operation == "new-profile"
    if creating:
        if Path(name).name != name or any(
            p.stem == name for p in profile_files(directories)
        ):
            raise ValueError(f"Invalid or existing profile {name}")
        directory = args.directory or directories[0]
        if directory not in directories:
            raise ValueError("Choose one of the suite's profile directories")
        path = directory / f"{name}.yaml"
        if path.exists():
            raise ValueError(f"{path} already exists")
        original = ""
        document = {
            "profile": name,
            "description": args.description,
            "parameters": {k: getattr(args, k) for k in parameter_types()},
            "baselines": {},
        }
        profile = parse_profile(path, yaml.safe_dump(document))
        print(
            f"Create {path} with {profile.parameters} ({profile.description})"
        )
    else:
        path = find_profile(name, directories)
        original = path.read_text()
        profile = parse_profile(path, original)
        document = codec.load(original)
    rows = document["baselines"]
    evidence: dict[str, dict[str, object]] = {}
    if args.operation == "accept":
        run, evidence = completed_run(args.results_file, args.run_id, name)
        if (
            run["parameters"] != dataclasses.asdict(profile.parameters)
            or run["profile_description"] != profile.description
        ):
            raise ValueError("Stale deployment parameters or description")
    selected = list(tests) if creating else sorted(set(args.tests))
    for test_id in selected:
        test = tests[test_id]
        if creating and not args.defer_all:
            continue
        if args.operation == "accept":
            if test_id not in evidence:
                raise ValueError(f"Run did not select {test_id}")
            expect = _accepted(test, profile, evidence[test_id], args.inherit)
            if evidence[test_id]["outcome"] == "match":
                continue
        elif args.operation == "pin":
            expect = yaml.safe_load(args.expect)
            if expect == PENDING or expect is None:
                raise ValueError("Use defer or inherit explicitly")
        elif args.operation == "inherit":
            expect = None
        else:
            expect = PENDING
        if expect is None:
            rows.pop(test_id, None)
        else:
            row = rows.setdefault(test_id, {})
            row["expect"] = expect
            if args.reason is not None:
                row["reason"] = args.reason
            if args.deadline:
                row["deadline"] = args.deadline
            else:
                row.pop("deadline", None)

    output = io.StringIO()
    if creating:
        output.write(_HEADER)
    codec.dump(document, output)
    proposed = output.getvalue()
    updated = parse_profile(path, proposed)
    found = check_profile(
        updated, list(tests.values()), datetime.now(timezone.utc).date()
    )
    if found.problems:
        raise ValueError(found.report())
    changed = creating
    for test_id, test in tests.items():
        before = None if creating else rule(profile, test)
        after = rule(updated, test)
        if before != after:
            if test_id not in selected:
                raise ValueError(f"Edit would affect unrelated row {test_id}")
            print(f"{name} {test_id}: {before} -> {after}")
            changed = True
    return path, original, proposed if changed else original


def main(argv: Sequence[str]) -> int:
    """Checks every proposed file and verifies the preview before writing."""
    args = _options(argv)
    suite = locate(args.suite_tests, args.suite_profiles)
    tests = collect_tests(
        [
            str(suite.tests),
            *isolation_arguments(suite),
            *(f"--suite-input={path}" for path in args.suite_input),
        ]
    )
    directories = [_source(path) for path in suite.profiles]
    if not directories:
        raise ValueError("Supply at least one profile directory")
    if args.operation == "sync":
        found = check_profiles(tests, directories)
        print(found.report())
        return int(bool(found.problems))
    indexed = {t.test_id: t for t in tests}
    if unknown := set(args.tests) - indexed.keys():
        raise ValueError(f"Unknown tests {sorted(unknown)}")
    changes = [
        _propose(args, indexed, directories, name)
        for name in sorted(set(args.profile))
    ]
    if all(old == new for _, old, new in changes):
        if args.apply is not None:
            raise ValueError("Stale preview. No changes remain.")
        print("No changes.")
        return 0
    inputs = [
        repr(changes),
        *(repr((t.test_id, t.definition, t.default.written)) for t in tests),
    ]
    if args.results_file:
        inputs.append(args.results_file.read_text())
    token = hashlib.sha256(repr(inputs).encode()).hexdigest()
    if args.apply is None:
        print(f"Repeat with --apply {token}")
        return 0
    if args.apply != token:
        raise ValueError(
            "Stale preview. Review the new proposal before applying."
        )
    for path, old, new in changes:
        if old == new:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, delete=False
        ) as output:
            output.write(new)
        temporary = Path(output.name)
        try:
            if old:
                if path.read_text() != old:
                    raise ValueError(f"{path} changed during apply")
                temporary.chmod(path.stat().st_mode)
                temporary.replace(path)
            else:
                temporary.chmod(0o644)
                path.hardlink_to(temporary)
        finally:
            temporary.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (
        ValueError,
        CollectionError,
        SuiteError,
        OSError,
        yaml.YAMLError,
    ) as error:
        sys.exit(str(error))
