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
"""Finds which CI tests run each MAX docs code file.

Asks Bazel (with one bazel query, no build) which test targets depend on
each Python and Mojo file in max/docs/site/code/ and max/examples/, and
writes a test map: a JSON file with each file's tests and CI status. Pass
the test map to report-code-coverage.py --test-map, so the coverage report
counts a docs code block as tested only when CI runs the file it matches.

Example, from the root of the modular repo:
    python3 max/docs/site/scripts/resolve-doc-test-targets.py \\
        --output /tmp/test-map.json
    ./bazelw run //max/docs/site/scripts:resolve-doc-test-targets -- \\
        --output /tmp/test-map.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, TypedDict, get_args

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(
    os.environ.get(
        "BUILD_WORKSPACE_DIRECTORY",
        SCRIPT_DIR.parent.parent.parent.parent,
    )
)

SCHEMA_VERSION = 1
SCOPE_PACKAGES = ("max/docs/site/code", "max/examples")
QUERY = " + ".join(f"//{package}/...:*" for package in SCOPE_PACKAGES)
CODE_EXTENSIONS = frozenset({".py", ".mojo"})

# Tests with these tags are checks on the source, not runs of it.
LINT_TAGS = frozenset({"lint-test", "pydeps"})
# CI runs a test with this tag only on its GPU lanes.
GPU_TAG = "gpu"
MANUAL_TAG = "manual"
# A target_compatible_with label that names a GPU (for example //:has_gpu or
# //:nvidia_gpu) keeps the target off the Linux CPU lane.
GPU_CONSTRAINT_RE = re.compile(r"gpu", re.IGNORECASE)

CiStatus = Literal["ci", "gpu_only", "manual_only", "no_test"]


@dataclass(frozen=True)
class Rule:
    """A Bazel rule from the query output, with only the fields we use."""

    label: str
    rule_class: str
    tags: tuple[str, ...]
    compatible_with: tuple[str, ...]
    inputs: tuple[str, ...]


@dataclass(frozen=True)
class TestTarget:
    """A test target and how CI treats it."""

    label: str
    tags: tuple[str, ...]
    manual: bool
    needs_gpu: bool
    gpu_untagged: bool


class TestEntry(TypedDict):
    tags: list[str]
    manual: bool
    needs_gpu: bool
    gpu_untagged: bool


class SourceEntry(TypedDict):
    status: CiStatus
    tests: list[str]


class TestMap(TypedDict):
    schema_version: int
    generated_at: str
    query: str
    tests: dict[str, TestEntry]
    sources: dict[str, SourceEntry]


def _attribute_list(
    attributes: Sequence[Mapping[str, object]], name: str
) -> tuple[str, ...]:
    for attribute in attributes:
        if attribute.get("name") == name:
            values = attribute.get("stringListValue", [])
            assert isinstance(values, list)
            return tuple(str(value) for value in values)
    return ()


def parse_query_output(
    lines: Iterable[str],
) -> tuple[dict[str, Rule], set[str]]:
    """Parses ``--output=streamed_jsonproto`` into rules and source files.

    Bazel flattens ``select()`` into the union of its branches here, so a
    ``target_compatible_with`` that is incompatible only on macOS still shows
    ``@platforms//:incompatible``. Callers must ignore that label.
    """
    rules: dict[str, Rule] = {}
    source_files: set[str] = set()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        target = json.loads(line)
        kind = target.get("type")
        if kind == "SOURCE_FILE":
            source_files.add(target["sourceFile"]["name"])
        elif kind == "RULE":
            rule = target["rule"]
            attributes = rule.get("attribute", [])
            rules[rule["name"]] = Rule(
                label=rule["name"],
                rule_class=rule["ruleClass"],
                tags=_attribute_list(attributes, "tags"),
                compatible_with=_attribute_list(
                    attributes, "target_compatible_with"
                ),
                inputs=tuple(rule.get("ruleInput", [])),
            )
    return rules, source_files


def is_test_rule(rule: Rule) -> bool:
    """Returns True for a test CI runs, leaving out lint and pydeps checks."""
    if not rule.rule_class.endswith("_test"):
        return False
    return not LINT_TAGS.intersection(rule.tags)


def label_to_path(label: str) -> str | None:
    """Returns the repo-relative path of a main-repo file label."""
    if not label.startswith("//") or ":" not in label:
        return None
    package, name = label[2:].split(":", 1)
    return f"{package}/{name}" if package else name


def local_closure(start: str, rules: Mapping[str, Rule]) -> set[str]:
    """Returns every in-scope label ``start`` reaches through rule inputs.

    The query covers only the two docs code trees, so the walk stops at the
    first label outside them. A source file that reaches a test only through
    a target in another tree is not found, which is acceptable because docs
    examples keep their sources and tests in the same package.
    """
    seen = {start}
    stack = [start]
    while stack:
        rule = rules.get(stack.pop())
        if rule is None:
            continue
        for dep in rule.inputs:
            if dep not in seen and (dep in rules or _in_scope(dep)):
                seen.add(dep)
                stack.append(dep)
    return seen


def _in_scope(label: str) -> bool:
    path = label_to_path(label)
    return path is not None and path.startswith(
        tuple(f"{package}/" for package in SCOPE_PACKAGES)
    )


def _needs_gpu(rule: Rule) -> bool:
    return any(
        GPU_CONSTRAINT_RE.search(label) for label in rule.compatible_with
    )


def classify_test(
    rule: Rule, closure: Iterable[str], rules: Mapping[str, Rule]
) -> TestTarget:
    """Decides which CI lanes run ``rule``.

    The ``gpu`` tag only adds a test to the GPU lanes: the Linux CPU lane
    still runs it. A GPU constraint on the test or on a rule it depends on
    (usually its binary) keeps it off the CPU lane, so only that sets
    ``needs_gpu``. Without the ``gpu`` tag the Linux GPU lanes skip a
    constrained test too, so ``gpu_untagged`` marks that case.
    """
    tagged_gpu = GPU_TAG in rule.tags
    constrained = _needs_gpu(rule) or any(
        _needs_gpu(rules[label]) for label in closure if label in rules
    )
    return TestTarget(
        label=rule.label,
        tags=rule.tags,
        manual=MANUAL_TAG in rule.tags,
        needs_gpu=constrained,
        gpu_untagged=constrained and not tagged_gpu,
    )


def status_for(tests: Sequence[TestTarget]) -> CiStatus:
    """Returns the strongest CI status among the tests on one file."""
    if any(not test.manual and not test.needs_gpu for test in tests):
        return "ci"
    if any(not test.manual for test in tests):
        return "gpu_only"
    if tests:
        return "manual_only"
    return "no_test"


def build_test_map(
    rules: Mapping[str, Rule],
    source_files: Iterable[str],
    repo_root: Path,
    generated_at: datetime | None = None,
) -> TestMap:
    """Builds the test map from parsed query output and the tree on disk."""
    tests: dict[str, TestTarget] = {}
    tests_by_source: dict[str, list[TestTarget]] = {}
    for rule in rules.values():
        if not is_test_rule(rule):
            continue
        closure = local_closure(rule.label, rules)
        test = classify_test(rule, closure, rules)
        tests[rule.label] = test
        for label in closure:
            path = label_to_path(label)
            if path is not None and Path(path).suffix in CODE_EXTENSIONS:
                tests_by_source.setdefault(path, []).append(test)

    # Files that no BUILD file names still belong in the map as no_test.
    paths = {
        path
        for path in (label_to_path(label) for label in source_files)
        if path is not None and Path(path).suffix in CODE_EXTENSIONS
    }
    for package in SCOPE_PACKAGES:
        root = repo_root / package
        if root.is_dir():
            for file in root.rglob("*"):
                if file.is_file() and file.suffix in CODE_EXTENSIONS:
                    paths.add(file.relative_to(repo_root).as_posix())
    paths.update(tests_by_source)

    sources: dict[str, SourceEntry] = {}
    for path in sorted(paths):
        on_file = sorted(
            tests_by_source.get(path, []), key=lambda test: test.label
        )
        sources[path] = {
            "status": status_for(on_file),
            "tests": [test.label for test in on_file],
        }

    when = generated_at or datetime.now(timezone.utc)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": when.isoformat(),
        "query": QUERY,
        "tests": {
            label: {
                "tags": list(test.tags),
                "manual": test.manual,
                "needs_gpu": test.needs_gpu,
                "gpu_untagged": test.gpu_untagged,
            }
            for label, test in sorted(tests.items())
        },
        "sources": sources,
    }


class ResolveError(Exception):
    """A problem with the script's inputs, explained for the person who ran it."""


def run_query(repo_root: Path, bazel: str) -> list[str]:
    """Runs the scoped ``bazel query`` and returns its JSON lines.

    Raises:
        ResolveError: Bazel could not be started or the query failed.
    """
    command = [bazel, "query", QUERY, "--output=streamed_jsonproto"]
    try:
        result = subprocess.run(
            command,
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        raise ResolveError(
            f"Could not run Bazel: {bazel!r} was not found in {repo_root}. "
            "Pass --repo-root with the path to your modular checkout "
            "(where ./bazelw is), or pass --bazel with the path to a bazel "
            "or bazelisk binary."
        ) from None
    except subprocess.CalledProcessError as error:
        tail = "\n".join(error.stderr.strip().splitlines()[-15:])
        raise ResolveError(
            "bazel query failed, so no test map was written. This script "
            "asks Bazel which tests depend on each file in "
            f"{' and '.join(SCOPE_PACKAGES)}; a BUILD.bazel error in those "
            "folders, or a broken Bazel setup, stops it. To see the full "
            f"error, run this from {repo_root}:\n  {' '.join(command[:2])} "
            f"'{QUERY}'\nLast lines of Bazel's output:\n{tail}"
        ) from None
    return result.stdout.splitlines()


def read_query_output(path: Path) -> list[str]:
    """Reads a saved ``streamed_jsonproto`` query result.

    Raises:
        ResolveError: The file is missing or unreadable.
    """
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise ResolveError(
            f"The saved query output {path} does not exist. --query-output "
            "takes a file written by:\n  ./bazelw query "
            f"'{QUERY}' --output=streamed_jsonproto > FILE\nLeave out "
            "--query-output to have this script run the query itself."
        ) from None
    except OSError as error:
        raise ResolveError(
            f"Could not read the saved query output {path}: {error.strerror}."
        ) from None


STATUS_DESCRIPTIONS: dict[str, str] = {
    "ci": "are tested in CI",
    "gpu_only": "are tested only on GPU CI lanes",
    "manual_only": 'have only tests tagged "manual", which CI skips',
    "no_test": "have no test",
}


def summarize(test_map: TestMap, output: Path) -> str:
    """Returns what the script found, for the terminal."""
    counts: dict[str, int] = {}
    for entry in test_map["sources"].values():
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    width = len(str(max(counts.values(), default=0)))
    lines = [
        f"Wrote the test map to {output}.",
        (
            f"Checked {len(test_map['sources'])} Python and Mojo files in "
            f"{' and '.join(f'{p}/' for p in SCOPE_PACKAGES)} against "
            f"{len(test_map['tests'])} Bazel tests:"
        ),
    ]
    for status in get_args(CiStatus):
        lines.append(
            f"  {counts.get(status, 0):>{width}} {STATUS_DESCRIPTIONS[status]}"
        )
    untagged = [
        label
        for label, test in test_map["tests"].items()
        if test["gpu_untagged"] and not test["manual"]
    ]
    if untagged:
        lines.append(
            f"Warning: {len(untagged)} tests need a GPU but are not tagged "
            '"gpu". CI\'s Linux GPU lanes run only tests tagged "gpu", so '
            "only macOS CI runs these. The map counts them as tested on GPU "
            'lanes. To fix this, add "gpu" to the tags of each test in its '
            "BUILD.bazel file:"
        )
        lines.extend(f"  {label}" for label in untagged)
    return "\n".join(lines)


def _user_path(path: Path) -> Path:
    """Resolves ``path`` against the caller's directory under ``bazel run``."""
    if path.is_absolute():
        return path
    return Path(os.environ.get("BUILD_WORKING_DIRECTORY", Path.cwd())) / path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="PATH",
        default=Path("test-map.json"),
        help=(
            "Write the test map (JSON) to this file (default: test-map.json "
            "in the current directory). Pass it to report-code-coverage.py "
            "--test-map."
        ),
    )
    parser.add_argument(
        "--query-output",
        type=Path,
        metavar="PATH",
        help=(
            "Read a saved `bazel query --output=streamed_jsonproto` result "
            "from this file instead of running Bazel. Mainly for testing."
        ),
    )
    parser.add_argument(
        "--bazel",
        default="./bazelw",
        help=(
            "The Bazel command to run, from the repo root (default: ./bazelw)."
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        metavar="PATH",
        default=REPO_ROOT,
        help=(
            "Root of the modular repo (default: found from this script's "
            "location)."
        ),
    )
    args = parser.parse_args(argv)

    try:
        test_map = _resolve(args)
    except ResolveError as error:
        print(f"resolve-doc-test-targets.py: error: {error}", file=sys.stderr)
        return 1
    output = _user_path(args.output)
    output.write_text(json.dumps(test_map, indent=2) + "\n")
    print(summarize(test_map, output), file=sys.stderr)
    return 0


def _resolve(args: argparse.Namespace) -> TestMap:
    repo_root = _user_path(args.repo_root).resolve()
    missing = [p for p in SCOPE_PACKAGES if not (repo_root / p).is_dir()]
    if missing:
        raise ResolveError(
            f"{repo_root} does not look like the modular repo: it has no "
            f"{' or '.join(f'{p}/' for p in missing)} folder. Pass "
            "--repo-root with the path to your modular checkout. Without "
            "it, the script uses the checkout it is in."
        )
    if args.query_output is not None:
        lines = read_query_output(_user_path(args.query_output))
    else:
        lines = run_query(repo_root, args.bazel)
    try:
        rules, source_files = parse_query_output(lines)
    except (json.JSONDecodeError, KeyError) as error:
        raise ResolveError(
            "Could not read Bazel's query output as "
            f"--output=streamed_jsonproto ({error}). If you passed "
            "--query-output, make sure the file came from that format."
        ) from None
    test_map = build_test_map(rules, source_files, repo_root)
    if not test_map["tests"]:
        raise ResolveError(
            "bazel query found no test targets in "
            f"{' or '.join(SCOPE_PACKAGES)}, so every file would count as "
            "untested. That usually means the query ran in the wrong "
            "directory or read the wrong saved output. No test map was "
            "written."
        )
    return test_map


if __name__ == "__main__":
    sys.exit(main())
