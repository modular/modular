#!/usr/bin/env python3
# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Merges complete `BENCHJSON` comparison matrices into per-model tables.

Every model/workload must contain `native`, `hf-python`, and every additional
implementation observed for that model. This makes `universal` optional for a model
that cannot build it, while rejecting a partial `universal` run. Pass
`--expect-impl` to require another implementation even when it produced no rows.

Guide: `tokenizer/docs/benchmarks-and-verification.md`.

Run: merge_bench.py rust.log python.log [--markdown]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Mapping, Sequence, TextIO

from benchmark_schema import (
    BenchmarkQuantity,
    human_rate,
    parse_operations,
    parse_quantity,
)

BASELINE = "native"
DEFAULT_REQUIRED_IMPLEMENTATIONS = (BASELINE, "hf-python")
CellKey = tuple[str, str]


class BenchmarkDataError(ValueError):
    """Reports an invalid or incomplete benchmark comparison."""


@dataclass(frozen=True)
class BenchmarkResult:
    """Stores one measured implementation cell and its source location."""

    model: str
    workload: str
    implementation: str
    operations: int
    quantity: BenchmarkQuantity
    source: str


BenchmarkRows = dict[CellKey, dict[str, BenchmarkResult]]


def _required_string(payload: Mapping[str, object], field: str, source: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value:
        raise BenchmarkDataError(
            f"{source}: BENCHJSON field {field!r} must be a non-empty string"
        )
    return value


def _parse_result(payload_text: str, source: str) -> BenchmarkResult:
    try:
        payload_object: object = json.loads(payload_text)
    except json.JSONDecodeError as error:
        raise BenchmarkDataError(
            f"{source}: malformed BENCHJSON: {error.msg}"
        ) from error
    if not isinstance(payload_object, dict):
        raise BenchmarkDataError(f"{source}: BENCHJSON payload must be an object")

    model = _required_string(payload_object, "model", source)
    workload = _required_string(payload_object, "workload", source)
    implementation = _required_string(payload_object, "impl", source)

    try:
        quantity = parse_quantity(payload_object, source)
        operations = parse_operations(payload_object, source)
    except ValueError as error:
        raise BenchmarkDataError(str(error)) from error
    return BenchmarkResult(
        model,
        workload,
        implementation,
        operations,
        quantity,
        source,
    )


def _load_stream(stream: TextIO, source_name: str, rows: BenchmarkRows) -> None:
    for line_number, line in enumerate(stream, start=1):
        _, marker, payload = line.partition("BENCHJSON ")
        if not marker:
            continue
        source = f"{source_name}:{line_number}"
        result = _parse_result(payload, source)
        cell = rows.setdefault((result.model, result.workload), {})
        previous = cell.get(result.implementation)
        if previous is not None:
            raise BenchmarkDataError(
                "duplicate benchmark row for "
                f"model {result.model!r}, workload {result.workload!r}, "
                f"implementation {result.implementation!r}: "
                f"first at {previous.source}, repeated at {source}"
            )
        cell[result.implementation] = result


def load_benchmarks(paths: Sequence[str]) -> BenchmarkRows:
    """Loads benchmark rows from paths, or standard input when paths is empty."""
    rows: BenchmarkRows = {}
    if paths:
        for path in paths:
            try:
                with open(path, encoding="utf-8") as stream:
                    _load_stream(stream, path, rows)
            except OSError as error:
                raise BenchmarkDataError(f"cannot read benchmark log {path!r}: {error}") from error
    else:
        _load_stream(sys.stdin, "<stdin>", rows)
    if not rows:
        sources = ", ".join(paths) if paths else "standard input"
        raise BenchmarkDataError(f"no BENCHJSON lines found in {sources}")
    return rows


def validate_comparisons(
    rows: Mapping[CellKey, Mapping[str, BenchmarkResult]],
    required_implementations: Sequence[str] = DEFAULT_REQUIRED_IMPLEMENTATIONS,
) -> dict[str, tuple[str, ...]]:
    """Validates complete model matrices and returns each model's column order."""
    required = {BASELINE, *required_implementations}
    if "" in required:
        raise BenchmarkDataError("expected implementation names must not be empty")

    model_implementations: dict[str, set[str]] = {}
    for (model, _), cell in rows.items():
        model_implementations.setdefault(model, set()).update(cell)

    ordered: dict[str, tuple[str, ...]] = {}
    for model, observed in sorted(model_implementations.items()):
        expected = required | observed
        ordered[model] = tuple(
            sorted(expected, key=lambda implementation: (implementation != BASELINE, implementation))
        )

    for (model, workload), cell in sorted(rows.items()):
        operation_counts = {
            implementation: result.operations
            for implementation, result in sorted(cell.items())
        }
        if len(set(operation_counts.values())) != 1:
            details = ", ".join(
                f"{implementation}={operations}"
                for implementation, operations in operation_counts.items()
            )
            raise BenchmarkDataError(
                f"operation counts disagree for model {model!r}, "
                f"workload {workload!r}: {details}"
            )
        quantity_kinds = {
            implementation: result.quantity["kind"]
            for implementation, result in sorted(cell.items())
        }
        if len(set(quantity_kinds.values())) != 1:
            details = ", ".join(
                f"{implementation}={kind}"
                for implementation, kind in quantity_kinds.items()
            )
            raise BenchmarkDataError(
                f"quantity kinds disagree for model {model!r}, "
                f"workload {workload!r}: {details}"
            )
        quantity_units = {
            implementation: result.quantity["units"]
            for implementation, result in sorted(cell.items())
        }
        if len(set(quantity_units.values())) != 1:
            details = ", ".join(
                f"{implementation}={units}"
                for implementation, units in quantity_units.items()
            )
            raise BenchmarkDataError(
                f"quantity units disagree for model {model!r}, "
                f"workload {workload!r}: {details}"
            )

        missing = [implementation for implementation in ordered[model] if implementation not in cell]
        if missing:
            found = ", ".join(sorted(cell)) or "none"
            raise BenchmarkDataError(
                f"incomplete comparison for model {model!r}, workload {workload!r}: "
                f"missing {', '.join(missing)}; found {found}. "
                "Each required implementation and each additional implementation "
                "observed for a model must emit every workload for that model."
            )
    return ordered


def required_implementations(additional: Sequence[str]) -> tuple[str, ...]:
    """Adds CLI requirements without weakening the default comparison contract."""
    return (*DEFAULT_REQUIRED_IMPLEMENTATIONS, *additional)


def render(
    rows: Mapping[CellKey, Mapping[str, BenchmarkResult]],
    model_implementations: Mapping[str, Sequence[str]],
    *,
    markdown: bool,
    output: TextIO = sys.stdout,
) -> None:
    """Renders validated comparisons without placeholder cells."""
    for model, implementations in sorted(model_implementations.items()):
        references = [
            implementation
            for implementation in implementations
            if implementation != BASELINE
        ]
        print(f"\n## {model}\n" if markdown else f"\n=== {model}", file=output)
        headings = (
            ["workload", "operations", "quantity"]
            + [f"{implementation} rate" for implementation in implementations]
            + [f"vs {implementation}" for implementation in references]
        )
        if markdown:
            print("| " + " | ".join(headings) + " |", file=output)
            print("|" + "|".join(["---"] * len(headings)) + "|", file=output)
        else:
            print(
                "  ".join(
                    f"{heading:>26}" if index == 0 else f"{heading:>14}"
                    for index, heading in enumerate(headings)
                ),
                file=output,
            )

        for (_, workload) in sorted(key for key in rows if key[0] == model):
            cell = rows[(model, workload)]
            baseline_rate = cell[BASELINE].quantity["units_per_sec"]
            values = [
                human_rate(cell[implementation].quantity)
                for implementation in implementations
            ]
            speedups = [
                f"{baseline_rate / cell[implementation].quantity['units_per_sec']:.1f}x"
                for implementation in references
            ]
            baseline_quantity = cell[BASELINE].quantity
            rendered_row = [
                workload,
                str(cell[BASELINE].operations),
                f"{baseline_quantity['units']} {baseline_quantity['kind']}",
            ] + values + speedups
            if markdown:
                print("| " + " | ".join(rendered_row) + " |", file=output)
            else:
                print(
                    "  ".join(
                        f"{value:>26}" if index == 0 else f"{value:>14}"
                        for index, value in enumerate(rendered_row)
                    ),
                    file=output,
                )


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument(
        "paths", nargs="*", help="files of BENCHJSON lines (default stdin)"
    )
    argument_parser.add_argument(
        "--markdown", action="store_true", help="emit a Markdown table for a PR"
    )
    argument_parser.add_argument(
        "--expect-impl",
        action="append",
        default=[],
        help=(
            "implementation required in every cell; repeat for additional "
            "implementations (default: native and hf-python)"
        ),
    )
    arguments = argument_parser.parse_args()

    required = required_implementations(arguments.expect_impl)
    try:
        rows = load_benchmarks(arguments.paths)
        implementations = validate_comparisons(rows, required)
    except BenchmarkDataError as error:
        raise SystemExit(f"error: {error}") from error
    render(rows, implementations, markdown=arguments.markdown)


if __name__ == "__main__":
    main()
