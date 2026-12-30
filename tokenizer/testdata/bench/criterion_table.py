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
"""Renders validated Criterion estimates for benchmark documentation.

Reads `target/criterion/<id>/<run>/` -- `benchmark.json` for the id and its
throughput, `estimates.json` for Criterion's own point estimate. Comparisons
require identical IDs and throughput quantities so ratios cannot cross corpora.

`<run>` is a name saved by `cargo bench -- --save-baseline <name>`. It is NOT
`new` or `base`: Criterion copies `new` to `base` at the end of every run, so
those two are byte-identical and any delta between them is always zero.

Run: criterion_report.py --run after --markdown
     criterion_report.py --run after --compare before
     criterion_report.py --run b --compare a --noise-floor
     criterion_report.py --clear-run current
Guide: `tokenizer/docs/benchmarks-and-verification.md`
"""

from __future__ import annotations

import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from benchmark_schema import benchmark_quantity

MIB = 1024.0 * 1024.0
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


class CriterionDataError(ValueError):
    """Reports incompatible, malformed, or stale Criterion data."""


@dataclass(frozen=True)
class Throughput:
    """Names the quantity and corpus units measured by one Criterion cell."""

    kind: str
    value: int

    def describe(self) -> str:
        return f"{self.kind}={self.value}"


@dataclass(frozen=True)
class CriterionCell:
    """Stores one benchmark estimate and the contract needed to compare it."""

    benchmark_id: str
    nanoseconds: float
    throughput: Throughput | None
    source: Path

    @property
    def iterations_per_second(self) -> float:
        return 1e9 / self.nanoseconds

    @property
    def mebibytes_per_second(self) -> float | None:
        if self.throughput is None or self.throughput.kind != "Bytes":
            return None
        return self.throughput.value * self.iterations_per_second / MIB


CriterionCells = dict[str, CriterionCell]


def _run_component(run: str) -> str:
    if not RUN_NAME.fullmatch(run):
        raise CriterionDataError(
            f"invalid Criterion run name {run!r}; expected one path component"
        )
    return run


def _load_object(path: Path) -> Mapping[str, object]:
    try:
        value: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CriterionDataError(f"cannot read Criterion JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise CriterionDataError(f"Criterion JSON {path} must contain an object")
    return value


def _throughput(metadata: Mapping[str, object], source: Path) -> Throughput | None:
    value = metadata.get("throughput")
    if value is None or value == {}:
        return None
    if not isinstance(value, dict) or len(value) != 1:
        raise CriterionDataError(
            f"{source}: throughput must contain exactly one quantity"
        )
    kind, count = next(iter(value.items()))
    if (
        not isinstance(kind, str)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
    ):
        raise CriterionDataError(
            f"{source}: throughput quantity must have a positive integer value"
        )
    return Throughput(kind, count)


def load_cells(root: Path, run: str) -> CriterionCells:
    """Loads every benchmark ID Criterion saved under one run name."""
    run = _run_component(run)
    cells: CriterionCells = {}
    for estimates_path in root.rglob(f"*/{run}/estimates.json"):
        metadata_path = estimates_path.parent / "benchmark.json"
        if not metadata_path.exists():
            continue
        metadata = _load_object(metadata_path)
        estimates = _load_object(estimates_path)
        benchmark_id = metadata.get("full_id")
        if not isinstance(benchmark_id, str) or not benchmark_id:
            raise CriterionDataError(
                f"{metadata_path}: full_id must be a non-empty string"
            )
        statistic = estimates.get("slope") or estimates.get("mean")
        if not isinstance(statistic, dict):
            raise CriterionDataError(
                f"{estimates_path}: missing slope or mean estimate"
            )
        nanoseconds = statistic.get("point_estimate")
        if (
            isinstance(nanoseconds, bool)
            or not isinstance(nanoseconds, (int, float))
            or not math.isfinite(nanoseconds)
            or nanoseconds <= 0
        ):
            raise CriterionDataError(
                f"{estimates_path}: point_estimate must be a positive finite number"
            )
        if benchmark_id in cells:
            raise CriterionDataError(
                f"duplicate Criterion ID {benchmark_id!r}: "
                f"{cells[benchmark_id].source} and {metadata_path}"
            )
        cells[benchmark_id] = CriterionCell(
            benchmark_id,
            float(nanoseconds),
            _throughput(metadata, metadata_path),
            metadata_path,
        )
    return cells


def clear_run(root: Path, run: str) -> int:
    """Removes only saved-baseline directories with a safe run name."""
    run = _run_component(run)
    if run in {"new", "base"}:
        raise CriterionDataError(
            f"refusing to clear Criterion's reserved {run!r} directory"
        )
    if not root.exists():
        return 0

    directories = sorted(
        {
            metadata_path.parent
            for metadata_path in root.rglob(f"*/{run}/benchmark.json")
        }
    )
    for directory in directories:
        if directory.is_symlink():
            raise CriterionDataError(
                f"refusing to clear symlinked Criterion baseline {directory}"
            )
        shutil.rmtree(directory)
    return len(directories)


def _describe_ids(ids: set[str]) -> str:
    return ", ".join(sorted(ids)) if ids else "none"


def validate_comparison(
    current: Mapping[str, CriterionCell],
    baseline: Mapping[str, CriterionCell],
    current_name: str,
    baseline_name: str,
) -> None:
    """Requires identical IDs, quantities, and corpus units before comparison."""
    current_ids = set(current)
    baseline_ids = set(baseline)
    missing = baseline_ids - current_ids
    extra = current_ids - baseline_ids
    if missing or extra:
        raise CriterionDataError(
            "Criterion benchmark ID sets differ: "
            f"missing from {current_name!r}: {_describe_ids(missing)}; "
            f"extra in {current_name!r}: {_describe_ids(extra)}"
        )

    for benchmark_id in sorted(current):
        current_throughput = current[benchmark_id].throughput
        baseline_throughput = baseline[benchmark_id].throughput
        if current_throughput != baseline_throughput:
            baseline_description = (
                baseline_throughput.describe()
                if baseline_throughput is not None
                else "none"
            )
            current_description = (
                current_throughput.describe()
                if current_throughput is not None
                else "none"
            )
            raise CriterionDataError(
                f"throughput differs for {benchmark_id!r}: "
                f"{baseline_name!r} has {baseline_description}, "
                f"{current_name!r} has {current_description}"
            )


def benchjson_lines(
    cells: Mapping[str, CriterionCell], implementation: str
) -> list[str]:
    """Serializes byte-throughput cells in the canonical comparison schema."""
    lines = []
    for benchmark_id, cell in sorted(cells.items()):
        if cell.throughput is None or cell.throughput.kind != "Bytes":
            quantity = (
                cell.throughput.describe()
                if cell.throughput is not None
                else "none"
            )
            raise CriterionDataError(
                f"cannot emit BENCHJSON for {benchmark_id!r}: "
                f"expected byte throughput, found {quantity}"
            )
        rate = cell.iterations_per_second
        lines.append(
            "BENCHJSON "
            + json.dumps(
                {
                    "model": benchmark_id,
                    "impl": implementation,
                    "workload": "criterion",
                    "operations": 1,
                    "quantity": benchmark_quantity(
                        "criterion",
                        operation_units=1,
                        quantity_units=cell.throughput.value,
                        operations_per_second=rate,
                    ),
                }
            )
        )
    return lines
