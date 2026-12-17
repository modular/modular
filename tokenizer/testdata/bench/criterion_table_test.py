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
"""Hermetic tests for Criterion result validation and rendering."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import criterion_table


class CriterionTableTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def write_cell(
        self,
        directory: str,
        run: str,
        benchmark_id: str,
        *,
        nanoseconds: float = 100.0,
        throughput: dict[str, int] | None = None,
    ) -> None:
        result_directory = self.root / directory / run
        result_directory.mkdir(parents=True)
        (result_directory / "benchmark.json").write_text(
            json.dumps(
                {
                    "full_id": benchmark_id,
                    "throughput": throughput or {"Bytes": 4096},
                }
            ),
            encoding="utf-8",
        )
        (result_directory / "estimates.json").write_text(
            json.dumps({"mean": {"point_estimate": nanoseconds}}),
            encoding="utf-8",
        )

    def test_complete_comparison_has_identical_measurement_contract(self) -> None:
        self.write_cell("first", "before", "encode/a", nanoseconds=200.0)
        self.write_cell("second", "before", "encode/b", nanoseconds=400.0)
        self.write_cell("first", "after", "encode/a", nanoseconds=100.0)
        self.write_cell("second", "after", "encode/b", nanoseconds=200.0)

        before = criterion_table.load_cells(self.root, "before")
        after = criterion_table.load_cells(self.root, "after")

        criterion_table.validate_comparison(after, before, "after", "before")

    def test_comparison_rejects_missing_and_extra_ids(self) -> None:
        self.write_cell("first", "before", "encode/only-before")
        self.write_cell("second", "after", "encode/only-after")

        with self.assertRaisesRegex(
            criterion_table.CriterionDataError,
            r"missing from 'after': encode/only-before.*extra in 'after': encode/only-after",
        ):
            criterion_table.validate_comparison(
                criterion_table.load_cells(self.root, "after"),
                criterion_table.load_cells(self.root, "before"),
                "after",
                "before",
            )

    def test_comparison_rejects_throughput_kind_or_unit_mismatch(self) -> None:
        mismatches = (
            ({"Bytes": 4096}, {"Elements": 4096}),
            ({"Bytes": 4096}, {"Bytes": 8192}),
        )
        for before_throughput, after_throughput in mismatches:
            with self.subTest(
                before=before_throughput,
                after=after_throughput,
            ):
                with tempfile.TemporaryDirectory() as directory:
                    self.root = Path(directory)
                    self.write_cell(
                        "cell",
                        "before",
                        "encode/a",
                        throughput=before_throughput,
                    )
                    self.write_cell(
                        "cell",
                        "after",
                        "encode/a",
                        throughput=after_throughput,
                    )
                    with self.assertRaisesRegex(
                        criterion_table.CriterionDataError,
                        r"throughput differs.*encode/a.*before.*after",
                    ):
                        criterion_table.validate_comparison(
                            criterion_table.load_cells(self.root, "after"),
                            criterion_table.load_cells(self.root, "before"),
                            "after",
                            "before",
                        )

    def test_clear_run_removes_only_safe_named_baseline(self) -> None:
        self.write_cell("first", "current", "encode/a")
        self.write_cell("second", "current", "encode/b")
        self.write_cell("first", "keep", "encode/a")

        removed = criterion_table.clear_run(self.root, "current")

        self.assertEqual(removed, 2)
        self.assertFalse((self.root / "first" / "current").exists())
        self.assertFalse((self.root / "second" / "current").exists())
        self.assertTrue((self.root / "first" / "keep").exists())
        for unsafe_name in ("", ".", "..", "a/b", "new", "base"):
            with self.subTest(unsafe_name=unsafe_name):
                with self.assertRaises(criterion_table.CriterionDataError):
                    criterion_table.clear_run(self.root, unsafe_name)

    def test_benchjson_uses_canonical_comparison_schema(self) -> None:
        self.write_cell("cell", "current", "encode/a", nanoseconds=2000.0)
        rows = criterion_table.load_cells(self.root, "current")

        payload = json.loads(
            criterion_table.benchjson_lines(rows, "current")[0].partition(" ")[2]
        )

        self.assertEqual(payload["model"], "encode/a")
        self.assertEqual(payload["impl"], "current")
        self.assertEqual(payload["workload"], "criterion")
        self.assertEqual(payload["operations"], 1)
        self.assertEqual(
            payload["quantity"],
            {
                "kind": "bytes",
                "units": 4096,
                "units_per_sec": 2_048_000_000.0,
            },
        )


if __name__ == "__main__":
    unittest.main()
