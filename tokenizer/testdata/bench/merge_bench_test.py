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
"""Hermetic tests for the benchmark-log merger."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import merge_bench


def benchmark_line(
    model: str,
    implementation: str,
    workload: str,
    *,
    operations: int = 2,
    quantity_kind: str = "bytes",
    quantity_units: int = 200,
    units_per_second: float = 100.0,
) -> str:
    return "BENCHJSON " + json.dumps(
        {
            "model": model,
            "impl": implementation,
            "workload": workload,
            "operations": operations,
            "quantity": {
                "kind": quantity_kind,
                "units": quantity_units,
                "units_per_sec": units_per_second,
            },
        }
    )


class MergeBenchTest(unittest.TestCase):
    def load(self, *lines: str) -> merge_bench.BenchmarkRows:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "bench.log"
            path.write_text("\n".join(lines), encoding="utf-8")
            return merge_bench.load_benchmarks([str(path)])

    def test_complete_input_supports_model_specific_extra_implementations(
        self,
    ) -> None:
        rows = self.load(
            benchmark_line("kimi-k3", "native", "text/all", units_per_second=400.0),
            benchmark_line("kimi-k3", "hf-python", "text/all"),
            benchmark_line("llama3", "native", "text/all", units_per_second=600.0),
            benchmark_line("llama3", "hf-python", "text/all"),
            benchmark_line("llama3", "universal", "text/all", units_per_second=200.0),
            benchmark_line(
                "llama3",
                "native",
                "decode/all",
                quantity_kind="tokens",
                units_per_second=300.0,
            ),
            benchmark_line(
                "llama3", "hf-python", "decode/all", quantity_kind="tokens"
            ),
            benchmark_line(
                "llama3",
                "universal",
                "decode/all",
                quantity_kind="tokens",
                units_per_second=150.0,
            ),
        )

        implementations = merge_bench.validate_comparisons(rows)
        output = io.StringIO()
        merge_bench.render(rows, implementations, markdown=True, output=output)

        rendered = output.getvalue()
        self.assertIn("## kimi-k3", rendered)
        self.assertIn("## llama3", rendered)
        self.assertIn("vs universal", rendered)
        self.assertIn("operations", rendered)
        self.assertIn("quantity", rendered)
        self.assertIn("200 tokens", rendered)
        self.assertIn("100.0 tokens/s", rendered)
        self.assertNotIn(" - ", rendered)

    def test_expected_implementation_is_additive(self) -> None:
        self.assertEqual(
            merge_bench.required_implementations(["universal"]),
            ("native", "hf-python", "universal"),
        )

    def test_missing_native_cell_is_rejected(self) -> None:
        rows = self.load(
            benchmark_line("llama3", "native", "text/all"),
            benchmark_line("llama3", "hf-python", "text/all"),
            benchmark_line("llama3", "hf-python", "decode/all"),
        )

        with self.assertRaisesRegex(
            merge_bench.BenchmarkDataError,
            r"llama3.*decode/all.*missing native",
        ):
            merge_bench.validate_comparisons(rows)

    def test_missing_reference_cell_is_rejected(self) -> None:
        rows = self.load(
            benchmark_line("llama3", "native", "text/all"),
            benchmark_line("llama3", "hf-python", "text/all"),
            benchmark_line("llama3", "native", "decode/all"),
        )

        with self.assertRaisesRegex(
            merge_bench.BenchmarkDataError,
            r"llama3.*decode/all.*missing hf-python",
        ):
            merge_bench.validate_comparisons(rows)

    def test_duplicate_model_workload_implementation_is_rejected(self) -> None:
        duplicate = benchmark_line("llama3", "native", "text/all")

        with self.assertRaisesRegex(
            merge_bench.BenchmarkDataError,
            r"duplicate.*llama3.*text/all.*native",
        ):
            self.load(duplicate, duplicate)

    def test_quantity_unit_mismatch_is_rejected(self) -> None:
        rows = self.load(
            benchmark_line("llama3", "native", "text/all", quantity_units=200),
            benchmark_line("llama3", "hf-python", "text/all", quantity_units=201),
        )

        with self.assertRaisesRegex(
            merge_bench.BenchmarkDataError,
            r"quantity units disagree.*hf-python=201.*native=200",
        ):
            merge_bench.validate_comparisons(rows)

    def test_operation_count_mismatch_rejects_equal_aggregate_bytes(self) -> None:
        rows = self.load(
            benchmark_line(
                "llama3",
                "native",
                "text/all",
                operations=2,
                quantity_units=200,
            ),
            benchmark_line(
                "llama3",
                "hf-python",
                "text/all",
                operations=3,
                quantity_units=200,
            ),
        )

        with self.assertRaisesRegex(
            merge_bench.BenchmarkDataError,
            r"operation counts disagree.*hf-python=3.*native=2",
        ):
            merge_bench.validate_comparisons(rows)

    def test_quantity_kind_mismatch_is_rejected(self) -> None:
        rows = self.load(
            benchmark_line("llama3", "native", "decode/all", quantity_kind="tokens"),
            benchmark_line("llama3", "hf-python", "decode/all", quantity_kind="bytes"),
        )

        with self.assertRaisesRegex(
            merge_bench.BenchmarkDataError,
            r"quantity kinds disagree.*hf-python=bytes.*native=tokens",
        ):
            merge_bench.validate_comparisons(rows)

    def test_legacy_duplicate_quantity_schema_is_rejected(self) -> None:
        legacy = "BENCHJSON " + json.dumps(
            {
                "model": "llama3",
                "impl": "native",
                "workload": "text/all",
                "units": 2,
                "bytes": 200,
                "units_per_sec": 100.0,
            }
        )

        with self.assertRaisesRegex(
            merge_bench.BenchmarkDataError,
            r"field 'quantity' must be an object",
        ):
            self.load(legacy)

    def test_missing_operations_is_rejected(self) -> None:
        payload = json.loads(benchmark_line("llama3", "native", "text/all").partition(" ")[2])
        del payload["operations"]

        with self.assertRaisesRegex(
            merge_bench.BenchmarkDataError,
            r"field 'operations' must be a positive integer",
        ):
            self.load("BENCHJSON " + json.dumps(payload))

    def test_malformed_operations_are_rejected(self) -> None:
        for operations in (0, -1, 1.5, True, "2"):
            with self.subTest(operations=operations):
                payload = json.loads(
                    benchmark_line("llama3", "native", "text/all").partition(" ")[2]
                )
                payload["operations"] = operations
                with self.assertRaisesRegex(
                    merge_bench.BenchmarkDataError,
                    r"field 'operations' must be a positive integer",
                ):
                    self.load("BENCHJSON " + json.dumps(payload))

    def test_malformed_json_is_rejected_with_source_location(self) -> None:
        with self.assertRaisesRegex(
            merge_bench.BenchmarkDataError,
            r"bench\.log:1: malformed BENCHJSON",
        ):
            self.load('BENCHJSON {"model":')

    def test_no_benchmark_rows_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            merge_bench.BenchmarkDataError,
            "no BENCHJSON lines found",
        ):
            self.load("# benchmark exited before reporting")


if __name__ == "__main__":
    unittest.main()
