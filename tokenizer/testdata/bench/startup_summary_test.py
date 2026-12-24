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
"""Hermetic tests for startup benchmark repetition validation."""

from __future__ import annotations

import io
import json
import unittest

import startup_summary


def startup_line(model: str, milliseconds: float) -> str:
    return "BENCHJSON " + json.dumps(
        {"model": model, "ms": milliseconds, "tokens": 100}
    )


class StartupSummaryTest(unittest.TestCase):
    def test_exact_repetition_count_is_summarized(self) -> None:
        output = startup_summary.summarize(
            io.StringIO(
                "\n".join(
                    [
                        startup_line("qwen3.5", 3.0),
                        startup_line("qwen3.5", 1.0),
                        startup_line("qwen3.5", 2.0),
                    ]
                )
            ),
            family="qwen3.5",
            expected_repetitions=3,
            source="startup.log",
        )

        self.assertIn("median   2.000 ms", output)
        self.assertIn("n=3", output)

    def test_even_repetition_count_uses_arithmetic_median(self) -> None:
        output = startup_summary.summarize(
            io.StringIO(
                "\n".join(
                    [
                        startup_line("qwen3.5", 1.0),
                        startup_line("qwen3.5", 9.0),
                    ]
                )
            ),
            family="qwen3.5",
            expected_repetitions=2,
            source="startup.log",
        )

        self.assertIn("median   5.000 ms", output)

    def test_missing_or_extra_repetition_is_rejected(self) -> None:
        for actual_count in (0, 2, 4):
            with self.subTest(actual_count=actual_count):
                stream = io.StringIO(
                    "\n".join(
                        startup_line("qwen3.5", float(index + 1))
                        for index in range(actual_count)
                    )
                )
                with self.assertRaisesRegex(
                    startup_summary.StartupDataError,
                    rf"expected 3 BENCHJSON rows.*found {actual_count}",
                ):
                    startup_summary.summarize(
                        stream,
                        family="qwen3.5",
                        expected_repetitions=3,
                        source="startup.log",
                    )

    def test_wrong_family_and_malformed_rows_are_rejected(self) -> None:
        cases = (
            (
                io.StringIO(startup_line("llama3", 1.0)),
                "expected model 'qwen3.5'.*found 'llama3'",
            ),
            (io.StringIO("BENCHJSON {"), "malformed BENCHJSON"),
        )
        for stream, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(startup_summary.StartupDataError, message):
                    startup_summary.summarize(
                        stream,
                        family="qwen3.5",
                        expected_repetitions=1,
                        source="startup.log",
                    )


if __name__ == "__main__":
    unittest.main()
