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
"""Hermetic tests for Python benchmark workload accounting."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import benchmark_schema
import benchmark_units


class HuggingFaceBenchmarkTest(unittest.TestCase):
    def test_nonce_expanded_chat_matches_cross_producer_fixture(self) -> None:
        fixture = json.loads(
            Path(__file__)
            .with_name("chat_quantity_fixture.json")
            .read_text(encoding="utf-8")
        )
        expanded = benchmark_units.conversation(
            fixture["turns"],
            fixture["nonce"],
            fixture["vary_all"],
            fixture["shape"],
        )
        source = benchmark_units.conversation(
            fixture["turns"],
            fixture["nonce"],
            False,
            fixture["shape"],
        )

        self.assertEqual(fixture["quantity"]["kind"], "bytes")
        self.assertEqual(
            benchmark_units.chat_bytes(expanded),
            fixture["quantity"]["units"],
        )
        self.assertGreater(
            benchmark_units.chat_bytes(expanded),
            benchmark_units.chat_bytes(source),
        )

    def test_chat_bytes_use_utf8_and_compact_tool_argument_json(self) -> None:
        messages: list[benchmark_units.ChatMessage] = [
            {
                "role": "assistant",
                "content": "café",
                "reasoning_content": "理由",
                "tool_calls": [
                    {
                        "id": "cåll",
                        "function": {
                            "name": "tøøl",
                            "arguments": {"path": "值", "limit": 3},
                        },
                    }
                ],
            }
        ]
        compact_arguments = json.dumps(
            messages[0]["tool_calls"][0]["function"]["arguments"],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        expected = sum(
            len(value.encode("utf-8"))
            for value in (
                "assistant",
                "café",
                "理由",
                "cåll",
                "tøøl",
                compact_arguments,
            )
        )

        self.assertEqual(benchmark_units.chat_bytes(messages), expected)

    def test_benchmark_quantity_distinguishes_bytes_from_tokens(self) -> None:
        self.assertEqual(
            benchmark_schema.benchmark_quantity("text/all", 2, 200, 100.0),
            {"kind": "bytes", "units": 200, "units_per_sec": 10_000.0},
        )
        self.assertEqual(
            benchmark_schema.benchmark_quantity("decode/all", 2, 50, 100.0),
            {"kind": "tokens", "units": 50, "units_per_sec": 2_500.0},
        )


if __name__ == "__main__":
    unittest.main()
