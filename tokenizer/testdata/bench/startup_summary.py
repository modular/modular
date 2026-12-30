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
"""Validates and summarizes one family's startup benchmark repetitions."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from typing import TextIO


class StartupDataError(ValueError):
    """Reports malformed or incomplete startup measurements."""


def summarize(
    stream: TextIO,
    *,
    family: str,
    expected_repetitions: int,
    source: str,
) -> str:
    """Returns a summary after validating every expected repetition."""
    if expected_repetitions <= 0:
        raise StartupDataError("expected repetitions must be positive")

    measurements = []
    for line_number, line in enumerate(stream, start=1):
        _, marker, payload_text = line.partition("BENCHJSON ")
        if not marker:
            continue
        location = f"{source}:{line_number}"
        try:
            payload: object = json.loads(payload_text)
        except json.JSONDecodeError as error:
            raise StartupDataError(
                f"{location}: malformed BENCHJSON: {error.msg}"
            ) from error
        if not isinstance(payload, dict):
            raise StartupDataError(f"{location}: BENCHJSON payload must be an object")
        model = payload.get("model")
        if model != family:
            raise StartupDataError(
                f"{location}: expected model {family!r}, found {model!r}"
            )
        milliseconds = payload.get("ms")
        if (
            isinstance(milliseconds, bool)
            or not isinstance(milliseconds, (int, float))
            or not math.isfinite(milliseconds)
            or milliseconds < 0
        ):
            raise StartupDataError(
                f"{location}: 'ms' must be a non-negative finite number"
            )
        measurements.append(float(milliseconds))

    if len(measurements) != expected_repetitions:
        raise StartupDataError(
            f"{source}: expected {expected_repetitions} BENCHJSON rows for "
            f"{family!r}, found {len(measurements)}"
        )
    measurements.sort()
    median = statistics.median(measurements)
    return (
        f"{family:<12} median {median:7.3f} ms  "
        f"(min {measurements[0]:7.3f}  max {measurements[-1]:7.3f}  "
        f"n={len(measurements)})"
    )


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("path")
    argument_parser.add_argument("--family", required=True)
    argument_parser.add_argument("--repetitions", required=True, type=int)
    arguments = argument_parser.parse_args()

    try:
        with open(arguments.path, encoding="utf-8") as stream:
            print(
                summarize(
                    stream,
                    family=arguments.family,
                    expected_repetitions=arguments.repetitions,
                    source=arguments.path,
                )
            )
    except (OSError, StartupDataError) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
