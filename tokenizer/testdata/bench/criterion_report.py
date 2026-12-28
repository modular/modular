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
"""Renders or clears validated Criterion benchmark runs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from criterion_table import (
    CriterionCells,
    CriterionDataError,
    benchjson_lines,
    clear_run,
    load_cells,
    validate_comparison,
)


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--root", default="target/criterion")
    argument_parser.add_argument(
        "--filter", default=".", help="regex over the Criterion ID"
    )
    argument_parser.add_argument(
        "--run", default="new", help="baseline name to report (default: new)"
    )
    argument_parser.add_argument("--markdown", action="store_true")
    argument_parser.add_argument(
        "--compare", metavar="NAME", help="ratio versus another saved baseline"
    )
    argument_parser.add_argument(
        "--noise-floor",
        action="store_true",
        help="report the maximum absolute delta between two same-binary runs",
    )
    argument_parser.add_argument("--benchjson", action="store_true")
    argument_parser.add_argument(
        "--clear-run", metavar="NAME", help="remove one safely named saved baseline"
    )
    arguments = argument_parser.parse_args()

    try:
        root = Path(arguments.root)
        if arguments.clear_run:
            removed = clear_run(root, arguments.clear_run)
            print(
                f"cleared {removed} Criterion cell(s) from baseline "
                f"{arguments.clear_run!r}"
            )
            return
        if not root.is_dir():
            raise CriterionDataError(
                f"no Criterion output at {root}; run `cargo bench` first"
            )
        pattern = re.compile(arguments.filter)
        if arguments.compare and arguments.compare == arguments.run:
            raise CriterionDataError(
                "--run and --compare name the same baseline; nothing to compare"
            )
        current = {
            benchmark_id: cell
            for benchmark_id, cell in load_cells(root, arguments.run).items()
            if pattern.search(benchmark_id)
        }
        if not current:
            raise CriterionDataError(
                f"no saved benchmark matched {arguments.filter!r} under {root}"
            )

        baseline: CriterionCells = {}
        if arguments.compare:
            baseline = {
                benchmark_id: cell
                for benchmark_id, cell in load_cells(root, arguments.compare).items()
                if pattern.search(benchmark_id)
            }
            validate_comparison(
                current,
                baseline,
                arguments.run,
                arguments.compare,
            )
        elif arguments.noise_floor:
            raise CriterionDataError(
                "--noise-floor needs --compare naming a second same-binary run"
            )

        if arguments.noise_floor:
            deltas = [
                (
                    benchmark_id,
                    (
                        current[benchmark_id].nanoseconds
                        - baseline[benchmark_id].nanoseconds
                    )
                    / baseline[benchmark_id].nanoseconds
                    * 100,
                )
                for benchmark_id in sorted(current)
            ]
            worst = max(deltas, key=lambda delta: abs(delta[1]))
            for benchmark_id, delta in deltas:
                print(f"{delta:+7.2f}%  {benchmark_id}")
            print(
                f"\nnoise floor (max |delta| over {len(deltas)} "
                f"same-binary cells): {abs(worst[1]):.2f}%  [{worst[0]}]"
            )
            print("Differences below this are not adjudicable on this host.")
            return

        if arguments.benchjson:
            print("\n".join(benchjson_lines(current, arguments.run)))
            return

        if arguments.markdown:
            heading = "| benchmark | MiB/s |" + (
                " ratio |" if arguments.compare else ""
            )
            print(heading)
            print("|---|---:|" + ("---:|" if arguments.compare else ""))
        for benchmark_id, cell in sorted(current.items()):
            rate = cell.mebibytes_per_second
            display_rate = (
                f"{rate:.1f}"
                if rate is not None
                else f"{cell.nanoseconds / 1e6:.3f} ms"
            )
            line = (
                f"| `{benchmark_id}` | {display_rate} |"
                if arguments.markdown
                else f"{display_rate:>12}  {benchmark_id}"
            )
            if arguments.compare:
                ratio = baseline[benchmark_id].nanoseconds / cell.nanoseconds
                line += (
                    f" {ratio:.2f}x |"
                    if arguments.markdown
                    else f"   {ratio:.2f}x"
                )
            print(line)
    except (CriterionDataError, re.error) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
