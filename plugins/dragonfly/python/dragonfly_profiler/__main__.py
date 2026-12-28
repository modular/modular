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

"""Merges a captured trace with its device dump from the command line.

Run ``python -m dragonfly_profiler <trace.json>``, or
``./bazelw run //plugins/dragonfly/python/dragonfly_profiler:merge -- <trace>``.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

# Absolute, since the bazel binary runs this file as a script.
from dragonfly_profiler._filter import DETAILS
from dragonfly_profiler.convert import SIDECAR_SUFFIX, merge_from_sidecar


def _path(arg: str) -> Path:
    # ``bazel run`` starts in the runfiles tree; resolve relative paths
    # against the directory the command was run from.
    base = os.environ.get("BUILD_WORKING_DIRECTORY", "")
    return Path(base, arg) if base else Path(arg)


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the merge and returns the exit status."""
    parser = argparse.ArgumentParser(
        prog="dragonfly_profiler",
        description=(
            "Splice the device spans named by <trace>"
            f"{SIDECAR_SUFFIX} into a host trace the MAX profiler wrote."
        ),
    )
    parser.add_argument("trace", type=_path, help="host trace to merge into")
    parser.add_argument(
        "--detail",
        choices=DETAILS,
        default="launch",
        help=(
            "launch: one span per kernel launch (default); core: one per "
            "core per launch; full: every span in the device dump"
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=_path,
        help="where to write the merged trace (default: over the input)",
    )
    parser.add_argument(
        "--keep-flow",
        action="store_true",
        help="keep the device dump's own flow events (needs --detail full)",
    )
    args = parser.parse_args(argv)

    if not args.trace.is_file():
        parser.error(f"{args.trace}: no such file")
    if args.keep_flow and args.detail != "full":
        parser.error("--keep-flow needs --detail full")
    out = merge_from_sidecar(
        args.trace,
        output_path=args.output,
        keep_flow=args.keep_flow,
        detail=args.detail,
    )
    if out is None:
        print(
            f"{args.trace}: no {SIDECAR_SUFFIX} sidecar; the trace armed no "
            "device, so there is nothing to merge",
            file=sys.stderr,
        )
        return 1
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
