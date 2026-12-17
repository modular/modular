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
"""Tabulates MAX Serve's DeepSeek-V4.1 thinking decision for the Rust differential test.

Imports `max/python/max/pipelines/architectures/deepseekV41/reasoning_effort.py` from the
path given by --resolver (copy it from `origin/main` into a scratch directory), runs
`resolve_reasoning_effort` over every combination of the request kwargs below, and writes
the decisions with the file's sha256 and the commit it came from. Nothing is hand-written.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import sys
import types
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "crates/tokenizer-models/testdata"

ABSENT = object()
THINKING = [ABSENT, True, False, None, 0, "x"]
ENABLE_THINKING = [ABSENT, True, False]
EFFORT = [ABSENT, "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "brutal", 50]
THINKING_MODE = [ABSENT, "thinking", "chat", "enabled", "disabled"]


def load_resolver(path: Path):
    """Imports the resolver with `InputError` stubbed, since `max` is not installed here."""
    exceptions = types.ModuleType("max.pipelines.context.exceptions")

    class InputError(Exception):
        pass

    exceptions.InputError = InputError
    for name in ("max", "max.pipelines", "max.pipelines.context"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["max.pipelines.context.exceptions"] = exceptions
    spec = importlib.util.spec_from_file_location("reasoning_effort", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, InputError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolver", type=Path, required=True)
    parser.add_argument("--commit", required=True, help="the origin/main commit it came from")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    module, input_error = load_resolver(args.resolver)
    rows = []
    for thinking, enable, effort, mode in itertools.product(
        THINKING, ENABLE_THINKING, EFFORT, THINKING_MODE
    ):
        kwargs = {}
        for key, value in (
            ("thinking", thinking),
            ("enable_thinking", enable),
            ("reasoning_effort", effort),
            ("thinking_mode", mode),
        ):
            if value is not ABSENT:
                kwargs[key] = value
        try:
            decision, budget = module.resolve_reasoning_effort(kwargs)
            row = {"kwargs": kwargs, "mode": decision, "budget": budget}
        except input_error:
            row = {"kwargs": kwargs, "refused": True}
        rows.append(row)
    document = {
        "source": {
            "path": "max/python/max/pipelines/architectures/deepseekV41/reasoning_effort.py",
            "commit": args.commit,
            "sha256": hashlib.sha256(args.resolver.read_bytes()).hexdigest(),
        },
        "rows": rows,
    }
    (args.out / "deepseek_v41_thinking_table.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=1) + "\n"
    )
    print(f"{len(rows)} rows, {sum('refused' in r for r in rows)} refusals")


if __name__ == "__main__":
    main()
