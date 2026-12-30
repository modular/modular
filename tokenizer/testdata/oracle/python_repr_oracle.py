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
"""CPython `repr`, the reference for `tokenizer_models::python::python_repr`.

Reads one request per line, writes one response per line, batched because the
sweep covers every codepoint. A request's `values` arrive already decoded by
`json.loads`, so a JSON string reprs as a `str`, an array as a `list` and an
object as a `dict` — the same mapping the Rust side models.

`repr` escapes on `str.isprintable()`, which reads this interpreter's own
Unicode table, so the `unassigned` request reports where that table stops. A
codepoint assigned since then is spelled differently by a newer table, and the
caller can only tell those apart from a real divergence by asking.

`json.dumps` writes pure ASCII, so only the inbound direction needs an encoding
pinned.
"""

from __future__ import annotations

import json
import sys
import unicodedata

LAST_CODEPOINT = 0x10FFFF


def unassigned_ranges() -> list[list[int]]:
    """Inclusive codepoint ranges with general category Cn, run-length encoded."""
    ranges: list[list[int]] = []
    start: int | None = None
    for cp in range(LAST_CODEPOINT + 1):
        if unicodedata.category(chr(cp)) == "Cn":
            if start is None:
                start = cp
        elif start is not None:
            ranges.append([start, cp - 1])
            start = None
    if start is not None:
        ranges.append([start, LAST_CODEPOINT])
    return ranges


def answer(req: dict) -> dict:
    if req["kind"] == "repr":
        return {"reprs": [repr(v) for v in req["values"]]}
    if req["kind"] == "unassigned":
        return {"ranges": unassigned_ranges()}
    raise ValueError(f"unknown request kind {req['kind']!r}")


def main() -> None:
    sys.stdin.reconfigure(encoding="utf-8", errors="strict")
    print(
        json.dumps({"ready": True, "unidata_version": unicodedata.unidata_version}),
        flush=True,
    )
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        print(json.dumps({"id": req["id"], **answer(req)}), flush=True)


if __name__ == "__main__":
    main()
