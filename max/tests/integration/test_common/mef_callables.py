# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Reads the ``$init`` and ``$exec`` callable bodies out of an IR dump."""

from __future__ import annotations

import re
from pathlib import Path


def mef_callable_bodies(ir_dir: Path) -> dict[str, str]:
    """Joins the ``$init`` and ``$exec`` bodies of the ``.mgp.mlir`` dump.

    The dump must hold exactly one ``.mgp.mlir`` file, as a compile with
    ``session.debug.ir_output_dir`` writes. Raises if either callable is
    missing, so a caller that reads the wrong pass's dump fails loudly.
    """
    (path,) = ir_dir.glob("*.mgp.mlir")
    chunks: dict[str, list[str]] = {"$init": [], "$exec": []}
    for chunk in re.split(r"(?m)^(?=\s*mef\.callable @)", path.read_text()):
        header = re.match(r"\s*mef\.callable @[^(]*?(\$init|\$exec)\(", chunk)
        if header:
            chunks[header.group(1)].append(chunk)
    assert chunks["$init"] and chunks["$exec"], "no init or exec callable"
    return {name: "".join(body) for name, body in chunks.items()}
