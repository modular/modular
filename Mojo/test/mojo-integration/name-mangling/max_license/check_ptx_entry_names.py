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
"""Checks that each PTX file is named after the entry symbol it defines."""

import sys
from pathlib import Path


def check_ptx_entry_names(directory: Path) -> bool:
    """Checks every ``out_<sym>.ptx`` file in a directory.

    Args:
        directory: The directory that holds the ``out_*.ptx`` files.

    Returns:
        True if every file defines ``.visible .entry <sym>(``, where ``<sym>``
        is its name without the ``out_`` prefix and the ``.ptx`` suffix.
    """
    ok = True
    for ptx in sorted(directory.glob("out_*.ptx")):
        sym = ptx.stem.removeprefix("out_")
        if f".visible .entry {sym}(" not in ptx.read_text():
            print(f"FAIL: {ptx.name} contains no entry {sym}", file=sys.stderr)
            ok = False
    return ok


if __name__ == "__main__":
    sys.exit(0 if check_ptx_entry_names(Path(sys.argv[1])) else 1)
