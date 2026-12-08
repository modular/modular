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

from std.os import remove, rmdir
from std.pathlib import Path


def main() raises:
    var notes_dir = Path("notes")
    var notes_path = notes_dir / "todo.txt"
    notes_path.write_text("Read the Mojo manual\n")

    if notes_path.exists():
        remove(notes_path)
        rmdir(notes_dir)

    print(notes_dir.exists())


# CHECK: False
