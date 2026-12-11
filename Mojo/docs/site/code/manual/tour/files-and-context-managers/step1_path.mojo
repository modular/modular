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

from std.pathlib import Path


def main():
    var notes_dir = Path("notes")
    var notes_path = notes_dir / "todo.txt"
    print(notes_path)
    print(notes_path.name())
    print(notes_path.suffix())
    print(notes_path.exists())


# CHECK: notes/todo.txt
# CHECK-NEXT: todo.txt
# CHECK-NEXT: .txt
# CHECK-NEXT: False
