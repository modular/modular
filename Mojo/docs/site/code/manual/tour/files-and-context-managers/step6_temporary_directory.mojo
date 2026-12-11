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

from std.os import listdir
from std.pathlib import Path
from std.tempfile import TemporaryDirectory


def main() raises:
    var directory_name: String
    with TemporaryDirectory(prefix="scratch-") as directory:
        directory_name = directory
        var path = Path(directory) / "notes.txt"
        path.write_text("temporary text\n")
        print(listdir(directory))

    print(Path(directory_name).exists())


# CHECK: [notes.txt]
# CHECK-NEXT: False
