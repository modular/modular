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


def main() raises:
    var path = Path("scores.txt")
    path.write_text("Ada 95\nGrace 92\n")

    with open(path, "r") as file:
        var text = file.read()
        for line in text.split_lines():
            var fields = List(line.split(" "))
            print(t"{fields[0]} scored {Int(fields[1])}")


# CHECK: Ada scored 95
# CHECK-NEXT: Grace scored 92
