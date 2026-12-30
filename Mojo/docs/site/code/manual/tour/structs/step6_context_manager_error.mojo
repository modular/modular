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


@fieldwise_init
struct Scope:
    var label: String

    def __enter__(self):
        print(t"entering {self.label}")

    def __exit__(self):
        print(t"exiting {self.label}")


def fail() raises:
    raise Error("stopped")


def main():
    try:
        with Scope("example"):
            fail()
    except e:
        print(e)


# CHECK: entering example
# CHECK-NEXT: exiting example
# CHECK-NEXT: stopped
