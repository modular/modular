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

# RUN: not %mojo %s 2>&1 | FileCheck %s

# CHECK: error: cannot implicitly convert 'Opaque' value to 'Error'


# A type that isn't Writable doesn't convert to Error.
struct Opaque(Movable):
    var code: Int

    def __init__(out self, code: Int):
        self.code = code


def bare_raises() raises:
    raise Opaque(1)


def main():
    try:
        bare_raises()
    except as e:
        print(e)
