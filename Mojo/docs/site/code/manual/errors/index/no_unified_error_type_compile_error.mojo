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

# CHECK: error: cannot find a unified error type for the try body: {{.*}}Opaque1, {{.*}}Opaque2


# start-no-unified-error-type
# Neither type is Writable, so neither converts to Error.
struct Opaque1(Movable):
    var code: Int

    def __init__(out self, code: Int):
        self.code = code


struct Opaque2(Movable):
    var code: Int

    def __init__(out self, code: Int):
        self.code = code


def raise_one() raises Opaque1:
    raise Opaque1(1)


def raise_two() raises Opaque2:
    raise Opaque2(2)


def check(flag: Bool):
    try:
        if flag:
            raise_one()
        raise_two()
    except as e:
        pass
        # end-no-unified-error-type


def main():
    check(False)
