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
# start-common-error-type
@fieldwise_init
struct A(Writable):
    var msg: String


@fieldwise_init
struct B(Writable):
    var msg: String

    @implicit
    def __init__(out self, from_a: A):
        self.msg = String(t"converted from A: {from_a.msg}")

    @implicit
    def __init__(out self, from_c: C):
        self.msg = String(t"converted from C: {from_c.msg}")


@fieldwise_init
struct C(Writable):
    var msg: String


def raises_a() raises A:
    pass


def raises_b() raises B:
    pass


def raises_c() raises C:
    raise C("raises_c failed.")


def common_error_type():
    try:
        raises_a()  # can raise A
        raises_b()  # can raise B
        raises_c()  # raises C
    except as e:  # type_of(e) is B
        print(e)  # B(msg=converted from C: raises_c failed.)
        # end-common-error-type


# start-mixed-to-error
def mixed():
    try:
        raises_a()
        raises_c()
    except as e:
        # e is typed as Error: no field access available
        print(e)
        # end-mixed-to-error


def main():
    common_error_type()
    mixed()
