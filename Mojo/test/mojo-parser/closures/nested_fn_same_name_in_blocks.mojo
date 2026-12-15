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
# RUN: %parse-mojo-isolated -verify-diagnostics %s

# Issue #7666: each block is its own scope, so nested functions with the same
# name in different blocks are not redefinitions.


def capture_list_in_if_else(flag: Bool, x: Int) -> Int:
    if flag:
        def g() {x} -> Int:
            return x

        return g()
    else:
        def g() {x} -> Int:
            return x

        return g()


def capture_list_in_comptime_if[flag: Bool](x: Int) -> Int:
    comptime if flag:
        def g() {x} -> Int:
            return x

        return g()
    else:
        def g() {x} -> Int:
            return x

        return g()


def different_captures_in_loops(flag: Bool, x: Int, y: Int):
    while flag:
        def g() {x} -> Int:
            return x

        _ = g()
    while flag:
        def g() {y} -> Int:
            return y

        _ = g()


def no_capture_list_in_if_else(flag: Bool) -> Int:
    if flag:
        def g() -> Int:
            return 1

        return g()
    else:
        def g() -> Int:
            return 2

        return g()


def inner_block_shadows_outer(flag: Bool) -> Int:
    def g() -> Int:
        return 1

    if flag:
        def g() -> Int:
            return 2

        return g()
    return g()


def redefinition_in_one_block():
    # expected-note @below {{previous definition here}}
    def g() -> Int:
        return 1

    # expected-error @below {{redefinition of function 'g' with identical signature}}
    def g() -> Int:
        return 2


def redefinition_in_second_block(flag: Bool):
    if flag:
        def g() -> Int:
            return 1
    else:
        # expected-note @below {{previous definition here}}
        def g() -> Int:
            return 2

        # expected-error @below {{redefinition of function 'g' with identical signature}}
        def g() -> Int:
            return 3


def redefinition_in_inner_block(flag: Bool):
    def g() -> Int:
        return 1

    if flag:
        # expected-note @below {{previous definition here}}
        def g() -> Int:
            return 2

        # expected-error @below {{redefinition of function 'g' with identical signature}}
        def g() -> Int:
            return 3


def overload_on_return_type_in_second_block(flag: Bool):
    if flag:
        def g() -> Int:
            return 1
    else:
        # expected-note @below {{previous definition here}}
        def g() -> Int:
            return 2

        # expected-error @below {{redefinition of function 'g', cannot overload on return type}}
        def g() -> Bool:
            return True


def overload_on_arg_conv_in_second_block(flag: Bool):
    if flag:
        def g(a: Int):
            pass
    else:
        # expected-note @below {{previous definition here}}
        def g(a: Int):
            pass

        # expected-error @below {{redefinition of function 'g', cannot overload on argument conventions}}
        def g(mut a: Int):
            pass


def overloads_in_each_block(flag: Bool) -> Int:
    if flag:
        def g() -> Int:
            return 1

        def g(a: Int) -> Int:
            return a

        return g() + g(1)
    else:
        def g(a: Int) -> Int:
            return a

        def g() -> Int:
            return 1

        return g() + g(1)


def capture_list_redefinition_in_second_block(flag: Bool, x: Int):
    if flag:
        def g() {x} -> Int:
            return x
    else:
        # expected-note @below {{cannot overload with this non-function definition}}
        def g() {x} -> Int:
            return x

        # expected-error @below {{invalid redefinition of 'g'}}
        def g() {x} -> Int:
            return x


def capture_list_redefinition_in_inner_block(flag: Bool, x: Int):
    def g() {x} -> Int:
        return x

    if flag:
        # expected-note @below {{cannot overload with this non-function definition}}
        def g() {x} -> Int:
            return x

        # expected-error @below {{invalid redefinition of 'g'}}
        def g() {x} -> Int:
            return x
