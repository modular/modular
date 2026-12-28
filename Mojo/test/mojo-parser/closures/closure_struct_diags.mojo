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
# RUN: %parse-mojo-isolated --emit-closure-struct -verify-diagnostics %s


def use(s: String):
    pass


def body_uses_enclosing_param[n: Int]():
    var x = 1

    # expected-error @below {{a closure emitted with --emit-closure-struct cannot use parameter 'n' of an enclosing scope from its body yet}}
    def closure() {var x} -> Int:
        return x + n

    _ = closure()


def body_uses_uncaptured_value(a: String, b: String):
    def closure() {var a}:
        use(a)
        # expected-error @below {{Could not infer capture convention of the captured value b}}
        use(b)

    closure()


def nested_closure_captures_through_body(a: String, b: String):
    def closure() {var a}:
        # expected-error @below {{Could not infer capture convention of the captured value b}}
        def inner() {var b}:
            use(b)

        inner()
        use(a)

    closure()
