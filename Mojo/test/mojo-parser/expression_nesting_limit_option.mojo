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
# RUN: %parse-mojo-isolated --max-expr-nesting-depth=20 -verify-diagnostics %s


def chain_at_limit(x: Int) -> Int:
    return x + x + x + x + x + x + x + x + x + x + x + x + x + x + x + x + x + x + x + x


def chain_past_limit(x: Int) -> Int:
    # expected-error @below {{expression is nested too deeply; split it into smaller expressions}}
    # expected-note @below {{the nesting limit is 20; raise it with --max-expr-nesting-depth}}
    return x + x + x + x + x + x + x + x + x + x + x + x + x + x + x + x + x + x + x + x + x


def parens_past_limit(x: Int) -> Int:
    # expected-error @below {{expression is nested too deeply; split it into smaller expressions}}
    # expected-note @below {{the nesting limit is 20; raise it with --max-expr-nesting-depth}}
    return ((((((((((((((((((((((x))))))))))))))))))))))
