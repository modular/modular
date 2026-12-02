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

# Tests the fixit on an enum case pattern whose name differs from a case only
# in letter case: the name is replaced by the case's spelling. Uses JSON
# diagnostic format to verify the exact fixit positions.

# RUN: not %parse-mojo-isolated --diagnostic-format json --use-mlir-diagnostics=false %s -o /dev/null 2>&1 | FileCheck %s


__union Tok(ImplicitlyCopyable):
    case eof()
    case word(String)


def match_tok(t: Tok):
    match t:
    # CHECK: "fixIts":[{"end":{"column":15,"line":[[#@LINE+2]]},"start":{"column":11,"line":[[#@LINE+2]]},"text":"word"}]
    # CHECK-SAME: "message":"'Word' is not a case of 'Tok'; did you mean 'word'?"
    case .Word(w):
        pass
    # CHECK: "fixIts":[{"end":{"column":17,"line":[[#@LINE+2]]},"start":{"column":14,"line":[[#@LINE+2]]},"text":"eof"}]
    # CHECK-SAME: "message":"'EOF' is not a case of 'Tok'; did you mean 'eof'?"
    case Tok.EOF():
        pass
    case _:
        pass


def guard_tok(t: Tok):
    # CHECK: "fixIts":[{"end":{"column":21,"line":[[#@LINE+2]]},"start":{"column":17,"line":[[#@LINE+2]]},"text":"word"}]
    # CHECK-SAME: "message":"'Word' is not a case of 'Tok'; did you mean 'word'?"
    guard case .Word(_) = t else:
        return
