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
# guard_statement.mojo
# The Guard statement sample from compound-statements.mdx, verbatim. The
# output is random, so the test checks only that it builds and runs.

from std.random import seed, random_si64


def roll() -> Optional[Int64]:
    # toss a coin
    guard random_si64(0, 1) else:
        return None  # fail the toss, return early

    # roll the D6 die
    return random_si64(1, 6)


def main():
    # `mojo format` splits this line, which would make the sample differ
    # from the page.
    # fmt: off
    seed(); var score: Int64 = 0; var rolls = 8 # turns
    # fmt: on

    for idx in range(rolls):
        guard case .some(value) = roll() else:
            # Failed coin toss
            continue
        score += value  # value remains bound
        print(t"Turn {idx + 1}: rolled {value} (total: {score})")
