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
from std.testing import assert_equal


# start-show-graphemes
def show(label: StaticString, s: StringSpan):
    print(
        label,
        "bytes=",
        s.byte_length(),
        "codepoints=",
        s.count_codepoints(),
        "graphemes=",
        s.count_graphemes(),
    )


# end-show-graphemes


def check(s: StringSpan, bytes: Int, codepoints: Int, graphemes: Int) raises:
    assert_equal(s.byte_length(), bytes)
    assert_equal(s.count_codepoints(), codepoints)
    assert_equal(s.count_graphemes(), graphemes)


def main() raises:
    show("family    ", "👨‍👩‍👧‍👦")
    show("flag      ", "🇺🇸")
    show("wave      ", "👋🏽")
    show("namaste   ", "नमस्ते")

    check("👨‍👩‍👧‍👦", 25, 7, 1)
    check("🇺🇸", 8, 2, 1)
    check("👋🏽", 8, 2, 1)
    check("नमस्ते", 18, 6, 3)
