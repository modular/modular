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


def widen_origin():
    var a = 1
    var b = 2
    var p = Pointer(to=a)
    var p_ab: Pointer[Int, origin_of(a, b)] = p
    print(p_ab[])


def cast_to_untracked():
    var list: List[Int] = [1, 2, 3]
    var p = Pointer(to=list).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    print(p[][0])
    # `p` doesn't keep `list` alive. Without this line, Mojo destroys `list`
    # right after the cast, and the read above is a use-after-free.
    _ = list^


def main():
    widen_origin()
    cast_to_untracked()
