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


@inline(.never)
def outer[tag: Int](seed: Int):
    @inline(.never)
    def worker(value: Int) {var seed} -> Int:
        var result = value + seed + tag
        return result  # breakpoint

    print(worker(seed))


def main():
    outer[1](10)
    outer[2](20)
