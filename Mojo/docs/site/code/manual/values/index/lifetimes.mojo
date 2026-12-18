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


# start-lifetimes
def consume(var list: List[Int]):
    pass


def lifetimes():
    var list: List[Int]  # list is uninitialized
    list = [1, 2, 3]  # value initialized
    print(list)  # last use of value
    # compiler destroys list's value here
    list = [4, 5, 6]  # list is re-initialized with new value
    consume(list^)  # value is explicitly transferred out
    # print(list)  # error: use of uninitialized value 'list'
    # end-lifetimes


def main():
    lifetimes()
