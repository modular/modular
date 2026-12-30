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


def overdraft_limit(has_overdraft_protection: Bool) -> Optional[UInt8]:
    if has_overdraft_protection:
        return UInt8(100)
    return None


def main():
    var limit = overdraft_limit(False)
    print(limit) if limit is not None else print("No overdraft protection")


# CHECK: No overdraft protection
