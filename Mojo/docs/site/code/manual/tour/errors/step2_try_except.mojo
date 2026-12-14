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


def withdraw(balance: UInt8, amount: UInt8) raises -> UInt8:
    if amount > balance:
        raise Error("insufficient funds")
    return balance - amount


def main():
    var balance: UInt8 = 100
    var amounts: List[UInt8] = [80, 50, 20]
    for amount in amounts:
        try:
            balance = withdraw(balance, amount)
            print(t"Withdrawn: {amount}")
        except e:
            print(t"Declined withdrawal of {amount}: {e}")


# CHECK: Withdrawn: 80
# CHECK-NEXT: Declined withdrawal of 50: insufficient funds
# CHECK-NEXT: Withdrawn: 20
