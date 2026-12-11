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
    var amounts: List[UInt8] = [80, 50]
    for amount in amounts:
        var new_balance: UInt8
        try:
            new_balance = withdraw(balance, amount)
        except e:
            print(t"Declined withdrawal of {amount}: {e}")
        else:
            balance = new_balance
            print(t"Withdrawn: {amount}")
        finally:
            print(t"Balance: {balance}")


# CHECK: Withdrawn: 80
# CHECK-NEXT: Balance: 20
# CHECK-NEXT: Declined withdrawal of 50: insufficient funds
# CHECK-NEXT: Balance: 20
