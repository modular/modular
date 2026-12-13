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


def main():
    var scores = {"Ada": 95, "Grace": 92}
    scores["Linus"] = 88
    scores["Grace"] = 94

    for entry in scores.items():
        print(t"{entry.key}: {entry.value}")

    print(scores.get("Ada", 0))
    print(scores.get("Alan", 0))
    print("Chris" in scores)


# CHECK: Ada: 95
# CHECK-NEXT: Grace: 94
# CHECK-NEXT: Linus: 88
# CHECK-NEXT: 95
# CHECK-NEXT: 0
# CHECK-NEXT: False
