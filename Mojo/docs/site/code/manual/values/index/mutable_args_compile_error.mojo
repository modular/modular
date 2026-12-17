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

# RUN: not %mojo %s 2>&1 | FileCheck %s


# The manual quotes this diagnostic in an `output` block; keep the two in sync.
# CHECK: error: invalid call to 'mutate_values': value passed to mutable argument 'values' must be mutable
# start-forward-values
def mutate_values(mut values: List[Int]):
    values.append(1)


def forward_values(values: List[Int]):
    mutate_values(values)
    # end-forward-values


def main():
    pass
