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
# RUN: %mojo -DVAR=1 %s | FileCheck %s
# RUN: %mojo -D VAR=1 %s | FileCheck %s

from std.sys import get_defined_bool, get_defined_string


def main() raises:
    # CHECK: True
    print(get_defined_bool["VAR", False]())
    # CHECK-NEXT: 1
    print(get_defined_string["VAR"]())
