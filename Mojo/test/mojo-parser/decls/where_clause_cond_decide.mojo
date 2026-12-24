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

# RUN: %parse-mojo-isolated -verify-diagnostics %s

##===----------------------------------------------------------------------===##
# The caller can select the else arm by ruling out the guard.
##===----------------------------------------------------------------------===##


# expected-note @below {{function declared here}}
# expected-note @below {{constraint declared here evaluated to False, expected 't if (N == Int(4)) else e'}}
def needs[N: Int, t: Bool, e: Bool]() where (t if N == 4 else e):
    pass


# COM: `N == 3` rules out `N == 4`, so only `e` needs proof.
def refuted_condition[N: Int, t: Bool, e: Bool]() where N == 3 and e:
    needs[N, t, e]()


def refuted_condition_false_arm[
    N: Int, t: Bool, e: Bool
]() where N == 3 and not e:
    # expected-error @below {{invalid call to 'needs': violated constraint}}
    needs[N, t, e]()
