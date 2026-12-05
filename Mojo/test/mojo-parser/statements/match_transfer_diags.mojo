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


# Regression for #7535.
def transfer_immutable_enum_binding(var opt: Optional[String]) -> String:
    match opt^:
        case .some(value):
            # expected-error @+1 {{cannot transfer out of immutable reference}}
            return value^
        case .none:
            return String()


def transfer_owned_enum_binding(var opt: Optional[String]) -> String:
    match opt^:
        case .some(var value):
            return value^
        case .none:
            return String()
