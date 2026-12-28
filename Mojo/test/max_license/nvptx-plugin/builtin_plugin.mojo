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

# MODULAR_COMPILER_PLUGINS names a file that does not exist, so only the
# compiler plugin directory can supply the plugin. The host links no NVPTX, so
# the section below appears only when that directory holds the plugin.
# RUN: env MODULAR_COMPILER_PLUGINS=%t.no-such-plugin \
# RUN:   %mojo-build --print-supported-accelerators | FileCheck %s

# CHECK-COUNT-1: NVIDIA (CUDA):
# CHECK: sm_90a
# CHECK-NOT: NVIDIA (CUDA):


def main():
    pass
