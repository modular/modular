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

# With MODULAR_COMPILER_PLUGINS cleared, the plugin is reached only through
# the compiler plugin directory.
#
# The host still links NVPTX and describes the target identically, so a table
# that reads right here does not prove the shipped path found anything. It
# rules out the table breaking or listing the target twice when nothing
# selects a plugin. Step 5 drops the host's copy and makes it proof.
# RUN: env MODULAR_COMPILER_PLUGINS= \
# RUN:   %mojo-build --print-supported-accelerators | FileCheck %s

# CHECK-COUNT-1: NVIDIA (CUDA):
# CHECK: sm_90a
# CHECK-NOT: NVIDIA (CUDA):


def main():
    pass
