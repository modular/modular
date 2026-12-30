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

# MODULAR_COMPILER_PLUGINS names a file that does not exist, so neither it nor
# modular.cfg selects a plugin. The plugin directory points at nothing, so no
# NVIDIA target is left. The test fails if the host links NVPTX.
# RUN: env MODULAR_COMPILER_PLUGINS=%t.no-such-plugin \
# RUN:   MODULAR_MOJO_MAX_COMPILER_PLUGIN_DIR=%t.no-such-dir \
# RUN:   %mojo-build --print-supported-accelerators | FileCheck %s

# CHECK: Supported Accelerator Architectures:
# CHECK-NOT: NVIDIA (CUDA):


def main():
    pass
