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

# RUN: not %mojo-no-debug -D DUMP_GPU_SASS=True %s 2>&1 | FileCheck %s

from max.gpu.host._dump import _apply_defines, _KernelDumps
from max.gpu.host.info import get_gpu_target


def main():
    # CHECK: only NVIDIA targets have SASS to dump; unset DUMP_GPU_SASS
    comptime dumps = _apply_defines[
        get_gpu_target["gfx942"](), _KernelDumps()
    ]()
    # An unused comptime value is never evaluated, so its assert would never
    # run.
    print(dumps.ptxas_info_verbose)
