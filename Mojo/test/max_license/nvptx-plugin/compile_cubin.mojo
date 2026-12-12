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

# The plugin assembles the PTX into a cubin with the CUDA compilation device
# it links. That device exists only on Linux.
# REQUIRES: system-linux
# RUN: %mojo %s | FileCheck %s

from std.compile import compile_info
from max.gpu.host import get_gpu_target


def add_one(dst: Pointer[Float32, MutAnyOrigin], x: Float32):
    dst[] = x + 1


def main():
    var cubin = compile_info[
        add_one, emission_kind="object", target=get_gpu_target["sm_90a"]()
    ]().asm.as_bytes()
    # A cubin keeps its SM version in the second byte of the ELF64 `e_flags`
    # word, which starts at byte 48.
    # CHECK: cubin sm: 90
    print("cubin sm:", Int(cubin[49]))
