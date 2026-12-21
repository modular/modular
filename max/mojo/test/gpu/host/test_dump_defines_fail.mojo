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
# RUN: not %mojo-no-debug -D DUMP_ACCEL=SOME %s 2>&1 | FileCheck %s --check-prefix=MODE
# RUN: not %mojo-no-debug -D DUMP_ACCEL=TRUE %s 2>&1 | FileCheck %s --check-prefix=EMPTY
# RUN: not %mojo-no-debug -D DUMP_ACCEL_FORMS=asm,vendr_ir %s 2>&1 | FileCheck %s --check-prefix=SHARED
# RUN: not %mojo-no-debug -D DUMP_ACCEL=TRUE -D DUMP_ACCEL_FORMS=asm,cuda.ptxas_inf %s 2>&1 | FileCheck %s --check-prefix=PLUGIN
# RUN: not %mojo-no-debug -D DUMP_ACCEL=ALL -D DUMP_ACCEL_FORMS=llvm -D DUMP_ACCEL_PATH=./out %s 2>&1 | FileCheck %s --check-prefix=ALL

from max.gpu import thread_idx
from max.gpu.host import dump_kernel
from max.gpu.host.info import get_gpu_target


def kernel(x: Pointer[Int, MutUnsafeUntrackedOrigin]):
    x.unsafe_offset(0)[] = thread_idx.x


def main() raises:
    # MODE: DUMP_ACCEL must be FALSE, TRUE or ALL, but is 'SOME'
    # EMPTY: DUMP_ACCEL=TRUE needs the forms to dump in DUMP_ACCEL_FORMS
    # SHARED: unknown dump form 'vendr_ir' in DUMP_ACCEL_FORMS
    # PLUGIN: unknown dump form 'cuda.ptxas_inf' in DUMP_ACCEL_FORMS; the cuda plugin has: asm,vendor_ir,llvm,cuda.ptxas_info
    # ALL: DUMP_ACCEL=ALL writes every kernel it dumps to DUMP_ACCEL_PATH, so the path needs a `%`
    dump_kernel[kernel, target=get_gpu_target["sm_90a"]()]()
