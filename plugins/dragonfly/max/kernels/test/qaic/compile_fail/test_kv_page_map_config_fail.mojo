# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

# RUN: not %mojo -D SLOTS=0 %s 2>&1 | FileCheck %s --check-prefix=EMPTY
# RUN: not %mojo -D GRANULES=0 %s 2>&1 | FileCheck %s --check-prefix=EMPTY
# RUN: not %mojo -D GRANULES=1 %s 2>&1 | FileCheck %s --check-prefix=EMPTY
# RUN: not %mojo -D GRANULES=65 %s 2>&1 | FileCheck %s --check-prefix=BUDGET
# RUN: not %mojo -D HELPER=1 -D SLOTS=0 %s 2>&1 | FileCheck %s --check-prefix=EMPTY
# RUN: not %mojo -D HELPER=1 -D GRANULES=65 %s 2>&1 | FileCheck %s --check-prefix=BUDGET
#
# KVPageMap rejects a map with no slot, under two granules, or past its
# granule share, both when the struct is built and through its config check.

from std.sys.defines import get_defined_int
from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.kv_cache.deferred import (
    KVPageMap,
    check_page_map_config,
)

comptime SLOTS = get_defined_int["SLOTS", 8]()
comptime GRANULES = get_defined_int["GRANULES", 64]()


def main():
    # EMPTY: KVPageMap: needs a slot and two granules
    # BUDGET: KVPageMap: max_granules passes KV_PAGE_MAP_MAX_GRANULES
    comptime if get_defined_int["HELPER", 0]():
        check_page_map_config[SLOTS, GRANULES]()
    else:
        # Compilation fails before this runs, so the buffer is never mapped.
        var buf = DeferredBuffer[DType.float16](
            unsafe_device_ptr=Pointer[
                Scalar[DType.float16], MutUnsafeUntrackedOrigin
            ].unsafe_dangling(),
            count=1,
        )
        _ = KVPageMap[DType.float16, slots=SLOTS, max_granules=GRANULES](buf, 1)
