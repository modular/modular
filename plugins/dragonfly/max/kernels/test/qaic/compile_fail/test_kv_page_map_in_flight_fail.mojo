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

# RUN: not %mojo -D SLOTS=16 %s 2>&1 | FileCheck %s --check-prefix=FULL
# RUN: not %mojo -D SLOTS=9 %s 2>&1 | FileCheck %s --check-prefix=FULL
# RUN: %mojo %s | FileCheck %s --check-prefix=FITS
#
# A kernel keeping DMAs in flight rejects more full windows than the page
# map's granule cap holds; the defaults (8 windows of 128 MiB) fit exactly.

from std.sys.defines import get_defined_int

from builtin_kernels.qaic.kv_cache.deferred import (
    KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES,
    check_page_map_in_flight,
)


def main():
    # FULL: KVPageMap: slots full windows pass KV_PAGE_MAP_MAX_GRANULES
    check_page_map_in_flight[
        get_defined_int["SLOTS", 8](), KV_PAGE_MAP_DEFAULT_MAX_RUN_BYTES
    ]()
    # FITS: in-flight windows fit
    print("in-flight windows fit")
