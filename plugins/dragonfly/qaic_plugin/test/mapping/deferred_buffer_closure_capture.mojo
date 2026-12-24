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

# A closure that captures a `DeferredBuffer` is a compile error: closure
# captures are not recorded as deferred-map descriptors, so the buffer
# would arrive as a plain address.

# RUN: not %mojo %s 2>&1 | FileCheck %s

from qaic_max.mapping import DeferredBuffer
from qaic_max.target import npu_slot_count


def count_slots_of_closure_capturing_a_deferred_buffer() -> Int:
    var buf = DeferredBuffer[DType.uint32](
        unsafe_device_ptr=Pointer[UInt32, MutUnsafeAnyOrigin](
            unsafe_from_address=4096
        ),
        count=16,
    )
    var closure = lambda () {var buf}: buf.map(UInt64(0), 16)
    _ = closure()
    # A closure argument is a scalar, so the slot count walks its captures.
    # CHECK: constraint failed: a DeferredBuffer must be a kernel parameter; closure captures
    return npu_slot_count[type_of(closure)]()


def main():
    print(count_slots_of_closure_capturing_a_deferred_buffer())
