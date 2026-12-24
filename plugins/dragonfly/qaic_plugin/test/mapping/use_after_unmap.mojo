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

# A pointer taken from a `MappedSpan` keeps the span alive, so using it after
# an explicit `unmap` is a compile error rather than a fault on the device.

# RUN: not %mojo %s 2>&1 | FileCheck %s

from qaic_max.mapping import MappedSpan


def use_after_unmap():
    var span = MappedSpan[DType.uint32](
        unsafe_mapped=Pointer[UInt32, MutUnsafeUntrackedOrigin](
            unsafe_from_address=4096
        ),
        count=16,
    )
    var p = span.unsafe_ptr()
    span^.unmap()
    # CHECK: use_after_unmap.mojo:[[@LINE+1]]:{{[0-9]+}}: error: use of uninitialized value 'span'
    p.unsafe_offset(0)[] = 1


def main():
    use_after_unmap()
