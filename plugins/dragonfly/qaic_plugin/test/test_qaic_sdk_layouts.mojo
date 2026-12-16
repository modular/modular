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
"""Pins the size and alignment of the structs that mirror SDK declarations.

The structs live in the `qaic_sdk` package and are reached here through the
modules that re-export them. Structs without pointer fields have the same
layout on the host and the NSP, so these host-side checks cover both. Structs
with pointer fields are checked at the host layout, which is the one the
runtime library reads.
"""

from std.sys import align_of, size_of
from std.testing import TestSuite

from qaic_max.host.qaic import QAicBufferDescriptor, QAicJitScalarArg
from qaic_max.host.qccl import (
    QAicQcclUniqueId,
    QAicSemaphoreSignal,
    QAicSemaphoreSignalList,
    QAicSemaphoreWait,
    QAicSemaphoreWaitList,
)
from qaic_max.host.qshmem import QAicQshmemUniqueId
from qaic_std.hmx import QAicHMXDims
from qaic_std.qshim import QShimThreadSyncStruct, QShimUdmaDescCommonAttrs
from qaic_std.qshmem_device import QshmemTimingSample
from qaic_std.target import AicJitEntryPointConfig, AicJitPointerArray


def test_device_struct_layouts() raises:
    comptime assert size_of[QShimUdmaDescCommonAttrs]() == 4
    comptime assert align_of[QShimUdmaDescCommonAttrs]() == 4
    comptime assert size_of[QShimThreadSyncStruct]() == 8
    comptime assert align_of[QShimThreadSyncStruct]() == 4
    comptime assert size_of[AicJitEntryPointConfig]() == 16
    comptime assert align_of[AicJitEntryPointConfig]() == 4
    # The header and the first `AicJitPtr` slot of the flexible array.
    comptime assert size_of[AicJitPointerArray]() == 16
    comptime assert align_of[AicJitPointerArray]() == 8
    comptime assert size_of[QAicHMXDims]() == 20
    comptime assert align_of[QAicHMXDims]() == 4
    comptime assert size_of[QshmemTimingSample]() == 24
    comptime assert align_of[QshmemTimingSample]() == 8


def test_host_struct_layouts() raises:
    comptime assert size_of[QAicJitScalarArg]() == 16
    comptime assert align_of[QAicJitScalarArg]() == 8
    comptime assert size_of[QAicBufferDescriptor]() == 40
    comptime assert align_of[QAicBufferDescriptor]() == 8
    comptime assert size_of[QAicQcclUniqueId]() == 128
    comptime assert align_of[QAicQcclUniqueId]() == 1
    comptime assert size_of[QAicQshmemUniqueId]() == 128
    comptime assert align_of[QAicQshmemUniqueId]() == 1
    comptime assert size_of[QAicSemaphoreWait]() == 24
    comptime assert align_of[QAicSemaphoreWait]() == 8
    comptime assert size_of[QAicSemaphoreWaitList]() == 16
    comptime assert align_of[QAicSemaphoreWaitList]() == 8
    comptime assert size_of[QAicSemaphoreSignal]() == 24
    comptime assert align_of[QAicSemaphoreSignal]() == 8
    comptime assert size_of[QAicSemaphoreSignalList]() == 16
    comptime assert align_of[QAicSemaphoreSignalList]() == 8


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
