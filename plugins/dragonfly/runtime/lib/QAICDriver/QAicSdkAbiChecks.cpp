//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// Compile-time checks that the declarations in qaic_sdk/QAicSdkTypes.h keep
// the x86_64 Linux layout of the SDK runtime structs that libQAic.so reads.
// The expected values are for LP64. To verify them against the real SDK,
// compile the same assertions against the SDK's QAicRuntimeTypes.h and
// QAicApiJit.h.
//
//===----------------------------------------------------------------------===//

#include "QAICDriver.h"

#if defined(__x86_64__) && defined(__linux__)

namespace M::Driver {

static_assert(sizeof(QBuffer) == 32 && alignof(QBuffer) == 8);
static_assert(sizeof(QData) == 16 && alignof(QData) == 8);
static_assert(sizeof(QAicProgramProperties_t) == 32 &&
              alignof(QAicProgramProperties_t) == 8);
static_assert(sizeof(QAicQueueProperties_t) == 8 &&
              alignof(QAicQueueProperties_t) == 4);
static_assert(sizeof(QAicProgramInfo_t) == 12 &&
              alignof(QAicProgramInfo_t) == 4);
static_assert(sizeof(QAicIoBufferInfoV2_t) == 16 &&
              alignof(QAicIoBufferInfoV2_t) == 8);
static_assert(sizeof(QAicQpcInfo_t) == 8 && alignof(QAicQpcInfo_t) == 4);
static_assert(sizeof(QAicConstantsProperties_t) == 16 &&
              alignof(QAicConstantsProperties_t) == 8);
static_assert(sizeof(QAicConstantsSegmentsInfo_t) == 16 &&
              alignof(QAicConstantsSegmentsInfo_t) == 8);
static_assert(sizeof(QAicHeapAllocatorProperties) == 16 &&
              alignof(QAicHeapAllocatorProperties) == 8);
static_assert(sizeof(QAicDmaAllocatorProperties) == 24 &&
              alignof(QAicDmaAllocatorProperties) == 8);
static_assert(sizeof(QAicAllocatorProperties) == 56 &&
              alignof(QAicAllocatorProperties) == 8);
static_assert(sizeof(QPciExtInfo) == 32 && alignof(QPciExtInfo) == 8);
static_assert(sizeof(QPciInfo) == 424 && alignof(QPciInfo) == 8);
static_assert(sizeof(QResourceInfo) == 56 && alignof(QResourceInfo) == 8);
static_assert(sizeof(QPerformanceInfo) == 36 && alignof(QPerformanceInfo) == 4);
static_assert(sizeof(QHostApiInfoDevData) == 472 &&
              alignof(QHostApiInfoDevData) == 8);
static_assert(sizeof(QHostApiInfoNspVersion) == 196 &&
              alignof(QHostApiInfoNspVersion) == 1);
static_assert(sizeof(QHostApiInfoNspData) == 196 &&
              alignof(QHostApiInfoNspData) == 1);
static_assert(sizeof(QDevInfo) == 1176 && alignof(QDevInfo) == 8);

static_assert(sizeof(QAicDeviceSpec_t) == 32 && alignof(QAicDeviceSpec_t) == 8);
static_assert(sizeof(QAicBufSpec_t) == 32 && alignof(QAicBufSpec_t) == 8);
static_assert(sizeof(QAicJitStreamProperties_t) == 8 &&
              alignof(QAicJitStreamProperties_t) == 8);
static_assert(sizeof(QAicSemaphoreWait_t) == 24 &&
              alignof(QAicSemaphoreWait_t) == 8);
static_assert(sizeof(QAicSemaphoreSignal_t) == 24 &&
              alignof(QAicSemaphoreSignal_t) == 8);
static_assert(sizeof(QAicQcclUniqueId) == 128 &&
              alignof(QAicQcclUniqueId) == 1);
static_assert(sizeof(QAicQshmemUniqueId) == 128 &&
              alignof(QAicQshmemUniqueId) == 1);
static_assert(sizeof(QAicJitSemaphoreStatus_t) == 16 &&
              alignof(QAicJitSemaphoreStatus_t) == 8);
static_assert(sizeof(QAicJitProfilingProperties_t) == 56 &&
              alignof(QAicJitProfilingProperties_t) == 8);
static_assert(sizeof(QAicDeviceExecutableAttributes_t) == 32 &&
              alignof(QAicDeviceExecutableAttributes_t) == 8);
static_assert(sizeof(QAicBufferDescriptor_t) == 40 &&
              alignof(QAicBufferDescriptor_t) == 8);
static_assert(sizeof(QAicSemaphoreWaitList_t) == 16 &&
              alignof(QAicSemaphoreWaitList_t) == 8);
static_assert(sizeof(QAicSemaphoreSignalList_t) == 16 &&
              alignof(QAicSemaphoreSignalList_t) == 8);
static_assert(sizeof(QAicCopyBufferParams_t) == 48 &&
              alignof(QAicCopyBufferParams_t) == 8);
static_assert(sizeof(QAicDispatchParams_t) == 48 &&
              alignof(QAicDispatchParams_t) == 8);

} // namespace M::Driver

#endif
