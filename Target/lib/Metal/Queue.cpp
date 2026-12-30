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

#include "Queue.h"

#include "Common.h"
#include "Context.h"
#include "Device.h"
#include "Driver.h"
#include "Event.h"
#include "Flag.h"
#include "Function.h"
#include "Memory.h"
#include "Target/lib/Support/Validate.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>

using M::Target::checkArgs;
using M::Target::checkFill;

DriverResult<M_driver_queue_t>
M_driver_queue::create(M_driver_context_t context) {
  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  NS::SharedPtr<MTL::CommandQueue> commandQueue =
      NS::TransferPtr(context->device->mDevice->newCommandQueue());
  if (!commandQueue)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  context->attachResidency(commandQueue.get());

  NS::SharedPtr<MTL::Fence> orderFence =
      NS::TransferPtr(context->device->mDevice->newFence());
  if (!orderFence)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  MTL::CommandBuffer *primer = commandQueue->commandBuffer();
  MTL::BlitCommandEncoder *blit =
      primer ? primer->blitCommandEncoder() : nullptr;
  if (!blit)
    return tl::unexpected(context->device->driver->status.create(
        "Failed to create command buffer to prime the ordering fence"));
  blit->updateFence(orderFence.get());
  blit->endEncoding();
  primer->commit();

  NS::SharedPtr<MTL::Event> timeline =
      NS::TransferPtr(context->device->mDevice->newEvent());
  if (!timeline)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);

  M_driver_queue_t queue = new (std::nothrow) M_driver_queue{
      context,          commandQueue,      orderFence,    /*mDonatedWaits=*/{},
      /*mCommitSeq=*/0, /*mDrainedSeq=*/0, /*mMutex=*/{}, timeline};
  if (!queue)
    return tl::unexpected(M_DRIVER_STATUS_OUT_OF_MEMORY);
  context->registerQueue(queue);
  return queue;
}

M_driver_status_t M_driver_queue::destroy(M_driver_queue_t queue) {
  queue->context->unregisterQueue(queue);
  delete queue;
  return M_DRIVER_STATUS_SUCCESS;
}

void M_driver_queue::encodeDonatedWaits(MTL::CommandBuffer *cb) {
  for (auto it = mDonatedWaits.begin(); it != mDonatedWaits.end();) {
    bool satisfied =
        it->sharedView
            ? (it->sharedView->signaledValue() >= it->value)
            : (it->retired && it->retired->load(std::memory_order_acquire));
    if (satisfied) {
      it = mDonatedWaits.erase(it);
      continue;
    }
    cb->encodeWait(it->event.get(), it->value);
    if (!it->sharedView && !it->handlerInstalled) {
      std::shared_ptr<std::atomic<bool>> flag = it->retired;
      cb->addCompletedHandler(^(MTL::CommandBuffer *) {
        flag->store(true, std::memory_order_release);
      });
      it->handlerInstalled = true;
    }
    ++it;
  }
}

bool M_driver_queue::allDonatedWaitsCarried() const {
  return std::all_of(mDonatedWaits.begin(), mDonatedWaits.end(),
                     [](const DonatedWait &w) { return w.carried; });
}

void M_driver_queue::commitWithTimeline(MTL::CommandBuffer *cb) {
  cb->encodeSignalEvent(mTimeline.get(), ++mTimelineSeq);
  cb->commit();
  mLastCommitted = NS::RetainPtr(cb);
  // Every caller encodes all pending waits into cb first.
  for (DonatedWait &wait : mDonatedWaits)
    wait.carried = true;
}

M_driver_status_t M_driver_queue::drainPriorWork() {
  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  MTL::CommandBuffer *cmdBuffer = nullptr;
  uint64_t seq = 0;
  {
    std::lock_guard<std::mutex> lock(mMutex);
    if (mCommitSeq == mDrainedSeq)
      return M_DRIVER_STATUS_SUCCESS;
    seq = mCommitSeq;
    cmdBuffer = mCommandQueue->commandBuffer();
    if (cmdBuffer == nullptr)
      return context->device->driver->status.create(
          "Failed to create command buffer for drain");
    encodeDonatedWaits(cmdBuffer);
    MTL::BlitCommandEncoder *blit = cmdBuffer->blitCommandEncoder();
    if (blit == nullptr)
      return context->device->driver->status.create(
          "Failed to create blit encoder for drain");
    blit->waitForFence(mOrderingFence.get());
    blit->endEncoding();
    commitWithTimeline(cmdBuffer);
  }
  cmdBuffer->waitUntilCompleted();
  {
    std::lock_guard<std::mutex> lock(mMutex);
    mDrainedSeq = std::max(mDrainedSeq, seq);
  }
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::copyToDevice(M_driver_memory_t dst,
                                               uint64_t dstOffset,
                                               const void *src, uint64_t size) {
  if (src == nullptr)
    return context->device->driver->status.create("Source pointer is null");
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;

  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  dstOffset += dst->offset;

  NS::UInteger bufferLength = dst->mBuffer->length();
  if (bufferLength == 0)
    return context->device->driver->status.create(
        "Metal buffer length is 0 - buffer may be invalid");

  // Check that copy fits within the buffer from the offset
  if (dstOffset + size > bufferLength)
    return context->device->driver->status.create(
        "Copy size exceeds Metal buffer length");

  // Pinned host memory is one of this context's MTLBuffers, so it blits without
  // waiting, like cuMemcpyHtoDAsync. Pageable memory stays synchronous below.
  if (auto pinned = context->getBufferWithOffset(src); pinned.isValid()) {
    if (pinned.offset + size > pinned.buffer->length())
      return context->device->driver->status.create(
          "Copy size exceeds pinned source buffer length");
    return enqueueBlit(dst->mBuffer, dstOffset, pinned.buffer, pinned.offset,
                       size);
  }

  void *dstContents = dst->mBuffer->contents();
  if (dstContents == nullptr)
    return context->device->driver->status.create(
        "Shared buffer contents() returned null");

  // The transfer is a host memcpy: drain prior GPU work, then copy inline.
  if (M_driver_status_t status = drainPriorWork();
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  std::memcpy(static_cast<char *>(dstContents) + dstOffset, src, size);
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::copyFromDevice(void *dst,
                                                 M_driver_memory_t src,
                                                 uint64_t srcOffset,
                                                 uint64_t size) {
  if (dst == nullptr)
    return context->device->driver->status.create(
        "Destination pointer cannot be null");
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;

  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  srcOffset += src->offset;

  if (srcOffset + size > src->mBuffer->length())
    return context->device->driver->status.create(
        "Copy size exceeds Metal source buffer length");

  if (auto pinned = context->getBufferWithOffset(dst); pinned.isValid()) {
    if (pinned.offset + size > pinned.buffer->length())
      return context->device->driver->status.create(
          "Copy size exceeds pinned destination buffer length");
    return enqueueBlit(pinned.buffer, pinned.offset, src->mBuffer, srcOffset,
                       size);
  }

  void *srcContents = src->mBuffer->contents();
  if (srcContents == nullptr)
    return context->device->driver->status.create(
        "Shared buffer contents() returned null");

  // Drain the work producing `src`, then read inline.
  if (M_driver_status_t status = drainPriorWork();
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  std::memcpy(dst, static_cast<char *>(srcContents) + srcOffset, size);
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::copyIntraDevice(M_driver_memory_t dst,
                                                  uint64_t dstOffset,
                                                  M_driver_memory_t src,
                                                  uint64_t srcOffset,
                                                  uint64_t size) {
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;

  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  dstOffset += dst->offset;
  srcOffset += src->offset;

  if (dstOffset + size > dst->mBuffer->length())
    return context->device->driver->status.create(
        "Copy size exceeds Metal destination buffer length");
  if (srcOffset + size > src->mBuffer->length())
    return context->device->driver->status.create(
        "Copy size exceeds Metal source buffer length");

  return enqueueBlit(dst->mBuffer, dstOffset, src->mBuffer, srcOffset, size);
}

M_driver_status_t M_driver_queue::enqueueBlit(MTL::Buffer *dst,
                                              uint64_t dstOffset,
                                              MTL::Buffer *src,
                                              uint64_t srcOffset,
                                              uint64_t size) {
  std::lock_guard<std::mutex> lock(mMutex);

  MTL::CommandBuffer *cmdBuffer = mCommandQueue->commandBuffer();
  if (cmdBuffer == nullptr)
    return context->device->driver->status.create(
        "Failed to create command buffer");

  encodeDonatedWaits(cmdBuffer);
  MTL::BlitCommandEncoder *encoder = cmdBuffer->blitCommandEncoder();
  if (encoder == nullptr)
    return context->device->driver->status.create(
        "Failed to create blit command encoder");
  encoder->waitForFence(mOrderingFence.get());
  encoder->copyFromBuffer(src, srcOffset, dst, dstOffset, size);
  encoder->updateFence(mOrderingFence.get());
  encoder->endEncoding();

  commitWithTimeline(cmdBuffer);
  mCommitSeq += 1;
  return M_DRIVER_STATUS_SUCCESS;
}

namespace {
// TODO(DRIV-712): copy of the legacy kernel in MetalDeviceContext.cpp; fix
// both until the legacy one is removed. Edge blocks are written byte by byte
// so bytes outside [begin, end) survive.
constexpr const char kPatternFillSource[] = R"(
#include <metal_stdlib>
using namespace metal;

struct PatternFillArgs {
  uint4 pattern;
  ulong begin;
  ulong end;
  ulong blocks;
};

kernel void pattern_fill(device uint4 *dst [[buffer(0)]],
                         constant PatternFillArgs &args [[buffer(1)]],
                         uint tid [[thread_position_in_grid]],
                         uint threads [[threads_per_grid]]) {
  for (ulong i = tid; i < args.blocks; i += threads) {
    ulong lo = i * 16;
    if (lo >= args.begin && lo + 16 <= args.end) {
      dst[i] = args.pattern;
      continue;
    }
    device uchar *out = reinterpret_cast<device uchar *>(dst + i);
    constant uchar *pat = reinterpret_cast<constant uchar *>(&args.pattern);
    for (uint b = 0; b < 16; ++b)
      if (lo + b >= args.begin && lo + b < args.end)
        out[b] = pat[b];
  }
}
)";

// Must match `PatternFillArgs` in kPatternFillSource.
struct PatternFillArgs {
  alignas(16) uint8_t pattern[16];
  uint64_t begin;
  uint64_t end;
  uint64_t blocks;
};
static_assert(sizeof(PatternFillArgs) == 48, "layout of the MSL struct");

DriverResult<MTL::ComputePipelineState *>
getPatternFillPipeline(M_driver_context_t context) {
  std::lock_guard<std::mutex> lock(context->patternFillMutex);
  if (context->patternFill)
    return context->patternFill.get();

  MTL::Device *device = context->device->mDevice;
  auto fail = [&](llvm::StringRef what, NS::Error *error) {
    std::string message = "Failed to " + what.str();
    if (error)
      message += std::string(": ") +
                 error->localizedDescription()->cString(NS::UTF8StringEncoding);
    return tl::unexpected(context->device->driver->status.create(message));
  };
  NS::Error *error = nullptr;
  NS::SharedPtr<MTL::Library> library = NS::TransferPtr(device->newLibrary(
      NS::String::string(kPatternFillSource, NS::UTF8StringEncoding),
      /*options=*/nullptr, &error));
  if (!library)
    return fail("compile the pattern fill kernel", error);
  NS::SharedPtr<MTL::Function> function = NS::TransferPtr(library->newFunction(
      NS::String::string("pattern_fill", NS::UTF8StringEncoding)));
  if (!function)
    return fail("find the pattern fill kernel", nullptr);
  NS::SharedPtr<MTL::ComputePipelineState> pipeline =
      NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
  if (!pipeline)
    return fail("create the pattern fill pipeline", error);
  context->patternFill = pipeline;
  return pipeline.get();
}

void encodePatternFill(MTL::ComputeCommandEncoder *encoder,
                       MTL::ComputePipelineState *pipeline, MTL::Buffer *dst,
                       uint64_t dstOffset, uint64_t size, uint64_t value,
                       uint64_t valueSize) {
  // Aligned for the kernel's 16-byte stores. valueSize divides both 16 and
  // dstOffset, so the pattern stays in phase.
  const uint64_t bindOffset = dstOffset & ~uint64_t(15);
  PatternFillArgs fillArgs;
  for (size_t i = 0; i < sizeof(fillArgs.pattern); ++i)
    fillArgs.pattern[i] = static_cast<uint8_t>(value >> (8 * (i % valueSize)));
  fillArgs.begin = dstOffset - bindOffset;
  fillArgs.end = fillArgs.begin + size;
  fillArgs.blocks = (fillArgs.end + 15) / 16;

  // The kernel loops over the range, so the grid only has to fill the GPU.
  constexpr uint64_t kMaxThreadgroups = 1 << 16;
  const NS::UInteger threadgroupSize =
      std::min<NS::UInteger>(256, pipeline->maxTotalThreadsPerThreadgroup());
  const NS::UInteger threadgroups = std::min<uint64_t>(
      (fillArgs.blocks + threadgroupSize - 1) / threadgroupSize,
      kMaxThreadgroups);

  encoder->setComputePipelineState(pipeline);
  encoder->setBuffer(dst, bindOffset, 0);
  encoder->setBytes(&fillArgs, sizeof(fillArgs), 1);
  encoder->dispatchThreadgroups(MTL::Size{threadgroups, 1, 1},
                                MTL::Size{threadgroupSize, 1, 1});
}
} // namespace

M_driver_status_t M_driver_queue::fillMemory(M_driver_memory_t dst,
                                             uint64_t dstOffset, uint64_t size,
                                             uint64_t value,
                                             uint64_t valueSize) {
  if (valueSize != 1 && valueSize != 2 && valueSize != 4 && valueSize != 8)
    return M_DRIVER_STATUS_INVALID_ARG;
  if (size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  if (size % valueSize != 0)
    return M_DRIVER_STATUS_INVALID_ARG;

  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  dstOffset += dst->offset;
  if (dstOffset + size > dst->mBuffer->length())
    return context->device->driver->status.create(
        "Fill size exceeds Metal buffer length");
  if (dstOffset % valueSize != 0)
    return context->device->driver->status.create(
        "destination buffer not properly aligned");

  // Encoded on the queue, like cuMemsetD*Async, so it orders behind pending
  // waits without blocking the host. `fillBuffer` takes only one byte.
  const auto fillByte = static_cast<uint8_t>(value);
  bool byteUniform = true;
  for (uint64_t i = 1; i < valueSize; ++i)
    byteUniform &= static_cast<uint8_t>(value >> (8 * i)) == fillByte;

  // Outside mMutex so a first-use compile does not stall other callers.
  MTL::ComputePipelineState *pipeline = nullptr;
  if (!byteUniform) {
    DriverResult<MTL::ComputePipelineState *> compiled =
        getPatternFillPipeline(context);
    if (!compiled)
      return compiled.error();
    pipeline = *compiled;
  }

  std::lock_guard<std::mutex> lock(mMutex);
  MTL::CommandBuffer *cmdBuffer = mCommandQueue->commandBuffer();
  if (cmdBuffer == nullptr)
    return context->device->driver->status.create(
        "Failed to create command buffer for fill");
  encodeDonatedWaits(cmdBuffer);
  if (byteUniform) {
    MTL::BlitCommandEncoder *encoder = cmdBuffer->blitCommandEncoder();
    if (encoder == nullptr)
      return context->device->driver->status.create(
          "Failed to create blit encoder for fill");
    encoder->waitForFence(mOrderingFence.get());
    encoder->fillBuffer(dst->mBuffer, NS::Range(dstOffset, size), fillByte);
    encoder->updateFence(mOrderingFence.get());
    encoder->endEncoding();
  } else {
    MTL::ComputeCommandEncoder *encoder = cmdBuffer->computeCommandEncoder();
    if (encoder == nullptr)
      return context->device->driver->status.create(
          "Failed to create compute encoder for fill");
    encoder->waitForFence(mOrderingFence.get());
    encodePatternFill(encoder, pipeline, dst->mBuffer, dstOffset, size, value,
                      valueSize);
    encoder->updateFence(mOrderingFence.get());
    encoder->endEncoding();
  }
  commitWithTimeline(cmdBuffer);
  mCommitSeq += 1;
  return M_DRIVER_STATUS_SUCCESS;
}

namespace {
MTL::Size toSize(M_driver_dim_t dim) { return {dim.x, dim.y, dim.z}; }

constexpr uint64_t kSetBytesLimit = 4096;
} // namespace

M_driver_status_t
M_driver_queue::execute(M_driver_function_t function,
                        M_driver_queue_execute_config_t *config, void **args,
                        uint64_t *argSizes, uint32_t numArgs) {
  if (config->mode != M_DRIVER_QUEUE_EXECUTE_MODE_GPU)
    return M_DRIVER_STATUS_EXECUTE_MODE_NOT_SUPPORTED;

  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  // Validate every argument before opening an encoder. Metal asserts when a
  // command buffer is dropped with an open encoder, so it is not safe to bail
  // out partway through encoding — check all arguments up front.
  const NS::UInteger maxBufferLength =
      context->device->mDevice->maxBufferLength();
  for (uint32_t i = 0; i < function->argumentCount; ++i) {
    if (args[i] == nullptr)
      return context->device->driver->status.create("Null argument at index " +
                                                    std::to_string(i));
    if (argSizes[i] == 0)
      return context->device->driver->status.create(
          "Unknown argument size at index " + std::to_string(i));
    if (argSizes[i] > maxBufferLength)
      return context->device->driver->status.create(
          "Failed to allocate MTL Buffer of a size " +
          std::to_string(argSizes[i]) + " bytes which is larger than allowed " +
          std::to_string(maxBufferLength) + " bytes");
  }

  // Validate the dynamic threadgroup (shared) memory request against the device
  // limit before opening an encoder — Metal asserts if a command buffer is
  // dropped with an open encoder, so reject early.
  const uint32_t sharedMemBytes = config->config.gpu.shared_mem_bytes;
  if (sharedMemBytes > 0) {
    NS::UInteger maxSharedMemBytes =
        context->device->mDevice->maxThreadgroupMemoryLength();
    if (sharedMemBytes > maxSharedMemBytes)
      return context->device->driver->status.create(
          "Shared memory byte count " + std::to_string(sharedMemBytes) +
          " exceeds device limit of " + std::to_string(maxSharedMemBytes));
  }

  // Allocated before the encoder opens so a failure cannot leave one open.
  llvm::SmallVector<NS::SharedPtr<MTL::Buffer>, 8> oversizedArgBuffers(
      function->argumentCount);
  for (uint32_t i = 0; i < function->argumentCount; ++i) {
    if (argSizes[i] <= kSetBytesLimit)
      continue;
    oversizedArgBuffers[i] =
        NS::TransferPtr(context->device->mDevice->newBuffer(
            args[i], argSizes[i],
            MTL::ResourceOptions(MTL::StorageModeShared) |
                MTL::ResourceOptions(MTL::CPUCacheModeWriteCombined)));
    if (!oversizedArgBuffers[i])
      return context->device->driver->status.create(
          "Failed to allocate MTL Buffer for argument " + std::to_string(i));
  }

  MTL::LogState *logState =
      function->mayPrint ? context->printLogState() : nullptr;

  std::lock_guard<std::mutex> lock(mMutex);

  MTL::CommandBuffer *cmdBuffer = nullptr;
  if (logState) {
    MTL::CommandBufferDescriptor *desc =
        MTL::CommandBufferDescriptor::alloc()->init();
    desc->setLogState(logState);
    cmdBuffer = mCommandQueue->commandBuffer(desc);
    desc->release();
  } else {
    cmdBuffer = mCommandQueue->commandBuffer();
  }
  if (cmdBuffer == nullptr)
    return context->device->driver->status.create(
        "Failed to create command buffer");

  encodeDonatedWaits(cmdBuffer);
  MTL::ComputeCommandEncoder *encoder = cmdBuffer->computeCommandEncoder();
  if (encoder == nullptr)
    return context->device->driver->status.create(
        "Failed to create compute command encoder");
  encoder->waitForFence(mOrderingFence.get());
  encoder->setComputePipelineState(function->pipelineState.get());

  for (uint32_t i = 0; i < function->argumentCount; ++i) {
    if (oversizedArgBuffers[i])
      encoder->setBuffer(oversizedArgBuffers[i].get(), 0, i);
    else
      encoder->setBytes(args[i], argSizes[i], i);
  }

  // Kernels reach buffers through raw GPU addresses, so the residency set
  // must hold every live buffer when this command buffer is scheduled.
  context->reapRetired();

  // Bind dynamic threadgroup (shared) memory if the kernel requested it.
  if (sharedMemBytes > 0)
    encoder->setThreadgroupMemoryLength(sharedMemBytes, /*index=*/0);

  // Dispatch
  MTL::Size gridSize = toSize(config->config.gpu.grid);
  MTL::Size threadgroupSize = toSize(config->config.gpu.block);
  encoder->dispatchThreadgroups(gridSize, threadgroupSize);

  encoder->updateFence(mOrderingFence.get());
  encoder->endEncoding();

  commitWithTimeline(cmdBuffer);
  mCommitSeq += 1;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::synchronize() {
  if (M_driver_status_t status = drainPriorWork();
      status != M_DRIVER_STATUS_SUCCESS)
    return status;
  context->reapRetired();
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::freeAsync(M_driver_memory_t memory) {
  // A non-owning handle wraps a buffer something else frees.
  if (!memory->owning)
    return context->free(memory);
  // Rejects a buffer from another context before any work is encoded.
  if (context->getBufferWithOffset(memory->mBuffer->contents()).buffer !=
      memory->mBuffer)
    return M_DRIVER_STATUS_BAD_MEMORY;

  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  std::lock_guard<std::mutex> lock(mMutex);

  MTL::CommandBuffer *cmdBuffer = mCommandQueue->commandBuffer();
  if (cmdBuffer == nullptr)
    return context->device->driver->status.create(
        "Failed to create command buffer for free_async");
  encodeDonatedWaits(cmdBuffer);
  MTL::BlitCommandEncoder *blit = cmdBuffer->blitCommandEncoder();
  if (blit == nullptr)
    return context->device->driver->status.create(
        "Failed to create blit encoder for free_async");
  blit->waitForFence(mOrderingFence.get());
  blit->endEncoding();

  // The blit waits for the work queued ahead of the free, which may still use
  // the buffer, so the buffer stays alive and resident until it completes.
  // The ownership check above guarantees that the retire finds the buffer.
  context->retireBuffer(memory->mBuffer->contents(),
                        {{mRetireList, NS::RetainPtr(cmdBuffer)}});
  delete memory;
  commitWithTimeline(cmdBuffer);
  mCommitSeq += 1;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::recordEvent(M_driver_event_t event) {
  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  std::lock_guard<std::mutex> lock(mMutex);

  // Signpost unless a wait is not on the timeline yet, or the host must wait.
  if (!event->sharedEvent && !mNativeHandleExported &&
      allDonatedWaitsCarried()) {
    std::lock_guard<std::mutex> eventLock(event->mutex);
    event->signpostTimeline.emplace(mTimeline);
    event->signpostValue = mTimelineSeq;
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (!event->ensureDeviceEvent())
    return M_DRIVER_STATUS_OUT_OF_MEMORY;

  MTL::CommandBuffer *cmdBuffer = mCommandQueue->commandBuffer();
  if (cmdBuffer == nullptr)
    return context->device->driver->status.create(
        "Failed to create command buffer for record_event");

  // Donated waits + the fence wait gather everything committed before us.
  encodeDonatedWaits(cmdBuffer);
  MTL::BlitCommandEncoder *blit = cmdBuffer->blitCommandEncoder();
  if (blit == nullptr)
    return context->device->driver->status.create(
        "Failed to create blit encoder for record_event");
  blit->waitForFence(mOrderingFence.get());
  blit->endEncoding();

  // Reserve after the fallible steps so a failure cannot strand the value.
  uint64_t previous =
      event->targetValue.fetch_add(1, std::memory_order_acq_rel);
  uint64_t reserved = previous + 1;
  // Chain so a cross-queue re-record cannot signal ahead of an earlier one.
  if (previous > 0)
    cmdBuffer->encodeWait(event->getEvent(), previous);
  cmdBuffer->encodeSignalEvent(event->getEvent(), reserved);
  {
    std::lock_guard<std::mutex> eventLock(event->mutex);
    event->signpostTimeline.reset();
  }
  commitWithTimeline(cmdBuffer);
  mCommitSeq += 1;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::waitForEvents(M_driver_event_t *events,
                                                uint32_t numEvents) {
  if (numEvents == 0)
    return M_DRIVER_STATUS_SUCCESS;

  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  std::lock_guard<std::mutex> lock(mMutex);

  // Capture each external's value now (CUDA capture-at-call semantics).
  for (uint32_t i = 0; i < numEvents; ++i) {
    {
      std::lock_guard<std::mutex> eventLock(events[i]->mutex);
      if (events[i]->signpostTimeline) {
        if (events[i]->signpostValue == 0)
          continue;
        mDonatedWaits.push_back(
            DonatedWait{*events[i]->signpostTimeline, /*sharedView=*/nullptr,
                        events[i]->signpostValue,
                        std::make_shared<std::atomic<bool>>(false)});
        mCommitSeq += 1;
        continue;
      }
    }
    uint64_t target = events[i]->targetValue.load(std::memory_order_acquire);
    // A never-recorded event is complete (CUDA semantics).
    if (target == 0)
      continue;
    DonatedWait wait;
    if (events[i]->sharedEvent) {
      wait.event = NS::SharedPtr<MTL::Event>(events[i]->sharedEvent);
      wait.sharedView = events[i]->sharedEvent.get();
    } else {
      wait.event = events[i]->deviceEvent;
      wait.retired = std::make_shared<std::atomic<bool>>(false);
    }
    wait.value = target;
    mDonatedWaits.push_back(std::move(wait));
    mCommitSeq += 1;
  }
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t
M_driver_queue::waitFlag(M_driver_flag_t flag, uint64_t value,
                         M_driver_flag_condition_t condition) {
  if (condition != M_DRIVER_FLAG_CONDITION_GEQ)
    return M_DRIVER_STATUS_UNSUPPORTED;
  NS::SharedPtr<MTL::SharedEvent> event = flag->currentEvent();
  // An event's value only rises, so a satisfied wait can never gate again.
  if (event->signaledValue() >= value)
    return M_DRIVER_STATUS_SUCCESS;

  std::lock_guard<std::mutex> lock(mMutex);
  // Every later command buffer encodes the wait until a signal satisfies it.
  // The entry's reference keeps the event alive past M_driver_flag_destroy
  // and M_driver_flag_reset.
  DonatedWait wait;
  wait.event = NS::SharedPtr<MTL::Event>(event);
  wait.sharedView = event.get();
  wait.value = value;
  mDonatedWaits.push_back(std::move(wait));
  mCommitSeq += 1;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue::signalFlag(M_driver_flag_t flag,
                                             uint64_t value) {
  // The command buffer retains the event, so a later reset or destroy cannot
  // free it. A reset after this call leaves the signal on the old event.
  NS::SharedPtr<MTL::SharedEvent> event = flag->currentEvent();
  if (value < event->signaledValue())
    return M_DRIVER_STATUS_INVALID_ARG;

  NS::SharedPtr<NS::AutoreleasePool> autoreleasePool =
      NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

  std::lock_guard<std::mutex> lock(mMutex);

  MTL::CommandBuffer *cmdBuffer = mCommandQueue->commandBuffer();
  if (cmdBuffer == nullptr)
    return context->device->driver->status.create(
        "Failed to create command buffer for queue_signal_flag");

  // Donated waits + the fence wait gather everything committed before us.
  encodeDonatedWaits(cmdBuffer);
  MTL::BlitCommandEncoder *blit = cmdBuffer->blitCommandEncoder();
  if (blit == nullptr)
    return context->device->driver->status.create(
        "Failed to create blit encoder for queue_signal_flag");
  blit->waitForFence(mOrderingFence.get());
  blit->endEncoding();
  cmdBuffer->encodeSignalEvent(event.get(), value);
  commitWithTimeline(cmdBuffer);
  mCommitSeq += 1;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue_create(M_driver_context_t context,
                                        M_driver_queue_t *queue) {
  if (M_driver_status_t status = checkArgs(context, queue))
    return status;
  auto queueOr = M_driver_queue::create(context);
  if (!queueOr)
    return queueOr.error();
  *queue = *queueOr;
  return M_DRIVER_STATUS_SUCCESS;
}

M_driver_status_t M_driver_queue_destroy(M_driver_context_t context,
                                         M_driver_queue_t queue) {
  if (M_driver_status_t status = checkArgs(context, queue))
    return status;
  return M_driver_queue::destroy(queue);
}

M_driver_status_t M_driver_queue_copy_to_device(M_driver_queue_t queue,
                                                M_driver_memory_view_t dst,
                                                const void *src) {
  if (M_driver_status_t status = checkArgs(queue, dst, src))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->copyToDevice(dst->memory, dst->offset, src, dst->size);
}

M_driver_status_t M_driver_queue_copy_from_device(M_driver_queue_t queue,
                                                  void *dst,
                                                  M_driver_memory_view_t src) {
  if (M_driver_status_t status = checkArgs(queue, dst, src))
    return status;
  if (src->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->copyFromDevice(dst, src->memory, src->offset, src->size);
}

M_driver_status_t M_driver_queue_copy_intra_device(M_driver_queue_t queue,
                                                   M_driver_memory_view_t dst,
                                                   M_driver_memory_view_t src) {
  if (M_driver_status_t status = checkArgs(queue, dst, src))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->copyIntraDevice(dst->memory, dst->offset, src->memory,
                                src->offset, dst->size);
}

// Apple silicon exposes a single GPU, so there is no peer to copy from.
M_driver_status_t M_driver_queue_copy_inter_device(
    M_driver_queue_t queue, M_driver_memory_view_t dst,
    M_driver_memory_view_t src, M_driver_context_t src_context) {
  if (M_driver_status_t status = checkArgs(queue, dst, src, src_context))
    return status;
  return M_DRIVER_STATUS_UNSUPPORTED;
}

M_driver_status_t M_driver_queue_set_memory(M_driver_queue_t queue,
                                            M_driver_memory_view_t dst,
                                            uint8_t value) {
  if (M_driver_status_t status = checkArgs(queue, dst))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->fillMemory(dst->memory, dst->offset, dst->size, value,
                           /*valueSize=*/1);
}

M_driver_status_t M_driver_queue_fill(M_driver_queue_t queue,
                                      M_driver_memory_view_t dst,
                                      uint64_t value, uint64_t value_size) {
  if (M_driver_status_t status = checkArgs(queue))
    return status;
  if (M_driver_status_t status = checkFill(dst, value_size))
    return status;
  if (dst->size == 0)
    return M_DRIVER_STATUS_SUCCESS;
  return queue->fillMemory(dst->memory, dst->offset, dst->size, value,
                           value_size);
}

M_driver_status_t
M_driver_queue_execute(M_driver_queue_t queue, M_driver_function_t function,
                       M_driver_queue_execute_config_t *config, void **args,
                       uint64_t *arg_sizes, uint32_t num_args) {
  if (M_driver_status_t status = checkArgs(queue, function, config))
    return status;
  // Launch attributes are a `CUlaunchAttribute` passthrough (clusters,
  // programmatic dependent launch, ...), none of which Metal can express.
  if (config->mode == M_DRIVER_QUEUE_EXECUTE_MODE_GPU &&
      config->config.gpu.num_attributes > 0)
    return M_DRIVER_STATUS_UNSUPPORTED;
  return queue->execute(function, config, args, arg_sizes, num_args);
}

M_driver_status_t M_driver_queue_record_event(M_driver_queue_t queue,
                                              M_driver_event_t event) {
  if (M_driver_status_t status = checkArgs(queue, event))
    return status;
  return queue->recordEvent(event);
}

M_driver_status_t M_driver_queue_wait_for_events(M_driver_queue_t queue,
                                                 M_driver_event_t *events,
                                                 uint32_t num_events) {
  if (M_driver_status_t status = checkArgs(queue))
    return status;
  if (events == nullptr)
    return M_DRIVER_STATUS_BAD_EVENT;
  return queue->waitForEvents(events, num_events);
}

M_driver_status_t
M_driver_queue_wait_flag(M_driver_queue_t queue, M_driver_flag_t flag,
                         uint64_t value, M_driver_flag_condition_t condition) {
  if (M_driver_status_t status = checkArgs(queue, flag))
    return status;
  // A condition is exactly one bit; 0 or several bits name none.
  if (condition == 0 || (condition & (condition - 1)) != 0)
    return M_DRIVER_STATUS_INVALID_ARG;
  return queue->waitFlag(flag, value, condition);
}

M_driver_status_t M_driver_queue_signal_flag(M_driver_queue_t queue,
                                             M_driver_flag_t flag,
                                             uint64_t value) {
  if (M_driver_status_t status = checkArgs(queue, flag))
    return status;
  return queue->signalFlag(flag, value);
}

M_driver_status_t M_driver_queue_synchronize(M_driver_queue_t queue) {
  if (M_driver_status_t status = checkArgs(queue))
    return status;
  return queue->synchronize();
}

M_driver_status_t M_driver_queue_property(M_driver_queue_t queue,
                                          const char *property_name,
                                          void *value) {
  if (M_driver_status_t status = checkArgs(queue, property_name, value))
    return status;
  if (llvm::StringRef(property_name) == M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE) {
    queue->mNativeHandleExported = true;
    *static_cast<uint64_t *>(value) =
        reinterpret_cast<uint64_t>(queue->mCommandQueue.get());
    return M_DRIVER_STATUS_SUCCESS;
  }
  return M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME;
}

M_driver_status_t M_driver_queue_is_stream(M_driver_queue_t queue,
                                           bool *is_stream) {
  if (M_driver_status_t status = checkArgs(queue, is_stream))
    return status;
  *is_stream = false;
  return M_DRIVER_STATUS_SUCCESS;
}
