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
// This file declares the QAIC (Dragonfly) device graph builder and device
// graph.
//
// A device graph records a sequence of kernel dispatches once and replays them
// many times. QAIC has no native graph object, so a graph is modeled as an
// ordered list of pre-recorded command-buffer batches (one batch per
// operation, each batch holding one command buffer per participating NSP core).
// On replay the batches are resubmitted in order onto the device's single
// functional stream; that stream's documented first-in-first-out ordering means
// each operation completes before the next begins, which is the "barrier
// between every operation" this first pass provides (no dependency scheduling,
// no per-dispatch semaphores). This first pass supports only kernel-dispatch
// nodes.
//
//===----------------------------------------------------------------------===//

#ifndef MLRT_LIB_DRIVER_DEVICECONTEXT_QAIC_QAICDEVICEGRAPHBUILDER_H
#define MLRT_LIB_DRIVER_DEVICECONTEXT_QAIC_QAICDEVICEGRAPHBUILDER_H

#include "QAICDeviceContext.h"
#include "QAICDriver.h"

#include "MLRT/Driver/DeviceContext/DeviceGraphBuilder.h"

#include <vector>

namespace M::Driver {

class QAICDeviceGraph;
class QAICDeviceGraphBuilder;

using QAICDeviceGraphRef = RCRef<QAICDeviceGraph>;
using QAICDeviceGraphBuilderRef = RCRef<QAICDeviceGraphBuilder>;

/// One pre-recorded operation: the set of command buffers (one per
/// participating NSP core) that were recorded and `End`ed for a single graph
/// node. Resubmitted verbatim on each replay.
using QAICOpBatch = std::vector<QAicCommandBuffer *>;

/// QAIC implementation of `DeviceGraph`.
///
/// Owns the ordered per-operation command-buffer batches. `replay()` resubmits
/// each batch in order onto the functional stream (whose FIFO ordering
/// serializes the operations) and blocks until all complete. Replay is
/// synchronous in this first pass.
class QAICDeviceGraph final : public DeviceGraph {
public:
  QAICDeviceGraph(QAICDeviceContext &ctx, std::vector<QAICOpBatch> opBatches);
  ~QAICDeviceGraph() override;

  /// No-op: QAIC command buffers are executable once `End`ed by the builder;
  /// there is no separate compile step.
  ErrorOrSuccess instantiate() override;

  /// Resubmit every operation batch in order and wait for completion.
  ErrorOrSuccess replay() const override;

private:
  QAICDeviceContextRef ctx_;
  std::vector<QAICOpBatch> opBatches_;
};

/// QAIC implementation of `DeviceGraphBuilder`.
///
/// `addFunctionDirect()` is not supported since the legacy launch path was
/// removed, and neither are copy/memset nodes.
class QAICDeviceGraphBuilder final : public DeviceGraphBuilder {
public:
  explicit QAICDeviceGraphBuilder(QAICDeviceContext &ctx,
                                  DeviceGraphMemoryPoolRef pool = {});
  ~QAICDeviceGraphBuilder() override;

  /// Create a builder for the given context.
  static ErrorOr<DeviceGraphBuilderRef>
  create(QAICDeviceContext &ctx, DeviceGraphMemoryPoolRef pool = {});

  DeviceContext &context() const override;

  std::optional<DeviceGraphNode> lastNode() const override;

  ErrorOr<DeviceGraphNode>
  addFunctionDirect(const DeviceFunction &func,
                    const DeviceFunctionLaunchParams &params,
                    llvm::ArrayRef<DeviceGraphNode> dependencies) override;

  using DeviceGraphBuilder::addCopyHostToDevice;
  ErrorOr<DeviceGraphNode>
  addCopyHostToDevice(void *dst, const void *src, size_t byteSize,
                      llvm::ArrayRef<DeviceGraphNode> dependencies) override;
  using DeviceGraphBuilder::addCopyDeviceToHost;
  ErrorOr<DeviceGraphNode>
  addCopyDeviceToHost(void *dst, const void *src, size_t byteSize,
                      llvm::ArrayRef<DeviceGraphNode> dependencies) override;
  using DeviceGraphBuilder::addCopyDeviceToDevice;
  ErrorOr<DeviceGraphNode>
  addCopyDeviceToDevice(DeviceBuffer &dst, DeviceBuffer &src,
                        size_t srcByteOffset, size_t srcByteSize,
                        llvm::ArrayRef<DeviceGraphNode> dependencies) override;
  ErrorOr<DeviceGraphNode>
  addSetMemory(void *dst, size_t byteSize, uint64_t val, size_t valSize,
               llvm::ArrayRef<DeviceGraphNode> dependencies) override;
  ErrorOr<DeviceGraphNode>
  addEmpty(llvm::ArrayRef<DeviceGraphNode> dependencies) override;

  ErrorOr<DeviceGraphRef> instantiate() override;

private:
  QAICDeviceContextRef ctx_;
  // One recorded batch per added operation, in insertion order.
  std::vector<QAICOpBatch> opBatches_;
};

} // namespace M::Driver

#endif // MLRT_LIB_DRIVER_DEVICECONTEXT_QAIC_QAICDEVICEGRAPHBUILDER_H
