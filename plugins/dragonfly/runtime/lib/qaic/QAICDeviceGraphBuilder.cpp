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
// This file implements the QAIC (Dragonfly) device graph builder and device
// graph.
//
//===----------------------------------------------------------------------===//

#include "QAICDeviceGraphBuilder.h"

#include "MLRT/Driver/DeviceContext/ErrorMacros.h"

#include <algorithm>
#include <utility>

using namespace M;
using namespace M::Driver;

namespace {
void freeAllCommandBuffers(std::vector<QAICOpBatch> &&batches,
                           const QAICDeviceContext &ctx) {
  for (auto &batch : batches)
    ctx.freeRecordedCommandBuffers(batch);

  batches = {};
}
} // end namespace

// ===== QAICDeviceGraph ===== //

QAICDeviceGraph::QAICDeviceGraph(QAICDeviceContext &ctx,
                                 std::vector<QAICOpBatch> opBatches)
    : DeviceGraph(DeviceContextRef::copy(&ctx), DeviceStreamRef{}),
      ctx_(QAICDeviceContextRef::copy(&ctx)), opBatches_(std::move(opBatches)) {
}

QAICDeviceGraph::~QAICDeviceGraph() {
  freeAllCommandBuffers(std::move(opBatches_), *ctx_);
}

ErrorOrSuccess QAICDeviceGraph::instantiate() {
  // QAIC command buffers do not require a 'compile' step. They are executable
  // at QAICDeviceGraph construction time.
  return success();
}

ErrorOrSuccess QAICDeviceGraph::replay() const {
  // Resubmit each operation's batch in order WITHOUT freeing the command
  // buffers (the graph owns and reuses them). The functional stream's FIFO
  // ordering serializes the operations.
  for (const QAICOpBatch &batch : opBatches_) {
    // Empty nodes (see addEmpty) record no command buffers; skip them.
    if (batch.empty())
      continue;

    if (auto err = ctx_->submitRetainedBatch(batch))
      return err.takeError();
  }

  if (auto err = ctx_->synchronize())
    return err.takeError();
  return success();
}

// ===== QAICDeviceGraphBuilder ===== //

QAICDeviceGraphBuilder::QAICDeviceGraphBuilder(QAICDeviceContext &ctx,
                                               DeviceGraphMemoryPoolRef pool)
    : DeviceGraphBuilder(DeviceContextRef::copy(&ctx), std::move(pool)),
      ctx_(QAICDeviceContextRef::copy(&ctx)) {}

QAICDeviceGraphBuilder::~QAICDeviceGraphBuilder() {
  freeAllCommandBuffers(std::move(opBatches_), *ctx_);
}

ErrorOr<DeviceGraphBuilderRef>
QAICDeviceGraphBuilder::create(QAICDeviceContext &ctx,
                               DeviceGraphMemoryPoolRef pool) {
  // Initialize the JIT device/stream up front so later failures are about
  // recording, not lazy init.
  if (auto err = ctx.getJitDevice())
    return err.takeError();
  return QAICDeviceGraphBuilderRef::create(ctx, std::move(pool));
}

DeviceContext &QAICDeviceGraphBuilder::context() const { return *ctx_; }

std::optional<DeviceGraphNode> QAICDeviceGraphBuilder::lastNode() const {
  if (opBatches_.empty())
    return std::nullopt;
  return DeviceGraphNode{static_cast<DeviceGraphNodeId>(opBatches_.size() - 1)};
}

ErrorOr<DeviceGraphNode>
QAICDeviceGraphBuilder::addFunctionDirect(const DeviceFunction &,
                                          const DeviceFunctionLaunchParams &,
                                          llvm::ArrayRef<DeviceGraphNode>) {
  return Error("QAICDeviceGraphBuilder::addFunctionDirect: the legacy launch "
               "path is not supported");
}

ErrorOr<DeviceGraphNode>
QAICDeviceGraphBuilder::addCopyHostToDevice(void *, const void *, size_t,
                                            llvm::ArrayRef<DeviceGraphNode>) {
  return Error("QAICDeviceGraphBuilder: host-to-device copy nodes are not "
               "supported in the QAIC graph first pass; stage inputs with an "
               "eager enqueue_copy before replay()");
}

ErrorOr<DeviceGraphNode>
QAICDeviceGraphBuilder::addCopyDeviceToHost(void *, const void *, size_t,
                                            llvm::ArrayRef<DeviceGraphNode>) {
  return Error("QAICDeviceGraphBuilder: device-to-host copy nodes are not "
               "supported in the QAIC graph first pass; read outputs with an "
               "eager enqueue_copy after replay()");
}

ErrorOr<DeviceGraphNode>
QAICDeviceGraphBuilder::addCopyDeviceToDevice(DeviceBuffer &, DeviceBuffer &,
                                              size_t, size_t,
                                              llvm::ArrayRef<DeviceGraphNode>) {
  return Error("QAICDeviceGraphBuilder: device-to-device copy nodes are not "
               "supported in the QAIC graph first pass");
}

ErrorOr<DeviceGraphNode>
QAICDeviceGraphBuilder::addSetMemory(void *, size_t, uint64_t, size_t,
                                     llvm::ArrayRef<DeviceGraphNode>) {
  return Error("QAICDeviceGraphBuilder: memset nodes are not supported in the "
               "QAIC graph first pass");
}

ErrorOr<DeviceGraphNode>
QAICDeviceGraphBuilder::addEmpty(llvm::ArrayRef<DeviceGraphNode> /*deps*/) {
  // `addEmpty` exists to satisfy the DeviceGraphBuilder APIs.
  // The current device graph implementation produces one command buffer
  // per-operation. Command buffer execution is serialized onto a single
  // execution stream. Any existing node ID is therefore legal to return.
  if (opBatches_.empty())
    opBatches_.push_back(QAICOpBatch{});

  DeviceGraphNodeId id = static_cast<DeviceGraphNodeId>(opBatches_.size() - 1);
  return DeviceGraphNode{id};
}

ErrorOr<DeviceGraphRef> QAICDeviceGraphBuilder::instantiate() {
  if (opBatches_.empty())
    return Error("QAICDeviceGraphBuilder::instantiate: no operations recorded");

  auto graph = QAICDeviceGraphRef::create(*ctx_, std::move(opBatches_));
  opBatches_ = {};

  if (auto err = graph->instantiate())
    return err.takeError();

  graph->setInputs(takeInputs());
  graph->setOutputs(takeOutputs());
  graph->setStableAssignments(takeStableAssignments());
  graph->setMemoryPool(takeMemoryPool());
  return DeviceGraphRef(std::move(graph));
}
