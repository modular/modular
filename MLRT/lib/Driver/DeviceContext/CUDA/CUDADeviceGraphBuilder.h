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
// This file declares the CUDA device graph builder.
//
//===----------------------------------------------------------------------===//

#ifndef MLRT_LIB_DRIVER_DEVICECONTEXT_CUDA_CUDADEVICEGRAPHBUILDER_H
#define MLRT_LIB_DRIVER_DEVICECONTEXT_CUDA_CUDADEVICEGRAPHBUILDER_H

#include "CUDADeviceContext.h"
#include "MLRT/Driver/DeviceContext/DeviceGraphBuilder.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace M::Driver {

class CUDADeviceGraphBuilder;

using CUDADeviceGraphBuilderRef = RCRef<CUDADeviceGraphBuilder>;

/// CUDA implementation of DeviceGraphBuilder.
///
/// Wraps a CUgraph under construction. Use create() to allocate a new empty
/// graph; each addFunctionDirect() call appends one kernel node.
class CUDADeviceGraphBuilder : public DeviceGraphBuilder {
public:
  /// Construct a builder that takes ownership of an already-created \p graph.
  /// Prefer create() to allocate both together.
  CUDADeviceGraphBuilder(CUDADeviceContext &ctx, CUgraph graph,
                         DeviceGraphMemoryPoolRef pool = {});
  ~CUDADeviceGraphBuilder() override;

  /// Allocate a new empty CUgraph and return a builder for it.
  static ErrorOr<DeviceGraphBuilderRef>
  create(CUDADeviceContext &ctx, DeviceGraphMemoryPoolRef pool = {});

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

  bool supportsSMPartitions() const override;
  ErrorOr<SMPartitionSplit> splitSMs(uint32_t smCount) override;
  ErrorOrSuccess setPartition(SMPartitionRef partition) override;

  ErrorOr<DeviceGraphRef> instantiate() override;

  ErrorOr<DeviceStreamRef> recordingStream() override;
  ErrorOr<std::optional<DeviceGraphNode>> finalizeRecordingStream(
      llvm::ArrayRef<DeviceGraphNode> dependencies) override;

  CUgraph cudaGraph() const { return graph_; }

  /// Returns the raw CUgraphNode for a previously added node.
  CUgraphNode cudaNode(DeviceGraphNodeId id) const { return nodes_[id]; }

private:
  /// Resolves a user-provided dependency list into raw CUgraphNode handles.
  /// An empty `ArrayRef` produces no dependencies (graph root).
  ErrorOr<llvm::SmallVector<CUgraphNode>>
  resolveDeps(llvm::ArrayRef<DeviceGraphNode> deps) const;

  CUDADeviceContextRef ctx_;
  CUgraph graph_;
  llvm::SmallVector<CUgraphNode> nodes_;
  // Ids of the kernel nodes: only a kernel predecessor can release its
  // dependents early, through a programmatic edge.
  llvm::DenseSet<DeviceGraphNodeId> kernelNodes_;

  CUcontext nodeContext() const;

  // One capture stream per partition, because captured work runs in its
  // stream's context. Each stays armed for the builder's lifetime.
  struct RecordingStream {
    SMPartitionRef partition;
    DeviceStreamRef stream;
    CUstream raw = nullptr;
  };
  RecordingStream *currentRecordingStream();
  llvm::SmallVector<RecordingStream, 1> recordingStreams_;

  // Null means the whole device. The graph keeps every partition used alive.
  SMPartitionRef partition_;
  llvm::SmallVector<SMPartitionRef> partitions_;
};

} // namespace M::Driver

#endif // MLRT_LIB_DRIVER_DEVICECONTEXT_CUDA_CUDADEVICEGRAPHBUILDER_H
