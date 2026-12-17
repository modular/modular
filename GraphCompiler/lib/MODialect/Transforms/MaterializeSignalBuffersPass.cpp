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

#include "GraphCompiler/MODialect/MOOps.h"
#include "GraphCompiler/MODialect/Transforms/MOTransforms.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/SetVector.h"

using namespace M;
using namespace MO;

namespace M::MO {

#define GEN_PASS_DEF_MATERIALIZESIGNALBUFFERS
#include "GraphCompiler/MODialect/Transforms/MOTransforms.h.inc"

} // namespace M::MO

namespace {

// Size of one collective signal buffer; the collective kernels expect exactly
// this many bytes.
constexpr int64_t kSignalBufferNumBytes = 294387728;

// Returns the device of each signal buffer `op` needs, in operand order.
static FailureOr<SmallVector<DeviceRefAttr>>
getSignalBufferDevices(MOSignalBufferOpInterface op) {
  auto hasDevice = dyn_cast<MOHasDeviceInterface>(op.getOperation());
  if (!hasDevice)
    return op.emitError("must report the devices it executes on");

  SmallVector<DeviceRefAttr> devices = hasDevice.getExecutionDevices();
  if (devices.size() != op.getNumSignalBuffers())
    return op.emitError() << "executes on " << devices.size()
                          << " devices but needs " << op.getNumSignalBuffers()
                          << " signal buffers";
  if (llvm::is_contained(devices, DeviceRefAttr()))
    return op.emitError("must have a known device for every input");
  return devices;
}

struct MaterializeSignalBuffersPass
    : public M::MO::impl::MaterializeSignalBuffersBase<
          MaterializeSignalBuffersPass> {
  using MaterializeSignalBuffersBase::MaterializeSignalBuffersBase;

  void runOnOperation() override {
    GraphOp graph = getOperation();
    Block *body = graph.getBodyBlock();

    // Collect first: replacing an op while walking would invalidate the walk.
    SmallVector<MOSignalBufferOpInterface> collectives;
    Operation *userWired = nullptr;
    graph.walk([&](Operation *op) {
      if (auto collective = dyn_cast<MOSignalBufferOpInterface>(op))
        collectives.push_back(collective);
      else if (!userWired && op->hasTrait<MOTakesSignalBuffers>())
        userWired = op;
    });
    if (collectives.empty())
      return;

    // TODO(GEX-4622): Create the buffers in the entry graph and pass them
    // into subgraph calls. Buffers created in a subgraph would be allocated
    // on every call.
    if (graph.getIsSubgraph()) {
      collectives.front().emitError("collectives inside subgraphs are not "
                                    "supported yet");
      return signalPassFailure();
    }

    if (userWired) {
      userWired
              ->emitError("collectives that take their own signal buffers "
                          "can't be mixed with collectives that take only "
                          "tensors; migrate every collective in this graph "
                          "to the pure ops")
              .attachNote(collectives.front().getLoc())
          << "collective that takes only tensors";
      return signalPassFailure();
    }

    SmallVector<SmallVector<DeviceRefAttr>> devicesPerCollective;
    llvm::SetVector<DeviceRefAttr> allDevices;
    for (MOSignalBufferOpInterface collective : collectives) {
      // TODO(GEX-4625): Thread the chain into nested regions and yield it out,
      // so collectives inside mo.if and mo.while are ordered too.
      if (collective->getBlock() != body) {
        collective.emitError("collectives inside nested regions are not "
                             "supported yet");
        return signalPassFailure();
      }
      FailureOr<SmallVector<DeviceRefAttr>> devices =
          getSignalBufferDevices(collective);
      if (failed(devices))
        return signalPassFailure();
      allDevices.insert(devices->begin(), devices->end());
      devicesPerCollective.push_back(std::move(*devices));
    }

    MLIRContext *ctx = &getContext();
    SmallVector<Type> bufferTypes =
        llvm::map_to_vector(allDevices, [&](DeviceRefAttr device) -> Type {
          return BufferType::get(
              ShapeAttr::get({kSignalBufferNumBytes}, ShapeType::get(ctx)),
              DType::ui8, device);
        });

    IRRewriter rewriter(ctx);
    rewriter.setInsertionPointToStart(body);
    auto create =
        SignalBuffersCreateOp::create(rewriter, graph.getLoc(), bufferTypes);
    DenseMap<DeviceRefAttr, Value> bufferOnDevice;
    for (auto [device, buffer] :
         llvm::zip_equal(allDevices, create.getBuffers()))
      bufferOnDevice[device] = buffer;
    auto chain = cast<ChainValue>(
        ChainCreateOp::create(rewriter, graph.getLoc(), ValueRange{})
            .getResult());

    for (auto [collective, devices] :
         llvm::zip_equal(collectives, devicesPerCollective)) {
      SmallVector<Value> buffers =
          llvm::map_to_vector(devices, [&](DeviceRefAttr device) {
            return bufferOnDevice[device];
          });
      rewriter.setInsertionPoint(collective);
      Operation *replacement =
          collective.buildWithSignalBuffers(rewriter, buffers, chain);
      chain = *cast<MOMutableOpInterface>(replacement).getUniqueOutChain();
      rewriter.replaceOp(collective, replacement->getResults().drop_back());
    }
  }
};

} // namespace
