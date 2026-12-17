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
// See shim.h for the role of this file.
//
//===----------------------------------------------------------------------===//

#include "shim.h"

// Internal MAX/MLRT C++ headers. Permitted only in this file.
#include "AsyncRT/Runtime/Algorithms.h"
#include "AsyncRT/Runtime/AnyAsyncValueRef.h"
#include "AsyncRT/Runtime/CPUDevice.h"
#include "GraphCompiler/Driver/Device/DeviceExecution.h"
#include "GraphCompiler/Support/QuantSpec.h"
#include "MLRT/Driver/DeviceContext/DeviceContext.h"
#include "Support/ML/TensorSpec.h"
#include "Support/Profiling/Ranges.h"
#include "max/c/tensor.h"
#include "max/max_license/API/c/EngineContext.h"
#include "max/max_license/API/c/ModelExecution.h"
#include "max/max_license/API/c/detail/types.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

// Every dtype a MAX tensor can carry, mirroring the C API's own mapping
// (`M::Detail::mapDType`): the integers, bool, and every float type MAX
// declares (float8 variants, f16, bf16, ...). Anything else maps to
// `DType::invalid`, which callers refuse (`dtypeKnown`) before building a
// spec: an invalid spec's byte size asserts.
M::DType toInternalDtype(M_Dtype d) {
  switch (d) {
  case M_INT8:
    return M::DType::si8;
  case M_INT16:
    return M::DType::si16;
  case M_INT32:
    return M::DType::si32;
  case M_INT64:
    return M::DType::si64;
  case M_UINT8:
    return M::DType::ui8;
  case M_UINT16:
    return M::DType::ui16;
  case M_UINT32:
    return M::DType::ui32;
  case M_UINT64:
    return M::DType::ui64;
  case M_BOOL:
    return M::DType::kBool;

#define DECLARE_FLOAT(SHORT_NAME, LONG_NAME, M_TYPE, ...)                      \
  case M_TYPE:                                                                 \
    return M::DType::SHORT_NAME;

#include "Support/ML/FloatTypes.def"
#undef DECLARE_FLOAT

  default:
    return M::DType::invalid;
  }
}

bool dtypeKnown(M_Dtype d) { return !toInternalDtype(d).isInvalid(); }

// The inverse of `toInternalDtype`, over every type the C API names; mirrors
// `M::Detail::mapDType`, which libmax does not export.
M_Dtype toCApiDtype(M::DType d) {
  switch (d.getValue()) {
  case M::DType::si8:
    return M_INT8;
  case M::DType::si16:
    return M_INT16;
  case M::DType::si32:
    return M_INT32;
  case M::DType::si64:
    return M_INT64;
  case M::DType::ui8:
    return M_UINT8;
  case M::DType::ui16:
    return M_UINT16;
  case M::DType::ui32:
    return M_UINT32;
  case M::DType::ui64:
    return M_UINT64;
  case M::DType::kBool:
    return M_BOOL;
#define DECLARE_FLOAT(SHORT_NAME, LONG_NAME, M_TYPE, ...)                      \
  case M::DType::SHORT_NAME:                                                   \
    return M_TYPE;
#include "Support/ML/FloatTypes.def"
#undef DECLARE_FLOAT
  default:
    return M_UNKNOWN;
  }
}

M::TensorSpec makeSpec(const int64_t *shape, size_t shape_len, M_Dtype dtype) {
  llvm::ArrayRef<int64_t> shapeRef(shape, shape_len);
  return M::TensorSpec(shapeRef, toInternalDtype(dtype));
}

// Finds the submodel of an awaited `CompiledModels` value whose exported
// graph name equals `name`. Shared by `m_ext_model_named_spec_input_info`
// and `m_ext_init_named_model` — both need to reach a non-zero-indexed
// submodel of a multi-submodel compiled artifact by name rather than by
// position (submodel export order is a Python graph-build artifact, not a
// stable ABI).
template <typename AwaitedCompiledModels>
const M::Model *findModelByName(AwaitedCompiledModels &compiled,
                                llvm::StringRef name) {
  for (size_t i = 0, e = compiled->getNumModels(); i != e; ++i) {
    const M::Model *candidate = compiled->getModel(i);
    if (candidate && candidate->getName() == name)
      return candidate;
  }
  return nullptr;
}

} // namespace

M_AsyncTensor *m_ext_device_alloc_tensor(const M_Device *device,
                                         const int64_t *shape, size_t shape_len,
                                         M_Dtype dtype) {
  if (!device || !device->context)
    return nullptr;
  if (!shape && shape_len > 0)
    return nullptr;
  if (!dtypeKnown(dtype))
    return nullptr;
  auto spec = makeSpec(shape, shape_len, dtype);
  auto bufferOr =
      M::GraphCompiler::Driver::allocateDeviceBuffer(device->context, spec);
  if (bufferOr.isError())
    return nullptr;
  return new M_AsyncTensor{std::make_shared<M_TensorStorage>(
      M_TensorStorage{bufferOr.takeValue(), spec, device->spec})};
}

M_AsyncTensor *m_ext_tensor_create_view(const M_AsyncTensor *src,
                                        const int64_t *new_shape,
                                        size_t shape_len, M_Dtype dtype) {
  if (!src || !src->storage)
    return nullptr;
  if (!new_shape && shape_len > 0)
    return nullptr;
  if (!dtypeKnown(dtype))
    return nullptr;
  auto spec = makeSpec(new_shape, shape_len, dtype);
  // A whole-buffer sub-buffer reinterpreted under `spec`, which is what
  // DeviceMemory::createView produced.
  auto viewOrErr =
      src->storage->buffer->createSubBuffer(0, spec.getSizeInBytes());
  if (viewOrErr.isError())
    return nullptr;
  return new M_AsyncTensor{std::make_shared<M_TensorStorage>(
      M_TensorStorage{viewOrErr.takeValue(), spec, src->storage->device})};
}

namespace {
// The byte size of a `dtype` tensor of `shape`, or nothing when a dim is
// negative or the element count or byte size overflows `size_t`. `TensorSpec`
// multiplies the dims unchecked (and asserts on a byte-size overflow), so a
// wrapped product would otherwise slip past a range check or abort.
std::optional<size_t> viewByteSize(const int64_t *shape, size_t shape_len,
                                   M::DType dtype) {
  size_t elements = 1;
  for (size_t i = 0; i < shape_len; ++i) {
    if (shape[i] < 0)
      return std::nullopt;
    if (__builtin_mul_overflow(elements, static_cast<size_t>(shape[i]),
                               &elements))
      return std::nullopt;
  }
  auto bytesOr = dtype.getSizeInBytesChecked(elements);
  if (llvm::failed(bytesOr))
    return std::nullopt;
  return *bytesOr;
}
} // namespace

M_AsyncTensor *m_ext_tensor_create_view_at(const M_AsyncTensor *src,
                                           size_t byte_offset,
                                           const int64_t *new_shape,
                                           size_t shape_len, M_Dtype dtype) {
  if (!src || !src->storage)
    return nullptr;
  if (!new_shape && shape_len > 0)
    return nullptr;
  const M::Driver::DeviceBufferRef &buffer = src->storage->buffer;
  if (!buffer)
    return nullptr;
  if (!dtypeKnown(dtype))
    return nullptr;
  std::optional<size_t> bytes =
      viewByteSize(new_shape, shape_len, toInternalDtype(dtype));
  if (!bytes)
    return nullptr;
  size_t viewBytes = *bytes;
  auto spec = makeSpec(new_shape, shape_len, dtype);
  // Bounds-check here rather than trusting createSubBuffer: a view that
  // silently reached past the buffer would alias whatever sits after it
  // (another leaf's pages in the shared arena).
  if (byte_offset > buffer->byteSize() ||
      viewBytes > buffer->byteSize() - byte_offset)
    return nullptr;
  auto viewOrErr = buffer->createSubBuffer(byte_offset, viewBytes);
  if (viewOrErr.isError())
    return nullptr;
  return new M_AsyncTensor{std::make_shared<M_TensorStorage>(
      M_TensorStorage{viewOrErr.takeValue(), spec, src->storage->device})};
}

int m_ext_tensor_copy_from_host_range_side_stream(const M_AsyncTensor *tensor,
                                                  size_t byte_offset,
                                                  const void *src_data,
                                                  size_t byte_len) {
  if (!tensor || !tensor->storage || !src_data)
    return 1;
  if (byte_len == 0)
    return 0;
  const M::Driver::DeviceBufferRef &buffer = tensor->storage->buffer;
  if (!buffer)
    return 1;
  if (byte_offset > buffer->byteSize() ||
      byte_len > buffer->byteSize() - byte_offset)
    return 1;
  auto subOrErr = buffer->createSubBuffer(byte_offset, byte_len);
  if (subOrErr.isError())
    return 1;
  M::Driver::DeviceBuffer &sub = **subOrErr;
  M::Driver::DeviceContext &ctx = sub.context();
  // A new non-blocking stream of the buffer's device, owned by the context's
  // stream pool; the view whose current stream it is runs the copy.
  auto streamOrErr = ctx.createStream();
  if (streamOrErr.isError())
    return 1;
  M::Driver::DeviceStreamRef stream = streamOrErr.takeValue();
  auto viewOrErr = ctx.selectStream(ctx.numStreams() - 1);
  if (viewOrErr.isError())
    return 1;
  M::Driver::DeviceContextRef view = viewOrErr.takeValue();
  if (view->enqueueCopyToDevice(sub, src_data).isError())
    return 1;
  return stream->synchronize().isError() ? 1 : 0;
}

void m_ext_map_init_input_slots(M_AsyncTensorMap *map, size_t num_slots) {
  if (!map)
    return;
  for (size_t i = 0; i < num_slots; ++i)
    map->indices["input" + std::to_string(i)] = i;
  map->tensors.resize(num_slots);
}

void m_ext_map_wire_slot(M_AsyncTensorMap *map, size_t slot_idx,
                         const M_AsyncTensor *src) {
  if (!map || !src || slot_idx >= map->tensors.size())
    return;
  map->tensors[slot_idx] = src->storage;
}

int m_ext_map_wire_scalar_borrowed(M_AsyncTensorMap *map, size_t slot_idx,
                                   const M_Device *cpu_device, void *ptr,
                                   const int64_t *shape, size_t shape_len,
                                   M_Dtype dtype) {
  if (!map || !cpu_device || !cpu_device->context || !ptr)
    return 1;
  if (slot_idx >= map->tensors.size())
    return 1;
  if (!shape && shape_len > 0)
    return 1;
  if (!dtypeKnown(dtype))
    return 1;
  auto spec = makeSpec(shape, shape_len, dtype);
  // Borrowed: ownership stays with the caller, so the destructor is a no-op.
  M::Driver::DeviceBufferRef buffer = M::GraphCompiler::Driver::borrowBuffer(
      cpu_device->context, ptr, spec.getSizeInBytes());
  if (!buffer)
    return 2;
  map->tensors[slot_idx] = std::make_shared<M_TensorStorage>(
      M_TensorStorage{std::move(buffer), spec, cpu_device->spec});
  return 0;
}

M_AsyncTensor **m_ext_map_to_raw_input_array(const M_AsyncTensorMap *map,
                                             size_t *out_count) {
  if (!map || !out_count)
    return nullptr;
  size_t n = map->tensors.size();
  *out_count = n;
  if (n == 0)
    return nullptr;
  auto **array =
      static_cast<M_AsyncTensor **>(std::malloc(n * sizeof(M_AsyncTensor *)));
  if (!array)
    return nullptr;
  for (size_t i = 0; i < n; ++i) {
    array[i] = new M_AsyncTensor{map->tensors[i]};
  }
  return array;
}

void m_ext_free_raw_input_array(M_AsyncTensor **array, size_t count) {
  if (!array)
    return;
  for (size_t i = 0; i < count; ++i) {
    if (array[i])
      delete array[i];
  }
  std::free(array);
}

void m_ext_map_populate_capture_outputs(M_AsyncTensorMap *map,
                                        M_AsyncTensor **raw_tensors,
                                        size_t count) {
  if (!raw_tensors)
    return;
  if (!map) {
    m_ext_free_raw_input_array(raw_tensors, count);
    return;
  }

  llvm::SmallDenseMap<M_TensorStorage *, std::shared_ptr<M_TensorStorage>, 8>
      storageCache;
  for (size_t i = 0; i < count; ++i) {
    map->indices["output" + std::to_string(i)] = i;
    const auto *tensor = raw_tensors[i];
    if (!tensor || !tensor->storage || !tensor->storage->buffer) {
      map->tensors.push_back(nullptr);
      continue;
    }
    const auto &storage = tensor->storage;
    auto [it, inserted] = storageCache.try_emplace(storage.get(), nullptr);
    if (inserted) {
      const auto &buffer = storage->buffer;
      auto &ctx = buffer->context();
      // Match MAX's createBorrowedStorage: warmup outputs must not keep
      // allocator-owned memory live across every captured shape.
      auto borrowed =
          buffer->isHost()
              ? ctx.createHostBufferOwning(buffer->ptr(), buffer->byteSize(),
                                           /*owning=*/false)
              : ctx.createBufferOwning(buffer->ptr(), buffer->byteSize(),
                                       /*owning=*/false);
      it->second = std::make_shared<M_TensorStorage>(
          M_TensorStorage{std::move(borrowed), storage->spec, storage->device});
    }
    map->tensors.push_back(it->second);
  }
  m_ext_free_raw_input_array(raw_tensors, count);
}

// ===== Async (non-blocking) execution =====
//
// Splits the monolithic synchronous `M_executeModelSync` (model.cpp) into its
// two natural halves so a forward pass can be launched without blocking and
// awaited later — the dispatch-before-commit primitive overlap needs. `launch`
// = await-model + marshal-inputs + `ExecutableModel::execute` (non-blocking).
// `await` = `extractDriverResults` (await + marshal to DeviceMemory) + wrap as
// an output map, reusing the same internal routines `M_executeModelSync` calls.

namespace {
// Why this thread's most recent launch below returned nullptr rather than a
// handle (see shim.h). Thread-local so a launch on another thread cannot
// overwrite the reason before the launching thread reads it. `snprintf` cuts a
// message longer than the buffer off, with no marker.
thread_local char lastLaunchError[2048] = {};

// Records `message` as this thread's refusal reason and yields the nullptr that
// refusal returns, so a refusal cannot report one without the other.
MExtAsyncExec *refuseLaunch(const std::string &message) {
  std::snprintf(lastLaunchError, sizeof(lastLaunchError), "%s",
                message.c_str());
  return nullptr;
}
} // namespace

struct MExtAsyncExec {
  llvm::SmallVector<M::AsyncRT::AnyAsyncValueRef> results;
  M::AsyncExecutableModel model;
};

namespace {
// Makes every input in `inputs` wait for `chain`: each becomes an indirect
// value that resolves to the input once `chain` is ready, or to `chain`'s
// error. The model's execution then dispatches its first kernel only once the
// execution `chain` closes has dispatched its last, with no host wait between.
void gateBehind(const M::AsyncRT::AnyAsyncValueRef &chain,
                llvm::SmallVectorImpl<M::AsyncRT::AnyAsyncValueRef> &inputs) {
  // A chain already ready has nothing to wait for; one already failed still
  // gates, so its error fails this execution (the callback runs at once).
  if (chain.isValueAvailable() && !chain.isError())
    return;
  llvm::SmallVector<M::AsyncRT::AnyAsyncValueRef> gates;
  llvm::SmallVector<M::AsyncRT::AnyAsyncValueRef> ready;
  gates.reserve(inputs.size());
  ready.reserve(inputs.size());
  for (auto &input : inputs) {
    auto gate =
        M::AsyncRT::AnyAsyncValueRef::createIndirect(chain.getCPUDevice());
    gates.push_back(gate.copy());
    ready.push_back(std::move(input));
    input = std::move(gate);
  }
  chain.andThenSync([chain = chain.copy(), gates = std::move(gates),
                     ready = std::move(ready)]() mutable {
    for (size_t i = 0; i < gates.size(); ++i)
      std::move(gates[i]).resolveIndirect(
          chain.isError() ? chain.copy() : std::move(ready[i]));
  });
}
} // namespace

MExtAsyncExec *m_ext_execute_model_async(const M_RuntimeContext *context,
                                         M_AsyncModel *model,
                                         M_AsyncTensorMap *inputs,
                                         MExtAsyncExec *after) {
  // Owned from here, so every return below frees it.
  std::unique_ptr<MExtAsyncExec> behind(after);
  // A launch that succeeds leaves no reason to report, so clear first: a
  // refusal path that forgets to record one then reports empty rather than the
  // previous launch's reason.
  lastLaunchError[0] = '\0';
  if (!context || !model || !inputs)
    return refuseLaunch("null context, model or input map");
  const M::Engine::Context &runtimeContext = context->context;
  auto &modelOrError = model->modelOrError;
  M::AsyncRT::await(modelOrError);
  if (modelOrError.isError())
    return refuseLaunch(std::string("the model is in an error state: ") +
                        modelOrError.getDiagnostic().getMessage().get());
  auto &executableModel = modelOrError.get();
  if (!executableModel)
    return refuseLaunch("the executable model is not ready");
  auto *m = executableModel->getModel();
  auto inputNames = m->getInputNames();

  // Marshal inputs in MEF input order (mirrors model.cpp:154-194).
  llvm::SmallVector<M::AsyncRT::AnyAsyncValueRef> inputValues;
  inputValues.reserve(inputNames.size());
  for (const auto &inputName : inputNames) {
    auto entry = inputs->indices.find(inputName);
    if (entry == inputs->indices.end())
      return refuseLaunch("Required input named '" + inputName +
                          "' not provided.");
    auto index = entry->second;
    if (index >= inputs->tensors.size())
      return refuseLaunch("input '" + inputName + "' indexes past the map");
    auto storage = inputs->tensors[index];
    if (!storage)
      return refuseLaunch("Input named '" + inputName +
                          "' has no backing storage.");
    auto inputSpec = m->getInputSpecByName(inputName);
    if (inputSpec.isError())
      return refuseLaunch("input '" + inputName + "' has no declared spec");
    if (auto validation = M::GraphCompiler::Driver::validateInputSpec(
            storage->spec, *inputSpec);
        validation.isError())
      return refuseLaunch("input '" + inputName +
                          "': " + validation.takeError().get());
    if (storage->device->ref != m->getInputDevices()[index])
      return refuseLaunch("input '" + inputName + "' on incorrect device");
    inputValues.push_back(M::GraphCompiler::Driver::prepareInput(
        runtimeContext.getCPUDevice(), storage->buffer, storage->spec));
  }

  // `after`'s chain (its results[0]) closes its execution's last dispatch.
  if (behind && !behind->results.empty())
    gateBehind(behind->results[0], inputValues);

  // Dispatch without awaiting (ExecutableModel::execute "does not await").
  auto results = executableModel->execute(inputValues);
  return new MExtAsyncExec{std::move(results), modelOrError.copy()};
}

const char *m_ext_last_launch_error() { return lastLaunchError; }

M_AsyncTensorMap *m_ext_await_async_results(const M_RuntimeContext *context,
                                            MExtAsyncExec *handle) {
  if (!context || !handle)
    return nullptr;
  const M::Engine::Context &ctx = context->context;

  // Await + marshal results to DeviceMemory (the blocking half). The context is
  // supplied by the live caller, not stored in the handle, so it cannot dangle.
  auto execResultsOr = M::GraphCompiler::Driver::extractDriverResults(
      ctx, handle->model.copy(), handle->results);
  if (execResultsOr.isError()) {
    std::string msg = execResultsOr.takeError().get();
    fprintf(stderr, "SHIM await: extractDriverResults error: %s\n",
            msg.c_str());
    delete handle;
    return nullptr;
  }
  auto execResults = execResultsOr.takeValue();

  // Output names from the (now-awaited) model, before we free the handle.
  auto &model = handle->model.get();
  auto outputNames = model->getModel()->getOutputNames();

  // Wrap results in shared storage, uniquing aliased outputs (mirrors
  // model.cpp's M_executeModelSync).
  llvm::SmallVector<std::shared_ptr<M_TensorStorage>> outputTensors;
  outputTensors.reserve(execResults.size());
  llvm::SmallDenseMap<M::Driver::DeviceBuffer *,
                      std::shared_ptr<M_TensorStorage>, 8>
      storageCache;
  for (const auto &result : execResults) {
    auto [it, inserted] =
        storageCache.try_emplace(result.buffer.getPointer(), nullptr);
    if (inserted)
      it->second = std::make_shared<M_TensorStorage>(
          M_TensorStorage{result.buffer, result.spec, result.device});
    outputTensors.push_back(it->second);
  }

  llvm::StringMap<size_t> indices;
  for (const auto &entry : llvm::enumerate(outputNames))
    indices[entry.value()] = entry.index();

  delete handle;
  return new M_AsyncTensorMap{std::move(outputTensors), std::move(indices),
                              &ctx};
}

void m_ext_async_exec_free(MExtAsyncExec *handle) { delete handle; }

// Non-consuming chain: `prev` is BORROWED (not freed), also on failure, so the
// caller keeps ownership and can await it later. The chained input is
// refcount-copied, so `prev`'s output survives independently. This is the
// overlap dual-consumer keystone: the previous step's sampler output feeds BOTH
// the next step's realize (this chain) AND the current step's retire await.
MExtAsyncExec *m_ext_execute_chained_async_keep(const M_RuntimeContext *context,
                                                MExtAsyncExec *prev,
                                                M_AsyncModel *model,
                                                M_AsyncTensorMap *inputs,
                                                const char *prev_output_name,
                                                const char *input_name) {
  // A launch that succeeds leaves no reason to report; see
  // `m_ext_execute_model_async`.
  lastLaunchError[0] = '\0';
  // Every refusal records its reason (see shim.h) as well as naming the
  // chain's two ends on stderr.
  auto fail = [&](const std::string &why) -> MExtAsyncExec * {
    refuseLaunch(why);
    fprintf(stderr,
            "SHIM m_ext_execute_chained_async_keep fail: %s (out=%s in=%s)\n",
            why.c_str(), prev_output_name ? prev_output_name : "?",
            input_name ? input_name : "?");
    return nullptr;
  };
  if (!context || !prev || !model || !inputs || !prev_output_name ||
      !input_name)
    return fail("null args");
  const M::Engine::Context &runtimeContext = context->context;

  // Locate the forward's logits among its in-flight results. results[0] is the
  // chain; output i is results[i + 1] in `prev` output-name order.
  M::AsyncRT::await(prev->model);
  if (prev->model.isError())
    return fail("forward await error");
  auto &fwdExec = prev->model.get();
  if (!fwdExec)
    return fail("forward exec null");
  auto fwdOutputNames = fwdExec->getModel()->getOutputNames();
  size_t logitsResultIdx = SIZE_MAX;
  for (size_t i = 0; i < fwdOutputNames.size(); ++i) {
    if (fwdOutputNames[i] == prev_output_name) {
      logitsResultIdx = i + 1;
      break;
    }
  }
  if (logitsResultIdx == SIZE_MAX || logitsResultIdx >= prev->results.size())
    return fail("logits output name not found in forward results");

  // The sampler model.
  auto &samplerOrError = model->modelOrError;
  M::AsyncRT::await(samplerOrError);
  if (samplerOrError.isError())
    return fail("sampler model await error");
  auto &samplerExec = samplerOrError.get();
  if (!samplerExec)
    return fail("sampler exec null");
  auto *sm = samplerExec->getModel();
  auto samplerInputNames = sm->getInputNames();

  // Build the sampler input list in MEF input order: the logits slot is the
  // `prev`'s un-awaited result (refcount-copied so it outlives `prev`'s
  // free); every other slot is marshaled from the device input map.
  llvm::SmallVector<M::AsyncRT::AnyAsyncValueRef> samplerInputs;
  samplerInputs.reserve(samplerInputNames.size());
  bool logitsWired = false;
  for (const auto &inputName : samplerInputNames) {
    if (inputName == input_name) {
      samplerInputs.push_back(prev->results[logitsResultIdx].copy());
      logitsWired = true;
      continue;
    }
    auto entry = inputs->indices.find(inputName);
    if (entry == inputs->indices.end())
      return fail("Required input named '" + inputName + "' not provided.");
    auto index = entry->second;
    if (index >= inputs->tensors.size())
      return fail("input '" + inputName + "' indexes past the map");
    auto storage = inputs->tensors[index];
    if (!storage)
      return fail("Input named '" + inputName + "' has no backing storage.");
    auto inputSpec = sm->getInputSpecByName(inputName);
    if (inputSpec.isError())
      return fail("input '" + inputName + "' has no declared spec");
    if (auto validation = M::GraphCompiler::Driver::validateInputSpec(
            storage->spec, *inputSpec);
        validation.isError())
      return fail("input '" + inputName + "': " + validation.takeError().get());
    if (storage->device->ref != sm->getInputDevices()[index])
      return fail("input '" + inputName + "' on incorrect device");
    samplerInputs.push_back(M::GraphCompiler::Driver::prepareInput(
        runtimeContext.getCPUDevice(), storage->buffer, storage->spec));
  }
  // Fail loud if the logits input name never matched a sampler input — feeding
  // the sampler stale/placeholder logits would silently corrupt sampling.
  if (!logitsWired)
    return fail("chained output->input name never matched");

  // Enqueue the sampler without awaiting; its output chains off `prev`.
  auto samplerResults = samplerExec->execute(samplerInputs);
  auto *out =
      new MExtAsyncExec{std::move(samplerResults), samplerOrError.copy()};
  return out;
}

// Multi-input chained exec (spec-overlap keystone, DISTINF-134 / eng-p39.7).
// Threads `num_threads` prior in-flight outputs into `model`'s inputs: thread t
// feeds `priors[t]`'s un-awaited output named `prior_output_names[t]` into
// `model`'s `input_names[t]` slot; every other model input is marshaled from
// the device `inputs` map. Enqueues `model.execute()` async (no host wait) and
// CONSUMES every distinct prior (a prior may feed >1 slot; freed exactly once).
// This is the spec-forward feed: plain decode threads ONE device input (the
// token); the fused spec graph needs THREE (realized tokens + drafts +
// cache_lengths), produced by the realize helper graphs chained off the
// previous spec step. Returns nullptr (freeing all distinct priors) on null
// inputs, an unready model, an unknown output/input name, or a missing input.
MExtAsyncExec *m_ext_execute_chained_async_multi(
    const M_RuntimeContext *context, M_AsyncModel *model,
    M_AsyncTensorMap *inputs, MExtAsyncExec *const *priors,
    const char *const *prior_output_names, const char *const *input_names,
    size_t num_threads) {
  // Distinct priors (one prior may feed multiple slots) — freed exactly once.
  llvm::SmallVector<MExtAsyncExec *, 4> distinctPriors;
  if (priors) {
    for (size_t t = 0; t < num_threads; ++t) {
      if (!priors[t])
        continue;
      bool seen = false;
      for (auto *p : distinctPriors)
        if (p == priors[t]) {
          seen = true;
          break;
        }
      if (!seen)
        distinctPriors.push_back(priors[t]);
    }
  }
  lastLaunchError[0] = '\0';
  auto fail = [&](const std::string &why) -> MExtAsyncExec * {
    refuseLaunch(why);
    for (auto *p : distinctPriors)
      delete p;
    return nullptr;
  };
  if (!context || !model || !inputs || !priors || !prior_output_names ||
      !input_names)
    return fail("null context, model, inputs, priors or names");
  const M::Engine::Context &runtimeContext = context->context;

  // Resolve each thread's device value: priors[t]'s un-awaited output named
  // prior_output_names[t] (results[idx+1], output i is results[i+1]) keyed by
  // the target input slot name. Refcount-copied so it outlives the prior frees.
  llvm::StringMap<M::AsyncRT::AnyAsyncValueRef> threaded;
  for (size_t t = 0; t < num_threads; ++t) {
    if (!priors[t] || !prior_output_names[t] || !input_names[t])
      return fail("thread " + std::to_string(t) +
                  ": null prior, output name or input name");
    M::AsyncRT::await(priors[t]->model);
    if (priors[t]->model.isError())
      return fail("thread " + std::to_string(t) + ": prior model await error");
    auto &pexec = priors[t]->model.get();
    if (!pexec)
      return fail("thread " + std::to_string(t) +
                  ": prior executable model is not ready");
    auto pOutNames = pexec->getModel()->getOutputNames();
    size_t idx = SIZE_MAX;
    for (size_t i = 0; i < pOutNames.size(); ++i)
      if (pOutNames[i] == prior_output_names[t]) {
        idx = i + 1;
        break;
      }
    if (idx == SIZE_MAX || idx >= priors[t]->results.size())
      return fail("thread " + std::to_string(t) + ": no prior output named '" +
                  prior_output_names[t] + "'");
    threaded[input_names[t]] = priors[t]->results[idx].copy();
  }

  // The target model.
  auto &modelOrError = model->modelOrError;
  M::AsyncRT::await(modelOrError);
  if (modelOrError.isError())
    return fail(std::string("the model is in an error state: ") +
                modelOrError.getDiagnostic().getMessage().get());
  auto &exec = modelOrError.get();
  if (!exec)
    return fail("the executable model is not ready");
  auto *m = exec->getModel();
  auto modelInputNames = m->getInputNames();

  // Build inputs in MEF order: threaded slots from priors, rest from the map.
  llvm::SmallVector<M::AsyncRT::AnyAsyncValueRef> modelInputs;
  modelInputs.reserve(modelInputNames.size());
  size_t wired = 0;
  for (const auto &inputName : modelInputNames) {
    auto th = threaded.find(inputName);
    if (th != threaded.end()) {
      modelInputs.push_back(th->second.copy());
      ++wired;
      continue;
    }
    auto entry = inputs->indices.find(inputName);
    if (entry == inputs->indices.end())
      return fail("Required input named '" + inputName + "' not provided.");
    auto index = entry->second;
    if (index >= inputs->tensors.size())
      return fail("input '" + inputName + "' indexes past the map");
    auto storage = inputs->tensors[index];
    if (!storage)
      return fail("Input named '" + inputName + "' has no backing storage.");
    auto inputSpec = m->getInputSpecByName(inputName);
    if (inputSpec.isError())
      return fail("input '" + inputName + "' has no declared spec");
    if (auto validation = M::GraphCompiler::Driver::validateInputSpec(
            storage->spec, *inputSpec);
        validation.isError())
      return fail("input '" + inputName + "': " + validation.takeError().get());
    if (storage->device->ref != m->getInputDevices()[index])
      return fail("input '" + inputName + "' on incorrect device");
    modelInputs.push_back(M::GraphCompiler::Driver::prepareInput(
        runtimeContext.getCPUDevice(), storage->buffer, storage->spec));
  }
  // Fail loud if any threaded input never matched a model input slot — feeding
  // the spec forward a stale placeholder would silently corrupt output.
  if (wired != threaded.size()) {
    for (const auto &threadedInput : threaded) {
      bool feedsSlot = false;
      for (const auto &modelInput : modelInputNames)
        if (modelInput == threadedInput.first()) {
          feedsSlot = true;
          break;
        }
      if (!feedsSlot)
        return fail("input '" + threadedInput.first().str() +
                    "' has no model input slot to feed");
    }
    return fail("a chained input never matched a model input slot");
  }

  auto results = exec->execute(modelInputs);
  auto *out = new MExtAsyncExec{std::move(results), modelOrError.copy()};
  for (auto *p : distinctPriors)
    delete p;
  return out;
}

// ===== Device compute stream =====

uint64_t m_ext_device_stream_handle(const M_Device *device) {
  if (!device || !device->context)
    return 0;
  const M::Driver::DeviceContextRef &ctx = device->context;
  if (!ctx)
    return 0;
  // Callers treat non-zero as a CUstream / hipStream_t.
  M::Driver::Device::API api = ctx->device().api();
  if (api != M::Driver::Device::cudaAPI && api != M::Driver::Device::hipAPI)
    return 0;
  auto streamOrErr = ctx->stream();
  if (streamOrErr.isError())
    return 0;
  return reinterpret_cast<uint64_t>((*streamOrErr)->ptr());
}

// ===== Peer-to-peer access =====

// ===== Model input introspection =====
//
// `Engine::Context::getInputSpecs` is the internal API; it `awaitOrError`s the
// compiled value, then returns the model's input `QuantTensorSpec`s in internal
// tensor order. `M::ErrorOr` is truthy on ERROR (note: inverse of LLVM
// `Expected`), so `if (specs)` means failure. `.copy()` makes a refcount-bump
// copy of the move-only `AsyncValueRef` without disturbing the model's.

int m_ext_model_spec_input_info(const M_AsyncCompiledModel *model,
                                size_t signal_input_index,
                                size_t *out_num_inputs,
                                uint64_t *out_signal_size_bytes) {
  if (!model || !out_num_inputs || !out_signal_size_bytes)
    return 0;
  auto specs = M::Engine::Context::getInputSpecs(model->valueOrError.copy());
  if (specs)
    return 0;
  *out_num_inputs = specs->size();
  *out_signal_size_bytes =
      signal_input_index < specs->size()
          ? static_cast<uint64_t>((*specs)[signal_input_index].getSizeInBytes())
          : 0;
  return 1;
}

int m_ext_model_named_spec_input_info(const M_AsyncCompiledModel *model,
                                      const char *model_name,
                                      size_t signal_input_index,
                                      size_t *out_num_inputs,
                                      uint64_t *out_signal_size_bytes) {
  if (!model || !model_name || !out_num_inputs || !out_signal_size_bytes)
    return 0;
  auto compiled = model->valueOrError.copy();
  if (M::AsyncRT::awaitOrError(compiled))
    return 0;
  const M::Model *submodel = findModelByName(compiled, model_name);
  if (!submodel)
    return 0;
  auto specs = submodel->getInputSpecs();
  *out_num_inputs = specs.size();
  *out_signal_size_bytes =
      signal_input_index < specs.size()
          ? static_cast<uint64_t>(specs[signal_input_index].getSizeInBytes())
          : 0;
  return 1;
}

size_t m_ext_model_device_refs(const M_AsyncCompiledModel *model,
                               char *out_labels, uint64_t *out_ids,
                               size_t capacity, size_t label_capacity) {
  if (!model)
    return 0;
  auto compiled = model->valueOrError.copy();
  if (M::AsyncRT::awaitOrError(compiled))
    return 0;
  // Distinct (label, id) refs across every submodel, insertion-ordered so
  // the error message the engine prints is deterministic.
  llvm::SmallVector<M::DeviceRef, 4> distinct;
  auto addRef = [&](const M::DeviceRef &ref) {
    if (std::find_if(distinct.begin(), distinct.end(),
                     [&](const M::DeviceRef &d) { return d == ref; }) ==
        distinct.end())
      distinct.push_back(ref);
  };
  for (size_t i = 0, e = compiled->getNumModels(); i != e; ++i) {
    const M::Model *submodel = compiled->getModel(i);
    if (!submodel)
      continue;
    for (const M::DeviceRef &ref : submodel->getDevices())
      addRef(ref);
    // A submodel may reference a device only through an input/output's
    // placement (e.g. a pinned host input on `cpu:0`); fold those in too.
    for (const M::DeviceRef &ref : submodel->getInputDevices())
      addRef(ref);
    for (const M::DeviceRef &ref : submodel->getOutputDevices())
      addRef(ref);
  }
  if (out_labels && out_ids) {
    if (capacity < distinct.size() || label_capacity == 0)
      return 0;
    for (size_t i = 0, e = distinct.size(); i != e; ++i) {
      llvm::StringRef label = distinct[i].label;
      if (label.size() + 1 > label_capacity)
        return 0;
      std::memcpy(out_labels + i * label_capacity, label.data(), label.size());
      out_labels[i * label_capacity + label.size()] = '\0';
      out_ids[i] = distinct[i].id;
    }
  }
  return distinct.size();
}

M_AsyncModel *m_ext_init_named_model(
    const M_RuntimeContext *context, const M_AsyncCompiledModel *compiled_model,
    const char *model_name, const M_WeightsRegistry *weights_registry) {
  // Every failure path reports its cause to stderr before returning null:
  // the engine treats a null from this entry point as "no such submodel or
  // initialization failed" and panics with no further detail, so without
  // these prints the AsyncRT error message is dropped on the floor.
  if (!context || !compiled_model || !model_name) {
    llvm::errs() << "m_ext_init_named_model: null argument (context="
                 << (context != nullptr)
                 << ", compiled_model=" << (compiled_model != nullptr)
                 << ", model_name="
                 << llvm::StringRef(model_name ? model_name : "(null)")
                 << ")\n";
    return nullptr;
  }
  auto compiled = compiled_model->valueOrError.copy();
  if (M::AsyncRT::awaitOrError(compiled)) {
    llvm::errs() << "m_ext_init_named_model: awaiting the compiled artifact "
                    "failed: "
                 << compiled.getDiagnostic().getMessage().get() << "\n";
    return nullptr;
  }
  const M::Model *submodel = findModelByName(compiled, model_name);
  if (!submodel) {
    llvm::errs() << "m_ext_init_named_model: the compiled artifact has no "
                    "submodel named \""
                 << model_name << "\" (" << compiled->getNumModels()
                 << " submodels)\n";
    return nullptr;
  }
  auto initializedModel = std::make_unique<M_AsyncModel>();
  initializedModel->modelOrError = context->context.initModel(
      submodel,
      weights_registry ? weights_registry->weights : M::WeightsRegistryRef());
  M::AsyncRT::await(initializedModel->modelOrError);
  if (initializedModel->modelOrError.isError()) {
    llvm::errs()
        << "m_ext_init_named_model: initializing submodel \"" << model_name
        << "\" failed: "
        << initializedModel->modelOrError.getDiagnostic().getMessage().get()
        << "\n";
    return nullptr;
  }
  return initializedModel.release();
}

// ===== Model output introspection =====

int m_ext_model_tensor_decls(const M_AsyncCompiledModel *model,
                             const char *model_name, MExtTensorSide side,
                             MExtTensorDecl *out_decls, size_t capacity,
                             size_t *out_count) {
  if (!model || !out_count || (!out_decls && capacity != 0))
    return 0;
  auto compiled = model->valueOrError.copy();
  if (M::AsyncRT::awaitOrError(compiled))
    return 0;
  const M::Model *submodel = model_name && model_name[0]
                                 ? findModelByName(compiled, model_name)
                                 : compiled->getModel(0);
  if (!submodel)
    return 0;
  bool inputs = side == M_EXT_TENSOR_INPUTS;
  auto specs = inputs ? submodel->getInputSpecs() : submodel->getOutputSpecs();
  auto devices =
      inputs ? submodel->getInputDevices() : submodel->getOutputDevices();
  for (size_t i = 0, e = std::min(specs.size(), capacity); i != e; ++i) {
    const M::QuantTensorSpec &spec = specs[i];
    MExtTensorDecl decl{};
    decl.dtype = toCApiDtype(spec.getEltType());
    decl.rank = -1;
    if (spec.hasRank()) {
      decl.rank = static_cast<int64_t>(spec.getRank());
      for (size_t d = 0, rank = std::min<size_t>(spec.getRank(),
                                                 M_EXT_MAX_TENSOR_RANK);
           d != rank; ++d)
        decl.dims[d] = spec[d];
    }
    // A device list that does not cover every tensor is reported as
    // unknown rather than misattributed.
    decl.device_kind = M_EXT_DEVICE_UNKNOWN;
    if (devices.size() == specs.size()) {
      const M::DeviceRef &device = devices[i];
      if (device.label == M::kCPULabel)
        decl.device_kind = M_EXT_DEVICE_CPU;
      else if (device.label == M::kGPULabel)
        decl.device_kind = M_EXT_DEVICE_GPU;
      decl.device_id = device.id;
    }
    out_decls[i] = decl;
  }
  *out_count = specs.size();
  return 1;
}

// ===== Profiling (on-demand, request-correlated kernel capture) =====

void m_ext_profiling_init_backend(void) {
  // Loading the profiler plugin (libMAXProfilerPlugin.so) lets
  // M::Profiling::activatePendingTrace() start a libkineto/CUPTI trace.
  // That path currently SIGSEGVs inside libkineto's
  // ActivityProfilerController::prepareTrace (null profiler_) on CUPTI 13.x —
  // a libkineto/CUPTI-init bug, not a mach-wiring bug (the wiring correctly
  // reaches prepareTrace on the executor's CUDA-context thread). Gate the load
  // behind an explicit env so default serving never starts a crashing
  // capture;
  // set MODULAR_MACH_ENABLE_KINETO=1 only when validating against a fixed
  // libkineto. The plugin must be deployed next to the engine libraries or
  // named via MODULAR_PROFILER_PLUGIN; when it is absent this degrades to a
  // no-op profiler.
  const char *optIn = std::getenv("MODULAR_MACH_ENABLE_KINETO");
  if (optIn && optIn[0] == '1') {
    // haveProfiler() performs the glue's full plugin-load attempt.
    (void)M::Profiling::haveProfiler();
  }
}

// Request-scoped capture intent, flipped by the arm coordinator from any
// thread. The libkineto trace is started AND stopped/saved from
// m_ext_profiling_ensure_recording() on the executor's CUDA-context thread:
// keeping the stop+save off the arm thread is what lets the executor observe
// the recording->idle edge and replay the finished capture into OTLP spans /
// per-request downloads. Function-local static to avoid a global constructor.
static std::atomic<bool> &machShouldRecord() {
  static std::atomic<bool> shouldRecord{false};
  return shouldRecord;
}

void m_ext_profiling_enable(void) {
  machShouldRecord().store(true, std::memory_order_relaxed);
  // Record intent so activatePendingTrace() (driven from ensure_recording on
  // the engine loop, with a live CUDA context) can subscribe libkineto.
  M::Profiling::enable();
}

void m_ext_profiling_disable(void) {
  // Lower the intent only; the stop+save happens in ensure_recording() on the
  // engine loop (see machShouldRecord()).
  machShouldRecord().store(false, std::memory_order_relaxed);
}

int m_ext_profiling_is_enabled(void) {
  return M::Profiling::isEnabled() ? 1 : 0;
}

void m_ext_profiling_step(void) { M::Profiling::step(); }

void m_ext_profiling_begin_user_range(uint64_t id, const char *name) {
  if (!name)
    return;
  // rangeBeginWithId carries `id` as the user correlation id so the exported
  // trace joins GPU kernels to the batch by exact id (kernel External id ==
  // id), not just by the "batch id=N" name/time window. Color is unused by
  // libkineto.
  M::Profiling::rangeBeginWithId(id, name, /*color=*/0);
}

void m_ext_profiling_end_user_range(uint64_t /*id*/) {
  // rangeEnd pops this thread's innermost open range (per-thread LIFO); the id
  // was captured at begin, so no argument is needed to close the pair.
  M::Profiling::rangeEnd();
}

void m_ext_profiling_ensure_recording(void) {
  // Reconcile the libkineto trace to the request-scoped intent, on THIS
  // (executor / CUDA-context) thread. Starting and stopping here — rather than
  // on the arm-coordinator thread — keeps the recording->idle transition
  // visible to the executor loop that drives the OTLP / scoped-trace export.
  const bool want = machShouldRecord().load(std::memory_order_relaxed);
  if (want) {
    if (!M::Profiling::isRangeRecordingActive())
      M::Profiling::activatePendingTrace();
  } else if (M::Profiling::isRangeRecordingActive() ||
             M::Profiling::isEnabled()) {
    // Intent fell: stop + save the trace here so the executor observes the edge
    // on its next is_recording() read (disable() also clears the enable
    // intent).
    M::Profiling::disable();
  }
}

int m_ext_profiling_is_recording(void) {
  return M::Profiling::isRangeRecordingActive() ? 1 : 0;
}

int ppTransportError(const char *message);
int ppNcclCreate(const unsigned char *id, size_t size, int rank, int ranks,
                 int device_ordinal, MExtPPChannel **out);

int m_ext_pp_nccl_create_for_device(const M_Device *device,
                                    const unsigned char *id, size_t size,
                                    int rank, int ranks, int device_ordinal,
                                    MExtPPChannel **out) {
  if (out)
    *out = nullptr;
  if (!device || !device->context)
    return ppTransportError("null PP device or context");
  M::Driver::DeviceContextScope scope(*device->context);
  if (scope.err().isError())
    return ppTransportError("failed to activate PP device context");
  return ppNcclCreate(id, size, rank, ranks, device_ordinal, out);
}
