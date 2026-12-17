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
// Privileged C shim over MAX/MLRT C++ internals not exposed by the public
// max/c/*.h API. Consumed via bindgen by the max-sys-internal Rust crate;
// re-exported to engine-rt as a thin escape hatch for routines that must
// reach past the public C API.
//
// This header is the only non-public-C-API surface the engine crates touch:
// every direct dependency on max/max_license/API/c/detail/types.h is
// concentrated here and nowhere else.
//
//===----------------------------------------------------------------------===//

#ifndef MAX_SYS_INTERNAL_SHIM_H
#define MAX_SYS_INTERNAL_SHIM_H

#include "max/c/common.h"
#include "max/c/device.h"
#include "max/c/model.h"
#include "max/c/symbol_export.h"

#include <stddef.h>
#include <stdint.h>

// `MODULAR_API_EXPORT` (from `symbol_export.h`) prepends `extern "C"` plus
// the default-visibility attribute so the shim symbols are exported from
// the `modular_shared_library` build.
#define MAX_SYS_INTERNAL_API MODULAR_API_EXPORT

// The block below is what keeps the opaque `MExt*` handles spellable as
// `typedef struct X X;`. They have to stay typedefs — bindgen reads this
// header as C, where `using` does not exist — and clang-tidy's
// `modernize-use-using` only exempts typedefs it finds inside an
// `extern "C"` block (`IgnoreExternC` in `.clang-tidy`). The per-declaration
// `extern "C"` that `MODULAR_API_EXPORT` carries decorates functions and so
// never covered them; without this block each new handle needs its own
// NOLINT, which is how the header's tidy test kept regressing.
#ifdef __cplusplus
extern "C" {
#endif

// Convention: every shim function silently no-ops or returns nullptr / 0
// on null inputs, out-of-range indices, and a null shape pointer paired
// with a non-zero `shape_len`. The C++ original asserts in these cases;
// the FFI boundary instead returns a recognisable failure value that the
// Rust wrapper can surface as an `Option` / `Result` without crashing
// through the FFI boundary.

// ===== Tensor allocation =====

/// Allocates uninitialized DeviceMemory on `device` matching the given
/// shape and dtype; wraps it in a new `M_AsyncTensor`. Supports both empty
/// and non-empty tensors. Callers must initialize non-empty tensors before
/// reading them, for example with a device fill on the buffer's own stream,
/// which needs no host upload.
/// Returns nullptr on allocation error or null inputs.
MAX_SYS_INTERNAL_API M_AsyncTensor *
m_ext_device_alloc_tensor(const M_Device *device, const int64_t *shape,
                          size_t shape_len, M_Dtype dtype);

/// Creates a zero-copy view of `src`'s DeviceMemory with a new shape and
/// dtype. The view shares the underlying buffer. Returns nullptr if the
/// view exceeds the buffer capacity or `src` is null.
MAX_SYS_INTERNAL_API M_AsyncTensor *
m_ext_tensor_create_view(const M_AsyncTensor *src, const int64_t *new_shape,
                         size_t shape_len, M_Dtype dtype);

/// Like `m_ext_tensor_create_view`, but the view starts `byte_offset` bytes
/// into `src`'s DeviceMemory instead of at its base, so one page (or one leaf
/// of a shared arena) can be addressed as its own tensor. The view shares the
/// underlying buffer and covers the new shape's size in bytes from that
/// offset. Returns nullptr if `src` is null, `shape` is null with a non-zero
/// rank, or `[byte_offset, byte_offset + view bytes)` does not lie inside the
/// buffer (checked here, including overflow). Alignment of `byte_offset` is
/// the caller's contract.
MAX_SYS_INTERNAL_API M_AsyncTensor *
m_ext_tensor_create_view_at(const M_AsyncTensor *src, size_t byte_offset,
                            const int64_t *new_shape, size_t shape_len,
                            M_Dtype dtype);

/// Test support: a ranged host-to-device copy into `tensor` issued on a new
/// side stream of the buffer's device, which does not wait on (and is not
/// waited on by) the compute stream: the kind of writer a dKV load under
/// overlap or a NIXL import is. Blocks the host until the write completes.
/// Returns 0 on success, non-zero on bad input or error.
MAX_SYS_INTERNAL_API int m_ext_tensor_copy_from_host_range_side_stream(
    const M_AsyncTensor *tensor, size_t byte_offset, const void *src_data,
    size_t byte_len);

// ===== Input-map slot management =====

/// Initializes a freshly-constructed `map` for positional input slots:
/// inserts indices "input0".."inputN-1" pointing at 0..N-1 and resizes
/// the tensor vector to `num_slots` empty entries. Used by
/// `createInputMap`. Callers must pass an empty map — calling this on a
/// map that already has indices or tensors leaves stale entries and is
/// undefined behavior at the C++ level.
MAX_SYS_INTERNAL_API void m_ext_map_init_input_slots(M_AsyncTensorMap *map,
                                                     size_t num_slots);

/// Sets `map->tensors[slot_idx]` to share storage with `src`. No-op if
/// `slot_idx` is out of range. Used by `wireSlot`.
MAX_SYS_INTERNAL_API void m_ext_map_wire_slot(M_AsyncTensorMap *map,
                                              size_t slot_idx,
                                              const M_AsyncTensor *src);

/// Wraps a host pointer in a borrowed DeviceMemory (no copy, lifetime
/// owned by the caller) and assigns it to `map->tensors[slot_idx]`. The
/// host pointer must remain valid until the slot is rewired or the map
/// drops the slot. Returns 0 on success, 1 for invalid arguments or an
/// out-of-range `slot_idx`, 2 when the driver refuses the borrow. Used by
/// `wireScalarSlot`.
MAX_SYS_INTERNAL_API int m_ext_map_wire_scalar_borrowed(
    M_AsyncTensorMap *map, size_t slot_idx, const M_Device *cpu_device,
    void *ptr, const int64_t *shape, size_t shape_len, M_Dtype dtype);

// ===== Graph-capture helpers =====

/// Allocates a heap array of `M_AsyncTensor*` whose storage is shared
/// with `map->tensors` (one entry per slot). Used to feed
/// `M_captureModelSync` / `M_replayModelSync` which take raw tensor
/// pointers. Caller must release via `m_ext_free_raw_input_array`.
/// Writes the slot count to `*out_count`. Returns nullptr on alloc
/// failure or if `map` is null.
MAX_SYS_INTERNAL_API M_AsyncTensor **
m_ext_map_to_raw_input_array(const M_AsyncTensorMap *map, size_t *out_count);

/// Releases an array returned by `m_ext_map_to_raw_input_array`. Frees
/// each wrapper (decrementing the shared storage refcount) and the
/// array itself. No-op if `array` is null.
MAX_SYS_INTERNAL_API void m_ext_free_raw_input_array(M_AsyncTensor **array,
                                                     size_t count);

// ===== Model input introspection =====

/// Introspects the compiled spec MEF's declared inputs (in MLRT internal
/// tensor order — the same positional order the engine wires
/// `input0..inputN-1`). On success, writes the input count to
/// `*out_num_inputs` and the byte size of input `signal_input_index` to
/// `*out_signal_size_bytes` (0 if that index is out of range), and returns 1.
/// Returns 0 — writing nothing — if `model` or an out-pointer is null, or the
/// compiled value cannot be resolved. The 0/1 return distinguishes "could not
/// introspect" from a successfully-read count, so the caller never mistakes a
/// failed query for a valid result. The public `max/c/model.h` API exposes no
/// input-spec query, so this reaches `Engine::Context::getInputSpecs` directly.
MAX_SYS_INTERNAL_API int
m_ext_model_spec_input_info(const M_AsyncCompiledModel *model,
                            size_t signal_input_index, size_t *out_num_inputs,
                            uint64_t *out_signal_size_bytes);

/// Like `m_ext_model_spec_input_info`, but for a compiled artifact that
/// bundles MULTIPLE submodels (e.g. gemma-4's fused MTP MEF, which bundles a
/// vision-encoder submodel ahead of the `gemma4_with_mtp_graph` submodel the
/// adapter actually wants). `m_ext_model_spec_input_info` always reads
/// submodel 0 — correct only for single-submodel MEFs. This instead looks
/// up the submodel whose exported graph name equals `model_name` (matching
/// on name rather than a positional index, since submodel export order is
/// an artifact of Python graph-build order, not a stable ABI). Returns 0 —
/// writing nothing — if any pointer is null, the compiled value can't be
/// resolved, or no submodel matches `model_name`.
MAX_SYS_INTERNAL_API int m_ext_model_named_spec_input_info(
    const M_AsyncCompiledModel *model, const char *model_name,
    size_t signal_input_index, size_t *out_num_inputs,
    uint64_t *out_signal_size_bytes);

/// Collects the distinct compile-time `DeviceRef`s every submodel of the
/// compiled artifact requires: the union of each submodel's `getDevices()`
/// (plus its per-input and per-output devices), as (label, id) pairs. The
/// engine compares these against the devices actually registered in the
/// runtime context to fail fast on an export/boot ordinal mismatch — a MEF
/// exported under `CUDA_VISIBLE_DEVICES=2,3` bakes `gpu:0`/`gpu:1`, and a
/// boot that instead registers raw ordinals 2 and 3 would otherwise die on
/// the first forward with a cryptic device error.
///
/// Two-call protocol: pass `out_labels`/`out_ids` null (with capacity 0) to
/// get the required pair count; pass both non-null with `capacity` pairs to
/// fill. Each label is written as a NUL-terminated string into
/// `label_capacity` bytes at the same pair index. Returns the number of
/// pairs written on fill, the required count on a sizing call, and 0 on a
/// null `model`, an unresolvable compiled value, or a too-small buffer.
MAX_SYS_INTERNAL_API size_t m_ext_model_device_refs(
    const M_AsyncCompiledModel *model, char *out_labels, uint64_t *out_ids,
    size_t capacity, size_t label_capacity);

/// Initializes the submodel named `model_name` of a compiled artifact that
/// bundles multiple submodels (see `m_ext_model_named_spec_input_info`).
/// The public `M_initModel` always initializes submodel 0 ("the C API
/// exposes only the first model from the compiled artifact") so it cannot
/// reach a later submodel; this reaches `Engine::Context::initModel`
/// directly with the matched `M::Model*`. Blocks until the model is ready,
/// mirroring `M_initModel` + `M_waitForModel`. Returns nullptr if any
/// pointer is null, no submodel matches `model_name`, or initialization
/// fails.
MAX_SYS_INTERNAL_API M_AsyncModel *m_ext_init_named_model(
    const M_RuntimeContext *context, const M_AsyncCompiledModel *compiled_model,
    const char *model_name, const M_WeightsRegistry *weights_registry);

// ===== Model output introspection =====

/// Highest rank whose dims `MExtTensorDecl` carries.
#define M_EXT_MAX_TENSOR_RANK 8

/// Where a declared tensor lives.
typedef enum MExtDeviceKind {
  /// The MEF records no device, or one of a kind other than CPU or GPU.
  M_EXT_DEVICE_UNKNOWN = 0,
  /// The host.
  M_EXT_DEVICE_CPU = 1,
  /// An accelerator.
  M_EXT_DEVICE_GPU = 2,
} MExtDeviceKind;

/// One declared tensor of a compiled submodel.
typedef struct MExtTensorDecl {
  /// `M_UNKNOWN` for an element type the C API does not name.
  M_Dtype dtype;
  /// The rank, or -1 for a dynamically ranked tensor.
  int64_t rank;
  /// The first `min(rank, M_EXT_MAX_TENSOR_RANK)` dims; -1 marks a symbolic
  /// dim.
  int64_t dims[M_EXT_MAX_TENSOR_RANK];
  MExtDeviceKind device_kind;
  /// The device's compile-time id among devices of its kind.
  uint64_t device_id;
} MExtTensorDecl;

/// Which side of a submodel's signature to introspect.
typedef enum MExtTensorSide {
  M_EXT_TENSOR_INPUTS = 0,
  M_EXT_TENSOR_OUTPUTS = 1,
} MExtTensorSide;

/// Introspects the declared inputs or outputs of a submodel, in MEF order.
/// `model_name` selects the submodel by exported graph name (as in
/// `m_ext_model_named_spec_input_info`); null or empty selects submodel 0,
/// the only one in a role's MEF. On success, writes the count to
/// `*out_count`, the first `min(count, capacity)` declarations to `out_decls`,
/// and returns 1; pass a `capacity` of 0 (and a null `out_decls`) to read the
/// count alone. Returns 0, writing nothing, if `model` or `out_count` is null,
/// `out_decls` is null with a non-zero `capacity`, the compiled value cannot
/// be resolved, or no submodel matches `model_name`.
MAX_SYS_INTERNAL_API int
m_ext_model_tensor_decls(const M_AsyncCompiledModel *model,
                         const char *model_name, MExtTensorSide side,
                         MExtTensorDecl *out_decls, size_t capacity,
                         size_t *out_count);

// ===== Async (non-blocking) execution =====

/// Opaque handle to an in-flight async forward pass: the `AnyAsyncValueRef`
/// result chain plus an owned (refcounted) handle to the executable model
/// needed to await and marshal the outputs. It deliberately does NOT store the
/// runtime context — that is supplied to `m_ext_await_async_results` by the
/// live caller, so the handle holds no borrowed pointer that could dangle.
/// Created by `m_ext_execute_model_async`; consumed by exactly one of
/// `m_ext_await_async_results` (await + marshal) or `m_ext_async_exec_free`
/// (drop without awaiting). Opaque across the FFI.
typedef struct MExtAsyncExec MExtAsyncExec;

/// Launches a forward pass WITHOUT blocking: marshals `inputs` in MEF input
/// order and dispatches `ExecutableModel::execute` (which does not await),
/// returning an opaque handle to the in-flight results. GPU work is queued but
/// not synced — the caller awaits later via `m_ext_await_async_results`. This
/// is the non-blocking half of the synchronous `M_executeModelSync`, exposed
/// for dispatch-before-commit overlap. Returns nullptr on null inputs, a
/// missing required input, an input spec/device mismatch, or an unready model;
/// `m_ext_last_launch_error` then reports which check refused the call.
///
/// A non-null `after` is an in-flight execution this one runs behind: every
/// input waits for `after`'s chain, so this execution dispatches nothing until
/// `after` has dispatched all of its work (an error in `after` fails this one).
/// That orders a model behind another's in-place writes to buffers it reads,
/// which marshaled inputs, ready when marshaled, do not. CONSUMES and frees
/// `after`, also on refusal.
MAX_SYS_INTERNAL_API MExtAsyncExec *
m_ext_execute_model_async(const M_RuntimeContext *context, M_AsyncModel *model,
                          M_AsyncTensorMap *inputs, MExtAsyncExec *after);

/// Why this thread's most recent async launch returned nullptr: the
/// input-contract check that rejected the call, or why the model could not run.
/// Empty when that launch succeeded, so a stale reason is never reported for a
/// later launch. Covers every async launch: `m_ext_execute_model_async` and
/// both chained variants. The contents change on the next launch on this
/// thread; the pointer stays valid for the thread's lifetime.
MAX_SYS_INTERNAL_API const char *m_ext_last_launch_error(void);

/// Blocks until the in-flight forward pass behind `handle` completes, then
/// marshals its outputs into a new `M_AsyncTensorMap` (named output0..outputN-1
/// in MEF output order), exactly as `M_executeModelSync` does. Consumes and
/// frees `handle` (also on error). Returns nullptr on a null/failed handle or
/// an execution error.
///
/// `context` is supplied here (not stored in the handle) so the handle never
/// holds a borrowed `Engine::Context*` that could dangle if the runtime were
/// torn down between launch and await. Pass the SAME runtime context that
/// launched the work (the caller's live `RuntimeBridge` owns it).
MAX_SYS_INTERNAL_API M_AsyncTensorMap *
m_ext_await_async_results(const M_RuntimeContext *context,
                          MExtAsyncExec *handle);

/// Frees an async-exec handle WITHOUT awaiting it (error/rollback path). The
/// queued GPU work still completes under MLRT's async runtime; this only
/// releases the host-side handle. No-op if `handle` is null.
MAX_SYS_INTERNAL_API void m_ext_async_exec_free(MExtAsyncExec *handle);

/// Chain `model` onto the in-flight `prev` with no host wait. `prev` is
/// BORROWED, not freed, so the caller keeps ownership and can await it later.
/// `prev`'s output named `prev_output_name` is refcount-copied into `model`'s
/// `input_name` slot (so it survives independently); the other inputs come from
/// `inputs`; `model` is enqueued async. This is the overlap dual-consumer
/// keystone — the previous step's sampler output feeds BOTH the next step's
/// realize (this chain) AND the current step's retire await. Returns nullptr
/// (WITHOUT freeing `prev`) on null inputs, an unready model, or an unknown
/// input/output name.
MAX_SYS_INTERNAL_API MExtAsyncExec *m_ext_execute_chained_async_keep(
    const M_RuntimeContext *context, MExtAsyncExec *prev, M_AsyncModel *model,
    M_AsyncTensorMap *inputs, const char *prev_output_name,
    const char *input_name);

/// Multi-input chained exec (spec-overlap keystone, DISTINF-134 / eng-p39.7).
/// Threads `num_threads` prior in-flight outputs into `model`'s inputs: thread
/// `t` feeds `priors[t]`'s un-awaited output named `prior_output_names[t]` into
/// `model`'s `input_names[t]` slot; other model inputs are marshaled from the
/// device `inputs` map; `model.execute()` is enqueued async (no host wait).
/// CONSUMES every distinct prior (a prior may feed multiple slots; each is
/// freed exactly once). The fused spec graph needs THREE device-resident inputs
/// (realized tokens + drafts + cache_lengths) vs plain decode's one, which the
/// single-input `m_ext_execute_chained_async_keep` cannot supply. Returns
/// nullptr (freeing all distinct priors) on null inputs, an unready model, an
/// unknown output/input name, or a missing non-threaded input, and records why
/// in `m_ext_last_launch_error`.
MAX_SYS_INTERNAL_API MExtAsyncExec *m_ext_execute_chained_async_multi(
    const M_RuntimeContext *context, M_AsyncModel *model,
    M_AsyncTensorMap *inputs, MExtAsyncExec *const *priors,
    const char *const *prior_output_names, const char *const *input_names,
    size_t num_threads);

// ===== Device compute stream =====

/// Native compute-stream handle (CUDA `CUstream` / HIP `hipStream_t`) of
/// `device`, as an integer. Test support: tells whether a tensor's context
/// shares the device's compute stream. Returns 0 when the device is null, has
/// no GPU context, or is a CPU/virtual device. Owned by the context; do not
/// destroy.
MAX_SYS_INTERNAL_API uint64_t
m_ext_device_stream_handle(const M_Device *device);

/// Populates an empty capture output map with non-owning aliases, preserving
/// the storage identity of aliased outputs, their specs, and their devices.
/// Consumes each raw tensor and the array, including when `map` is null.
/// A null array is a no-op. The returned buffers may share storage across
/// captured shapes: consume them only after their graph's replay and before
/// the next dispatch on the ordered device stream can overwrite them.
MAX_SYS_INTERNAL_API void
m_ext_map_populate_capture_outputs(M_AsyncTensorMap *map,
                                   M_AsyncTensor **raw_tensors, size_t count);

// ===== Profiling (on-demand, request-correlated kernel capture) =====
//
// Thin C surface over M::Profiling (Support/Profiling/Ranges.h) so
// engine-rt can drive on-demand, request-gated CUPTI/libkineto capture from
// Rust. All calls are process-local and cheap when disabled. A capture only
// records when the profiler plugin (libMAXProfilerPlugin.so) is
// deployed and m_ext_profiling_init_backend() loaded it; otherwise
// enable/step/range calls are safe no-ops and the seam stays inert (the
// correlation still works offline via the `batch id=` NVTX markers + nsys).

/// Loads the profiler plugin (env-gated, see the implementation).
/// Idempotent; call once at engine startup. Degrades to a no-op when the
/// plugin is absent.
MAX_SYS_INTERNAL_API void m_ext_profiling_init_backend(void);

/// Arms the profiler (M::Profiling::enable()): flips the process-global
/// enabled flag and, with a live CUDA context + libkineto backend, starts a
/// CUPTI trace. On-demand control surface for the admin endpoint.
MAX_SYS_INTERNAL_API void m_ext_profiling_enable(void);

/// Disarms the profiler: lowers the capture intent only. The actual stop +
/// save of an active trace (M::Profiling::disable()) happens on the next
/// m_ext_profiling_ensure_recording() on the executor's CUDA-context thread,
/// keeping the recording->idle edge visible to the executor loop that drives
/// the export.
MAX_SYS_INTERNAL_API void m_ext_profiling_disable(void);

/// Returns 1 iff the profiler's enable intent is set, else 0 (one relaxed
/// atomic load; `int` not `bool` to match the shim's C ABI convention). Set
/// by m_ext_profiling_enable(); cleared when m_ext_profiling_ensure_recording()
/// applies the disarm on the engine loop — so it can still return 1 after
/// m_ext_profiling_disable() until that reconciliation runs. engine-rt uses it
/// to skip the per-batch user range when disarmed.
MAX_SYS_INTERNAL_API int m_ext_profiling_is_enabled(void);

/// Advances the profiler step counter (M::Profiling::step()); call once per
/// engine iteration to drive the warmup/active window. No-op when disarmed.
MAX_SYS_INTERNAL_API void m_ext_profiling_step(void);

/// Begin / end a named user range grouping the GPU work launched between them
/// under a readable annotation (correlation id `id`) in the recorded trace.
/// engine-rt passes the batch id + a "batch id=N ..." name so kernels group by
/// batch (and thence request): the batch id becomes the kernels' `External id`
/// for an exact join, backed by the "batch id=N" name/time window. `name` is
/// copied. Balanced per thread (LIFO); no-op unless a capture is recording this
/// (sampled) range.
MAX_SYS_INTERNAL_API void m_ext_profiling_begin_user_range(uint64_t id,
                                                           const char *name);
MAX_SYS_INTERNAL_API void m_ext_profiling_end_user_range(uint64_t id);

/// Reconcile the libkineto backend's trace with the armed state, on the
/// CALLING thread. MUST be called from a thread holding a live CUDA context
/// (the executor/GPU thread) — not the control thread that arms via
/// m_ext_profiling_enable — because CUPTI subscribes on the calling thread.
/// Starts a trace when armed but inactive; stops + saves when disarmed.
/// Idempotent, cheap in steady state, no-op without a linked backend.
MAX_SYS_INTERNAL_API void m_ext_profiling_ensure_recording(void);

/// Returns 1 iff a backend trace is currently active, else 0.
MAX_SYS_INTERNAL_API int m_ext_profiling_is_recording(void);

// Independent NCCL PP edge; calls are serialized by the worker. Creation
// requires the owning MAX CUDA context current on the calling thread. That
// context and all device buffers must outlive the channel and its operations.
typedef struct MExtPPChannel MExtPPChannel;
typedef struct MExtPPCompletion MExtPPCompletion;

// NCCL bootstrap ID is exactly 128 bytes. Exchange it via the control plane.
MAX_SYS_INTERNAL_API int m_ext_pp_nccl_unique_id(unsigned char *id,
                                                 size_t size);
// Activates the MAX device context for creation, then restores the caller's
// previous context. Prefer this entry point from Rust execution threads.
MAX_SYS_INTERNAL_API int
m_ext_pp_nccl_create_for_device(const M_Device *device, const unsigned char *id,
                                size_t size, int rank, int ranks,
                                int device_ordinal, MExtPPChannel **out);
// BF16 element counts, not byte counts. Source readiness must be host-fenced
// after actual MAX completion; this bridge does not infer producer submission.
// Retain each buffer until its completion is ready. Receives must complete
// before MAX reads the destination. Match per-peer order/counts at both ends.
MAX_SYS_INTERNAL_API int m_ext_pp_nccl_send_bf16(MExtPPChannel *channel,
                                                 const void *data,
                                                 size_t elements, int peer,
                                                 MExtPPCompletion **out);
MAX_SYS_INTERNAL_API int m_ext_pp_nccl_recv_bf16(MExtPPChannel *channel,
                                                 void *data, size_t elements,
                                                 int peer,
                                                 MExtPPCompletion **out);
// 0 pending, 1 complete, -1 error. Errors never grant buffer reuse.
MAX_SYS_INTERNAL_API int m_ext_pp_nccl_poll(MExtPPChannel *channel,
                                            MExtPPCompletion *completion);
// Frees only a completed handle; returns failure if still pending.
MAX_SYS_INTERNAL_API int
m_ext_pp_nccl_completion_free(MExtPPChannel *channel,
                              MExtPPCompletion *completion);
// Abort poisons the channel; the supervisor must tear down the entire runtime
// before reusing any outstanding buffers. Native init/abort can block, so the
// caller requires an independent process watchdog.
MAX_SYS_INTERNAL_API int m_ext_pp_nccl_abort(MExtPPChannel *channel);
// Graceful destruction requires no completion handles. After abort, outstanding
// handles may be freed, but their buffers remain leased until runtime teardown.
MAX_SYS_INTERNAL_API int m_ext_pp_nccl_destroy(MExtPPChannel *channel);
// Thread-local error string, valid until the next bridge call on this thread.
MAX_SYS_INTERNAL_API const char *m_ext_pp_nccl_last_error(void);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // MAX_SYS_INTERNAL_SHIM_H
