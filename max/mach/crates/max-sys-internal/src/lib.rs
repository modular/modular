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
//! Privileged FFI shim over MAX/MLRT C++ internals not exposed by
//! `max/c/*.h`. Consumed by `engine-rt` as a thin escape hatch for
//! routines that must reach past the public C API.
//!
//! The C++ shim source lives in `cpp/shim.{h,cpp}`. It is compiled by the
//! `modular_shared_library` rule in this crate's `BUILD.bazel`; the
//! resulting dylib (`.so` on Linux) bundles the needed llvm Support and
//! MAX/MLRT C++ symbols so this crate links cleanly against just the dylib
//! plus `libmax` from `//max/lib/max_license:max`.
//!
//! `M_*` C API types are not re-bindgen'd here — they come from `max-sys`
//! via `use max_sys::*;` in the generated bindings. Function signatures in
//! the shim surface use `max_sys::M_Device`, `max_sys::M_AsyncTensor`,
//! etc., so consumers see one type identity across both crates.
//!
//! Build prerequisite: run
//! `./bazelw build //max/mach/crates/max-sys-internal:max_sys_internal_shim //max/lib/max_license:max`
//! from the monorepo root before `cargo test -p max-sys-internal`.
//!
//! The `#[ignore]`d tests need a GPU; CI runs them through the `*_gpu_test`
//! targets in `BUILD.bazel`.

mod bindings {
    #![allow(
        non_upper_case_globals,
        non_camel_case_types,
        non_snake_case,
        dead_code,
        clippy::all,
        clippy::pedantic
    )]

    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

    /// Forces a `DT_NEEDED` entry on `libAsyncRTMojoBindings.so` ahead of the
    /// shim. The shim bundles its own copy of the MLRT Driver code; without this
    /// pin `--as-needed` drops the bindings library and the shim's copy wins ELF
    /// interposition, so device contexts created by one copy get dereferenced by
    /// the other (null `RCRef<Device>` assert / heap corruption when MEF kernel
    /// code calls back into AsyncRT, e.g. the fused spec graph's comm path).
    /// `build.rs` sets `mlrt_bindings_pin` only when it links the library.
    /// The pinned symbol is one both device context builds export.
    #[cfg(mlrt_bindings_pin)]
    mod mlrt_bindings_pin {
        unsafe extern "C" {
            fn AsyncRT_AsyncValue_release(value: *mut core::ffi::c_void);
        }
        #[used]
        static PIN: unsafe extern "C" fn(*mut core::ffi::c_void) = AsyncRT_AsyncValue_release;
    }
}

pub use bindings::*;
pub use max_sys;

/// Safe wrappers over the `m_ext_profiling_*` shim: on-demand,
/// request-correlated CUPTI/libkineto kernel capture (the design's
/// "Mechanism B"). All calls are process-global and cheap when the profiler is
/// disarmed.
///
/// The libkineto backend is **not linked into this shim**. It lives in a
/// separately-built runtime plugin, `//max/internal/profiler:MAXProfilerPlugin`,
/// which [`profiling::init_backend`] dlopens. A capture therefore only *records*
/// when that plugin was built and is findable; otherwise every call here is a
/// safe no-op and correlation still works offline via the `batch id=` NVTX
/// markers plus nsys.
///
/// Whether the plugin loaded is not observable from Rust — the shim exposes arm,
/// disarm, and a recording flag, but no "is the backend present" query. Arm a
/// capture and check that a trace file appears.
pub mod profiling {
    /// Attempt to load the profiler plugin. Idempotent, and a no-op unless
    /// `MODULAR_MACH_ENABLE_KINETO=1`: the load is env-gated because libkineto
    /// has crashed during trace setup on some CUPTI versions, and default
    /// serving must never start a capture that can take the process down.
    ///
    /// When permitted, the host glue resolves `libMAXProfilerPlugin.so` in
    /// order: the explicit path in `MODULAR_PROFILER_PLUGIN`, then next to the
    /// host DSO, then the default dlopen search. Setting `MODULAR_MACH_ENABLE_KINETO`
    /// alone is not enough — with no plugin to find, arming a capture records
    /// nothing and reports nothing.
    pub fn init_backend() {
        // SAFETY: FFI to a stateless, idempotent, thread-safe registration.
        unsafe { super::m_ext_profiling_init_backend() }
    }

    /// Arm the profiler (on-demand). Process-global.
    pub fn enable() {
        // SAFETY: FFI to a mutex-guarded, thread-safe enable.
        unsafe { super::m_ext_profiling_enable() }
    }

    /// Disarm the profiler. Process-global. Lowers the capture intent only:
    /// the actual stop + save of an active trace happens on the next
    /// [`ensure_recording`] call on the executor's CUDA-context thread, so the
    /// executor observes the recording->idle edge and runs the export.
    pub fn disable() {
        // SAFETY: FFI to a single relaxed atomic store.
        unsafe { super::m_ext_profiling_disable() }
    }

    /// True iff the profiler's enable intent is set (one relaxed atomic
    /// load). Set by [`enable`]; cleared when [`ensure_recording`] applies
    /// the disarm on the engine loop — so this can still read `true`
    /// after [`disable`] until that reconciliation runs.
    #[must_use]
    pub fn is_enabled() -> bool {
        // SAFETY: FFI to a single relaxed atomic load. The shim returns 1/0
        // (C `int` ABI); map to `bool`.
        unsafe { super::m_ext_profiling_is_enabled() != 0 }
    }

    /// Advance the per-iteration step counter; call once per engine step.
    /// No-op when disarmed.
    pub fn step() {
        // SAFETY: FFI, guarded internally by the enabled fast path.
        unsafe { super::m_ext_profiling_step() }
    }

    /// Reconcile the backend trace with the armed state on the CALLING thread.
    /// MUST run on a thread holding a live CUDA context (the executor/GPU
    /// thread), not the control thread that arms via [`enable`]: CUPTI
    /// subscribes on the calling thread. Lazily starts recording once armed and
    /// stops + saves once disarmed. Idempotent and cheap in steady state.
    pub fn ensure_recording() {
        // SAFETY: FFI; internally guarded + idempotent.
        unsafe { super::m_ext_profiling_ensure_recording() }
    }

    /// True iff a backend trace is currently active (started by
    /// [`ensure_recording`] while armed).
    #[must_use]
    pub fn is_recording() -> bool {
        // SAFETY: FFI; single relaxed atomic load, 1/0 → bool.
        unsafe { super::m_ext_profiling_is_recording() != 0 }
    }

    /// RAII named user-range scope: groups the GPU work launched during its
    /// lifetime under a `name` annotation keyed by `batch_id` in the recorded
    /// trace, so kernels join back to the batch (and thence the request). The
    /// caller must have verified the batch is sampled AND a capture is recording
    /// (see [`is_recording`]) before calling [`CorrelationScope::begin`] — it
    /// begins unconditionally so begin/end stay balanced across every drop path.
    /// `name` is only read during construction (copied on the C++ side).
    #[must_use = "the scope must be held for the duration of the batch's GPU work"]
    pub struct CorrelationScope {
        id: u64,
    }

    impl CorrelationScope {
        /// Begin a named user range for `batch_id`. Caller-gated (see the type
        /// docs). Pairs with the `end` issued on drop.
        pub fn begin(batch_id: u64, name: &core::ffi::CStr) -> Self {
            // SAFETY: FFI; `name` is a valid NUL-terminated C string for the
            // duration of the call, and the range is closed by `drop`.
            unsafe { super::m_ext_profiling_begin_user_range(batch_id, name.as_ptr()) }
            Self { id: batch_id }
        }
    }

    impl Drop for CorrelationScope {
        fn drop(&mut self) {
            // SAFETY: FFI; pairs the `begin`.
            unsafe { super::m_ext_profiling_end_user_range(self.id) }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use super::*;

    #[test]
    fn pp_transport_rejects_invalid_bootstrap_without_loading_cuda() {
        unsafe {
            let mut id = [0_u8; 128];
            assert_eq!(m_ext_pp_nccl_unique_id(id.as_mut_ptr(), 127), -1);
            assert_eq!(m_ext_pp_nccl_unique_id(ptr::null_mut(), 128), -1);
            let mut channel = ptr::null_mut();
            assert_eq!(
                m_ext_pp_nccl_create_for_device(
                    ptr::null(),
                    id.as_ptr(),
                    128,
                    0,
                    2,
                    0,
                    &raw mut channel
                ),
                -1
            );
            assert!(channel.is_null());
            let message = std::ffi::CStr::from_ptr(m_ext_pp_nccl_last_error());
            assert_eq!(message.to_bytes(), b"null PP device or context");
        }
    }

    #[test]
    fn pp_transport_rejects_invalid_handles() {
        unsafe {
            let mut completion = ptr::null_mut();
            assert_eq!(
                m_ext_pp_nccl_send_bf16(ptr::null_mut(), ptr::null(), 1, 1, &raw mut completion),
                -1
            );
            assert!(completion.is_null());
            assert_eq!(
                m_ext_pp_nccl_recv_bf16(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    1,
                    1,
                    &raw mut completion
                ),
                -1
            );
            assert_eq!(m_ext_pp_nccl_poll(ptr::null_mut(), ptr::null_mut()), -1);
            assert_eq!(
                m_ext_pp_nccl_completion_free(ptr::null_mut(), ptr::null_mut()),
                -1
            );
            assert_eq!(m_ext_pp_nccl_abort(ptr::null_mut()), -1);
            assert_eq!(m_ext_pp_nccl_destroy(ptr::null_mut()), -1);
            let message = std::ffi::CStr::from_ptr(m_ext_pp_nccl_last_error());
            assert_eq!(message.to_bytes(), b"null PP channel");
        }
    }

    /// Anchors the FFI pipeline (bazel-built shim + libmax). The shim
    /// explicitly returns 0 on a null device, so a `0` result here proves
    /// bindgen generated the function signature, the shim object linked,
    /// and libmax resolved the transitive C++ symbols.
    #[test]
    fn stream_handle_null_device_returns_zero() {
        let v = unsafe { m_ext_device_stream_handle(ptr::null()) };
        assert_eq!(v, 0);
    }

    /// Null-input round trip across every shim function. Each shim has
    /// an explicit null guard; this proves all symbols link and the
    /// guards behave. Real-tensor coverage is exercised by the engine-rt
    /// smoke test under the GPU CI lane.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn null_inputs_are_handled() {
        unsafe {
            assert!(
                m_ext_device_alloc_tensor(ptr::null(), ptr::null(), 0, max_sys::M_Dtype::M_FLOAT32)
                    .is_null()
            );
            assert!(
                m_ext_tensor_create_view(ptr::null(), ptr::null(), 0, max_sys::M_Dtype::M_FLOAT32)
                    .is_null()
            );
            assert!(
                m_ext_tensor_create_view_at(
                    ptr::null(),
                    4096,
                    ptr::null(),
                    0,
                    max_sys::M_Dtype::M_FLOAT32
                )
                .is_null()
            );
            assert_eq!(
                m_ext_tensor_copy_from_host_range_side_stream(ptr::null(), 0, ptr::null(), 4),
                1
            );
            m_ext_map_init_input_slots(ptr::null_mut(), 4);
            m_ext_map_wire_slot(ptr::null_mut(), 0, ptr::null());
            assert_eq!(
                m_ext_map_wire_scalar_borrowed(
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null(),
                    0,
                    max_sys::M_Dtype::M_FLOAT32,
                ),
                1,
            );
            let mut count: usize = 99;
            assert!(m_ext_map_to_raw_input_array(ptr::null(), &raw mut count).is_null());
            m_ext_free_raw_input_array(ptr::null_mut(), 0);
            m_ext_map_populate_capture_outputs(ptr::null_mut(), ptr::null_mut(), 0);
            m_ext_map_populate_capture_outputs(ptr::null_mut(), ptr::null_mut(), 3);
            let mut num_inputs: usize = 99;
            let mut signal_size: u64 = 99;
            assert_eq!(
                m_ext_model_spec_input_info(
                    ptr::null(),
                    5,
                    &raw mut num_inputs,
                    &raw mut signal_size
                ),
                0
            );
            let name = std::ffi::CString::new("gemma4_with_mtp_graph").unwrap();
            assert_eq!(
                m_ext_model_named_spec_input_info(
                    ptr::null(),
                    name.as_ptr(),
                    5,
                    &raw mut num_inputs,
                    &raw mut signal_size,
                ),
                0
            );
            assert!(
                m_ext_init_named_model(ptr::null(), ptr::null(), name.as_ptr(), ptr::null())
                    .is_null()
            );
            // Null sizing call: returns 0 without touching the out-params.
            assert_eq!(
                m_ext_model_device_refs(ptr::null(), ptr::null_mut(), ptr::null_mut(), 0, 0),
                0
            );
            // A null model with buffers must not write them either.
            let mut ids: [u64; 2] = [99; 2];
            let mut labels: [u8; 8] = [b'x'; 8];
            assert_eq!(
                m_ext_model_device_refs(
                    ptr::null(),
                    labels.as_mut_ptr().cast(),
                    ids.as_mut_ptr(),
                    ids.len(),
                    4
                ),
                0
            );
            let mut count: usize = 99;
            let mut decl = MExtTensorDecl::default();
            assert_eq!(
                m_ext_model_tensor_decls(
                    ptr::null(),
                    name.as_ptr(),
                    MExtTensorSide::M_EXT_TENSOR_OUTPUTS,
                    &raw mut decl,
                    1,
                    &raw mut count,
                ),
                0
            );
            assert_eq!(count, 99, "a failed query writes nothing");
        }
    }

    /// `m_ext_tensor_create_view_at` over a real host buffer: a view at a
    /// nonzero offset aliases the source's bytes, a view ending exactly at the
    /// buffer's end is accepted, a view one byte past it (or starting past it)
    /// and a shape whose byte size overflows `size_t` are refused, and a view
    /// keeps its storage alive after the source handle is freed.
    #[test]
    fn create_view_at_aliases_bounds_checks_and_outlives_its_source() {
        // SAFETY: every handle is freed once, after its last use; the host
        // source data outlives the copy into the buffer.
        unsafe {
            let status = max_sys::M_newStatus();
            let cpu = max_sys::M_newDevice(max_sys::M_DeviceType::M_HOST, 0, status);
            assert_eq!(max_sys::M_isError(status), 0);
            let config = max_sys::M_newRuntimeConfig();
            max_sys::M_runtimeConfigAddDevice(config, cpu);
            let context = max_sys::M_newRuntimeContext(config, status);
            max_sys::M_freeRuntimeConfig(config);
            assert_eq!(max_sys::M_isError(status), 0);

            let u8 = max_sys::M_Dtype::M_UINT8;
            let shape = [64_i64];
            let src = m_ext_device_alloc_tensor(cpu, shape.as_ptr(), 1, u8);
            assert!(!src.is_null());
            let bytes: Vec<u8> = (0..64).collect();
            let base = max_sys::M_getTensorData(src).cast::<u8>().cast_mut();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base, bytes.len());
            let base = base.cast_const();

            // Nonzero offset: the view's data is the source's, 16 bytes in.
            let sixteen = [16_i64];
            let mid = m_ext_tensor_create_view_at(src, 16, sixteen.as_ptr(), 1, u8);
            assert!(!mid.is_null());
            let mid_data = max_sys::M_getTensorData(mid).cast::<u8>();
            assert_eq!(mid_data, base.add(16), "the view aliases the source");
            assert_eq!(std::slice::from_raw_parts(mid_data, 16), &bytes[16..32]);

            // A view ending exactly at the end of the buffer is accepted.
            let tail = m_ext_tensor_create_view_at(src, 48, sixteen.as_ptr(), 1, u8);
            assert!(!tail.is_null());
            assert_eq!(
                std::slice::from_raw_parts(max_sys::M_getTensorData(tail).cast::<u8>(), 16),
                &bytes[48..64]
            );

            // One byte past the end, a start past the end, and a shape whose
            // byte size wraps `size_t` are refused.
            assert!(m_ext_tensor_create_view_at(src, 49, sixteen.as_ptr(), 1, u8).is_null());
            assert!(m_ext_tensor_create_view_at(src, 65, ptr::null(), 0, u8).is_null());
            let wraps = [4_611_686_018_427_387_905_i64, 4];
            assert!(m_ext_tensor_create_view_at(src, 0, wraps.as_ptr(), 2, u8).is_null());
            let negative = [-1_i64];
            assert!(m_ext_tensor_create_view_at(src, 0, negative.as_ptr(), 1, u8).is_null());

            // Every dtype a KV leaf can carry is sized by its own width (one
            // byte for each float8 variant, two for f16 and bf16, four for
            // f32): a view filling the 64-byte buffer exactly is accepted and
            // one element more is refused. An unknown dtype is refused
            // cleanly instead of asserting on its byte size.
            for (dtype, width) in [
                (max_sys::M_Dtype::M_FLOAT8_E4M3FN, 1),
                (max_sys::M_Dtype::M_FLOAT8_E4M3FNUZ, 1),
                (max_sys::M_Dtype::M_FLOAT8_E5M2, 1),
                (max_sys::M_Dtype::M_FLOAT8_E5M2FNUZ, 1),
                (max_sys::M_Dtype::M_FLOAT8_E3M4, 1),
                (max_sys::M_Dtype::M_FLOAT8_E8M0FNU, 1),
                (max_sys::M_Dtype::M_FLOAT16, 2),
                (max_sys::M_Dtype::M_BFLOAT16, 2),
                (max_sys::M_Dtype::M_FLOAT32, 4),
                (max_sys::M_Dtype::M_INT8, 1),
                (max_sys::M_Dtype::M_UINT16, 2),
            ] {
                let fits = [64 / width];
                let view = m_ext_tensor_create_view_at(src, 0, fits.as_ptr(), 1, dtype);
                assert!(!view.is_null(), "{dtype:?}: a whole-buffer view");
                assert_eq!(max_sys::M_getTensorType(view), dtype, "{dtype:?}");
                max_sys::M_freeTensor(view);
                let over = [64 / width + 1];
                assert!(
                    m_ext_tensor_create_view_at(src, 0, over.as_ptr(), 1, dtype).is_null(),
                    "{dtype:?}: one element past the buffer"
                );
            }
            assert!(
                m_ext_tensor_create_view_at(
                    src,
                    0,
                    sixteen.as_ptr(),
                    1,
                    max_sys::M_Dtype::M_UNKNOWN
                )
                .is_null()
            );

            // The view keeps its storage alive once the source handle is gone.
            max_sys::M_freeTensor(src);
            assert_eq!(
                std::slice::from_raw_parts(max_sys::M_getTensorData(mid).cast::<u8>(), 16),
                &bytes[16..32]
            );

            max_sys::M_freeTensor(tail);
            max_sys::M_freeTensor(mid);
            max_sys::M_freeRuntimeContext(context);
            max_sys::M_freeDevice(cpu);
            max_sys::M_freeStatus(status);
        }
    }

    #[test]
    fn borrowed_host_binding_reports_failures_and_preserves_the_pointer() {
        // SAFETY: values outlive the map and all raw tensor wrappers; every MAX
        // handle is freed after the borrowed wrappers have dropped.
        unsafe {
            let status = max_sys::M_newStatus();
            let cpu = max_sys::M_newDevice(max_sys::M_DeviceType::M_HOST, 0, status);
            assert_eq!(max_sys::M_isError(status), 0);
            let config = max_sys::M_newRuntimeConfig();
            max_sys::M_runtimeConfigAddDevice(config, cpu);
            let context = max_sys::M_newRuntimeContext(config, status);
            max_sys::M_freeRuntimeConfig(config);
            assert_eq!(max_sys::M_isError(status), 0);
            let map = max_sys::M_newAsyncTensorMap(context);
            m_ext_map_init_input_slots(map, 1);
            let mut values = [13_u8, 17, 19, 23];
            let shape = [4_i64];
            assert_eq!(
                m_ext_map_wire_scalar_borrowed(
                    map,
                    1,
                    cpu,
                    values.as_mut_ptr().cast(),
                    shape.as_ptr(),
                    1,
                    max_sys::M_Dtype::M_UINT8,
                ),
                1
            );
            assert_eq!(
                m_ext_map_wire_scalar_borrowed(
                    map,
                    0,
                    cpu,
                    ptr::null_mut(),
                    shape.as_ptr(),
                    1,
                    max_sys::M_Dtype::M_UINT8,
                ),
                1
            );
            assert_eq!(
                m_ext_map_wire_scalar_borrowed(
                    map,
                    0,
                    cpu,
                    values.as_mut_ptr().cast(),
                    ptr::null(),
                    1,
                    max_sys::M_Dtype::M_UINT8,
                ),
                1
            );
            assert_eq!(
                m_ext_map_wire_scalar_borrowed(
                    map,
                    0,
                    cpu,
                    values.as_mut_ptr().cast(),
                    shape.as_ptr(),
                    1,
                    max_sys::M_Dtype::M_UINT8,
                ),
                0
            );
            let mut count = 0;
            let raw = m_ext_map_to_raw_input_array(map, &raw mut count);
            assert_eq!(count, 1);
            assert!(!raw.is_null());
            assert!(!(*raw).is_null());
            assert_eq!(
                max_sys::M_getTensorData(*raw).cast::<u8>(),
                values.as_mut_ptr()
            );
            assert_eq!(
                std::slice::from_raw_parts(max_sys::M_getTensorData(*raw).cast::<u8>(), 4),
                values
            );
            m_ext_free_raw_input_array(raw, count);
            max_sys::M_freeAsyncTensorMap(map);
            max_sys::M_freeRuntimeContext(context);
            max_sys::M_freeDevice(cpu);
            max_sys::M_freeStatus(status);
        }
    }

    #[test]
    fn capture_output_map_preserves_aliases_specs_and_owner() {
        // SAFETY: the owning CPU tensor remains alive until every borrowed
        // wrapper is dropped. Raw arrays are created and consumed by the shim.
        unsafe {
            let status = max_sys::M_newStatus();
            let cpu = max_sys::M_newDevice(max_sys::M_DeviceType::M_HOST, 0, status);
            assert_eq!(max_sys::M_isError(status), 0);
            let config = max_sys::M_newRuntimeConfig();
            max_sys::M_runtimeConfigAddDevice(config, cpu);
            let context = max_sys::M_newRuntimeContext(config, status);
            max_sys::M_freeRuntimeConfig(config);
            assert_eq!(max_sys::M_isError(status), 0);

            let shape = [2_i64, 3];
            let owner = m_ext_device_alloc_tensor(
                cpu,
                shape.as_ptr(),
                shape.len(),
                max_sys::M_Dtype::M_FLOAT32,
            );
            assert!(!owner.is_null());
            let values = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
            let data = max_sys::M_getTensorData(owner);
            std::ptr::copy_nonoverlapping(
                values.as_ptr(),
                data.cast::<f32>().cast_mut(),
                values.len(),
            );

            let inputs = max_sys::M_newAsyncTensorMap(context);
            m_ext_map_init_input_slots(inputs, 2);
            m_ext_map_wire_slot(inputs, 0, owner);
            m_ext_map_wire_slot(inputs, 1, owner);
            let mut count = 0;
            let raw = m_ext_map_to_raw_input_array(inputs, &raw mut count);
            assert_eq!(count, 2);
            assert!(!raw.is_null());
            max_sys::M_freeAsyncTensorMap(inputs);

            let outputs = max_sys::M_newAsyncTensorMap(context);
            m_ext_map_populate_capture_outputs(outputs, ptr::null_mut(), 2);
            m_ext_map_populate_capture_outputs(outputs, raw, count);
            for name in [c"output0", c"output1"] {
                let tensor = max_sys::M_getTensorByNameFrom(outputs, name.as_ptr(), status);
                assert_eq!(max_sys::M_isError(status), 0);
                assert!(!tensor.is_null());
                assert_eq!(max_sys::M_getTensorData(tensor), data);
                assert_eq!(max_sys::M_getTensorNumElements(tensor), values.len());
                let spec = max_sys::M_getTensorSpec(tensor);
                assert!(!spec.is_null());
                assert_eq!(max_sys::M_getRank(spec), 2);
                assert_eq!(max_sys::M_getDimAt(spec, 0), shape[0]);
                assert_eq!(max_sys::M_getDimAt(spec, 1), shape[1]);
                assert_eq!(max_sys::M_getDtype(spec), max_sys::M_Dtype::M_FLOAT32);
                assert_eq!(
                    max_sys::M_getDeviceTypeFromSpec(spec),
                    max_sys::M_DeviceType::M_HOST,
                );
                assert_eq!(max_sys::M_getDeviceIdFromSpec(spec), 0);
                max_sys::M_freeTensorSpec(spec);
                max_sys::M_freeTensor(tensor);
            }
            max_sys::M_freeAsyncTensorMap(outputs);
            assert_eq!(
                std::slice::from_raw_parts(
                    max_sys::M_getTensorData(owner).cast::<f32>(),
                    values.len(),
                ),
                values,
            );

            // A failed map allocation must still consume the raw output array.
            let inputs = max_sys::M_newAsyncTensorMap(context);
            m_ext_map_init_input_slots(inputs, 1);
            m_ext_map_wire_slot(inputs, 0, owner);
            let raw = m_ext_map_to_raw_input_array(inputs, &raw mut count);
            max_sys::M_freeAsyncTensorMap(inputs);
            m_ext_map_populate_capture_outputs(ptr::null_mut(), raw, count);
            max_sys::M_freeTensor(owner);
            max_sys::M_freeRuntimeContext(context);
            max_sys::M_freeDevice(cpu);
            max_sys::M_freeStatus(status);
        }
    }

    /// Device-buffer branch of `m_ext_map_populate_capture_outputs` (the
    /// `createBufferOwning(owning=false)` arm in shim.cpp): borrowed device
    /// storages must alias the owning GPU tensor's memory, carry its spec
    /// (with `M_ACCELERATOR` device info), and leave the owner's bytes
    /// intact. Mirrors
    /// `capture_output_map_preserves_aliases_specs_and_owner`, which covers
    /// only the host branch.
    #[test]
    #[ignore = "requires a GPU; run //max/mach/crates/max-sys-internal:max-sys-internal_gpu_test"]
    fn capture_output_map_device_branch_borrows_gpu_buffers() {
        use max_sys::{
            M_freeAsyncTensorMap, M_freeDevice, M_freeStatus, M_freeTensor, M_freeTensorSpec,
            M_getDeviceIdFromSpec, M_getDeviceTypeFromSpec, M_getDimAt, M_getDtype, M_getRank,
            M_getTensorByNameFrom, M_getTensorData, M_getTensorNumElements, M_getTensorSpec,
            M_isError, M_newDevice, M_newRuntimeConfig, M_newRuntimeContext, M_newStatus,
        };
        // SAFETY: the owning GPU tensor stays alive until every borrowed
        // wrapper is dropped; raw arrays are created and consumed by the shim.
        unsafe {
            let status = M_newStatus();
            let gpu = M_newDevice(max_sys::M_DeviceType::M_ACCELERATOR, 0, status);
            assert_eq!(M_isError(status), 0, "M_newDevice failed");
            let config = M_newRuntimeConfig();
            max_sys::M_runtimeConfigAddDevice(config, gpu);
            let context = M_newRuntimeContext(config, status);
            max_sys::M_freeRuntimeConfig(config);
            assert_eq!(M_isError(status), 0);

            let shape = [2_i64, 3];
            let owner = m_ext_device_alloc_tensor(
                gpu,
                shape.as_ptr(),
                shape.len(),
                max_sys::M_Dtype::M_FLOAT32,
            );
            assert!(!owner.is_null());
            let values = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
            let data = M_getTensorData(owner);
            assert!(!data.is_null());

            let inputs = max_sys::M_newAsyncTensorMap(context);
            m_ext_map_init_input_slots(inputs, 2);
            m_ext_map_wire_slot(inputs, 0, owner);
            m_ext_map_wire_slot(inputs, 1, owner);
            let mut count = 0;
            let raw = m_ext_map_to_raw_input_array(inputs, &raw mut count);
            assert_eq!(count, 2);
            assert!(!raw.is_null());
            M_freeAsyncTensorMap(inputs);

            let outputs = max_sys::M_newAsyncTensorMap(context);
            m_ext_map_populate_capture_outputs(outputs, raw, count);
            for name in [c"output0", c"output1"] {
                let tensor = M_getTensorByNameFrom(outputs, name.as_ptr(), status);
                assert_eq!(M_isError(status), 0);
                assert!(!tensor.is_null());
                // Borrowed, not copied: the wrapper points at the owner's
                // device memory.
                assert_eq!(M_getTensorData(tensor), data);
                assert_eq!(M_getTensorNumElements(tensor), values.len());
                let spec = M_getTensorSpec(tensor);
                assert!(!spec.is_null());
                assert_eq!(M_getRank(spec), 2);
                assert_eq!(M_getDimAt(spec, 0), shape[0]);
                assert_eq!(M_getDimAt(spec, 1), shape[1]);
                assert_eq!(M_getDtype(spec), max_sys::M_Dtype::M_FLOAT32);
                // The device branch preserves accelerator device info.
                assert_eq!(
                    M_getDeviceTypeFromSpec(spec),
                    max_sys::M_DeviceType::M_ACCELERATOR,
                );
                assert_eq!(M_getDeviceIdFromSpec(spec), 0);
                M_freeTensorSpec(spec);
                M_freeTensor(tensor);
            }
            M_freeAsyncTensorMap(outputs);

            // The null-map branch must still consume the raw output array.
            let inputs = max_sys::M_newAsyncTensorMap(context);
            m_ext_map_init_input_slots(inputs, 1);
            m_ext_map_wire_slot(inputs, 0, owner);
            let raw = m_ext_map_to_raw_input_array(inputs, &raw mut count);
            M_freeAsyncTensorMap(inputs);
            m_ext_map_populate_capture_outputs(ptr::null_mut(), raw, count);

            M_freeTensor(owner);
            max_sys::M_freeRuntimeContext(context);
            M_freeDevice(gpu);
            M_freeStatus(status);
        }
    }

    /// Round-trips `m_ext_device_stream_handle` against a real GPU
    /// device created through the public C API.
    /// A non-zero return proves the shim resolves
    /// `M_Device::context->stream()` end-to-end on a real
    /// `M::Driver::DeviceContext`.
    #[test]
    #[ignore = "requires a GPU; run //max/mach/crates/max-sys-internal:max-sys-internal_gpu_test"]
    fn stream_handle_real_gpu_returns_nonzero() {
        use max_sys::{M_freeDevice, M_freeStatus, M_isError, M_newDevice, M_newStatus};
        unsafe {
            let status = M_newStatus();
            let device = M_newDevice(max_sys::M_DeviceType::M_ACCELERATOR, 0, status);
            assert_eq!(M_isError(status), 0, "M_newDevice failed");
            let handle = m_ext_device_stream_handle(device);
            assert!(handle != 0, "expected a nonzero CUstream handle, got 0");
            M_freeDevice(device);
            M_freeStatus(status);
        }
    }
}

#[cfg(test)]
mod pp_transport_gpu_tests;
