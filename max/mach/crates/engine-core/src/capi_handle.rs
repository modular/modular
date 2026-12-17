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
//! Move-only RAII wrappers for the MAX C-API opaque pointer types.
//!
//! [`CAPIHandle`] is generic over the wrapped type `T` and a [`Deleter`]
//! `D` carried at the type level, so each handle is one pointer wide
//! with no per-instance function pointer. Ten type aliases bind the
//! matching `M_free*` destructor per MAX C handle.

use std::{marker::PhantomData, ptr};

use max_sys::{
    M_AsyncCompiledModel, M_AsyncModel, M_AsyncTensor, M_AsyncTensorMap, M_CompileConfig, M_Device,
    M_RuntimeConfig, M_RuntimeContext, M_Status, M_TensorSpec, M_WeightsRegistry,
    M_freeAsyncTensorMap, M_freeCompileConfig, M_freeCompiledModel, M_freeDevice, M_freeModel,
    M_freeRuntimeConfig, M_freeRuntimeContext, M_freeStatus, M_freeTensor, M_freeTensorSpec,
    M_freeWeightsRegistry,
};

/// Type-level deleter for a C-API opaque pointer.
///
/// One implementor exists per MAX C handle (the `Free*` ZST tags below).
///
/// # Safety
///
/// Implementors guarantee `free` is the matching `M_free*` destructor
/// for pointers returned by the corresponding `M_new*` constructor.
pub unsafe trait Deleter<T> {
    /// Release the underlying handle.
    ///
    /// # Safety
    ///
    /// `ptr` must be non-null and previously returned by the matching
    /// `M_new*` constructor, or come from a [`CAPIHandle::release`]
    /// that transferred ownership out.
    unsafe fn free(ptr: *mut T);
}

/// Move-only RAII wrapper around a MAX C-API opaque pointer.
///
/// On [`Drop`], invokes the deleter `D` if the wrapped pointer is
/// non-null. The wrapper is `Send` (one thread of ownership transfer
/// is safe) but **not** `Sync` — `as_ptr(&self)` plus shared cross-
/// thread access would let two threads obtain the raw pointer and
/// concurrently call MAX entry points that mutate handle-internal
/// state. Container types like `engine_rt::RuntimeBridge` opt into
/// `Sync` themselves with a documented thread-of-ownership invariant.
pub struct CAPIHandle<T, D: Deleter<T>> {
    ptr: *mut T,
    _phantom: PhantomData<fn() -> D>,
}

/// Low-bit tag marking a handle as a test-only non-owning sentinel.
/// Real MAX/heap pointers are at least 8-byte aligned, so the low bit
/// is unused; a `1` here means [`CAPIHandle::drop`] must skip the
/// deleter. Production code never sets it.
#[cfg(feature = "test-util")]
const TEST_SENTINEL_TAG: usize = 1;

/// Returns `true` when `ptr` is a tagged test sentinel. Compiles to a
/// constant `false` in production builds — `is_test_sentinel` is only
/// defined with the `test-util` feature on, and the call sites in
/// [`CAPIHandle::drop`] / [`CAPIHandle::reset`] are gated identically,
/// so production `Drop` semantics are byte-identical to pre-sentinel.
#[cfg(feature = "test-util")]
#[inline]
fn is_test_sentinel<T>(ptr: *const T) -> bool {
    (ptr as usize) & TEST_SENTINEL_TAG != 0
}

impl<T, D: Deleter<T>> CAPIHandle<T, D> {
    /// Take ownership of `ptr`. Passing a null pointer is allowed and
    /// produces a handle equivalent to [`CAPIHandle::null`].
    #[must_use]
    pub fn new(ptr: *mut T) -> Self {
        Self {
            ptr,
            _phantom: PhantomData,
        }
    }

    /// Test-only constructor: returns a handle holding a tagged
    /// sentinel pointer whose [`Drop`] skips the deleter. Two
    /// sentinels with the same `id` carry the same [`as_ptr`] value,
    /// so tests can verify that a specific handle was wired to a
    /// specific slot.
    ///
    /// The returned pointer must never be dereferenced or passed to
    /// MAX entry points — its low bit is set, so any such use would
    /// produce undefined behaviour. Reserved for fake-bridge unit
    /// tests; gated on the `test-util` feature so production builds
    /// can't reach it.
    #[cfg(feature = "test-util")]
    #[must_use]
    pub fn test_sentinel(id: u32) -> Self {
        let val = ((id as usize) << 3) | TEST_SENTINEL_TAG;
        Self::new(val as *mut T)
    }

    /// Construct a null handle. Dropping it is a no-op.
    #[must_use]
    pub fn null() -> Self {
        Self::new(ptr::null_mut())
    }

    /// Borrow the underlying pointer without transferring ownership.
    /// The handle continues to own the pointer; callers must not free
    /// it.
    #[must_use]
    pub fn as_ptr(&self) -> *mut T {
        self.ptr
    }

    /// Returns `true` when the wrapper holds the null pointer.
    #[must_use]
    pub fn is_null(&self) -> bool {
        self.ptr.is_null()
    }

    /// Transfer ownership out of the wrapper. The caller becomes
    /// responsible for calling the matching `M_free*` on the returned
    /// pointer; the wrapper is reset to null without invoking the
    /// deleter.
    #[must_use]
    pub fn release(mut self) -> *mut T {
        let tmp = self.ptr;
        self.ptr = ptr::null_mut();
        tmp
    }

    /// Replace the wrapped pointer, freeing the previous one (if any)
    /// first.
    ///
    /// Passing the result of [`as_ptr`](Self::as_ptr) of the same
    /// handle frees the pointer and then re-installs the freed
    /// address, leaving the handle dangling. Use [`release`](Self::release)
    /// to extract a pointer without freeing it.
    pub fn reset(&mut self, ptr: *mut T) {
        if !self.ptr.is_null() {
            #[cfg(feature = "test-util")]
            if is_test_sentinel(self.ptr) {
                self.ptr = ptr;
                return;
            }
            // SAFETY: `D` is the deleter for the pointer this handle owns.
            unsafe { D::free(self.ptr) };
        }
        self.ptr = ptr;
    }
}

impl<T, D: Deleter<T>> Default for CAPIHandle<T, D> {
    fn default() -> Self {
        Self::null()
    }
}

impl<T, D: Deleter<T>> Drop for CAPIHandle<T, D> {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        #[cfg(feature = "test-util")]
        if is_test_sentinel(self.ptr) {
            return;
        }
        // SAFETY: `D` is the deleter for the pointer this handle owns.
        unsafe { D::free(self.ptr) };
    }
}

// MAX C handles transfer ownership cleanly across threads but are not
// reentrant from a shared reference: `as_ptr(&self)` plus `Sync` would
// let two threads obtain the raw pointer and concurrently call a
// MAX C entry point that mutates handle-internal state. Aggregating
// containers like `RuntimeBridge` opt into `Sync` themselves with a
// documented thread-of-ownership invariant.
//
// SAFETY: the wrapper holds a raw pointer; transfer of ownership
// between threads is safe because no concurrent shared access is
// possible without an explicit container opt-in.
unsafe impl<T, D: Deleter<T>> Send for CAPIHandle<T, D> {}

// ===== Deleter tags =====
//
// One zero-sized tag per MAX C handle type, each binding its `M_free*`
// destructor to `T` at the type level.

/// Deleter tag for [`max_sys::M_Status`] handles.
pub struct FreeStatus;
unsafe impl Deleter<M_Status> for FreeStatus {
    unsafe fn free(ptr: *mut M_Status) {
        // SAFETY: caller upholds the `Deleter` trait invariant.
        unsafe { M_freeStatus(ptr) }
    }
}

/// Deleter tag for [`max_sys::M_RuntimeConfig`] handles.
pub struct FreeRuntimeConfig;
unsafe impl Deleter<M_RuntimeConfig> for FreeRuntimeConfig {
    unsafe fn free(ptr: *mut M_RuntimeConfig) {
        // SAFETY: caller upholds the `Deleter` trait invariant.
        unsafe { M_freeRuntimeConfig(ptr) }
    }
}

/// Deleter tag for [`max_sys::M_RuntimeContext`] handles.
pub struct FreeRuntimeContext;
unsafe impl Deleter<M_RuntimeContext> for FreeRuntimeContext {
    unsafe fn free(ptr: *mut M_RuntimeContext) {
        // SAFETY: caller upholds the `Deleter` trait invariant.
        unsafe { M_freeRuntimeContext(ptr) }
    }
}

/// Deleter tag for [`max_sys::M_Device`] handles.
pub struct FreeDevice;
unsafe impl Deleter<M_Device> for FreeDevice {
    unsafe fn free(ptr: *mut M_Device) {
        // SAFETY: caller upholds the `Deleter` trait invariant.
        unsafe { M_freeDevice(ptr) }
    }
}

/// Deleter tag for [`max_sys::M_AsyncCompiledModel`] handles.
pub struct FreeCompiledModel;
unsafe impl Deleter<M_AsyncCompiledModel> for FreeCompiledModel {
    unsafe fn free(ptr: *mut M_AsyncCompiledModel) {
        // SAFETY: caller upholds the `Deleter` trait invariant.
        unsafe { M_freeCompiledModel(ptr) }
    }
}

/// Deleter tag for [`max_sys::M_AsyncModel`] handles.
pub struct FreeModel;
unsafe impl Deleter<M_AsyncModel> for FreeModel {
    unsafe fn free(ptr: *mut M_AsyncModel) {
        // SAFETY: caller upholds the `Deleter` trait invariant.
        unsafe { M_freeModel(ptr) }
    }
}

/// Deleter tag for [`max_sys::M_WeightsRegistry`] handles.
pub struct FreeWeightsRegistry;
unsafe impl Deleter<M_WeightsRegistry> for FreeWeightsRegistry {
    unsafe fn free(ptr: *mut M_WeightsRegistry) {
        // SAFETY: caller upholds the `Deleter` trait invariant.
        unsafe { M_freeWeightsRegistry(ptr) }
    }
}

/// Deleter tag for [`max_sys::M_AsyncTensor`] handles.
pub struct FreeTensor;
unsafe impl Deleter<M_AsyncTensor> for FreeTensor {
    unsafe fn free(ptr: *mut M_AsyncTensor) {
        // SAFETY: caller upholds the `Deleter` trait invariant.
        unsafe { M_freeTensor(ptr) }
    }
}

/// Deleter tag for [`max_sys::M_AsyncTensorMap`] handles.
pub struct FreeAsyncTensorMap;
unsafe impl Deleter<M_AsyncTensorMap> for FreeAsyncTensorMap {
    unsafe fn free(ptr: *mut M_AsyncTensorMap) {
        // SAFETY: caller upholds the `Deleter` trait invariant.
        unsafe { M_freeAsyncTensorMap(ptr) }
    }
}

/// Deleter tag for [`max_sys::M_CompileConfig`] handles.
pub struct FreeCompileConfig;
unsafe impl Deleter<M_CompileConfig> for FreeCompileConfig {
    unsafe fn free(ptr: *mut M_CompileConfig) {
        // SAFETY: caller upholds the `Deleter` trait invariant.
        unsafe { M_freeCompileConfig(ptr) }
    }
}

/// Deleter tag for [`max_sys::M_TensorSpec`] handles.
pub struct FreeTensorSpec;
unsafe impl Deleter<M_TensorSpec> for FreeTensorSpec {
    unsafe fn free(ptr: *mut M_TensorSpec) {
        // SAFETY: caller upholds the `Deleter` trait invariant.
        unsafe { M_freeTensorSpec(ptr) }
    }
}

// ===== Type aliases =====

/// RAII wrapper for [`max_sys::M_Status`].
pub type StatusHandle = CAPIHandle<M_Status, FreeStatus>;

/// RAII wrapper for [`max_sys::M_RuntimeConfig`].
pub type RuntimeConfigHandle = CAPIHandle<M_RuntimeConfig, FreeRuntimeConfig>;

/// RAII wrapper for [`max_sys::M_RuntimeContext`].
pub type RuntimeContextHandle = CAPIHandle<M_RuntimeContext, FreeRuntimeContext>;

/// RAII wrapper for [`max_sys::M_Device`].
pub type DeviceHandle = CAPIHandle<M_Device, FreeDevice>;

/// RAII wrapper for [`max_sys::M_AsyncCompiledModel`].
pub type CompiledModelHandle = CAPIHandle<M_AsyncCompiledModel, FreeCompiledModel>;

/// RAII wrapper for [`max_sys::M_AsyncModel`].
pub type ModelHandle = CAPIHandle<M_AsyncModel, FreeModel>;

/// RAII wrapper for [`max_sys::M_WeightsRegistry`].
pub type WeightsRegistryHandle = CAPIHandle<M_WeightsRegistry, FreeWeightsRegistry>;

/// RAII wrapper for [`max_sys::M_AsyncTensor`].
pub type TensorHandle = CAPIHandle<M_AsyncTensor, FreeTensor>;

/// RAII wrapper for [`max_sys::M_AsyncTensorMap`].
pub type TensorMapHandle = CAPIHandle<M_AsyncTensorMap, FreeAsyncTensorMap>;

/// RAII wrapper for [`max_sys::M_TensorSpec`].
pub type TensorSpecHandle = CAPIHandle<M_TensorSpec, FreeTensorSpec>;

/// RAII wrapper for [`max_sys::M_CompileConfig`].
///
/// Ownership transfers into `M_compileModel{,Sync}` via
/// [`CAPIHandle::release`]; the wrapper guards against leaks on any
/// failure path that runs before the compile call (e.g. an error
/// inside `M_setModelPath`).
pub type CompileConfigHandle = CAPIHandle<M_CompileConfig, FreeCompileConfig>;

#[cfg(test)]
mod tests {
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        sync::atomic::{AtomicUsize, Ordering},
    };

    use super::*;

    #[test]
    fn default_is_null() {
        let h: TensorHandle = TensorHandle::default();
        assert!(h.is_null());
    }

    #[test]
    fn null_handle_drops_without_freeing() {
        let _h: StatusHandle = StatusHandle::default();
    }

    /// Declares a counting deleter with its own free-counter. Each RAII test
    /// below owns one, so parallel test threads can't race each other's
    /// counter reads (the sentinel tests at the bottom already isolate
    /// theirs for the same reason) and assertions can use absolute counts.
    macro_rules! counting_deleter {
        ($deleter:ident, $count:ident) => {
            struct $deleter;
            static $count: AtomicUsize = AtomicUsize::new(0);
            unsafe impl Deleter<usize> for $deleter {
                unsafe fn free(_ptr: *mut usize) {
                    $count.fetch_add(1, Ordering::SeqCst);
                }
            }
        };
    }

    /// A `release()` followed by drop must invoke the deleter zero
    /// times.
    #[test]
    fn release_does_not_invoke_deleter() {
        counting_deleter!(ReleaseDeleter, RELEASE_FREES);
        let mut sentinel: usize = 0;
        let raw: *mut usize = &raw mut sentinel;
        let h = CAPIHandle::<usize, ReleaseDeleter>::new(raw);
        let returned = h.release();
        assert_eq!(returned, raw);
        assert_eq!(RELEASE_FREES.load(Ordering::SeqCst), 0);
    }

    /// `reset(ptr)` must invoke the deleter once on the previous
    /// non-null pointer; a final drop on the new non-null pointer
    /// invokes it a second time.
    #[test]
    fn reset_invokes_deleter_on_previous_pointer() {
        counting_deleter!(ResetDeleter, RESET_FREES);
        let mut a: usize = 1;
        let mut b: usize = 2;
        let mut h = CAPIHandle::<usize, ResetDeleter>::new(&raw mut a);
        h.reset(&raw mut b);
        assert_eq!(RESET_FREES.load(Ordering::SeqCst), 1);
        // Dropping `h` here frees the second pointer.
        drop(h);
        assert_eq!(RESET_FREES.load(Ordering::SeqCst), 2);
    }

    /// `reset(null)` from a previously-non-null state still invokes
    /// the deleter once; a final drop on the null state does not.
    #[test]
    fn reset_to_null_invokes_then_silences_deleter() {
        counting_deleter!(ResetNullDeleter, RESET_NULL_FREES);
        let mut sentinel: usize = 0;
        let mut h = CAPIHandle::<usize, ResetNullDeleter>::new(&raw mut sentinel);
        h.reset(std::ptr::null_mut());
        assert_eq!(RESET_NULL_FREES.load(Ordering::SeqCst), 1);
        drop(h);
        assert_eq!(RESET_NULL_FREES.load(Ordering::SeqCst), 1);
    }

    /// Dropping a null handle never calls the deleter.
    #[test]
    fn drop_on_null_does_not_invoke_deleter() {
        counting_deleter!(DropNullDeleter, DROP_NULL_FREES);
        drop(CAPIHandle::<usize, DropNullDeleter>::default());
        assert_eq!(DROP_NULL_FREES.load(Ordering::SeqCst), 0);
    }

    /// A panic that unwinds past a live handle must run the deleter exactly
    /// once — not zero times (the handle would leak the pointer it owns) and
    /// not twice (the unwind consumes the handle, so nothing may free it
    /// again). Every other test here drops its handle on a normal path, so
    /// without this one the `Drop` impl is never exercised during an unwind.
    #[test]
    fn unwinding_past_a_live_handle_frees_exactly_once() {
        counting_deleter!(UnwindDeleter, UNWIND_FREES);
        let mut backing: usize = 0;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let _h = CAPIHandle::<usize, UnwindDeleter>::new(&raw mut backing);
            panic!("unwind past a live handle");
        }));
        assert!(outcome.is_err(), "the closure panicked");
        assert_eq!(UNWIND_FREES.load(Ordering::SeqCst), 1);
    }

    /// Sentinel tests use their own deleter + counter, like the RAII tests
    /// above, so parallel tests never share a counter.
    #[cfg(feature = "test-util")]
    struct SentinelDeleter;
    #[cfg(feature = "test-util")]
    static SENTINEL_FREE_COUNT: AtomicUsize = AtomicUsize::new(0);
    #[cfg(feature = "test-util")]
    unsafe impl Deleter<usize> for SentinelDeleter {
        unsafe fn free(_ptr: *mut usize) {
            SENTINEL_FREE_COUNT.fetch_add(1, Ordering::SeqCst);
        }
    }
    #[cfg(feature = "test-util")]
    type SentinelHandle = CAPIHandle<usize, SentinelDeleter>;

    #[cfg(feature = "test-util")]
    #[test]
    fn test_sentinel_skips_deleter_on_drop_and_reset() {
        let before = SENTINEL_FREE_COUNT.load(Ordering::SeqCst);

        let h = SentinelHandle::test_sentinel(7);
        assert!(!h.is_null(), "sentinel handle reports non-null");
        assert!(
            is_test_sentinel(h.as_ptr()),
            "sentinel pointer carries the tag bit"
        );

        // Two sentinels with the same id are pointer-equal — tests
        // depend on this to assert "this slot was wired with handle N".
        let h2 = SentinelHandle::test_sentinel(7);
        assert_eq!(h.as_ptr(), h2.as_ptr());
        // Different ids produce different pointer values.
        let h3 = SentinelHandle::test_sentinel(8);
        assert_ne!(h.as_ptr(), h3.as_ptr());

        // Dropping the sentinels skips the deleter.
        drop(h);
        drop(h2);
        drop(h3);
        assert_eq!(SENTINEL_FREE_COUNT.load(Ordering::SeqCst), before);

        // `reset(real_ptr)` on a sentinel also skips the deleter for
        // the previous pointer, then takes ownership of the new one.
        let mut owner = SentinelHandle::test_sentinel(11);
        let mut backing: usize = 42;
        owner.reset(&raw mut backing);
        assert_eq!(SENTINEL_FREE_COUNT.load(Ordering::SeqCst), before);
        drop(owner); // frees `backing` exactly once
        assert_eq!(SENTINEL_FREE_COUNT.load(Ordering::SeqCst), before + 1);
    }
}
