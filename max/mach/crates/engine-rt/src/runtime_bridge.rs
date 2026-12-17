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
//! Engine-side bridge to the MAX runtime.
//!
//! [`RuntimeBridge`] owns every MAX C handle used by the engine —
//! devices, runtime context, model handles, and the per-execution
//! status object — and is the only component allowed to call into MAX
//! / MLRT internals through [`max_sys_internal`].
//!
//! Handles are grouped into nested layers ([`Devices`] → [`Runtime`] →
//! [`Loaded`] → `RuntimeBridge`) that mirror the MAX teardown
//! dependency graph: model handles freed before runtime context, runtime
//! context before its devices. Rust drops struct fields top-to-bottom,
//! so the layering type-encodes the destruction order and removes the
//! "do not reorder fields" footgun from the C++ original.

// The long init routines and default-then-fill test fixtures are inherent to
// bridge setup. The size <-> MAX C ABI casts (i32 device ordinals, i64 tensor
// shapes/byte counts) are annotated per function so a stray cast elsewhere in
// the module still lints.
#![allow(
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::field_reassign_with_default
)]

use std::{
    collections::BTreeMap,
    ffi::{CStr, CString, c_char, c_int, c_void},
    path::{Path, PathBuf},
    time::Instant,
};

use engine_core::{
    AsyncExecToken, CompileConfigHandle, CompiledModelHandle, Config, DeclaredDevice,
    DeclaredTensor, DeviceEventToken, DeviceFence, DeviceHandle, Dtype, HostPadToken,
    HostRegionToken, HostTask, ModelHandle, ModelParams, PeerCopyEngine, RuntimeContextHandle,
    StatusHandle, TensorHandle, TensorMapHandle, TensorRangeCopy, TensorSide, TensorSpecHandle,
    WeightsRegistryHandle, phase, phase::Phase,
};
use engine_safetensors::{AdaptedWeight, WeightLoader, contract, prefetch_files};
use max_sys::{
    M_AsyncCompiledModel, M_Device, M_DeviceType, M_borrowTensorInto, M_captureModelSync,
    M_compileModelSync, M_copyTensorToDevice, M_executeModelSync, M_getDeviceId, M_getDimAt,
    M_getError, M_getRank, M_getTensorByNameFrom, M_getTensorData, M_getTensorDevice,
    M_getTensorNumElements, M_getTensorSpec, M_getTensorType, M_initModel, M_isError,
    M_isHostDevice, M_newAsyncTensorMap, M_newCompileConfig, M_newDevice, M_newRuntimeConfig,
    M_newRuntimeContext, M_newStatus, M_newTensorSpec, M_newWeightsRegistry,
    M_releaseCapturedGraphs, M_replayModelSync, M_runtimeConfigAddDevice, M_setModelPath,
    M_synchronizeDevice, M_tensorFromDriverBuffer, M_waitForModel,
};
use max_sys_internal::{
    MExtAsyncExec, MExtDeviceKind, MExtTensorDecl, MExtTensorSide, m_ext_async_exec_free,
    m_ext_await_async_results, m_ext_device_alloc_tensor, m_ext_execute_chained_async_keep,
    m_ext_execute_chained_async_multi, m_ext_execute_model_async, m_ext_free_raw_input_array,
    m_ext_init_named_model, m_ext_last_launch_error, m_ext_map_init_input_slots,
    m_ext_map_populate_capture_outputs, m_ext_map_to_raw_input_array,
    m_ext_map_wire_scalar_borrowed, m_ext_map_wire_slot, m_ext_model_device_refs,
    m_ext_model_named_spec_input_info, m_ext_model_spec_input_info, m_ext_model_tensor_decls,
    m_ext_tensor_create_view, m_ext_tensor_create_view_at,
};
use tracing::{debug, error, info, warn};

use crate::driver::{self, Buffer, DriverDevices, DriverError, DriverView, Event, tensor_view};

/// Free thunk for [`AsyncExecToken`]: the engine-core token's `Drop` calls this
/// through a function pointer, so engine-core never references the shim symbol
/// directly (its test binary can't link the shim). Bridges the opaque token
/// back to the shim's `MExtAsyncExec` destructor.
///
/// # Safety
/// `ptr` must be a live `MExtAsyncExec*` from `m_ext_execute_model_async` or a
/// chained launch, not yet consumed/freed.
unsafe fn async_exec_free_thunk(ptr: *mut c_void) {
    unsafe { m_ext_async_exec_free(ptr.cast::<MExtAsyncExec>()) };
}

/// Fallback used when the device reports no multiprocessor count. Matches the
/// C++ prototype's hard-coded fallback for an H100, which is why it is an
/// NVIDIA figure: it stands in for a failed query, not for a vendor.
const DEFAULT_GPU_SM_COUNT: usize = 132;

// Keep these offsets synchronized with `max.nn.legacy.comm.allreduce.Signals`;
// a mismatch silently corrupts Lamport state.
const LAMPORT_REGION_OFFSET: usize = 8 * 3 * 1024 * 8 * 4 + 16;
const LAMPORT_REGION_BYTES: usize = 3 * 8 * 1024 * 1024;
/// The fp32 `-0.0` Lamport "unwritten" sentinel as a uint32.
const LAMPORT_SENTINEL_U32: u32 = 0x8000_0000;

/// Initializes a TP signal buffer; `+0.0` would appear written and race the first collective.
fn signal_buffer_host_init(bytes: usize) -> Vec<u8> {
    let mut host = vec![0u8; bytes];
    let start = LAMPORT_REGION_OFFSET.min(bytes);
    let end = (LAMPORT_REGION_OFFSET + LAMPORT_REGION_BYTES).min(bytes);
    for chunk in host[start..end].as_chunks_mut::<4>().0.iter_mut() {
        chunk.copy_from_slice(&LAMPORT_SENTINEL_U32.to_ne_bytes());
    }
    host
}

/// Strip the first matching prefix (if any) and apply any configured
/// substring replacements (in order). Used at weight-load time to map
/// safetensors weight names onto what the MEF expects.
///
/// Extracted from the closure inside [`RuntimeBridge::initialize`] so the
/// rule can be unit-tested without exposing it as crate API. Shared by the
/// main-model load here and the executor's spec/vision MEF loads, so all
/// three apply the registry's rename table with identical semantics
/// (first-matching-prefix strip, then each replacement applied in order to
/// every occurrence).
#[must_use]
pub(crate) fn transform_weight_name(
    name: &str,
    prefixes: &[String],
    replacements: &[(String, String)],
) -> String {
    let stripped = {
        let mut out = name;
        for prefix in prefixes {
            if !prefix.is_empty() && name.starts_with(prefix.as_str()) {
                out = &name[prefix.len()..];
                break;
            }
        }
        out.to_owned()
    };
    replacements.iter().fold(stripped, |acc, (from, to)| {
        acc.replace(from.as_str(), to.as_str())
    })
}

/// First repeated accelerator ordinal in `ordinals`, if any. MAX keys its
/// device map by `DeviceRef.id == physical ordinal`, so a duplicate collapses
/// to one keyed entry and under-registers the device count — callers reject it
/// before registration.
fn duplicate_ordinal(ordinals: &[usize]) -> Option<usize> {
    let mut seen = std::collections::HashSet::new();
    ordinals.iter().copied().find(|&o| !seen.insert(o))
}

/// Ordered pairs `(from, to)` of distinct devices among `count` where
/// `can_reach(from, to)` reports that `from` can address `to`'s memory.
/// Each direction is queried, since reachability can differ by direction.
fn reachable_edges<F>(count: usize, mut can_reach: F) -> Result<Vec<(usize, usize)>, String>
where
    F: FnMut(usize, usize) -> Result<bool, String>,
{
    let mut edges = Vec::new();
    for from in 0..count {
        for to in 0..count {
            if from != to && can_reach(from, to)? {
                edges.push((from, to));
            }
        }
    }
    Ok(edges)
}

/// Enable-all runs unless no device reaches another. With some pairs
/// unreachable it still runs and fails, as it does without this check.
fn should_enable_all(edges: &[(usize, usize)]) -> bool {
    !edges.is_empty()
}

/// Enables peer access between the accelerators at `ordinals`, which `capi`
/// holds in the same order when the device-query slice runs on the C
/// interface. Returns whether peer access is available.
///
/// Skips the enable-all call when no device reaches another, so accelerators
/// without peer access can serve.
fn configure_peer_access(ordinals: &[usize], driver: &DriverDevices) -> Result<bool, String> {
    if ordinals.len() < 2 {
        return Ok(true);
    }
    let edges = reachable_edges(ordinals.len(), |from, to| {
        driver
            .device(from)
            .can_access(driver.device(to))
            .map_err(|err| {
                format!(
                    "cannot query whether GPU {} reaches GPU {}: {err}",
                    ordinals[from], ordinals[to]
                )
            })
    })?;
    if !should_enable_all(&edges) {
        warn!(
            ?ordinals,
            "peer access is unavailable between the {} devices; cross-device copies will not use it",
            ordinals.len()
        );
        return Ok(false);
    }
    driver::enable_all_peer_access()
        .map(|()| true)
        .map_err(|err| err.to_string())
}

/// `(env var, file name)` for the two host-JIT libs the Mojo JIT needs.
const MOJO_COMPILERRT: (&str, &str) = (
    "MODULAR_MOJO_MAX_COMPILERRT_PATH",
    "libKGENCompilerRTShared.so",
);
const MOJO_MGPRT: (&str, &str) = ("MODULAR_MOJO_MAX_MGPRT_PATH", "libMGPRT.so");
/// Point the Mojo JIT at the `compiler_rt` / `mgprt` `.so`s so a host-JIT MEF
/// init block resolves them without bazel runfiles.
///
/// # Call ordering (load-bearing)
/// Mutates process-global env, so it must run before the process spawns ANY
/// thread that reads the environment — including the async runtime's worker
/// threads and telemetry exporters. `engine-cli` / `engine-benchmark` call it at
/// the top of `main` before building the runtime. A direct `Engine` /
/// `RuntimeBridge` embedder MUST do the same (call this first, single-threaded)
/// rather than relying on `RuntimeBridge::initialize`, which now runs on a
/// worker thread where concurrent env mutation is unsound on Unix.
///
/// Override handling is atomic (a build-mixing guard): both vars caller-set is
/// honored as-is; neither set installs the pair resolved from one root (see
/// [`resolve_mojo_jit_libs`]); exactly one set is a startup misconfiguration and
/// panics, because pairing a caller-set lib with a resolved sibling could mix
/// builds. No-ops when nothing resolves (a build with no host-JIT model), so
/// ordinary MEF loads are unaffected.
pub fn ensure_mojo_jit_lib_paths() {
    let compilerrt_set = std::env::var_os(MOJO_COMPILERRT.0).is_some();
    let mgprt_set = std::env::var_os(MOJO_MGPRT.0).is_some();
    match (compilerrt_set, mgprt_set) {
        // Both caller-set: honor them as a pair, resolve nothing.
        (true, true) => {}
        // Exactly one set: a partial override would pair the caller's lib with a
        // resolved sibling from a possibly-different build. Reject fail-fast.
        (true, false) | (false, true) => panic!(
            "host-JIT lib paths must be set as a pair: set both {} and {}, or neither",
            MOJO_COMPILERRT.0, MOJO_MGPRT.0,
        ),
        // Neither set: install the atomically-resolved pair (both from one root).
        (false, false) => {
            if let Some((compilerrt, mgprt)) = resolve_mojo_jit_libs(
                loaded_lib_dir().as_deref(),
                option_env!("MACH_MOJO_COMPILERRT_PATH"),
                option_env!("MACH_MOJO_MGPRT_PATH"),
            ) {
                // SAFETY: callers document (and are responsible for) invoking this
                // before any other thread exists, so there are no concurrent env
                // readers on this process.
                unsafe {
                    std::env::set_var(MOJO_COMPILERRT.0, &compilerrt);
                    std::env::set_var(MOJO_MGPRT.0, &mgprt);
                }
            }
        }
    }
}

/// Resolve BOTH host-JIT libs from a SINGLE verified root, atomically. Prefers
/// the loaded-libmax directory (the release image flattens every `.so` into one
/// dir), else the baked build-tree pair (bazel dev: both derive from one libmax
/// build's solib tree). A root that lacks EITHER lib is rejected as a unit — so
/// libmax / compiler-rt / mgprt never come from different builds. Pure (no env
/// or other global state) so it is unit-testable without the concurrency hazard
/// that `ensure_mojo_jit_lib_paths` guards against.
fn resolve_mojo_jit_libs(
    loaded_dir: Option<&Path>,
    baked_compilerrt: Option<&str>,
    baked_mgprt: Option<&str>,
) -> Option<(PathBuf, PathBuf)> {
    // Runtime root: both libs beside the actually-loaded libmax.
    if let Some(dir) = loaded_dir {
        let compilerrt = dir.join(MOJO_COMPILERRT.1);
        let mgprt = dir.join(MOJO_MGPRT.1);
        if compilerrt.is_file() && mgprt.is_file() {
            return Some((compilerrt, mgprt));
        }
    }
    // Baked pair: both from one libmax build's solib tree, or neither.
    if let (Some(compilerrt), Some(mgprt)) = (baked_compilerrt, baked_mgprt) {
        let compilerrt = PathBuf::from(compilerrt);
        let mgprt = PathBuf::from(mgprt);
        if compilerrt.is_file() && mgprt.is_file() {
            return Some((compilerrt, mgprt));
        }
    }
    None
}

/// Directory of the loaded libmax/shim, via `dladdr` on a known exported symbol
/// (`M_newStatus`). The release image flattens every `.so` into this one dir, so
/// the host-JIT libs are siblings; deriving them from here (rather than an
/// independent build tree) keeps libmax / compiler-rt / mgprt from the same
/// install. Returns `None` if resolution fails.
fn loaded_lib_dir() -> Option<PathBuf> {
    // Field names mirror the C `Dl_info` ABI exactly.
    #[allow(clippy::struct_field_names)]
    #[repr(C)]
    struct DlInfo {
        dli_fname: *const c_char,
        dli_fbase: *mut c_void,
        dli_sname: *const c_char,
        dli_saddr: *mut c_void,
    }
    unsafe extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
    }

    let mut info = DlInfo {
        dli_fname: std::ptr::null(),
        dli_fbase: std::ptr::null_mut(),
        dli_sname: std::ptr::null(),
        dli_saddr: std::ptr::null_mut(),
    };
    // SAFETY: `dladdr` only reads the code address and fills `info`; `M_newStatus`
    // is a resolved libmax/shim symbol whose address is valid for the process.
    let rc = unsafe { dladdr(M_newStatus as *const c_void, &raw mut info) };
    if rc == 0 || info.dli_fname.is_null() {
        return None;
    }
    // SAFETY: on success `dli_fname` points at a NUL-terminated path the loader
    // owns for the process lifetime.
    let fname = unsafe { CStr::from_ptr(info.dli_fname) };
    let path = PathBuf::from(fname.to_string_lossy().into_owned());
    // Canonicalize first: a versioned/loader-facing symlink would otherwise take
    // a parent that lacks the real sibling libs.
    let path = path.canonicalize().unwrap_or(path);
    path.parent().map(Path::to_path_buf)
}

// ===== Layered ownership =====
//
// The MAX teardown graph is: model handles depend on the runtime
// context, the runtime context depends on its devices. Expressing the
// graph as nested structs gets Rust's drop-in-declaration-order rule
// to enforce it for us — there's exactly one valid layering, and the
// compiler refuses to construct an inner layer without its outer
// prerequisites.
//
// Drop order produced (top-to-bottom): `Loaded.model → Loaded.compiled
// → Runtime.forward_event → Runtime.ctx → Runtime.status → Runtime.driver
// → Devices.gpus → Devices.cpu`. `status` is an independent error-code
// workspace; its mid-list position is functionally irrelevant. `driver`
// holds its own context refcounts, so its position is convention only.

/// CPU + accelerator handles plus cached SM count.
struct Devices {
    /// Accelerator handles in registration order. `gpus[0]` is the primary
    /// device every single-GPU deref routes through; extra entries are the
    /// TP devices. Always holds at least one entry (`Default` and
    /// `initialize` both guarantee it).
    gpus: Vec<DeviceHandle>,
    cpu: DeviceHandle,
    /// The raw accelerator ordinals the devices were registered with, in
    /// registration order: the `gpu:<ordinal>` refs MAX's device map keys
    /// on. Kept next to the handles so MEF device-ref validation
    /// (`load_mef`) can compare against what the context actually carries.
    ordinals: Vec<usize>,
    /// SM count of the primary device (`gpus[0]`); TP assumes homogeneous
    /// accelerators.
    sm_count: usize,
}

impl Devices {
    /// Accelerator handle at registration `index`. Index 0 is the primary
    /// device used by every single-GPU path; higher indices are the extra
    /// TP devices. Valid for `index < gpus.len()` post-`initialize`.
    fn gpu_at(&self, index: usize) -> &DeviceHandle {
        &self.gpus[index]
    }
}

impl Default for Devices {
    fn default() -> Self {
        Self {
            gpus: vec![DeviceHandle::default()],
            cpu: DeviceHandle::default(),
            ordinals: Vec::new(),
            sm_count: DEFAULT_GPU_SM_COUNT,
        }
    }
}

/// The host bytes this process may still pin: the node's `MemAvailable`,
/// capped by the container's cgroup headroom, less 1 GiB.
///
/// # Errors
/// The node reports no `MemAvailable`.
pub fn available_host_bytes() -> Result<usize, String> {
    let info = std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
    let mut available = info
        .lines()
        .find_map(|line| {
            line.strip_prefix("MemAvailable:")?
                .split_whitespace()
                .next()?
                .parse::<usize>()
                .ok()?
                .checked_mul(1024)
        })
        .ok_or("MemAvailable unavailable")?;
    // Account for the container's headroom even when the node itself has RAM.
    for root in ["/sys/fs/cgroup", "/sys/fs/cgroup/memory"] {
        let v1 = root.ends_with("/memory");
        let (max, current, reclaimable_key) = if v1 {
            (
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
                "total_inactive_file",
            )
        } else {
            ("memory.max", "memory.current", "inactive_file")
        };
        let read = |file: &str| std::fs::read_to_string(format!("{root}/{file}"));
        if let (Ok(max), Ok(current)) = (read(max), read(current))
            && let Some(headroom) = cgroup_headroom(
                &max,
                &current,
                &read("memory.stat").unwrap_or_default(),
                reclaimable_key,
            )
        {
            available = available.min(headroom);
        }
    }
    Ok(available.saturating_sub(1 << 30))
}

/// A cgroup's headroom: its limit less its charge, where the charge's
/// reclaimable file cache (`reclaimable_key` in `memory.stat`) does not
/// count. `memory.current` charges the checkpoint pages the loader just read,
/// which the kernel releases on demand; `MemAvailable` already discounts them
/// for the node, so the cgroup figure must too or it refuses boots that fit.
/// `None` when the limit is unset (`max`) or unreadable.
fn cgroup_headroom(max: &str, current: &str, stat: &str, reclaimable_key: &str) -> Option<usize> {
    let max = max.trim().parse::<usize>().ok()?;
    let current = current.trim().parse::<usize>().ok()?;
    let reclaimable = stat
        .lines()
        .find_map(|line| {
            let mut fields = line.split_whitespace();
            (fields.next()? == reclaimable_key).then(|| fields.next()?.parse::<usize>().ok())?
        })
        .unwrap_or(0);
    Some(max.saturating_sub(current.saturating_sub(reclaimable)))
}

/// Runtime context + per-execution status, owning the [`Devices`].
#[derive(Default)]
struct Runtime {
    /// Completion event the eager forward gates on. Declared first so it frees
    /// before the context and devices its handle retains.
    forward_event: Option<DeviceEventToken>,
    /// Before `ctx`, so its drop drains the device while MAX still runs it.
    flags: Option<capi::Flags>,
    ctx: RuntimeContextHandle,
    status: StatusHandle,
    /// `None` only before `initialize`.
    driver: Option<DriverDevices>,
    devices: Devices,
    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// `--device-resident-bytes`: held as every device's resident figure,
    /// so the free reading reports `total - resident`.
    device_resident_bytes: Option<u64>,
    /// Set when no device reaches another, so peer access stays off.
    no_peer_access: bool,
}

impl Runtime {
    /// `None` before `initialize` opens the driver C interface.
    fn handles(&self) -> Option<capi::Handles<'_>> {
        self.driver.as_ref().map(|driver| capi::Handles {
            driver,
            ordinals: &self.devices.ordinals,
        })
    }

    /// Stops the process before `initialize`, as a null device handle did.
    fn driver_or_exit(&self, what: &str) -> &DriverDevices {
        self.driver.as_ref().unwrap_or_else(|| {
            error!("{what}: the runtime is not initialized");
            engine_core::exit_now(1);
        })
    }

    fn initialized_handles(&self, what: &str) -> capi::Handles<'_> {
        self.handles()
            .unwrap_or_else(|| panic!("{what}: the runtime is not initialized"))
    }
}

/// Compiled MEF + initialized model handle, owning the [`Runtime`].
#[derive(Default)]
struct Loaded {
    model: ModelHandle,
    /// Held for ownership only — the initialized `model` keeps a
    /// reference into the compiled program, so `compiled` must
    /// outlive `model` (declaration order enforces drop-after-model).
    #[allow(dead_code)]
    compiled: CompiledModelHandle,
    /// Host-resident weight memory the initialized model keeps reading at
    /// EXECUTE time, not just during init: the MEF's host-JIT launch code
    /// loads CPU-resident external constants (per-tensor scale scalars, the
    /// GDN decay scalars) through the registry pointers on
    /// every step. `host_weight_storage` owns adaptation-materialized cast
    /// buffers, `weight_names` the registry name strings, and
    /// `weight_loader` the checkpoint mmaps every borrowed byte pointer
    /// references. Learned on Qwen3.8-27B: freeing these at the end of
    /// `initialize` segfaults the first forward inside JIT frames.
    #[allow(dead_code)]
    host_weight_storage: Vec<Vec<u8>>,
    #[allow(dead_code)]
    weight_names: Vec<CString>,
    /// The model passes its registry to the runtime on every execute, so the
    /// registry lives as long as the model does.
    #[allow(dead_code)]
    weights_registry: WeightsRegistryHandle,
    /// Registries of the models built after `initialize`, with the names
    /// they borrow.
    #[allow(dead_code)]
    secondary_registries: Vec<(WeightsRegistryHandle, Vec<CString>)>,
    #[allow(dead_code)]
    weight_loader: Option<WeightLoader>,
    /// A pipeline stage's `DSpark` draft checkpoint
    /// ([`Config::pipeline_draft_weights`]), whose mmap the `draft.`
    /// registry pointers borrow, like `weight_loader`'s.
    #[allow(dead_code)]
    draft_weight_loader: Option<WeightLoader>,
    /// What the base load captured of the target's weight-registry
    /// contract (registry, shard digests, MEF binding hash) after
    /// [`check_weight_contract`] checked it against the bytes the load
    /// read — so the dKV target term folds what the engine serves
    /// rather than a re-read at identity time. `Unrecorded` when the MEF
    /// ships no sidecar, and on a spec-only boot, whose adapter's load
    /// does the verifying instead.
    target_checkpoint_identity: engine_core::CheckpointIdentity,
    runtime: Runtime,
}

/// Owns the MAX C handles and dispatches every C-API call the engine
/// makes against the runtime.
pub struct RuntimeBridge {
    inner: Loaded,
    capture_headroom: Vec<usize>,
    /// Whether the last capture attempt was refused for the floor
    /// ([`engine_core::RuntimeBridge::capture_refused`]).
    capture_refused: bool,
    /// What a capture that runs out of memory reports
    /// ([`engine_core::RuntimeBridge::set_capture_hint`]).
    capture_hint: Option<String>,
}

impl RuntimeBridge {
    /// Transfers the initialized main graph to a pipeline stage executor.
    ///
    /// The bridge retains its weight storage and runtime, which must outlive
    /// the returned model. Subsequent execution uses `execute_model_with`.
    ///
    /// # Errors
    /// Returns an error when no initialized main model remains in the bridge.
    pub fn take_pipeline_stage_model(&mut self) -> Result<ModelHandle, String> {
        if self.inner.model.is_null() {
            return Err("pipeline stage model is uninitialized or already transferred".into());
        }
        Ok(std::mem::take(&mut self.inner.model))
    }

    /// Creates a pipeline communicator using this runtime's primary GPU context.
    ///
    /// The runtime must outlive the channel. Run initialization and shutdown
    /// under an independent process watchdog because native NCCL can block.
    ///
    /// # Errors
    /// Returns invalid topology, CUDA context, and native NCCL errors.
    pub fn create_pipeline_nccl_channel(
        &self,
        id: &[u8; 128],
        rank: i32,
        ranks: i32,
        device_ordinal: i32,
        peer: i32,
        timeout: std::time::Duration,
    ) -> Result<crate::pipeline_transport::PipelineNcclChannel, String> {
        // SAFETY: the primary device belongs to this initialized MAX runtime.
        unsafe {
            crate::pipeline_transport::PipelineNcclChannel::create(
                self.inner.runtime.devices.gpu_at(0).as_ptr(),
                id,
                rank,
                ranks,
                device_ordinal,
                peer,
                timeout,
            )
        }
    }

    /// Default-constructed bridge: every handle is null and
    /// `gpu_sm_count` falls back to the H100 SM count.
    /// [`initialize`](Self::initialize) replaces both.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Loaded::default(),
            capture_headroom: Vec::new(),
            capture_refused: false,
            capture_hint: None,
        }
    }

    /// Each opened GPU's PCI bus id as its backend reports it, in device
    /// order; `None` for a GPU whose backend reports none. Empty before the
    /// runtime opens its devices.
    #[must_use]
    pub fn device_pci_bus_ids(&self) -> Vec<Option<String>> {
        let Some(driver) = self.inner.runtime.driver.as_ref() else {
            return Vec::new();
        };
        (0..self.inner.runtime.devices.ordinals.len())
            .map(|index| driver.device(index).pci_bus_id())
            .collect()
    }

    /// Creates a context for a standalone tower without loading a language model.
    pub fn initialize_vision_context(&mut self, ordinal: usize) -> Result<(), String> {
        self.open_devices(&[ordinal])
    }

    /// A runtime on the GPUs `ordinals` names, the first of them the primary
    /// device, with no model loaded: the caller loads each model it runs with
    /// [`load_mef`](Self::load_mef) and binds its weights.
    ///
    /// # Errors
    /// No ordinal, a repeated one, or peer access MAX cannot enable between
    /// the GPUs.
    pub fn open(ordinals: &[usize]) -> Result<Self, String> {
        let mut bridge = Self::new();
        bridge.open_devices(ordinals)?;
        Ok(bridge)
    }

    fn open_devices(&mut self, ordinals: &[usize]) -> Result<(), String> {
        if !self.inner.runtime.ctx.is_null() {
            return Err("runtime is already initialized".into());
        }
        if ordinals.is_empty() {
            return Err("no GPU to open a runtime on".into());
        }
        if let Some(ordinal) = duplicate_ordinal(ordinals) {
            return Err(format!("GPU {ordinal} is named twice in {ordinals:?}"));
        }
        let status = StatusHandle::new(unsafe { M_newStatus() });
        let cpu =
            DeviceHandle::new(unsafe { M_newDevice(M_DeviceType::M_HOST, 0, status.as_ptr()) });
        check_status(&status, "Failed to create CPU device");
        let mut gpus = Vec::with_capacity(ordinals.len());
        for &ordinal in ordinals {
            let device_id = i32::try_from(ordinal).map_err(|e| e.to_string())?;
            gpus.push(DeviceHandle::new(unsafe {
                M_newDevice(M_DeviceType::M_ACCELERATOR, device_id, status.as_ptr())
            }));
            check_status(&status, "Failed to create GPU device");
        }
        let config = unsafe { M_newRuntimeConfig() };
        unsafe {
            M_runtimeConfigAddDevice(config, cpu.as_ptr());
            for gpu in &gpus {
                M_runtimeConfigAddDevice(config, gpu.as_ptr());
            }
        }
        let ctx =
            RuntimeContextHandle::new(unsafe { M_newRuntimeContext(config, status.as_ptr()) });
        check_status(&status, "Failed to create runtime context");
        let driver = open_driver(ordinals).map_err(|err| err.to_string())?;
        let no_peer_access = gpus.len() > 1
            && !configure_peer_access(ordinals, &driver)
                .map_err(|err| format!("GPUs {ordinals:?}: {err}"))?;
        let sm_count = query_multiprocessor_count(&driver);
        self.inner = Loaded {
            runtime: Runtime {
                device_resident_bytes: None,
                no_peer_access,
                forward_event: None,
                flags: open_flags(ordinals).map_err(|err| err.to_string())?,
                ctx,
                status,
                driver: Some(driver),
                devices: Devices {
                    gpus,
                    cpu,
                    ordinals: ordinals.to_vec(),
                    sm_count,
                },
            },
            ..Loaded::default()
        };
        Ok(())
    }

    /// Allocate GPU devices, create the runtime context, compile the
    /// MEF, upload weights, and query the GPU SM count.
    ///
    /// Must be called before any other method. Errors at any C-API
    /// boundary are logged to stderr and abort the process with exit
    /// code 1, matching the C++ prototype's behaviour.
    // Device ordinal (usize) narrows to the C ABI's i32 device id, bounded by
    // the GPU count.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn initialize(&mut self, config: &Config, model: &ModelParams) {
        // One-shot contract: re-initializing would briefly hold two
        // live runtime contexts and two live model handles while the
        // new `self.inner` is assembled and assigned, then drop the
        // old. The C++ prototype carries the same hazard implicitly;
        // surface it loudly in Rust.
        debug_assert!(
            self.inner.runtime.ctx.is_null(),
            "RuntimeBridge::initialize called more than once"
        );

        // Host-JIT Mojo lib paths (compiler_rt / mgprt) are set once at process
        // start, before the async runtime spawns worker threads — see
        // `ensure_mojo_jit_lib_paths`. Setting them here would race concurrent
        // env readers on Unix.

        let status = StatusHandle::new(unsafe { M_newStatus() });

        // SAFETY: `status` is a freshly-allocated valid handle.
        let cpu =
            DeviceHandle::new(unsafe { M_newDevice(M_DeviceType::M_HOST, 0, status.as_ptr()) });
        check_status(&status, "Failed to create CPU device");

        // One accelerator per effective device id (single-GPU default =
        // `[gpu_ordinal]`). MAX's compiled graph shards weights/compute across
        // whatever accelerators are registered here; `gpus[0]` is the primary
        // device every single-GPU deref uses.
        let device_ordinals = config.effective_device_ordinals();
        if let Some(dup) = duplicate_ordinal(&device_ordinals) {
            // MAX keys its device map by `DeviceRef.id`, so a repeated ordinal
            // silently collapses to one entry and under-registers the device
            // count — reject it rather than run with the wrong device set.
            error!(
                ordinal = dup,
                ?device_ordinals,
                "duplicate accelerator ordinal in device set",
            );
            engine_core::exit_now(1);
        }
        let mut gpus = Vec::with_capacity(device_ordinals.len());
        for &ordinal in &device_ordinals {
            let gpu = DeviceHandle::new(unsafe {
                M_newDevice(M_DeviceType::M_ACCELERATOR, ordinal as i32, status.as_ptr())
            });
            check_status(&status, "Failed to create GPU device");
            gpus.push(gpu);
        }

        // `M_newRuntimeConfig` allocates the config; ownership is
        // transferred into `M_newRuntimeContext`, which frees it
        // internally. No CAPIHandle wrapper needed.
        let runtime_config = unsafe { M_newRuntimeConfig() };
        unsafe {
            M_runtimeConfigAddDevice(runtime_config, cpu.as_ptr());
            for gpu in &gpus {
                M_runtimeConfigAddDevice(runtime_config, gpu.as_ptr());
            }
        }
        let ctx = RuntimeContextHandle::new(unsafe {
            M_newRuntimeContext(runtime_config, status.as_ptr())
        });
        check_status(&status, "Failed to create runtime context");

        let driver = open_driver(&device_ordinals).unwrap_or_else(|err| {
            error!(%err, "cannot open the driver C interface");
            engine_core::exit_now(1);
        });
        let no_peer_access = gpus.len() > 1
            && !configure_peer_access(&device_ordinals, &driver).unwrap_or_else(|err| {
                error!(%err, "multi-device serving");
                engine_core::exit_now(1);
            });

        config
            .validate_executable_load(model)
            .unwrap_or_else(|err| {
                error!(%err, "executable load refused");
                engine_core::exit_now(1);
            });
        let loads_base = config.executable_load().loads_base();
        let compiled = if loads_base {
            info!(model_path = %config.model_path, "loading model");
            let model_path_cstr = CString::new(config.model_path.as_str())
                .expect("Config::model_path contains an interior NUL byte");
            let compile_config = CompileConfigHandle::new(unsafe { M_newCompileConfig() });
            unsafe { M_setModelPath(compile_config.as_ptr(), model_path_cstr.as_ptr()) };
            let mut raw_compile_config = compile_config.release();
            // MEF compile from disk. The span's start/end bracket the compile call;
            // `load_ms` is recorded on close as a convenience for backends that
            // surface attributes more prominently than span duration.
            let load_mef_span = tracing::info_span!(
                "max.model.load_mef",
                mef_path = %config.model_path,
                bytes = std::fs::metadata(config.model_path.as_str())
                    .map_or(0, |m| m.len()),
                load_ms = tracing::field::Empty,
            );
            let mef_start = Instant::now();
            let compiled = {
                let _enter = load_mef_span.enter();
                CompiledModelHandle::new(unsafe {
                    M_compileModelSync(ctx.as_ptr(), &raw mut raw_compile_config, status.as_ptr())
                })
            };
            load_mef_span.record("load_ms", mef_start.elapsed().as_secs_f64() * 1000.0);
            check_status(&status, "Failed to load model");
            // Fail fast on an export/boot device mismatch: a MEF baked with
            // refs this context never registered would otherwise die on the
            // first forward with an opaque MLRT device error. The bridge's
            // devices are not in place yet (set below), so compare against
            // the boot ordinals directly.
            if let Some(refs) = Self::introspect_device_refs(compiled.as_ptr())
                && let Err(err) = engine_core::device_refs::check_device_refs(
                    &refs,
                    &engine_core::device_refs::registered_refs(&device_ordinals),
                )
            {
                error!(model_path = %config.model_path, "{err}");
                engine_core::exit_now(1);
            }

            compiled
        } else {
            info!(spec_mef_path = %config.spec.spec_mef_path, "skipping base MEF compile and realization");
            CompiledModelHandle::default()
        };

        if !loads_base {
            // Every spec adapter reads its host-origin checkpoints itself.
            let sm_count = query_multiprocessor_count(&driver);
            self.inner = Loaded {
                weight_loader: None,
                runtime: Runtime {
                    device_resident_bytes: None,
                    no_peer_access,
                    forward_event: None,
                    flags: open_flags_or_exit(&device_ordinals),
                    ctx,
                    status: StatusHandle::new(unsafe { M_newStatus() }),
                    driver: Some(driver),
                    devices: Devices {
                        gpus,
                        cpu,
                        ordinals: device_ordinals.clone(),
                        sm_count,
                    },
                },
                ..Loaded::default()
            };
            info!(
                sm_count,
                "spec-only load: the spec adapter loads its own weights"
            );
            return;
        }

        // Weight load from disk + model realize (`init_model_with_registry`).
        // The guard is held across the whole weight region and dropped right
        // after realize, so the span duration is the real load+realize cost.
        let init_weights_span = tracing::info_span!(
            "max.model.init_weights",
            weights_path = %config.weights_path,
            load_ms = tracing::field::Empty,
        );
        let weights_start = Instant::now();
        let weights_guard = init_weights_span.enter();
        info!(weights_path = %config.weights_path, "loading weights");
        let weight_loader = load_target_checkpoint(config, model).unwrap_or_else(|err| {
            error!(weights_path = %config.weights_path, %err, "refusing the target checkpoint");
            engine_core::exit_now(1);
        });
        info!(
            tensors = weight_loader.len(),
            files = weight_loader.file_count(),
            "loaded weights",
        );

        // The registry stores borrowed pointers into the safetensors mmap,
        // the adaptation cast buffers, and the `CString` storage — and the
        // initialized model keeps reading CPU-resident constants through
        // them at EXECUTE time (host-JIT launch code). So the mmap
        // (`weight_loader`), the cast buffers, and the name strings move
        // into `Loaded` below and live as long as the model.
        // Host-origin byte transforms — the bf16->f32 upcasts, and the stacks
        // and fusions an adaptation builds: the adapted set owns those buffers
        // until their backing moves into `Loaded`, exactly like the loader
        // mmap it otherwise borrows. Empty for every rename-only model.
        //
        // This is the tensor- and expert-parallel path, and it cannot stream:
        // MAX slices these per device from the host pointers below, so every
        // tensor needs stable host backing through model destruction.
        // File-backed adaptations can release their clean resident pages
        // without invalidating pointers.
        let host_origin_adapts = model.weight_adaptation.adapts_host_origin();
        let host_adapted: Vec<AdaptedWeight<'_>> = if host_origin_adapts {
            weight_loader.adapt(&model.weight_adaptation)
        } else {
            Vec::new()
        };
        // Cross-check what we are about to hand MAX against the MEF's own
        // weight-registry contract, while dtype and shape are still in hand:
        // the `(name, pointer)` table below drops both, and MAX then reads each
        // pointer at the MEF's declared width.
        // A pipeline stage's DSpark draft weights, bound under `draft.` beside
        // the target's: the stage MEF declares those it reads, and the
        // contract check below ignores the rest.
        let draft_weight_loader = config.pipeline_draft_weights.as_ref().map(|draft| {
            WeightLoader::load(&draft.path, str::to_owned).unwrap_or_else(|err| {
                error!(weights_path = %draft.path, %err, "failed to load the DSpark draft's weights");
                engine_core::exit_now(1);
            })
        });
        let draft_adapted: Vec<AdaptedWeight<'_>> =
            match (&draft_weight_loader, &config.pipeline_draft_weights) {
                (Some(loader), Some(draft)) => loader
                    .adapt_minimax_m3_dspark_draft(draft.num_layers)
                    .into_iter()
                    .map(|mut w| {
                        w.name = format!("draft.{}", w.name);
                        w
                    })
                    .collect(),
                _ => Vec::new(),
            };
        let mut supplied = if host_adapted.is_empty() {
            weight_loader.supplied_weights()
        } else {
            contract::supplied_from_adapted(&host_adapted)
        };
        supplied.extend(contract::supplied_from_adapted(&draft_adapted));
        // Every weight here is host-origin, so a contract that records one
        // on a device is refused rather than handed a host pointer.
        let residency: Vec<_> = supplied
            .iter()
            .map(|w| (w.name, contract::WeightResidency::Host))
            .collect();
        let target_checkpoint_identity = check_weight_contract(
            &config.model_path,
            &config.weights_path,
            &supplied,
            &residency,
            engine_core::model_registry::requires_strict_load(&model.name),
            // A base MEF has no staged snapshot to bind its contract to;
            // the dKV gate alone decides whether the shard pass runs.
            None,
            config.attached_dkv_endpoint().is_ok(),
        );

        // Adaptation-materialized (cast) host buffers; moved into `Loaded`
        // with the loader so execute-time reads stay valid.
        let mut host_weight_storage: Vec<Vec<u8>> = Vec::new();
        let (name_storage, data_ptrs) = if host_adapted.is_empty() {
            weight_loader
                .iter()
                .map(|(name, bytes)| {
                    let cstr = CString::new(name)
                        .expect("safetensors weight name contains an interior NUL byte");
                    (cstr, bytes.as_ptr().cast::<c_void>())
                })
                .unzip()
        } else {
            let tensors = host_adapted.len();
            let pairs: (Vec<CString>, Vec<*const c_void>) = host_adapted
                .into_iter()
                .map(|w| {
                    let cstr = CString::new(w.name.as_str())
                        .expect("safetensors weight name contains an interior NUL byte");
                    // Borrowed bytes point into the loader mmap; owned cast
                    // buffers move into `host_weight_storage`. Both live in
                    // `Loaded` for the model's lifetime.
                    let ptr = match w.bytes {
                        std::borrow::Cow::Borrowed(b) => b.as_ptr().cast::<c_void>(),
                        std::borrow::Cow::Owned(v) => {
                            let ptr = v.as_ptr().cast::<c_void>();
                            host_weight_storage.push(v);
                            ptr
                        }
                    };
                    (cstr, ptr)
                })
                .unzip();
            info!(
                tensors,
                owned = host_weight_storage.len(),
                // Bytes, not just a count: for a model whose adaptation folds
                // sharded weights (the PLE n-gram table) one of these buffers
                // is tens of GiB while the rest are scalars, so a count alone
                // reads as "a few small upcasts" and hides the real footprint.
                owned_bytes = host_weight_storage.iter().map(Vec::len).sum::<usize>(),
                "host-origin weights adapted (owned buffers: bf16->f32 upcasts \
                 and any folded shard set)",
            );
            pairs
        };
        let (mut name_storage, mut data_ptrs) = (name_storage, data_ptrs);
        for w in draft_adapted {
            name_storage.push(
                CString::new(w.name.as_str())
                    .expect("safetensors weight name contains an interior NUL byte"),
            );
            data_ptrs.push(match w.bytes {
                std::borrow::Cow::Borrowed(b) => b.as_ptr().cast::<c_void>(),
                std::borrow::Cow::Owned(v) => {
                    let ptr = v.as_ptr().cast::<c_void>();
                    host_weight_storage.push(v);
                    ptr
                }
            });
        }
        let mut name_ptrs: Vec<*const c_char> = name_storage.iter().map(|s| s.as_ptr()).collect();

        info!("uploading weights to GPU");
        // SAFETY: `name_ptrs` and `data_ptrs` borrow the `CString`
        // storage and the `weight_loader` mmap, all alive across the call;
        // `ctx`/`compiled` are freshly built above.
        let (model_handle, weights_registry) = if loads_base {
            unsafe {
                init_model_with_registry(&ctx, &compiled, &mut name_ptrs, &mut data_ptrs, &status)
            }
        } else {
            (ModelHandle::default(), WeightsRegistryHandle::default())
        };
        drop(weights_guard);
        init_weights_span.record("load_ms", weights_start.elapsed().as_secs_f64() * 1000.0);

        // Query the primary device (`gpus[0]`); TP assumes homogeneous
        // accelerators, so device 0's multiprocessor count represents the set.
        let sm_count = query_multiprocessor_count(&driver);
        let exec_status = StatusHandle::new(unsafe { M_newStatus() });

        // Assemble the layered owner. The previous `self.inner` is
        // dropped here, releasing any pre-initialize null handles.
        self.inner = Loaded {
            model: model_handle,
            compiled,
            host_weight_storage,
            weight_names: name_storage,
            weights_registry,
            secondary_registries: Vec::new(),
            weight_loader: Some(weight_loader),
            draft_weight_loader,
            target_checkpoint_identity,
            runtime: Runtime {
                device_resident_bytes: None,
                no_peer_access,
                forward_event: None,
                flags: open_flags_or_exit(&device_ordinals),
                ctx,
                status: exec_status,
                driver: Some(driver),
                devices: Devices {
                    gpus,
                    cpu,
                    ordinals: device_ordinals,
                    sm_count,
                },
            },
        };

        info!(sm_count = self.gpu_sm_count(), "initialized");
    }

    /// Allocate a zero-initialized GPU tensor.
    ///
    /// `shape.iter().product() == 0` is allocated directly via the
    /// internal `createDeviceMemory` path because the public
    /// `M_borrowTensorInto` rejects empty data buffers; non-zero sizes
    /// take the upload path with a zero-filled CPU buffer.
    pub fn alloc_gpu_tensor(&mut self, name: &str, shape: &[i64], dtype: Dtype) -> TensorHandle {
        self.alloc_gpu_tensor_on(name, shape, dtype, 0)
    }

    /// Device-aware [`alloc_gpu_tensor`](Self::alloc_gpu_tensor): place the new
    /// tensor on accelerator `device_index` (registration order). `device_index
    /// == 0` is byte-identical to `alloc_gpu_tensor`.
    // Element count is a non-negative i64 product narrowed to usize for the host
    // zero-fill buffer.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn alloc_gpu_tensor_on(
        &mut self,
        name: &str,
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        let num_elements: usize = shape.iter().product::<i64>().max(0) as usize;
        if num_elements == 0 {
            // SAFETY: `gpu` is initialized post-`initialize`; the
            // shim tolerates `shape == null && len == 0`.
            let ptr = unsafe {
                m_ext_device_alloc_tensor(
                    self.inner.runtime.devices.gpu_at(device_index).as_ptr(),
                    shape.as_ptr(),
                    shape.len(),
                    dtype.to_m_dtype(),
                )
            };
            assert!(
                !ptr.is_null(),
                "alloc_gpu_tensor: createDeviceMemory failed"
            );
            return TensorHandle::new(ptr);
        }
        let zeros = vec![0u8; num_elements * dtype.size_bytes()];
        self.upload_to_gpu_on(name, &zeros, shape, dtype, device_index)
    }

    /// Allocates a signal buffer with zeroed barriers and `-0.0` Lamport sentinels.
    // Byte count is a non-negative i64 narrowed to usize for the host init buffer.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn alloc_signal_buffer_on(
        &mut self,
        name: &str,
        bytes: i64,
        device_index: usize,
    ) -> TensorHandle {
        let host = signal_buffer_host_init(bytes.max(0) as usize);
        self.upload_to_gpu_on(name, &host, &[bytes], Dtype::Uint8, device_index)
    }

    /// Upload `bytes` to a new GPU tensor named `name`.
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is shorter than
    /// `shape.iter().product() * dtype.size_bytes()`.
    pub fn upload_to_gpu(
        &mut self,
        name: &str,
        bytes: &[u8],
        shape: &[i64],
        dtype: Dtype,
    ) -> TensorHandle {
        self.upload_to_gpu_on(name, bytes, shape, dtype, 0)
    }

    /// Device-aware [`upload_to_gpu`](Self::upload_to_gpu): place the new tensor
    /// on accelerator `device_index`. `device_index == 0` is byte-identical to
    /// `upload_to_gpu`.
    ///
    /// # Panics
    ///
    /// Same contract as [`upload_to_gpu`](Self::upload_to_gpu).
    // Shape rank (usize) widens to the C ABI's i64 `rankSize` for `M_newTensorSpec`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn upload_to_gpu_on(
        &mut self,
        name: &str,
        bytes: &[u8],
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        let runtime = &self.inner.runtime;
        let needed = shape
            .iter()
            .map(|&d| usize::try_from(d).expect("tensor dim is non-negative"))
            .try_fold(dtype.size_bytes(), usize::checked_mul)
            .expect("tensor byte size overflows usize");
        assert!(
            bytes.len() >= needed,
            "upload_to_gpu: `{name}` has {} bytes, shape {shape:?} needs {needed}",
            bytes.len()
        );
        // SAFETY: every C-API call below operates on freshly-constructed
        // handles (or `runtime`'s initialized handles). MAX reads `needed`
        // bytes from `bytes`, which the assert above bounds, and stages them
        // onto the device before `M_borrowTensorInto` returns.
        unsafe {
            let status = StatusHandle::new(M_newStatus());
            // RAII-wrap so the map is freed when this scope ends —
            // `M_getTensorByNameFrom` returns an independently-owned
            // tensor handle with its own shared-storage refcount, so
            // dropping the map does not invalidate the returned
            // tensor.
            let tmp_map = TensorMapHandle::new(M_newAsyncTensorMap(runtime.ctx.as_ptr()));
            let name_cstr = CString::new(name).expect("tensor name contains a NUL byte");
            let spec = TensorSpecHandle::new(M_newTensorSpec(
                shape.as_ptr(),
                shape.len() as i64,
                dtype.to_m_dtype(),
                name_cstr.as_ptr(),
                runtime.devices.gpu_at(device_index).as_ptr(),
            ));
            M_borrowTensorInto(
                tmp_map.as_ptr(),
                bytes.as_ptr().cast_mut().cast::<c_void>(),
                spec.as_ptr(),
                status.as_ptr(),
            );
            assert_eq!(
                M_isError(status.as_ptr()),
                0,
                "upload_to_gpu: M_borrowTensorInto failed"
            );
            let tensor =
                M_getTensorByNameFrom(tmp_map.as_ptr(), name_cstr.as_ptr(), status.as_ptr());
            assert!(
                !tensor.is_null() && M_isError(status.as_ptr()) == 0,
                "upload_to_gpu: tensor not found in temporary map"
            );
            TensorHandle::new(tensor)
        }
    }

    /// Allocate a `CompletionFlag` (pinned host memory mapped to the GPU) for
    /// the fused MTP spec graph's grammar-bitmask host-wait gate. Returns the
    /// `CompletionFlag` object pointer the graph's `wait_host_value` op expects
    /// (the wait-payload address), or null on failure and before `initialize`.
    /// Lives as long as the runtime, which destroys it after draining the
    /// device on drop. Allocate once per executor.
    #[must_use]
    pub fn alloc_completion_flag(&mut self) -> *mut core::ffi::c_void {
        let Some(flags) = &self.inner.runtime.flags else {
            return core::ptr::null_mut();
        };
        flags.alloc().unwrap_or_else(|err| {
            error!(%err, "alloc_completion_flag");
            core::ptr::null_mut()
        })
    }

    /// Signal a `CompletionFlag` (host producer side) so its stream-side
    /// `wait_host_value` gate passes. No-op on a null flag.
    // `flag` is an opaque handle from `alloc_completion_flag`, which `Flags`
    // looks up rather than dereferences, so a non-`unsafe` wrapper is the
    // intended public API (mirrors `alloc_completion_flag`, which returns it).
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn signal_completion_flag(&mut self, flag: *mut core::ffi::c_void, value: u64) {
        let Some(flags) = &self.inner.runtime.flags else {
            return;
        };
        if let Err(err) = flags.signal(flag, value) {
            error!(%err, "signal_completion_flag");
        }
    }

    /// Runs `task` on a runtime worker once device 0's stream reaches this
    /// point, with `flag` held at 0 until it returns (see
    /// [`RuntimeBridge::enqueue_gated_host_task`]). Hands `task` back unrun
    /// when the backend has no stream host functions.
    // `flag` is the opaque handle `alloc_completion_flag` returns, as for
    // `signal_completion_flag`.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn enqueue_gated_host_task(
        &mut self,
        flag: *mut c_void,
        value: u64,
        task: HostTask,
    ) -> Result<(), HostTask> {
        let Some(flags) = &self.inner.runtime.flags else {
            return Err(task);
        };
        flags
            .enqueue_gated(flag, value, task)
            .map_err(|(task, err)| {
                warn!(%err, "the C interface refused the gated host task");
                task
            })
    }

    /// Create a view of `src` with a new shape and dtype. Shares the
    /// underlying GPU memory — no copy.
    #[must_use]
    pub fn create_view(&self, src: &TensorHandle, new_shape: &[i64], dtype: Dtype) -> TensorHandle {
        // SAFETY: `src` is a valid `TensorHandle` (callers hold a
        // borrow); the shim guards null `shape` + non-zero `len`.
        let ptr = unsafe {
            m_ext_tensor_create_view(
                src.as_ptr(),
                new_shape.as_ptr(),
                new_shape.len(),
                dtype.to_m_dtype(),
            )
        };
        assert!(
            !ptr.is_null(),
            "create_view: exceeds buffer capacity: source_elements={} requested_shape={new_shape:?} dtype={dtype:?}",
            // SAFETY: `src` remains borrowed and valid throughout this call.
            unsafe { M_getTensorNumElements(src.as_ptr()) },
        );
        TensorHandle::new(ptr)
    }

    /// Create a view of `src` that starts `byte_offset` bytes into its buffer,
    /// with a new shape and dtype. Shares the underlying GPU memory, no copy:
    /// one leaf of a shared arena addressed as its own paged tensor.
    ///
    /// # Panics
    ///
    /// If the view `[byte_offset, byte_offset + shape bytes)` does not lie
    /// inside `src`'s buffer.
    #[must_use]
    pub fn create_view_at(
        &self,
        src: &TensorHandle,
        byte_offset: usize,
        new_shape: &[i64],
        dtype: Dtype,
    ) -> TensorHandle {
        // SAFETY: `src` is a valid `TensorHandle` (callers hold a borrow); the
        // shim guards a null `shape` with a non-zero `len` and bounds-checks
        // the byte range against the buffer.
        let ptr = unsafe {
            m_ext_tensor_create_view_at(
                src.as_ptr(),
                byte_offset,
                new_shape.as_ptr(),
                new_shape.len(),
                dtype.to_m_dtype(),
            )
        };
        assert!(
            !ptr.is_null(),
            "create_view_at: range outside the buffer: offset={byte_offset} source_elements={} requested_shape={new_shape:?} dtype={dtype:?}",
            // SAFETY: `src` remains borrowed and valid throughout this call.
            unsafe { M_getTensorNumElements(src.as_ptr()) },
        );
        TensorHandle::new(ptr)
    }

    /// Copy `src` into the existing GPU buffer backing `tensor` (in-place
    /// H2D).
    ///
    /// # Panics
    ///
    /// Panics if `src` is shorter than
    /// `tensor.num_elements() * tensor.dtype.size_bytes()`.
    pub fn copy_to_tensor(&mut self, tensor: &TensorHandle, src: &[u8]) {
        let needed = self.tensor_num_elements(tensor) * self.tensor_dtype(tensor).size_bytes();
        assert!(
            src.len() >= needed,
            "copy_to_tensor: source has {} bytes, the tensor needs {needed}",
            src.len()
        );
        // The ranged copy takes the length, so the driver reads only the
        // bytes checked above whatever the size of the tensor's buffer.
        // SAFETY: `src` holds `needed` bytes and outlives the call.
        unsafe { self.copy_to_tensor_range(tensor, 0, src.as_ptr(), needed) };
    }

    /// See [`engine_core::traits::RuntimeBridge::copy_to_tensor_range`]. The
    /// range is checked against the real buffer, so a range outside it is an
    /// error here rather than a write past the allocation.
    ///
    /// # Safety
    ///
    /// `src_data` must point to at least `byte_len` initialized pageable bytes
    /// and remain valid for the duration of the call.
    pub unsafe fn copy_to_tensor_range(
        &mut self,
        dst: &TensorHandle,
        dst_offset: usize,
        src_data: *const u8,
        byte_len: usize,
    ) {
        let handles = self
            .inner
            .runtime
            .initialized_handles("copy_to_tensor_range");
        // SAFETY: the caller vouches for `byte_len` bytes at `src_data`.
        let result =
            unsafe { handles.copy_host_to_tensor(dst, dst_offset, src_data, Some(byte_len)) };
        if let Err(err) = result {
            panic!("copy_to_tensor_range: {err}");
        }
    }

    /// See [`engine_core::traits::RuntimeBridge::copy_host_pad_to_tensor_range`].
    /// `false` before `initialize`.
    pub fn copy_host_pad_to_tensor_range(
        &mut self,
        dst: &TensorHandle,
        dst_offset: usize,
        pad: &HostPadToken,
        src_offset: usize,
        byte_len: usize,
    ) -> bool {
        let Some(handles) = self.inner.runtime.handles() else {
            return false;
        };
        handles
            .copy_pad_to_tensor(dst, dst_offset, pad, src_offset, byte_len)
            .inspect_err(|err| warn!(%err, "copy_host_pad_to_tensor_range"))
            .is_ok()
    }

    /// See [`engine_core::traits::RuntimeBridge::zero_tensor_range`]. A device
    /// fill on the tensor's compute queue, so the wipe is stream-ordered
    /// against the forward and no host memory is touched. The range is checked
    /// against the real buffer size, so an out-of-range slot is an error here
    /// rather than a silent no-op.
    pub fn zero_tensor_range(
        &mut self,
        tensor: &TensorHandle,
        byte_offset: usize,
        byte_len: usize,
    ) {
        let handles = self.inner.runtime.initialized_handles("zero_tensor_range");
        if let Err(err) = handles.zero_range(tensor, byte_offset, byte_len) {
            panic!("zero_tensor_range: [{byte_offset}, {byte_offset}+{byte_len}): {err}");
        }
    }

    /// Copy `byte_len` bytes from `src[src_offset..]` into `dst[dst_offset..]`.
    ///
    /// Enqueued on the destination's context, so it is stream-ordered against
    /// the forward that reads the destination.
    pub fn copy_tensor_range(
        &mut self,
        dst: &TensorHandle,
        dst_offset: usize,
        src: &TensorHandle,
        src_offset: usize,
        byte_len: usize,
    ) {
        let handles = self.inner.runtime.initialized_handles("copy_tensor_range");
        if let Err(err) = handles.copy_range(dst, dst_offset, src, src_offset, byte_len) {
            panic!(
                "copy_tensor_range: {byte_len} bytes from src[{src_offset}..] into \
                 dst[{dst_offset}..]: {err}"
            );
        }
    }

    /// [`copy_tensor_range`](Self::copy_tensor_range) for a batch of ranges in
    /// one submit (`DeviceContext::enqueueBatchCopy`, `cuMemcpyBatchAsync`),
    /// enqueued on the destinations' stream with the driver's events around
    /// every foreign source stream. Every destination must live on one device:
    /// anything else is refused with nothing enqueued, which panics (the arena
    /// batches per destination device). A driver that refuses the submit may
    /// have enqueued part of it: that stops the process.
    pub fn copy_tensor_ranges(&mut self, copies: &[TensorRangeCopy<'_>]) {
        if copies.is_empty() {
            return;
        }
        let handles = self.inner.runtime.initialized_handles("copy_tensor_ranges");
        match handles.copy_ranges(copies) {
            Ok(()) => {}
            Err(capi::CopiesError::Input(err)) => panic!(
                "copy_tensor_ranges: bad input in a batch of {} copies: {err}",
                copies.len()
            ),
            // A part of the batch may already be enqueued, and nothing can
            // undo that. Stop the process, as a failed status does, instead
            // of unwinding into a half-copied KV cache.
            Err(capi::CopiesError::Driver(err)) => {
                error!(
                    %err,
                    "copy_tensor_ranges: the driver refused a batch of {} copies; aborting",
                    copies.len()
                );
                engine_core::exit_now(1);
            }
        }
    }

    /// Create an empty tensor map pre-sized for `num_slots` inputs.
    ///
    /// Slots are pre-registered under names `"input0".."inputN-1"`
    /// pointing at indices `0..N-1`; the tensor vector is sized to
    /// `num_slots` empty entries. Callers populate slots via
    /// [`wire_slot`](Self::wire_slot) /
    /// [`wire_scalar_slot`](Self::wire_scalar_slot).
    pub fn create_input_map(&mut self, num_slots: usize) -> TensorMapHandle {
        // SAFETY: `ctx` is initialized post-`initialize`; the shim
        // no-ops on null inputs.
        let map = unsafe { M_newAsyncTensorMap(self.inner.runtime.ctx.as_ptr()) };
        unsafe { m_ext_map_init_input_slots(map, num_slots) };
        TensorMapHandle::new(map)
    }

    /// Number of input slots in `map` (the size the shim reports via
    /// `m_ext_map_to_raw_input_array`). Used as a structural pre-capture guard:
    /// the count must equal the graph's declared input arity, else capture
    /// derefs an un-wired (null) slot. Counts total slots, not non-null storage.
    #[must_use]
    pub fn input_map_slot_count(&self, map: &TensorMapHandle) -> usize {
        let mut count: usize = 0;
        // SAFETY: `map` is a valid handle; the shim writes `count` and returns a
        // heap array we immediately free without dereferencing its elements.
        unsafe {
            let raw = m_ext_map_to_raw_input_array(map.as_ptr(), &raw mut count);
            m_ext_free_raw_input_array(raw, count);
        }
        count
    }

    /// Point the tensor at slot `slot_idx` of `map` to the GPU storage
    /// owned by `tensor`. No-op if `slot_idx` is out of range.
    pub fn wire_slot(&mut self, map: &mut TensorMapHandle, slot_idx: usize, tensor: &TensorHandle) {
        // SAFETY: `map` and `tensor` are valid handles; the shim
        // guards slot bounds and null inputs.
        unsafe { m_ext_map_wire_slot(map.as_ptr(), slot_idx, tensor.as_ptr()) };
    }

    /// Wire a CPU-borrowed scalar into slot `slot_idx` of `map`. The
    /// CPU pointer is borrowed, not copied; it must remain valid until
    /// the slot is rewired or the map is dropped. The caller may
    /// continue to write to the buffer between dispatches (this is how
    /// `PersistentInputMap` updates CPU scalars in place); only
    /// concurrent reads from a runtime dispatch are forbidden.
    ///
    /// # Safety
    ///
    /// `ptr` must point to at least
    /// `shape.iter().product() * dtype.size_bytes()` initialized bytes
    /// and remain valid until the slot is rewired or the map is
    /// dropped.
    ///
    /// # Panics
    ///
    /// When the shim refuses the binding. A refusal leaves the slot
    /// unwired, so a dispatch would read whatever the slot held
    /// before — silent corruption, not an error — so it panics rather
    /// than returning. The scalar slots' map, slot index, pointer and
    /// shape all come from validated invariants, so this cannot be a
    /// reportable serve-time failure.
    pub unsafe fn wire_scalar_slot(
        &mut self,
        map: &mut TensorMapHandle,
        slot_idx: usize,
        ptr: *mut u8,
        shape: &[i64],
        dtype: Dtype,
    ) {
        // SAFETY: caller upholds the `ptr` validity contract; the shim
        // guards slot bounds, null `map`/`cpu`/`ptr`, and null shape
        // paired with non-zero len.
        let status = unsafe {
            m_ext_map_wire_scalar_borrowed(
                map.as_ptr(),
                slot_idx,
                self.inner.runtime.devices.cpu.as_ptr(),
                ptr.cast::<c_void>(),
                shape.as_ptr(),
                shape.len(),
                dtype.to_m_dtype(),
            )
        };
        assert!(
            status == 0,
            "cannot bind scalar input at slot {slot_idx}: status {status}"
        );
    }

    /// Run the main model forward pass against `input_map`, blocking until the
    /// device has finished it (when the completion event is available).
    ///
    /// `_batch_id` is threaded through so a future CUPTI correlation-id
    /// push/pop can bracket the call below; unused until then.
    pub fn execute_model(
        &mut self,
        _batch_id: u64,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        let output = {
            let runtime = &self.inner.runtime;
            // SAFETY: `runtime.ctx`/`model`/`status` are initialized
            // post-`initialize`; `input_map` is borrowed exclusively for
            // the call.
            let output = unsafe {
                M_executeModelSync(
                    runtime.ctx.as_ptr(),
                    self.inner.model.as_ptr(),
                    input_map.as_ptr(),
                    runtime.status.as_ptr(),
                )
            };
            if unsafe { M_isError(runtime.status.as_ptr()) } != 0 {
                report_status_and_exit(&runtime.status, "Forward pass failed");
            }
            output
        };
        self.wait_for_forward_device_completion();
        TensorMapHandle::new(output)
    }

    /// Block until the device finishes the forward `M_executeModelSync` enqueued,
    /// so its GPU tail reads as `exec.forward` instead of the sampler's first D2H.
    /// Costs the sampler's host prep its overlap with the GPU tail (sub-ms on a
    /// ~100 ms prefill step); an event failure warns once and keeps the old timing.
    fn wait_for_forward_device_completion(&mut self) {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let warn_once = |what: &str| {
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                warn!("{what}; the eager forward's device tail stays billed to exec.sample");
            }
        };
        let runtime = &mut self.inner.runtime;
        let Some(driver) = runtime.driver.as_ref() else {
            warn_once("no forward-completion event before initialize");
            return;
        };
        if runtime.forward_event.is_none() {
            let Ok(event) = capi::new_event(driver.device(0)) else {
                warn_once("no forward-completion event");
                return;
            };
            runtime.forward_event = Some(event);
        }
        let event = capi::event(runtime.forward_event.as_ref().expect("created above"));
        phase!(Phase::ExecForwardGpuWait);
        if driver.stream(0).record(event).is_err() {
            // An unrecorded event must not be synchronized: its state is undefined.
            warn_once("failed to record the forward-completion event");
        } else if event.synchronize().is_err() {
            warn_once("failed to synchronize the forward-completion event");
        }
    }

    /// Run a forward pass against an explicit (secondary) model
    /// handle. Used for the GPU sampler MEF, etc.
    ///
    /// `_batch_id`: see [`execute_model`](Self::execute_model).
    pub fn execute_model_with(
        &mut self,
        _batch_id: u64,
        model: &ModelHandle,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        let runtime = &self.inner.runtime;
        // SAFETY: `model` is a borrowed valid handle; the rest is as
        // documented on `execute_model`.
        let output = unsafe {
            M_executeModelSync(
                runtime.ctx.as_ptr(),
                model.as_ptr(),
                input_map.as_ptr(),
                runtime.status.as_ptr(),
            )
        };
        if unsafe { M_isError(runtime.status.as_ptr()) } != 0 {
            report_status_and_exit(&runtime.status, "Forward pass failed");
        }
        TensorMapHandle::new(output)
    }

    /// The floor of [`engine_core::RuntimeBridge::set_capture_headroom`],
    /// claimed for the capture of `key`, or `None` when a device cannot hold it.
    fn claim_capture_headroom(&mut self, key: u64) -> Option<Vec<TensorHandle>> {
        let floor = self.capture_headroom.clone();
        let held = engine_core::traits::claim_capture_headroom(self, &floor);
        self.capture_refused = held.is_none();
        if held.is_none() {
            debug!(
                key,
                ?floor,
                "graph capture skipped: a device cannot hold the eager room"
            );
        }
        held
    }

    /// Capture a device graph for the current input state under `key`.
    /// Returns borrowed output buffers updated in place by later
    /// [`replay_graph`](Self::replay_graph) calls. Consume them after replay
    /// and before another ordered dispatch can overwrite their storage.
    /// Returns an empty map only when the capture was refused for the eager
    /// room ([`Self::claim_capture_headroom`]); a capture that fails ends the
    /// process ([`capture_failed`]).
    ///
    /// `_batch_id`: see [`execute_model`](Self::execute_model).
    pub fn capture_graph(
        &mut self,
        _batch_id: u64,
        key: u64,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        let Some(_headroom) = self.claim_capture_headroom(key) else {
            return TensorMapHandle::default();
        };
        let hint = self.capture_hint.as_deref();
        capture_model_sync(&self.inner.runtime, &self.inner.model, key, input_map)
            .unwrap_or_else(|err| capture_failed(key, "graph capture", &err, hint))
    }

    /// Replay a previously captured device graph against `input_map`.
    /// The graph's output tensors are updated in place.
    ///
    /// `_batch_id`: see [`execute_model`](Self::execute_model).
    pub fn replay_graph(&mut self, _batch_id: u64, key: u64, input_map: &mut TensorMapHandle) {
        let runtime = &self.inner.runtime;
        let mut input_count: usize = 0;
        // SAFETY: same as `capture_graph`.
        unsafe {
            let raw_inputs = m_ext_map_to_raw_input_array(input_map.as_ptr(), &raw mut input_count);
            M_replayModelSync(
                runtime.ctx.as_ptr(),
                self.inner.model.as_ptr(),
                &raw const key,
                1,
                raw_inputs.cast_const(),
                input_count,
                runtime.status.as_ptr(),
            );
            m_ext_free_raw_input_array(raw_inputs, input_count);
            if M_isError(runtime.status.as_ptr()) != 0 {
                report_status_and_exit(
                    &runtime.status,
                    &format!("Graph replay failed for key={key}"),
                );
            }
        }
    }

    /// Capture a device graph for an explicit (secondary) model handle.
    /// Mirrors [`capture_graph`](Self::capture_graph) but targets `model`
    /// instead of the bridge's own main model — used for the fused spec
    /// graph and a pipeline artifact's decoder, each driven through a
    /// secondary `ModelHandle` (see `execute_model_with`). Outputs have the
    /// same borrowed lifetime as [`capture_graph`](Self::capture_graph), and a
    /// refusal or a failure is answered as there.
    ///
    /// `_batch_id`: see [`execute_model`](Self::execute_model).
    pub fn capture_graph_with(
        &mut self,
        _batch_id: u64,
        model: &ModelHandle,
        key: u64,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        let Some(_headroom) = self.claim_capture_headroom(key) else {
            return TensorMapHandle::default();
        };
        let hint = self.capture_hint.as_deref();
        capture_model_sync(&self.inner.runtime, model, key, input_map)
            .unwrap_or_else(|err| capture_failed(key, "graph capture", &err, hint))
    }

    /// Replay a previously captured device graph for an explicit (secondary)
    /// model handle. Mirrors [`replay_graph`](Self::replay_graph) but targets
    /// `model` instead of the bridge's own main model.
    ///
    /// `_batch_id`: see [`execute_model`](Self::execute_model).
    pub fn replay_graph_with(
        &mut self,
        _batch_id: u64,
        model: &ModelHandle,
        key: u64,
        input_map: &mut TensorMapHandle,
    ) {
        let runtime = &self.inner.runtime;
        let mut input_count: usize = 0;
        // SAFETY: same as `replay_graph` except `model` is a secondary handle.
        unsafe {
            let raw_inputs = m_ext_map_to_raw_input_array(input_map.as_ptr(), &raw mut input_count);
            M_replayModelSync(
                runtime.ctx.as_ptr(),
                model.as_ptr(),
                &raw const key,
                1,
                raw_inputs.cast_const(),
                input_count,
                runtime.status.as_ptr(),
            );
            m_ext_free_raw_input_array(raw_inputs, input_count);
            if M_isError(runtime.status.as_ptr()) != 0 {
                report_status_and_exit(
                    &runtime.status,
                    &format!("Secondary-model graph replay failed for key={key}"),
                );
            }
        }
    }

    /// Look up a named tensor in `map`. Returns a null handle if the
    /// lookup fails or the map doesn't contain the tensor. Takes
    /// `&mut self` — the call allocates a fresh status object and
    /// reads through the runtime context, so concurrent `&self`
    /// callers would race.
    #[must_use]
    pub fn get_tensor_from_map(&mut self, map: &mut TensorMapHandle, name: &str) -> TensorHandle {
        let name_cstr = CString::new(name).expect("tensor name contains a NUL byte");
        // SAFETY: `map` is a valid handle; we own `status` for the
        // duration of the lookup; `name_cstr` is alive across the
        // call.
        unsafe {
            let status = StatusHandle::new(M_newStatus());
            let tensor = M_getTensorByNameFrom(map.as_ptr(), name_cstr.as_ptr(), status.as_ptr());
            if M_isError(status.as_ptr()) != 0 || tensor.is_null() {
                return TensorHandle::default();
            }
            TensorHandle::new(tensor)
        }
    }

    /// Copy a tensor to the CPU device. Returns a null handle on copy
    /// failure so callers can fall back instead of killing the engine loop.
    /// A copy out of a host tensor is waited for before this returns.
    /// Takes `&mut self` — the call allocates a fresh tensor and does
    /// a full H↔D copy through the runtime context, so concurrent
    /// `&self` callers would race.
    #[must_use]
    pub fn copy_tensor_to_host(&mut self, tensor: &TensorHandle) -> TensorHandle {
        // SAFETY: `tensor` is a valid handle; `cpu` is initialized
        // post-`initialize`; `status` is freshly allocated.
        unsafe {
            let status = StatusHandle::new(M_newStatus());
            let host = M_copyTensorToDevice(
                tensor.as_ptr(),
                self.inner.runtime.devices.cpu.as_ptr(),
                status.as_ptr(),
            );
            if M_isError(status.as_ptr()) == 0 {
                let source = DeviceHandle::new(M_getTensorDevice(tensor.as_ptr()));
                wait_for_host_source(
                    source.as_ptr(),
                    |device| M_isHostDevice(device) == 1,
                    || {
                        M_synchronizeDevice(
                            self.inner.runtime.devices.cpu.as_ptr(),
                            status.as_ptr(),
                        );
                    },
                );
            }
            if M_isError(status.as_ptr()) != 0 {
                let msg_ptr = M_getError(status.as_ptr());
                let msg = if msg_ptr.is_null() {
                    "<unknown MAX status error>".to_owned()
                } else {
                    CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
                };
                warn!(error = %msg, "copy_tensor_to_host failed");
                return TensorHandle::default();
            }
            TensorHandle::new(host)
        }
    }

    /// Return the tensor's dtype as the engine-side [`Dtype`].
    #[must_use]
    pub fn tensor_dtype(&self, tensor: &TensorHandle) -> Dtype {
        // SAFETY: `tensor` is a valid handle.
        Dtype::from_m_dtype(unsafe { M_getTensorType(tensor.as_ptr()) })
    }

    /// Return the tensor's logical element count.
    #[must_use]
    pub fn tensor_num_elements(&self, tensor: &TensorHandle) -> usize {
        // SAFETY: `tensor` is a valid handle.
        unsafe { M_getTensorNumElements(tensor.as_ptr()) }
    }

    /// Return a raw read-only pointer into the tensor's storage.
    ///
    /// # Safety
    ///
    /// The returned pointer is valid only while `tensor` exists and
    /// no other call mutates the underlying storage. Callers must
    /// not dereference it past either event.
    #[must_use]
    pub unsafe fn tensor_data(&self, tensor: &TensorHandle) -> *const u8 {
        // SAFETY: `tensor` is a valid handle.
        let ptr = unsafe { M_getTensorData(tensor.as_ptr()) };
        ptr.cast::<u8>()
    }

    /// Return the cached multiprocessor count -- SMs on NVIDIA, CUs on AMD --
    /// queried during [`initialize`](Self::initialize). Falls back to
    /// [`DEFAULT_GPU_SM_COUNT`] when the backend doesn't report the attribute.
    #[must_use]
    pub fn gpu_sm_count(&self) -> usize {
        self.inner.runtime.devices.sm_count
    }

    /// The attention kernels' decode dispatch on the first accelerator. Every
    /// device of an engine is one model of GPU, so one answers for all.
    /// `None` when no accelerator is registered or the driver hands out no
    /// address for its context.
    ///
    /// # Errors
    /// The driver fails to open the device or to hand out the address.
    pub fn attn_dispatch_resolver(&self) -> Result<Option<crate::KernelAttnDispatch>, String> {
        let Some(ordinal) = self.inner.runtime.devices.ordinals.first() else {
            return Ok(None);
        };
        let ordinal = i64::try_from(*ordinal).map_err(|e| e.to_string())?;
        crate::KernelAttnDispatch::accelerator(ordinal)
    }

    /// The C interface's devices in registration order; `None` before
    /// `initialize`.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "only the GPU tests call it until a subsystem migrates"
        )
    )]
    pub(crate) fn driver_devices(&self) -> Option<&DriverDevices> {
        self.inner.runtime.driver.as_ref()
    }

    /// Views `tensor` on the shared queue, so a C interface copy of it is
    /// ordered after the `execute_model_with` launches that wrote it. Graph
    /// replay and the async and chained execute paths are untested.
    ///
    /// # Errors
    /// [`DriverError::View`] before `initialize`, or for a null, host,
    /// foreign-GPU or unknown-dtype tensor.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "only the GPU tests call it until a subsystem migrates"
        )
    )]
    pub(crate) fn driver_view(&self, tensor: &TensorHandle) -> Result<DriverView<'_>, DriverError> {
        let runtime = &self.inner.runtime;
        tensor_view(runtime.driver.as_ref(), &runtime.devices.ordinals, tensor)
    }

    /// Byte size of the loaded main model's input slot `slot_idx`, as declared
    /// by the compiled MEF, or `None` if the model isn't loaded, introspection
    /// fails, or `slot_idx` is out of range. Lets callers size the
    /// signal/comm-scratch buffer from the MEF instead of hardcoding it.
    #[must_use]
    pub fn input_size_bytes(&self, slot_idx: usize) -> Option<u64> {
        if self.inner.compiled.is_null() {
            return None;
        }
        let ptr: *const _ = self.inner.compiled.as_ptr();
        let mut num_inputs: usize = 0;
        let mut size_bytes: u64 = 0;
        // SAFETY: `ptr` is a live `M_AsyncCompiledModel` for the duration of the
        // call; the shim only reads input specs and writes the two out-params on
        // success.
        let ok = unsafe {
            m_ext_model_spec_input_info(ptr, slot_idx, &raw mut num_inputs, &raw mut size_bytes)
        };
        if ok == 0 || slot_idx >= num_inputs {
            return None;
        }
        Some(size_bytes)
    }

    /// Return the GPU device's currently free memory in bytes. Returns
    /// 0 when the underlying `getMemoryInfo` query fails or the device
    /// hasn't been initialized.
    #[must_use]
    pub fn free_gpu_memory_bytes(&self) -> usize {
        self.free_gpu_memory_bytes_on(0)
    }

    /// Free bytes on the accelerator at registration index `index`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn free_gpu_memory_bytes_on(&self, index: usize) -> usize {
        let runtime = &self.inner.runtime;
        let bytes = runtime.driver.as_ref().map_or(0, |driver| {
            allocator_memory_info(driver, index).1.unwrap_or(0)
        });
        // TODO(HWB-1202): remove once the runtime's free-memory reading
        // reflects its allocations.
        match runtime.device_resident_bytes {
            Some(resident) => engine_core::kv_sizing::overridden_free_bytes(
                self.total_gpu_memory_bytes_on(index),
                bytes as usize,
                Some(resident),
            ),
            None => bytes as usize,
        }
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// Holds `resident_bytes` as every device's resident figure, warning
    /// once with the driver reading it replaces.
    #[allow(clippy::cast_precision_loss)] // a log line, in GiB
    pub fn set_device_resident_bytes(&mut self, resident_bytes: u64) {
        let gib = 1_u64 << 30;
        let total = self.total_gpu_memory_bytes_on(0);
        let driver_free = self.free_gpu_memory_bytes_on(0);
        self.inner.runtime.device_resident_bytes = Some(resident_bytes);
        warn!(
            resident_gib = resident_bytes as f64 / gib as f64,
            driver_free_gib = driver_free as f64 / gib as f64,
            total_gib = total as f64 / gib as f64,
            "device memory: --device-resident-bytes holds this much resident on every \
             device, replacing the driver's free reading"
        );
    }

    /// The MLRT memory manager's allocation statistics on the accelerator at
    /// registration index `index`; `None` before `initialize`, or when the
    /// driver keeps none, as in a HAL device context build.
    #[must_use]
    pub fn alloc_stats_on(&self, index: usize) -> Option<engine_core::memory_ledger::AllocStats> {
        self.on_driver_device(index, |device| device.allocator_stats().ok())
            .flatten()
    }

    /// Restarts the allocation peaks on the accelerator at `index`.
    pub fn reset_alloc_peaks_on(&self, index: usize) {
        self.on_driver_device(index, |device| {
            let _ = device.reset_allocator_peaks();
        });
    }

    /// See [`engine_core::RuntimeBridge::allocator_headroom_on`].
    #[must_use]
    pub fn allocator_headroom_on(&self, index: usize) -> Option<u64> {
        self.on_driver_device(index, |device| device.allocator_headroom().ok())
            .flatten()
    }

    /// Runs `query` on the C interface's device at registration index
    /// `index`; `None` before `initialize`.
    fn on_driver_device<T>(
        &self,
        index: usize,
        query: impl FnOnce(&driver::Device) -> T,
    ) -> Option<T> {
        let driver = self.inner.runtime.driver.as_ref()?;
        Some(query(driver.device(index)))
    }

    /// The largest single contiguous allocation, in bytes, the accelerator
    /// at registration index `index` supports, or `None` before `initialize`
    /// and when the runtime cannot report it.
    #[must_use]
    pub fn max_single_allocation_bytes_on(&self, index: usize) -> Option<u64> {
        let driver = self.inner.runtime.driver.as_ref()?;
        reported_max_single_allocation(driver.device(index).max_single_allocation_bytes())
    }

    /// The driver C API's handle to the accelerator at registration index
    /// `index`, which shares the memory manager MAX allocates from.
    fn reserving_device(&self, index: usize) -> Result<driver::Device, String> {
        let ordinal = (self.inner.runtime.devices.ordinals.get(index))
            .ok_or_else(|| format!("no accelerator at index {index}"))?;
        let ordinal = i64::try_from(*ordinal).map_err(|e| e.to_string())?;
        driver::Device::accelerator(ordinal).map_err(|e| e.to_string())
    }

    /// Whether the accelerator at registration index `index` can allocate a
    /// growable tensor: false before `initialize` and when its memory manager
    /// is off, runs without its VMM arena, or cannot hand memory back (HIP).
    #[must_use]
    pub fn supports_growable_on(&self, index: usize) -> bool {
        self.reserving_device(index).is_ok_and(|device| {
            device.commit_granularity().is_ok() && device.allocator_headroom().is_ok()
        })
    }

    /// See [`engine_core::RuntimeBridge::alloc_gpu_tensor_growable_on`]. The
    /// tensor is a reserved driver buffer of `total_bytes` with its first
    /// `committed_bytes`, rounded up to the commit granularity, committed.
    ///
    /// # Errors
    /// The memory manager's refusal.
    pub fn alloc_gpu_tensor_growable_on(
        &mut self,
        name: &str,
        total_bytes: u64,
        committed_bytes: u64,
        device_index: usize,
    ) -> Result<TensorHandle, String> {
        let shape = i64::try_from(total_bytes).map_err(|e| format!("{name}: {e}"))?;
        let device = self
            .reserving_device(device_index)
            .map_err(|e| format!("{name}: {e}"))?;
        let reserve = |device: &driver::Device| -> Result<Buffer, DriverError> {
            let granularity = device.commit_granularity()?;
            let buffer = Buffer::create_reserved(device, total_bytes)?;
            let committed = committed_bytes.min(total_bytes).div_ceil(granularity) * granularity;
            buffer.commit(0, committed.min(buffer.byte_size()?))?;
            Ok(buffer)
        };
        let buffer = reserve(&device).map_err(|e| format!("{name}: {e}"))?;
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        // SAFETY: `gpu` is initialized post-`initialize`; `shape` and `c_name`
        // outlive the calls; `buffer` is live, and the tensor takes its own
        // reference to it.
        let tensor = unsafe {
            let status = StatusHandle::new(M_newStatus());
            let spec = TensorSpecHandle::new(M_newTensorSpec(
                &raw const shape,
                1,
                Dtype::Uint8.to_m_dtype(),
                c_name.as_ptr(),
                self.inner.runtime.devices.gpu_at(device_index).as_ptr(),
            ));
            let ptr = M_tensorFromDriverBuffer(buffer.as_raw(), spec.as_ptr(), status.as_ptr());
            if ptr.is_null() || M_isError(status.as_ptr()) != 0 {
                return Err(format!("{name}: {}", status_error_text(&status)));
            }
            TensorHandle::new(ptr)
        };
        let committed =
            usize::try_from(committed_bytes.min(total_bytes)).map_err(|e| e.to_string())?;
        if committed > 0 {
            Self::zero_tensor_range(self, &tensor, 0, committed);
        }
        Ok(tensor)
    }

    /// See [`engine_core::RuntimeBridge::grow_tensor`].
    ///
    /// # Errors
    /// The memory manager's refusal; the tensor keeps what it had.
    pub fn grow_tensor(
        &mut self,
        tensor: &TensorHandle,
        from_bytes: u64,
        committed_bytes: u64,
    ) -> Result<(), String> {
        // SAFETY: `tensor` is a live handle; the device handle is freed on drop.
        let ordinal = unsafe {
            let device = DeviceHandle::new(M_getTensorDevice(tensor.as_ptr()));
            M_getDeviceId(device.as_ptr())
        };
        let device = driver::Device::accelerator(i64::from(ordinal)).map_err(|e| e.to_string())?;
        let grow = || -> Result<(), DriverError> {
            let buffer = Buffer::from_tensor(tensor)?;
            let granularity = device.commit_granularity()?;
            let committed = buffer.committed_size()?;
            let target =
                (committed_bytes.div_ceil(granularity) * granularity).min(buffer.byte_size()?);
            if target > committed {
                buffer.commit(committed, target - committed)?;
            }
            Ok(())
        };
        grow().map_err(|e| e.to_string())?;
        if committed_bytes > from_bytes {
            let from = usize::try_from(from_bytes).map_err(|e| e.to_string())?;
            let committed = usize::try_from(committed_bytes).map_err(|e| e.to_string())?;
            Self::zero_tensor_range(self, tensor, from, committed - from);
        }
        Ok(())
    }

    /// Total GPU bytes on the primary accelerator, or 0 before `initialize`.
    #[must_use]
    pub fn total_gpu_memory_bytes(&self) -> usize {
        self.total_gpu_memory_bytes_on(0)
    }

    /// What the base load captured of the target's weight-registry
    /// contract (registry, verified shard digests, MEF binding hash) —
    /// or `Unrecorded` when the MEF ships no sidecar, or a spec-only
    /// boot whose adapter's load verified its own contract. The dKV
    /// target term folds exactly this, never a re-read at identity time.
    #[must_use]
    pub fn target_checkpoint_identity(&self) -> engine_core::CheckpointIdentity {
        self.inner.target_checkpoint_identity.clone()
    }

    /// Total bytes on the accelerator at registration index `index`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn total_gpu_memory_bytes_on(&self, index: usize) -> usize {
        let runtime = &self.inner.runtime;
        let bytes = runtime
            .driver
            .as_ref()
            .map_or(0, |driver| allocator_memory_info(driver, index).0);
        bytes as usize
    }

    /// Native compute-stream handle (CUDA `CUstream` / HIP `hipStream_t`) of
    /// the accelerator at ordinal `index` (0 is primary, higher are TP
    /// devices), as an integer: the stream `event_record` enqueues on. Returns
    /// 0 when the device is uninitialized, has no GPU context, or is a
    /// CPU/virtual device. Owned by the context; do not destroy.
    #[must_use]
    pub fn compute_stream_handle(&self, index: usize) -> u64 {
        let Some(driver) = self.inner.runtime.driver.as_ref() else {
            return 0;
        };
        driver.stream(index).native_handle().map_or_else(
            |err| {
                warn!(index, %err, "no compute-stream handle");
                0
            },
            |handle| handle as u64,
        )
    }

    /// Compile (load) a secondary MEF from disk and return its
    /// compiled-model handle. Used for non-main models such as the GPU
    /// sampler MEF.
    pub fn load_mef(&mut self, mef_path: &str) -> CompiledModelHandle {
        let compiled = self
            .compile_mef(mef_path)
            .unwrap_or_else(|why| panic!("load_mef failed for {mef_path}: {why}"));
        self.check_compiled_device_refs(mef_path, compiled.as_ptr());
        compiled
    }

    /// [`Self::load_mef`], returning a MEF that does not compile or that
    /// names devices this context did not register as an error.
    pub fn try_load_mef(&mut self, mef_path: &str) -> Result<CompiledModelHandle, String> {
        let compiled = self
            .compile_mef(mef_path)
            .map_err(|why| format!("{mef_path} does not load: {why}"))?;
        if let Some(refs) = Self::introspect_device_refs(compiled.as_ptr()) {
            let registered =
                engine_core::device_refs::registered_refs(&self.inner.runtime.devices.ordinals);
            engine_core::device_refs::check_device_refs(&refs, &registered)
                .map_err(|why| format!("{mef_path}: {why}"))?;
        }
        Ok(compiled)
    }

    fn compile_mef(&mut self, mef_path: &str) -> Result<CompiledModelHandle, String> {
        let path_cstr =
            CString::new(mef_path).map_err(|_| "the MEF path contains a NUL byte".to_owned())?;
        let ctx_ptr = self.inner.runtime.ctx.as_ptr();
        // SAFETY: `ctx` is initialized post-`initialize`;
        // `M_compileModelSync` consumes the compile config (we
        // `release` the wrapper just before the call).
        unsafe {
            let status = StatusHandle::new(M_newStatus());
            let compile_config = CompileConfigHandle::new(M_newCompileConfig());
            M_setModelPath(compile_config.as_ptr(), path_cstr.as_ptr());
            let mut raw_compile_config = compile_config.release();
            let compiled = CompiledModelHandle::new(M_compileModelSync(
                ctx_ptr,
                &raw mut raw_compile_config,
                status.as_ptr(),
            ));
            if M_isError(status.as_ptr()) != 0 {
                return Err(status_error_text(&status));
            }
            Ok(compiled)
        }
    }

    /// Fails the boot when a compiled MEF's baked-in device refs name
    /// devices this runtime context did not register. A MEF exported under
    /// `CUDA_VISIBLE_DEVICES=<gpus>` addresses `gpu:0..N-1`; a boot that
    /// instead registers raw `--devices` ordinals dies on the first forward
    /// with an opaque MLRT device error ("input 'input0' on incorrect
    /// device"). Refusing here names both sides and the visibility
    /// convention. Introspection unavailable (older shim, unresolvable
    /// value) skips the check rather than blocking the boot.
    fn check_compiled_device_refs(&self, mef_path: &str, compiled: *mut M_AsyncCompiledModel) {
        let Some(refs) = Self::introspect_device_refs(compiled) else {
            return;
        };
        let registered =
            engine_core::device_refs::registered_refs(&self.inner.runtime.devices.ordinals);
        if let Err(err) = engine_core::device_refs::check_device_refs(&refs, &registered) {
            error!(mef_path = %mef_path, "{err}");
            engine_core::exit_now(1);
        }
    }

    /// The distinct compile-time `DeviceRef`s (label, id) the compiled
    /// artifact's submodels require, or `None` when introspection is
    /// unavailable (older shim, unresolvable compiled value, or a
    /// too-small label bound).
    fn introspect_device_refs(compiled: *mut M_AsyncCompiledModel) -> Option<Vec<(String, u64)>> {
        // Sizing call first: null buffers return the required pair count.
        // SAFETY: `compiled` is a live `M_AsyncCompiledModel`; the sizing
        // call writes nothing (null out-params) and returns 0 on failure.
        let count = unsafe {
            m_ext_model_device_refs(compiled, std::ptr::null_mut(), std::ptr::null_mut(), 0, 0)
        };
        if count == 0 {
            return None;
        }
        // Labels are short (the closed "cpu"/"gpu" set of
        // `DeviceSpecs.h`); 32 bytes per label is a generous bound.
        const LABEL_CAPACITY: usize = 32;
        let mut labels = vec![0_u8; count * LABEL_CAPACITY];
        let mut ids = vec![0_u64; count];
        // SAFETY: the buffers are sized exactly as the sizing call
        // required; the shim writes within them or returns 0 without
        // writing.
        let written = unsafe {
            m_ext_model_device_refs(
                compiled,
                labels.as_mut_ptr().cast(),
                ids.as_mut_ptr(),
                count,
                LABEL_CAPACITY,
            )
        };
        (written == count).then(|| {
            labels
                .chunks(LABEL_CAPACITY)
                .zip(ids)
                .map(|(label, id)| {
                    let end = label.iter().position(|&b| b == 0).unwrap_or(label.len());
                    (String::from_utf8_lossy(&label[..end]).into_owned(), id)
                })
                .collect()
        })
    }

    /// Initialize a compiled MEF with no weights and block until ready.
    /// Used to materialize a secondary MEF after [`load_mef`](Self::load_mef).
    pub fn init_mef(&mut self, compiled: &CompiledModelHandle) -> ModelHandle {
        self.try_init_mef(compiled)
            .unwrap_or_else(|why| panic!("init_mef: {why}"))
    }

    /// [`Self::init_mef`], returning a failed initialization as an error.
    pub fn try_init_mef(&mut self, compiled: &CompiledModelHandle) -> Result<ModelHandle, String> {
        let ctx_ptr = self.inner.runtime.ctx.as_ptr();
        // SAFETY: `compiled` is a borrowed valid handle; `ctx` is
        // initialized; a null weights pointer is permitted by the
        // public C API for weights-free models.
        unsafe {
            let status = StatusHandle::new(M_newStatus());
            let model = ModelHandle::new(M_initModel(
                ctx_ptr,
                compiled.as_ptr(),
                std::ptr::null_mut(),
                status.as_ptr(),
            ));
            if M_isError(status.as_ptr()) != 0 {
                return Err(format!("init failed: {}", status_error_text(&status)));
            }
            M_waitForModel(model.as_ptr(), status.as_ptr());
            if M_isError(status.as_ptr()) != 0 {
                return Err(format!("wait failed: {}", status_error_text(&status)));
            }
            Ok(model)
        }
    }

    /// Initialize a compiled secondary MEF *with* a weights registry built
    /// from the parallel `weight_names` / `weight_data` arrays, then block
    /// until ready.
    ///
    /// Unlike [`init_mef`](Self::init_mef) (which passes a null registry for
    /// weight-free graphs such as the sampler MEF), this path is for
    /// weighted secondary graphs — e.g. the fused speculative-decoding MEF,
    /// whose `target.*` and `draft.*` weights are not baked into the MEF and
    /// must be supplied at init time. The registry construction mirrors the
    /// main-model path in [`initialize`](Self::initialize).
    ///
    /// `weight_names[i]` is the registry key the compiled graph expects (e.g.
    /// `target.layers.0.self_attn.q_proj.weight`) and `weight_data[i]` points
    /// at the corresponding raw weight bytes.
    ///
    /// # Safety
    ///
    /// Each pointer in `weight_data` must point at a valid buffer for the
    /// corresponding weight tensor for every use by the returned model.
    /// Host-resident constants can keep borrowing host buffers during
    /// execution; initialization does not establish that they were copied.
    pub unsafe fn init_mef_with_weights(
        &mut self,
        compiled: &CompiledModelHandle,
        weight_names: &[&str],
        weight_data: &[*const u8],
    ) -> ModelHandle {
        assert_eq!(
            weight_names.len(),
            weight_data.len(),
            "init_mef_with_weights: weight_names / weight_data length mismatch",
        );
        let status = StatusHandle::new(unsafe { M_newStatus() });

        // `name_storage` owns the CStrings the registry borrows by pointer;
        // the bridge keeps both together.
        let name_storage: Vec<CString> = weight_names
            .iter()
            .map(|n| CString::new(*n).expect("weight name contains an interior NUL byte"))
            .collect();
        let mut name_ptrs: Vec<*const c_char> = name_storage.iter().map(|s| s.as_ptr()).collect();
        let mut data_ptrs: Vec<*const c_void> =
            weight_data.iter().map(|p| (*p).cast::<c_void>()).collect();

        // SAFETY: `ctx` is initialized post-`initialize`; `name_ptrs` borrow
        // `name_storage`, kept with the registry, and `data_ptrs` borrow caller
        // buffers valid for every model use per this method's `# Safety`
        // contract.
        let (model, registry) = unsafe {
            init_model_with_registry(
                &self.inner.runtime.ctx,
                compiled,
                &mut name_ptrs,
                &mut data_ptrs,
                &status,
            )
        };
        self.inner
            .secondary_registries
            .push((registry, name_storage));
        model
    }

    /// Like [`init_mef_with_weights`](Self::init_mef_with_weights), but
    /// initializes submodel `model_name` instead of submodel 0 — needed for
    /// gemma-4's fused MTP MEF, whose vision submodel is submodel 0.
    ///
    /// # Safety
    /// Same contract as [`init_mef_with_weights`](Self::init_mef_with_weights).
    pub unsafe fn init_mef_with_weights_named(
        &mut self,
        compiled: &CompiledModelHandle,
        model_name: &str,
        weight_names: &[&str],
        weight_data: &[*const u8],
    ) -> ModelHandle {
        assert_eq!(
            weight_names.len(),
            weight_data.len(),
            "init_mef_with_weights_named: weight_names / weight_data length mismatch",
        );
        let ctx_ptr = self.inner.runtime.ctx.as_ptr();
        let model_name_cstr =
            CString::new(model_name).expect("model name contains an interior NUL byte");

        // `name_storage` owns the CStrings the registry borrows by pointer;
        // the bridge keeps both together.
        let name_storage: Vec<CString> = weight_names
            .iter()
            .map(|n| CString::new(*n).expect("weight name contains an interior NUL byte"))
            .collect();
        let mut name_ptrs: Vec<*const c_char> = name_storage.iter().map(|s| s.as_ptr()).collect();
        let mut data_ptrs: Vec<*const c_void> =
            weight_data.iter().map(|p| (*p).cast::<c_void>()).collect();

        // SAFETY: `ctx_ptr` is initialized post-`initialize`; `name_ptrs` /
        // `data_ptrs` borrow buffers valid for the call per this method's
        // `# Safety` contract.
        unsafe {
            let status = StatusHandle::new(M_newStatus());
            let weights_registry = M_newWeightsRegistry(
                name_ptrs.as_mut_ptr(),
                data_ptrs.as_mut_ptr(),
                name_ptrs.len(),
                status.as_ptr(),
            );
            check_status(&status, "Failed to create weights registry");

            let model = m_ext_init_named_model(
                ctx_ptr,
                compiled.as_ptr(),
                model_name_cstr.as_ptr(),
                weights_registry,
            );
            assert!(
                !model.is_null(),
                "init_mef_with_weights_named: named submodel init failed \
                 (no submodel named {model_name:?}, or initialization errored)",
            );
            self.inner
                .secondary_registries
                .push((WeightsRegistryHandle::new(weights_registry), name_storage));
            ModelHandle::new(model)
        }
    }

    /// Drop the resident pages of the checkpoint mmap, keeping the mapping:
    /// the registry's host pointers stay valid, since the MEF's host-JIT
    /// launch code reads its scalar scales through them every step (see
    /// `host_weight_storage`). Everything else was copied to the GPU at
    /// initialization, so only those few pages fault back in.
    #[must_use]
    pub fn release_weight_pages(&self) -> usize {
        self.inner
            .weight_loader
            .as_ref()
            .map_or(0, WeightLoader::release_all_pages)
    }
}

impl Default for RuntimeBridge {
    fn default() -> Self {
        Self::new()
    }
}

// `CAPIHandle` is `Send` but not `Sync` (no per-handle synchronization;
// see its module doc). `RuntimeBridge` opts into `Sync` at the
// container level: the engine architecture owns the bridge on the
// executor `std::thread`, the scheduler tokio task coordinates via
// message passing, and `&mut self` methods enforce exclusive access to
// every C-API call through the borrow checker. Method paths that take
// `&self` only read from cached fields or hand off to MAX C calls
// whose documented contract is reentrancy-safe for queries. Tightening
// this back to a `Mutex<State>` is post-port refactoring.
unsafe impl Sync for RuntimeBridge {}

/// The inputs or outputs that `compiled`'s submodel `model_name` (the first
/// when `None`) declares, or `None` when the runtime cannot report them.
pub(crate) fn compiled_tensor_decls(
    compiled: &CompiledModelHandle,
    model_name: Option<&str>,
    side: TensorSide,
) -> Option<Vec<DeclaredTensor>> {
    let name = model_name.map(CString::new).transpose().ok()?;
    let name = name.as_ref().map_or(std::ptr::null(), |n| n.as_ptr());
    let side = match side {
        TensorSide::Inputs => MExtTensorSide::M_EXT_TENSOR_INPUTS,
        TensorSide::Outputs => MExtTensorSide::M_EXT_TENSOR_OUTPUTS,
    };
    let mut count: usize = 0;
    // SAFETY: `compiled` is a live `M_AsyncCompiledModel`; a zero capacity
    // with a null buffer asks the shim for the count alone.
    let ok = unsafe {
        m_ext_model_tensor_decls(
            compiled.as_ptr(),
            name,
            side,
            std::ptr::null_mut(),
            0,
            &raw mut count,
        )
    };
    if ok == 0 {
        return None;
    }
    let mut decls: Vec<MExtTensorDecl> = std::iter::repeat_with(MExtTensorDecl::default)
        .take(count)
        .collect();
    let mut written: usize = 0;
    // SAFETY: as above; `decls` holds `count` writable declarations.
    let ok = unsafe {
        m_ext_model_tensor_decls(
            compiled.as_ptr(),
            name,
            side,
            decls.as_mut_ptr(),
            decls.len(),
            &raw mut written,
        )
    };
    (ok != 0 && written == count).then(|| decls.iter().map(declared_tensor).collect())
}

fn declared_tensor(decl: &MExtTensorDecl) -> DeclaredTensor {
    let shape = usize::try_from(decl.rank)
        .ok()
        .and_then(|rank| decl.dims.get(..rank))
        .map(|dims| dims.iter().map(|&d| u64::try_from(d).ok()).collect());
    let device = match decl.device_kind {
        MExtDeviceKind::M_EXT_DEVICE_CPU => Some(DeclaredDevice::Cpu),
        MExtDeviceKind::M_EXT_DEVICE_GPU => Some(DeclaredDevice::Gpu(decl.device_id)),
        MExtDeviceKind::M_EXT_DEVICE_UNKNOWN => None,
    };
    DeclaredTensor {
        dtype: Dtype::from_m_dtype(decl.dtype),
        shape,
        device,
    }
}

impl engine_core::traits::RuntimeBridge for RuntimeBridge {
    fn target_checkpoint_identity(&self) -> engine_core::CheckpointIdentity {
        Self::target_checkpoint_identity(self)
    }

    fn alloc_gpu_tensor(&mut self, name: &str, shape: &[i64], dtype: Dtype) -> TensorHandle {
        Self::alloc_gpu_tensor(self, name, shape, dtype)
    }

    fn alloc_gpu_tensor_on(
        &mut self,
        name: &str,
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        Self::alloc_gpu_tensor_on(self, name, shape, dtype, device_index)
    }

    fn alloc_gpu_tensor_zeroed_on(
        &mut self,
        name: &str,
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        let tensor =
            Self::alloc_gpu_tensor_uninitialized_on(self, name, shape, dtype, device_index);
        let elements = usize::try_from(shape.iter().product::<i64>().max(0)).expect("fits usize");
        let bytes = elements * dtype.size_bytes();
        if bytes > 0 {
            Self::zero_tensor_range(self, &tensor, 0, bytes);
        }
        tensor
    }

    fn alloc_gpu_tensor_uninitialized_on(
        &mut self,
        _name: &str,
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        // SAFETY: `gpu` is initialized post-`initialize`; `shape` is live for
        // the call.
        let ptr = unsafe {
            m_ext_device_alloc_tensor(
                self.inner.runtime.devices.gpu_at(device_index).as_ptr(),
                shape.as_ptr(),
                shape.len(),
                dtype.to_m_dtype(),
            )
        };
        assert!(!ptr.is_null(), "device tensor allocation failed");
        TensorHandle::new(ptr)
    }

    fn try_reserve_device_bytes(
        &mut self,
        bytes: usize,
        device_index: usize,
    ) -> Option<TensorHandle> {
        let shape = [i64::try_from(bytes).ok()?];
        // SAFETY: `gpu` is initialized post-`initialize`; `shape` is live for
        // the call. The shim returns null when the allocator refuses.
        let ptr = unsafe {
            m_ext_device_alloc_tensor(
                self.inner.runtime.devices.gpu_at(device_index).as_ptr(),
                shape.as_ptr(),
                shape.len(),
                Dtype::Uint8.to_m_dtype(),
            )
        };
        (!ptr.is_null()).then(|| TensorHandle::new(ptr))
    }

    fn alloc_signal_buffer_on(
        &mut self,
        name: &str,
        bytes: i64,
        device_index: usize,
    ) -> TensorHandle {
        Self::alloc_signal_buffer_on(self, name, bytes, device_index)
    }

    fn alloc_completion_flag(&mut self) -> *mut core::ffi::c_void {
        Self::alloc_completion_flag(self)
    }

    fn signal_completion_flag(&mut self, flag: *mut core::ffi::c_void, value: u64) {
        Self::signal_completion_flag(self, flag, value);
    }

    fn enqueue_gated_host_task(
        &mut self,
        flag: *mut core::ffi::c_void,
        value: u64,
        task: HostTask,
    ) -> Result<(), HostTask> {
        Self::enqueue_gated_host_task(self, flag, value, task)
    }

    fn upload_to_gpu(
        &mut self,
        name: &str,
        bytes: &[u8],
        shape: &[i64],
        dtype: Dtype,
    ) -> TensorHandle {
        Self::upload_to_gpu(self, name, bytes, shape, dtype)
    }

    fn upload_to_gpu_on(
        &mut self,
        name: &str,
        bytes: &[u8],
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        Self::upload_to_gpu_on(self, name, bytes, shape, dtype, device_index)
    }

    fn create_view(&self, src: &TensorHandle, new_shape: &[i64], dtype: Dtype) -> TensorHandle {
        Self::create_view(self, src, new_shape, dtype)
    }

    fn create_view_at(
        &self,
        src: &TensorHandle,
        byte_offset: usize,
        new_shape: &[i64],
        dtype: Dtype,
    ) -> TensorHandle {
        Self::create_view_at(self, src, byte_offset, new_shape, dtype)
    }

    fn copy_to_tensor(&mut self, tensor: &TensorHandle, src: &[u8]) {
        Self::copy_to_tensor(self, tensor, src);
    }

    unsafe fn copy_to_tensor_range(
        &mut self,
        dst: &TensorHandle,
        dst_offset: usize,
        src_data: *const u8,
        byte_len: usize,
    ) {
        // SAFETY: see `Self::copy_to_tensor_range`.
        unsafe { Self::copy_to_tensor_range(self, dst, dst_offset, src_data, byte_len) }
    }

    fn copy_host_pad_to_tensor_range(
        &mut self,
        dst: &TensorHandle,
        dst_offset: usize,
        pad: &HostPadToken,
        src_offset: usize,
        byte_len: usize,
    ) -> bool {
        Self::copy_host_pad_to_tensor_range(self, dst, dst_offset, pad, src_offset, byte_len)
    }

    fn zero_tensor_range(&mut self, tensor: &TensorHandle, byte_offset: usize, byte_len: usize) {
        Self::zero_tensor_range(self, tensor, byte_offset, byte_len);
    }

    fn copy_tensor_range(
        &mut self,
        dst: &TensorHandle,
        dst_offset: usize,
        src: &TensorHandle,
        src_offset: usize,
        byte_len: usize,
    ) {
        Self::copy_tensor_range(self, dst, dst_offset, src, src_offset, byte_len);
    }

    fn copy_tensor_ranges(&mut self, copies: &[TensorRangeCopy<'_>]) {
        Self::copy_tensor_ranges(self, copies);
    }

    fn alloc_host_pad(&mut self, len: usize, device_index: usize) -> Option<HostPadToken> {
        if len == 0 {
            return None;
        }
        let driver = self.inner.runtime.driver.as_ref()?;
        capi::alloc_pad(driver.device(device_index), len)
            .inspect_err(|err| warn!(len, device_index, %err, "alloc_host_pad"))
            .ok()
    }

    fn alloc_host_region(
        &mut self,
        byte_size: usize,
        row_bytes: usize,
        chunk_bytes: usize,
        device_index: usize,
        alloc: engine_core::HostStagingAlloc,
        mlock: bool,
    ) -> Result<(HostRegionToken, engine_core::HostRegionChunks), String> {
        if self.inner.runtime.driver.is_none() {
            return Err("the runtime is not initialized".to_owned());
        }
        capi::alloc_host_region(
            self.inner.runtime.devices.ordinals[device_index],
            byte_size,
            row_bytes,
            chunk_bytes,
            alloc,
            mlock,
        )
        .map_err(|err| err.to_string())
    }

    fn copy_tensor_to_host_pad_async(&mut self, tensor: &TensorHandle, pad: &HostPadToken) -> bool {
        let Some(handles) = self.inner.runtime.handles() else {
            return false;
        };
        handles
            .copy_tensor_to_pad(tensor, pad)
            .inspect_err(|err| warn!(%err, "copy_tensor_to_host_pad_async"))
            .is_ok()
    }

    fn compute_stream_handle(&self, device_index: usize) -> u64 {
        Self::compute_stream_handle(self, device_index)
    }

    fn create_input_map(&mut self, num_slots: usize) -> TensorMapHandle {
        Self::create_input_map(self, num_slots)
    }

    fn input_map_slot_count(&self, map: &TensorMapHandle) -> usize {
        Self::input_map_slot_count(self, map)
    }

    fn wire_slot(&mut self, map: &mut TensorMapHandle, slot_idx: usize, tensor: &TensorHandle) {
        Self::wire_slot(self, map, slot_idx, tensor);
    }

    unsafe fn wire_scalar_slot(
        &mut self,
        map: &mut TensorMapHandle,
        slot_idx: usize,
        ptr: *mut u8,
        shape: &[i64],
        dtype: Dtype,
    ) {
        // SAFETY: see `Self::wire_scalar_slot`.
        unsafe { Self::wire_scalar_slot(self, map, slot_idx, ptr, shape, dtype) }
    }

    fn execute_model(&mut self, batch_id: u64, input_map: &mut TensorMapHandle) -> TensorMapHandle {
        Self::execute_model(self, batch_id, input_map)
    }

    fn execute_model_with(
        &mut self,
        batch_id: u64,
        model: &ModelHandle,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        Self::execute_model_with(self, batch_id, model, input_map)
    }

    fn capture_graph(
        &mut self,
        batch_id: u64,
        key: u64,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        Self::capture_graph(self, batch_id, key, input_map)
    }

    fn replay_graph(&mut self, batch_id: u64, key: u64, input_map: &mut TensorMapHandle) {
        Self::replay_graph(self, batch_id, key, input_map);
    }

    fn capture_graph_with(
        &mut self,
        batch_id: u64,
        model: &ModelHandle,
        key: u64,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        Self::capture_graph_with(self, batch_id, model, key, input_map)
    }

    fn set_capture_headroom(&mut self, floor: &[usize]) {
        self.capture_headroom = floor.to_vec();
    }

    fn capture_headroom(&self) -> &[usize] {
        &self.capture_headroom
    }

    fn capture_refused(&self) -> bool {
        self.capture_refused
    }

    fn set_capture_hint(&mut self, hint: Option<String>) {
        self.capture_hint = hint;
    }

    fn replay_graph_with(
        &mut self,
        batch_id: u64,
        model: &ModelHandle,
        key: u64,
        input_map: &mut TensorMapHandle,
    ) {
        Self::replay_graph_with(self, batch_id, model, key, input_map);
    }

    fn get_tensor_from_map(&mut self, map: &mut TensorMapHandle, name: &str) -> TensorHandle {
        Self::get_tensor_from_map(self, map, name)
    }

    fn copy_tensor_to_host(&mut self, tensor: &TensorHandle) -> TensorHandle {
        Self::copy_tensor_to_host(self, tensor)
    }

    fn copy_tensor_owned(&mut self, tensor: &TensorHandle) -> Option<TensorHandle> {
        // SAFETY: `tensor` is a live handle. The device is owned, and freed,
        // by its handle; the copy allocates on that device's context and
        // enqueues on its stream, behind the forward that writes `tensor`.
        unsafe {
            let device = DeviceHandle::new(M_getTensorDevice(tensor.as_ptr()));
            if device.is_null() {
                error!("copy_tensor_owned: the tensor has no storage");
                flush_telemetry_and_exit();
            }
            let status = StatusHandle::new(M_newStatus());
            let copy = M_copyTensorToDevice(tensor.as_ptr(), device.as_ptr(), status.as_ptr());
            check_status(
                &status,
                "copying a step's output out of its forward's block failed",
            );
            Some(TensorHandle::new(copy))
        }
    }

    fn tensor_dtype(&self, tensor: &TensorHandle) -> Dtype {
        Self::tensor_dtype(self, tensor)
    }

    fn tensor_num_elements(&self, tensor: &TensorHandle) -> usize {
        Self::tensor_num_elements(self, tensor)
    }

    fn tensor_shape(&self, tensor: &TensorHandle) -> Option<Vec<i64>> {
        // SAFETY: the live tensor owns its storage; the returned spec is newly
        // allocated and released by TensorSpecHandle on every return path.
        let spec = TensorSpecHandle::new(unsafe { M_getTensorSpec(tensor.as_ptr()) });
        if spec.is_null() {
            return None;
        }
        let rank = usize::try_from(unsafe { M_getRank(spec.as_ptr()) }).ok()?;
        let dims: Vec<_> = (0..rank)
            .map(|axis| unsafe { M_getDimAt(spec.as_ptr(), axis) })
            .collect();
        // A zero extent is a real empty axis, such as a data-parallel
        // replica with no rows; a dynamic dimension reads as negative.
        dims.iter().all(|&dim| dim >= 0).then_some(dims)
    }

    unsafe fn tensor_data(&self, tensor: &TensorHandle) -> *const u8 {
        // SAFETY: see `Self::tensor_data`.
        unsafe { Self::tensor_data(self, tensor) }
    }

    fn load_mef(&mut self, mef_path: &str) -> CompiledModelHandle {
        Self::load_mef(self, mef_path)
    }

    fn init_mef(&mut self, compiled: &CompiledModelHandle) -> ModelHandle {
        Self::init_mef(self, compiled)
    }

    fn try_load_mef(&mut self, mef_path: &str) -> Result<CompiledModelHandle, String> {
        Self::try_load_mef(self, mef_path)
    }

    fn try_init_mef(&mut self, compiled: &CompiledModelHandle) -> Result<ModelHandle, String> {
        Self::try_init_mef(self, compiled)
    }

    unsafe fn init_mef_with_weights(
        &mut self,
        compiled: &CompiledModelHandle,
        weight_names: &[&str],
        weight_data: &[*const u8],
    ) -> ModelHandle {
        unsafe { Self::init_mef_with_weights(self, compiled, weight_names, weight_data) }
    }

    unsafe fn init_mef_with_weights_named(
        &mut self,
        compiled: &CompiledModelHandle,
        model_name: &str,
        weight_names: &[&str],
        weight_data: &[*const u8],
    ) -> ModelHandle {
        unsafe {
            Self::init_mef_with_weights_named(self, compiled, model_name, weight_names, weight_data)
        }
    }

    fn release_weight_pages(&self) -> usize {
        Self::release_weight_pages(self)
    }

    fn model_input_count(&self, compiled: &CompiledModelHandle) -> Option<usize> {
        let mut num_inputs: usize = 0;
        let mut signal_size_bytes: u64 = 0;
        // Pass an out-of-range signal index so the shim skips the
        // per-input `getSizeInBytes()` (it computes a signal size only when
        // the index is in range). That call aborts on a spec with symbolic
        // dimensions — every sampler input (logits `[*, vocab]`, bitmask
        // `[batch, vocab]`, ...) has one — and we only need `num_inputs`.
        // SAFETY: `compiled` is a live `M_AsyncCompiledModel`; the shim reads
        // its input specs and writes the out-params on success. Returns 0 —
        // writing nothing — when the count can't be resolved → `None`.
        let ok = unsafe {
            m_ext_model_spec_input_info(
                compiled.as_ptr(),
                usize::MAX,
                &raw mut num_inputs,
                &raw mut signal_size_bytes,
            )
        };
        (ok != 0).then_some(num_inputs)
    }

    fn input_size_bytes(&self, slot_idx: usize) -> Option<u64> {
        Self::input_size_bytes(self, slot_idx)
    }

    fn named_submodel_input_info(
        &self,
        compiled: &CompiledModelHandle,
        model_name: &str,
        size_slot: usize,
    ) -> Option<(usize, u64)> {
        let name = CString::new(model_name).ok()?;
        let mut num_inputs: usize = 0;
        let mut size_bytes: u64 = 0;
        // SAFETY: `compiled` is a live `M_AsyncCompiledModel`; the shim reads
        // the named submodel's input specs and writes the out-params only on
        // success (returns 0 otherwise).
        let ok = unsafe {
            m_ext_model_named_spec_input_info(
                compiled.as_ptr(),
                name.as_ptr(),
                size_slot,
                &raw mut num_inputs,
                &raw mut size_bytes,
            )
        };
        (ok != 0 && size_slot < num_inputs).then_some((num_inputs, size_bytes))
    }

    fn submodel_tensors(
        &self,
        compiled: &CompiledModelHandle,
        model_name: Option<&str>,
        side: TensorSide,
    ) -> Option<Vec<DeclaredTensor>> {
        compiled_tensor_decls(compiled, model_name, side)
    }

    fn gpu_sm_count(&self) -> usize {
        Self::gpu_sm_count(self)
    }

    fn free_gpu_memory_bytes(&self) -> usize {
        Self::free_gpu_memory_bytes(self)
    }

    fn total_gpu_memory_bytes(&self) -> usize {
        Self::total_gpu_memory_bytes(self)
    }

    fn free_gpu_memory_bytes_on(&self, index: usize) -> usize {
        Self::free_gpu_memory_bytes_on(self, index)
    }

    fn total_gpu_memory_bytes_on(&self, index: usize) -> usize {
        Self::total_gpu_memory_bytes_on(self, index)
    }

    fn alloc_stats_on(&self, index: usize) -> Option<engine_core::memory_ledger::AllocStats> {
        Self::alloc_stats_on(self, index)
    }

    fn reset_alloc_peaks_on(&self, index: usize) {
        Self::reset_alloc_peaks_on(self, index);
    }

    fn allocator_headroom_on(&self, index: usize) -> Option<u64> {
        Self::allocator_headroom_on(self, index)
    }

    fn max_single_allocation_bytes_on(&self, index: usize) -> Option<u64> {
        Self::max_single_allocation_bytes_on(self, index)
    }

    fn supports_growable_on(&self, index: usize) -> bool {
        Self::supports_growable_on(self, index)
    }

    fn alloc_gpu_tensor_growable_on(
        &mut self,
        name: &str,
        total_bytes: u64,
        committed_bytes: u64,
        device_index: usize,
    ) -> Result<TensorHandle, String> {
        Self::alloc_gpu_tensor_growable_on(self, name, total_bytes, committed_bytes, device_index)
    }

    fn grow_tensor(
        &mut self,
        tensor: &TensorHandle,
        from_bytes: u64,
        committed_bytes: u64,
    ) -> Result<(), String> {
        Self::grow_tensor(self, tensor, from_bytes, committed_bytes)
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    fn set_device_resident_bytes(&mut self, resident_bytes: u64) {
        Self::set_device_resident_bytes(self, resident_bytes);
    }

    // ---- Async (dispatch-before-commit) execution + device events ----------
    //
    // The FFI returns opaque `MExt*` pointers; we hand them to engine-core
    // tokens with a free *thunk* so engine-core never references the shim
    // symbol directly (its test binary can't link the shim). All abort the
    // process on failure, matching `execute_model`'s fail-fast (a panic on the
    // the loop thread would poison its mutexes).

    fn execute_model_async(&mut self, input_map: &mut TensorMapHandle) -> AsyncExecToken {
        let runtime = &self.inner.runtime;
        // SAFETY: ctx/model are initialized post-`initialize`; `input_map` is
        // borrowed exclusively for the call.
        let handle = unsafe {
            m_ext_execute_model_async(
                runtime.ctx.as_ptr(),
                self.inner.model.as_ptr(),
                input_map.as_ptr(),
                std::ptr::null_mut(),
            )
        };
        if handle.is_null() {
            let why = last_launch_error();
            error!(reason = %why, "execute_model_async: async launch failed");
            engine_core::exit_now(1);
        }
        // SAFETY: non-null handle from the shim, freed by the matching thunk.
        unsafe { AsyncExecToken::new(handle.cast::<c_void>(), async_exec_free_thunk) }
    }

    fn execute_model_async_with(
        &mut self,
        model: &ModelHandle,
        input_map: &mut TensorMapHandle,
    ) -> AsyncExecToken {
        let ctx = self.inner.runtime.ctx.as_ptr();
        // SAFETY: ctx is initialized post-`initialize`; `model` and `input_map`
        // are live and borrowed exclusively for the call.
        let handle = unsafe {
            m_ext_execute_model_async(
                ctx,
                model.as_ptr(),
                input_map.as_ptr(),
                std::ptr::null_mut(),
            )
        };
        if handle.is_null() {
            let why = last_launch_error();
            error!(
                reason = %why,
                "execute_model_async_with: async launch failed"
            );
            engine_core::exit_now(1);
        }
        // SAFETY: non-null handle from the shim, freed by the matching thunk.
        unsafe { AsyncExecToken::new(handle.cast::<c_void>(), async_exec_free_thunk) }
    }

    fn execute_model_async_after(
        &mut self,
        model: &ModelHandle,
        input_map: &mut TensorMapHandle,
        after: AsyncExecToken,
    ) -> AsyncExecToken {
        let ctx = self.inner.runtime.ctx.as_ptr();
        let after = after.into_raw().cast::<MExtAsyncExec>();
        // SAFETY: ctx is initialized post-`initialize`; `model` and `input_map`
        // are live and borrowed exclusively for the call; `after` is a live
        // handle the shim consumes exactly once, also on refusal.
        let handle =
            unsafe { m_ext_execute_model_async(ctx, model.as_ptr(), input_map.as_ptr(), after) };
        if handle.is_null() {
            let why = last_launch_error();
            error!(
                reason = %why,
                "execute_model_async_after: async launch failed"
            );
            engine_core::exit_now(1);
        }
        // SAFETY: non-null handle from the shim, freed by the matching thunk.
        unsafe { AsyncExecToken::new(handle.cast::<c_void>(), async_exec_free_thunk) }
    }

    fn execute_chained_async_keep(
        &mut self,
        prev: &AsyncExecToken,
        model: &ModelHandle,
        inputs: &mut TensorMapHandle,
        prev_output_name: &str,
        input_name: &str,
    ) -> AsyncExecToken {
        let out_name = CString::new(prev_output_name).expect("prev output name has NUL");
        let in_name = CString::new(input_name).expect("input name has NUL");
        // `as_raw` BORROWS `prev` (the shim does not free it), so `prev` stays
        // awaitable by the caller (e.g. retire's host D2H).
        let prev_ptr = prev.as_raw().cast::<MExtAsyncExec>();
        let ctx = self.inner.runtime.ctx.as_ptr();
        // SAFETY: `prev_ptr` is a live, borrowed handle (not consumed); the
        // model + map are live; names are valid C strings.
        let handle = unsafe {
            m_ext_execute_chained_async_keep(
                ctx,
                prev_ptr,
                model.as_ptr(),
                inputs.as_ptr(),
                out_name.as_ptr(),
                in_name.as_ptr(),
            )
        };
        if handle.is_null() {
            let why = last_launch_error();
            error!(
                reason = %why,
                "execute_chained_async_keep: chained launch failed"
            );
            engine_core::exit_now(1);
        }
        // SAFETY: non-null handle from the shim, freed by the matching thunk.
        unsafe { AsyncExecToken::new(handle.cast::<c_void>(), async_exec_free_thunk) }
    }

    fn execute_chained_async_multi(
        &mut self,
        model: &ModelHandle,
        inputs: &mut TensorMapHandle,
        priors: Vec<AsyncExecToken>,
        prior_output_names: &[&str],
        input_names: &[&str],
    ) -> AsyncExecToken {
        let n = priors.len();
        assert_eq!(
            n,
            prior_output_names.len(),
            "priors/output_names length mismatch"
        );
        assert_eq!(n, input_names.len(), "priors/input_names length mismatch");
        // Build C strings first (a NUL panic must not leak the about-to-be-
        // consumed prior handles).
        let out_cs: Vec<CString> = prior_output_names
            .iter()
            .map(|s| CString::new(*s).expect("prior output name has NUL"))
            .collect();
        let in_cs: Vec<CString> = input_names
            .iter()
            .map(|s| CString::new(*s).expect("input name has NUL"))
            .collect();
        let out_ptrs: Vec<*const c_char> = out_cs.iter().map(|c| c.as_ptr()).collect();
        let in_ptrs: Vec<*const c_char> = in_cs.iter().map(|c| c.as_ptr()).collect();
        // Consume the prior tokens: the shim frees each distinct prior exactly
        // once. `into_raw` makes the tokens' Drop a no-op.
        let prior_ptrs: Vec<*mut MExtAsyncExec> = priors
            .into_iter()
            .map(|p| p.into_raw().cast::<MExtAsyncExec>())
            .collect();
        let ctx = self.inner.runtime.ctx.as_ptr();
        // SAFETY: `prior_ptrs` are live handles consumed once by the shim; the
        // model + map are live; name arrays parallel `prior_ptrs` (len `n`).
        let handle = unsafe {
            m_ext_execute_chained_async_multi(
                ctx,
                model.as_ptr(),
                inputs.as_ptr(),
                prior_ptrs.as_ptr(),
                out_ptrs.as_ptr(),
                in_ptrs.as_ptr(),
                n,
            )
        };
        if handle.is_null() {
            let why = last_launch_error();
            error!(
                reason = %why,
                "execute_chained_async_multi: chained multi-input launch failed"
            );
            engine_core::exit_now(1);
        }
        // SAFETY: non-null handle from the shim, freed by the matching thunk.
        unsafe { AsyncExecToken::new(handle.cast::<c_void>(), async_exec_free_thunk) }
    }

    fn await_async_results(&mut self, handle: AsyncExecToken) -> TensorMapHandle {
        // `into_raw` transfers ownership to the consuming shim call (which frees
        // it), so the token's Drop is a no-op.
        let ptr = handle.into_raw().cast::<MExtAsyncExec>();
        let ctx = self.inner.runtime.ctx.as_ptr();
        // SAFETY: `ptr` is a live handle consumed exactly once; `ctx` is this
        // bridge's live runtime context.
        let output = unsafe { m_ext_await_async_results(ctx, ptr) };
        if output.is_null() {
            error!("await_async_results: async execution failed");
            engine_core::exit_now(1);
        }
        TensorMapHandle::new(output)
    }

    fn release_captured_graph(&mut self, model: &ModelHandle, key: u64) {
        // The C API retains any live replay; the adapter retains its input/output buffers.
        unsafe {
            M_releaseCapturedGraphs(
                self.inner.runtime.ctx.as_ptr(),
                model.as_ptr(),
                &raw const key,
                1,
                self.inner.runtime.status.as_ptr(),
            );
        }
        check_status(&self.inner.runtime.status, "captured graph release failed");
    }

    fn synchronize_devices(&mut self) {
        for device in &self.inner.runtime.devices.gpus {
            // Unlike event waiting, this polls DeviceContext's deferred frees.
            unsafe {
                M_synchronizeDevice(device.as_ptr(), self.inner.runtime.status.as_ptr());
            }
            check_status(&self.inner.runtime.status, "device synchronization failed");
        }
    }

    fn event_create(&mut self) -> DeviceEventToken {
        let driver = self.inner.runtime.driver_or_exit("event_create");
        capi::new_event(driver.device(0)).unwrap_or_else(|err| {
            error!(%err, "event_create");
            engine_core::exit_now(1);
        })
    }

    fn event_record(&mut self, event: &DeviceEventToken) {
        let driver = self.inner.runtime.driver_or_exit("event_record");
        if let Err(err) = driver.stream(0).record(capi::event(event)) {
            error!(%err, "event_record");
            engine_core::exit_now(1);
        }
    }

    fn event_synchronize(&mut self, event: &DeviceEventToken) {
        if let Err(err) = capi::event(event).synchronize() {
            error!(%err, "event_synchronize");
            engine_core::exit_now(1);
        }
    }

    fn event_is_ready(&mut self, event: &DeviceEventToken) -> bool {
        capi::event(event).is_ready().unwrap_or(false)
    }

    fn event_create_timed(&mut self) -> Option<DeviceEventToken> {
        let driver = self.inner.runtime.driver_or_exit("event_create_timed");
        capi::new_event_timed(driver.device(0))
            .inspect_err(|err| warn!(%err, "event_create_timed"))
            .ok()
    }

    fn event_elapsed_ms(
        &mut self,
        start: &DeviceEventToken,
        end: &DeviceEventToken,
    ) -> Option<f64> {
        capi::elapsed_ms(start, end)
    }

    fn record_fence(&mut self, device_index: usize) -> Box<dyn DeviceFence> {
        let driver = self.inner.runtime.driver_or_exit("record_fence");
        let event = Event::new(driver.device(device_index)).and_then(|event| {
            driver.stream(device_index).record(&event)?;
            Ok(event)
        });
        match event {
            Ok(event) => Box::new(capi::EventFence(event)),
            Err(err) => {
                error!(device_index, %err, "record_fence");
                engine_core::exit_now(1);
            }
        }
    }

    fn peer_access_available(&self) -> bool {
        !self.inner.runtime.no_peer_access
    }

    fn peer_copy_engine(&mut self, arenas: &[&TensorHandle]) -> Option<Box<dyn PeerCopyEngine>> {
        match capi::SideCopies::open(&self.inner.runtime.devices.ordinals, arenas) {
            Ok(engine) => engine.map(|engine| Box::new(engine) as Box<dyn PeerCopyEngine>),
            Err(err) => {
                warn!(%err, "peer copy engine: the side queues did not open");
                None
            }
        }
    }
}

/// Ends the process on a capture attempt that failed.
///
/// A capture that fails inside the record can leave its stream's capture
/// sequence invalidated, and CUDA then refuses every enqueue on that stream
/// until the sequence is ended, which MAX's driver cannot do. Rather than guess
/// whether the devices can still serve eager, any failure stops here, naming
/// the CUDA error. One that ran out of memory names what to lower: `hint`,
/// the flag values the capturing caller computed for its shape, or the
/// batch size when the caller gave none.
fn capture_failed(key: u64, what: &str, err: &str, hint: Option<&str>) -> ! {
    error!(key, %err, "{}", capture_failure_message(what, err, hint));
    flush_telemetry_and_exit()
}

/// The error [`capture_failed`] logs.
fn capture_failure_message(what: &str, err: &str, hint: Option<&str>) -> String {
    const NO_CAPTURE: &str = "--no-device-graph-capture to serve without capture";
    if !is_out_of_memory(err) {
        return format!("{what} failed; reboot with {NO_CAPTURE}");
    }
    match hint {
        // A hint that names a flag offers a remedy, so ours is the other one.
        Some(hint) if hint.contains("--") => {
            format!("{what} ran out of device memory {hint}; or reboot with {NO_CAPTURE}")
        }
        Some(hint) => format!("{what} ran out of device memory {hint}; reboot with {NO_CAPTURE}"),
        None => format!(
            "{what} ran out of device memory; reboot with a lower --max-batch-size, or with \
             {NO_CAPTURE}"
        ),
    }
}

/// Whether a capture error is a device running out of memory: the driver's
/// (`CUDA_ERROR_OUT_OF_MEMORY`, `hipErrorOutOfMemory`, or their text) or MLRT's
/// memory manager missing an allocation (`Memory manager cannot satisfy
/// allocation`), except a map refused mid-capture, which is not a shortfall.
fn is_out_of_memory(err: &str) -> bool {
    let err = err.to_ascii_lowercase();
    let manager_miss = err.contains("memory manager cannot satisfy allocation")
        && !err.contains("illegal during graph capture");
    manager_miss
        || ["out of memory", "out_of_memory", "outofmemory"]
            .iter()
            .any(|needle| err.contains(needle))
}

/// Flushes the telemetry exporters before a boot-ending error. The normal exit
/// path (the CLI after `serve_until_shutdown`) does the same; without it a
/// failure that ends the boot drops the spans and metrics already recorded.
fn flush_telemetry_and_exit() -> ! {
    engine_telemetry::shutdown();
    engine_core::exit_now(1);
}

/// Abort the process with an error log. Mirrors the C++ prototype's
/// "log + `std::exit(1)`" pattern, through [`flush_telemetry_and_exit`] so the
/// spans and metrics recorded before the failure are not dropped. This file's
/// other exits call `engine_core::exit_now(1)` directly, many of them before
/// telemetry is initialized at all.
fn report_status_and_exit(status: &StatusHandle, message: &str) -> ! {
    error!(
        error = %status_error_text(status),
        context = message,
        "runtime status error"
    );
    flush_telemetry_and_exit()
}

/// `M_captureModelSync` against `model`, returning the freshly populated output
/// map or the runtime's error message.
///
/// Shared by the main and the secondary-model capture paths: both record on the
/// same device streams, so both fail the same way and end in
/// [`capture_failed`].
fn capture_model_sync(
    runtime: &Runtime,
    model: &ModelHandle,
    key: u64,
    input_map: &mut TensorMapHandle,
) -> Result<TensorMapHandle, String> {
    let mut input_count: usize = 0;
    // SAFETY: `input_map` is a valid handle; the shim returns a heap-allocated
    // raw array that the matching shim frees; `runtime.ctx` and `model` are
    // handles the bridge owns and initialized.
    unsafe {
        let raw_inputs = m_ext_map_to_raw_input_array(input_map.as_ptr(), &raw mut input_count);
        let status = StatusHandle::new(M_newStatus());
        let mut num_outputs: usize = 0;
        let raw_outputs = M_captureModelSync(
            runtime.ctx.as_ptr(),
            model.as_ptr(),
            &raw const key,
            1,
            raw_inputs.cast_const(),
            input_count,
            &raw mut num_outputs,
            status.as_ptr(),
        );
        m_ext_free_raw_input_array(raw_inputs, input_count);
        if M_isError(status.as_ptr()) != 0 {
            return Err(status_error_text(&status));
        }
        let output_map = M_newAsyncTensorMap(runtime.ctx.as_ptr());
        m_ext_map_populate_capture_outputs(output_map, raw_outputs, num_outputs);
        Ok(TensorMapHandle::new(output_map))
    }
}

/// Why the shim refused this thread's most recent async launch, empty if that
/// launch succeeded. The launch hands back a bare null pointer, so this is the
/// only account of which input and which check stopped it.
fn last_launch_error() -> String {
    // SAFETY: the shim returns a non-null, NUL-terminated thread-local buffer
    // that only a later launch on this thread rewrites; the copy ends the borrow.
    unsafe { CStr::from_ptr(m_ext_last_launch_error()) }
        .to_string_lossy()
        .into_owned()
}

/// The runtime's error message for a status that has already been observed
/// to hold an error, for panic messages that name what failed.
/// Returns `"(no error message)"` when the runtime supplies none.
pub(crate) fn status_error_text(status: &StatusHandle) -> String {
    // SAFETY: `status.as_ptr()` is valid while `status` is alive; the
    // status accessors accept null safely.
    let err_cstr = unsafe { M_getError(status.as_ptr()) };
    if err_cstr.is_null() {
        "(no error message)".to_owned()
    } else {
        unsafe { CStr::from_ptr(err_cstr) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Verifies `contract`'s recorded checkpoint shard digests against
/// `weights_path` — the bytes the load reads — and returns the binding
/// identity the VERIFIED contract keys: its registry, its shard digests
/// and its MEF's own binding hash, the dKV target term's input. A
/// contract that records no shards verifies nothing and keys its
/// recorded identity as-is.
///
/// `verify_shards` is the dKV gate: the stale-KV hazard the digests
/// protect exists only when the tier attaches, so a boot without it keeps
/// main's exact behavior — no hash pass, no refusal — and keys the
/// identity over the recorded (unverified) digests, which no fold reads
/// on such a boot.
///
/// A gated verification whose record disagrees with the bytes returns
/// [`engine_core::CheckpointIdentity::Refused`] — the load warns the
/// reason here, and the driver answers by skipping the tier: the tier
/// never blocks serving, so a checkpoint that moved under its MEF costs
/// the share, not the boot.
pub(crate) fn verified_target_identity(
    contract: &contract::WeightContract,
    weights_path: &Path,
    verify_shards: bool,
) -> engine_core::CheckpointIdentity {
    let mut verified_shards = BTreeMap::new();
    if verify_shards {
        match contract.verify_checkpoint_shards(weights_path) {
            Ok(0) => info!(
                "the weight-registry contract records no checkpoint shard digests, so the \
                 checkpoint's bytes went unverified; re-export with gen_mef --weight-registry \
                 to have them keyed",
            ),
            Ok(shards) => {
                info!(
                    shards,
                    "every checkpoint shard matches the sha256 the weight-registry contract records",
                );
                verified_shards = contract.checkpoint_weights_sha256.clone();
            }
            Err(err) => {
                warn!(
                    %err,
                    "the checkpoint does not match its weight-registry contract; keying no \
                     target identity — the dKV tier skips this boot"
                );
                return engine_core::CheckpointIdentity::Refused(err);
            }
        }
    }
    engine_core::CheckpointIdentity::Verified {
        identity: contract.binding_identity_digest(),
        verified_shards,
    }
}

/// Whether `contract` describes the bytes the boot staged:
/// `expected_mef_sha256` is the capability snapshot's hash of the staged
/// spec MEF, and a contract read from the published path that binds
/// other bytes means the MEF was republished in place after staging —
/// the engine still runs the staged bytes while the contract would key
/// the new pair. `None` (no snapshot hash) binds nothing, so it counts
/// as bound: main keyed whatever the published pair said on such boots.
pub(crate) fn contract_binds_snapshot(
    contract: &contract::WeightContract,
    expected_mef_sha256: Option<&str>,
) -> bool {
    expected_mef_sha256.is_none_or(|hash| hash == contract.mef_sha256)
}

/// The capture for a contract that binds bytes its capability snapshot
/// did not resolve (see [`contract_binds_snapshot`]): the load warns the
/// republish, and the boot keeps serving — a gated boot refuses the
/// tier (the driver skips it on the reason already named here), an
/// ungated one keys nothing, which no fold reads without the tier.
pub(crate) fn snapshot_mismatch(
    mef_path: &str,
    contract: &contract::WeightContract,
    expected_mef_sha256: Option<&str>,
    gate: bool,
) -> engine_core::CheckpointIdentity {
    let reason = format!(
        "{mef_path}: the spec MEF's weight contract binds bytes its capability snapshot did \
         not resolve (published path replaced in place?)"
    );
    warn!(
        mef_path,
        recorded = %contract.mef_sha256,
        expected = ?expected_mef_sha256,
        "{reason}; keying no target identity — the dKV tier does not attach on this boot"
    );
    if gate {
        engine_core::CheckpointIdentity::Refused(reason)
    } else {
        engine_core::CheckpointIdentity::Unrecorded
    }
}

/// Cross-check the weights about to be handed to MAX against the MEF's
/// weight-registry contract, exiting on disagreement.
///
/// The check exists because the handoff loses the information needed to detect
/// the failure: MAX gets a pointer per weight and reads it at whatever width
/// the MEF's `constant_external` declares, and the safetensors data region is
/// contiguous, so a mis-sized read lands in a neighbouring tensor rather than
/// faulting. See `engine_safetensors::contract`.
///
/// A missing sidecar is reported, not tolerated silently: an unchecked load is
/// a different state from a checked one, and the log has to say which happened.
///
/// `residency` adds a device check for the weights it names. `strict` (a
/// `strict_load` registry entry) also refuses a missing sidecar, a contract
/// entry with no device, and the report's [`contract::strict_violations`].
/// Crate-visible so a secondary MEF's `target.*` and `draft.*` set can take
/// the same check.
///
/// The return is what the load captured over everything it verified:
/// the registry, the recorded shard digests and the MEF's own binding
/// hash, the dKV target term's input — or
/// [`engine_core::CheckpointIdentity::Unrecorded`] when the MEF ships
/// no sidecar. `expected_mef_sha256` binds a spec boot's contract to its
/// staged snapshot ([`contract_binds_snapshot`]); a contract binding
/// other bytes refuses the TIER, never the boot — which keeps serving
/// without dKV, exactly the skip main's snapshot check performed — and
/// the recorded shard digests verify only when `verify_shards` (the dKV
/// gate: the shard hash runs only when the tier attaches) is set, keying
/// the recorded (unverified) digests otherwise.
pub(crate) fn check_weight_contract(
    mef_path: &str,
    weights_path: &str,
    supplied: &[contract::SuppliedWeight<'_>],
    residency: &[(&str, contract::WeightResidency)],
    strict: bool,
    expected_mef_sha256: Option<&str>,
    verify_shards: bool,
) -> engine_core::CheckpointIdentity {
    let contract = match contract::read_weight_contract(mef_path) {
        Ok(Some(contract)) => contract,
        Ok(None) if strict => {
            error!(
                sidecar = %contract::weight_contract_path(mef_path).display(),
                "this model requires a weight-registry contract beside its MEF; \
                  re-export with gen_mef --weight-registry",
            );
            engine_core::exit_now(1);
        }
        Ok(None) => {
            info!(
                sidecar = %contract::weight_contract_path(mef_path).display(),
                "MEF declares no weight-registry contract, so weight names and byte \
                  extents are unchecked; re-export with gen_mef --weight-registry to have \
                  them verified",
            );
            return engine_core::CheckpointIdentity::Unrecorded;
        }
        Err(err) => {
            error!(%err, "weight-registry contract is not usable");
            engine_core::exit_now(1);
        }
    };
    // The snapshot refusal waits for the registry checks below, so a boot
    // whose contract also misdescribes its weights still refuses on the
    // serving-correctness check — the snapshot alone costs only the tier.
    let mut snapshot_refusal = None;
    if !contract_binds_snapshot(&contract, expected_mef_sha256) {
        snapshot_refusal = Some(snapshot_mismatch(
            mef_path,
            &contract,
            expected_mef_sha256,
            verify_shards,
        ));
    }

    match contract::check_weight_devices(&contract, residency, strict) {
        Ok(checked) if !residency.is_empty() => {
            info!(
                checked,
                "weight devices match the MEF's weight-registry contract"
            );
        }
        Ok(_) => {}
        Err(err) => {
            error!(%err, mef_path, "weight-registry device check failed");
            engine_core::exit_now(1);
        }
    }
    match contract::check_weights_against_contract(&contract, supplied) {
        Ok(report) if strict && !contract::strict_violations(&report).is_empty() => {
            error!(
                violations = ?contract::strict_violations(&report),
                mef_path,
                "the weight-registry check passed, but this model refuses anything \
                  short of a proven load",
            );
            engine_core::exit_now(1);
        }
        Ok(report) => {
            if !report.unknown_dtypes.is_empty() {
                warn!(
                    unchecked = report.unknown_dtypes.len(),
                    examples = ?report.unknown_dtypes.iter().take(5).collect::<Vec<_>>(),
                    "weight-registry entries name a dtype this engine cannot size, so \
                     their width went unchecked",
                );
            }
            if !report.unconsumed_scales.is_empty() {
                warn!(
                    scales = report.unconsumed_scales.len(),
                    examples = ?report.unconsumed_scales.iter().take(5).collect::<Vec<_>>(),
                    "the checkpoint supplies quantization scale tensors the graph does \
                     not resolve; whatever they calibrate is being read uncalibrated",
                );
            }
            if !report.fp8_weights_with_scale.is_empty() {
                // Declaration, not use: a re-export with the in-graph multiply
                // deleted produced a name-identical registry, so this line must
                // not be read as evidence that the dequant happens. See
                // `ContractReport::fp8_weights_with_scale`.
                info!(
                    fp8_weights = report.fp8_weights_with_scale.len(),
                    names = ?report.fp8_weights_with_scale.iter().take(5).collect::<Vec<_>>(),
                    "every FP8 weight the MEF declares has a scale constant declared \
                      beside it (declaration only — this does not prove the graph \
                      multiplies by it)",
                );
            }
            info!(
                checked = report.checked,
                unused = report.unused,
                "every weight the MEF resolves is supplied at the byte extent it \
                  declares (extent only: a same-width dtype relabel passes by design)",
            );
            // The shard hash is the expensive step, so it runs last — after
            // the millisecond checks above refused the boots it would never
            // verify (the order `validate_spec_drafter_files` states for the
            // drafter's own hash).
            if let Some(refusal) = snapshot_refusal {
                return refusal;
            }
            verified_target_identity(&contract, Path::new(weights_path), verify_shards)
        }
        Err(err) => {
            error!(%err, "weight-registry contract violated");
            engine_core::exit_now(1);
        }
    }
}

fn validate_weight_contract(
    declared: &contract::WeightContract,
    supplied: &[contract::SuppliedWeight<'_>],
    residency: &[(&str, contract::WeightResidency)],
) -> Result<(), String> {
    contract::check_weight_devices(declared, residency, true)?;
    let report = contract::check_weights_against_contract(declared, supplied)?;
    let violations = contract::strict_violations(&report);
    if !violations.is_empty() {
        return Err(format!("weight contract: {violations:?}"));
    }
    Ok(())
}

/// One weight of a fused spec MEF's registry, under the name the MEF knows it
/// by. Every weight is host-origin: the MEF reads it from this pointer.
struct SpecWeight<'a> {
    name: String,
    dtype: &'a str,
    shape: &'a [usize],
    byte_len: usize,
    ptr: *const u8,
}

/// `w` under `prefix` (`target.` or `draft.`).
fn adapted_entry<'a>(prefix: &str, w: &'a AdaptedWeight<'_>) -> SpecWeight<'a> {
    SpecWeight {
        name: format!("{prefix}{}", w.name),
        dtype: &w.dtype,
        shape: &w.shape,
        byte_len: w.bytes.len(),
        ptr: w.bytes.as_ptr(),
    }
}

/// The drafter checkpoint's tensors as `prefix` plus the loader's name, for
/// the names `keep` accepts.
fn loader_draft_entries<'a>(
    draft: &'a WeightLoader,
    prefix: &'a str,
    keep: impl Fn(&str) -> bool + 'a,
) -> impl Iterator<Item = SpecWeight<'a>> {
    draft
        .iter_with_metadata()
        .zip(draft.iter())
        .filter(move |((name, _, _), _)| keep(name))
        .map(move |((name, _, meta), (_, bytes))| SpecWeight {
            name: format!("{prefix}{name}"),
            dtype: meta.dtype.as_str(),
            shape: meta.shape.as_slice(),
            byte_len: meta.byte_size,
            ptr: bytes.as_ptr(),
        })
}

/// The name, dtype, extent and residency views a weight-contract check takes.
/// Every entry is host-origin, so a registry exported with device-resident
/// weights fails the residency check.
fn registry_contract_inputs<'a>(
    entries: &'a [SpecWeight<'_>],
) -> (
    Vec<contract::SuppliedWeight<'a>>,
    Vec<(&'a str, contract::WeightResidency)>,
) {
    entries
        .iter()
        .map(|w| {
            (
                contract::SuppliedWeight {
                    name: &w.name,
                    dtype: w.dtype,
                    shape: w.shape,
                    byte_len: w.byte_len,
                },
                (w.name.as_str(), contract::WeightResidency::Host),
            )
        })
        .unzip()
}

fn into_registry(entries: Vec<SpecWeight<'_>>) -> (Vec<String>, Vec<*const u8>) {
    entries.into_iter().map(|w| (w.name, w.ptr)).unzip()
}

/// A spec MEF's weight registry (names and pointers, in the graph's order),
/// the bytes it points into that its adaptation owns, and what its verified
/// weight contract captured — the dKV target term.
pub(crate) type SpecRegistry = (
    Vec<String>,
    Vec<*const u8>,
    Vec<Vec<u8>>,
    engine_core::CheckpointIdentity,
);

/// A spec MEF's weight registry (names and pointers, in the graph's order)
/// beside what its verified weight contract captured — the dKV target
/// term — for the adapters whose weights need no owned-byte slot.
pub(crate) type VerifiedSpecWeights =
    (Vec<String>, Vec<*const u8>, engine_core::CheckpointIdentity);

/// The binding-and-gate decision every Result-shaped spec adapter shares:
/// a contract that does not describe the staged bytes refuses the TIER
/// (the dKV gate is on, and the identity would key bytes the engine is
/// not serving — the driver skips the tier on the reason
/// [`snapshot_mismatch`] already warned) or keys nothing (no tier:
/// main's serve-and-skip). A bound contract's identity follows from
/// [`verified_target_identity`] under the same gate.
pub(crate) fn bound_spec_identity(
    spec_mef_path: &str,
    contract: &contract::WeightContract,
    config: &Config,
) -> engine_core::CheckpointIdentity {
    let gate = config.attached_dkv_endpoint().is_ok();
    if !contract_binds_snapshot(
        contract,
        config.spec_mef_capabilities().mef_sha256.as_deref(),
    ) {
        return snapshot_mismatch(
            spec_mef_path,
            contract,
            config.spec_mef_capabilities().mef_sha256.as_deref(),
            gate,
        );
    }
    verified_target_identity(contract, Path::new(&config.weights_path), gate)
}

/// The MiniMax-M3.1 `DSpark` spec MEF's registry: the adapted target weights
/// under `target.` and the drafter's under `draft.`, checked against the spec
/// MEF's weight contract, which is required.
///
/// # Errors
/// A missing contract, or one the supplied weights disagree with.
pub(crate) fn minimax_m3_dspark_spec_weights(
    spec_mef_path: &str,
    target: &[AdaptedWeight<'_>],
    draft: &[AdaptedWeight<'_>],
    config: &Config,
) -> Result<VerifiedSpecWeights, String> {
    let entries: Vec<SpecWeight<'_>> = target
        .iter()
        .map(|w| adapted_entry("target.", w))
        .chain(draft.iter().map(|w| adapted_entry("draft.", w)))
        .collect();
    let declared = contract::read_weight_contract(spec_mef_path)?
        .ok_or("MiniMax-M3 DSpark requires a hash-bound weight-registry contract")?;
    let (supplied, residency) = registry_contract_inputs(&entries);
    validate_weight_contract(&declared, &supplied, &residency)?;
    let identity = bound_spec_identity(spec_mef_path, &declared, config);
    let (names, ptrs) = into_registry(entries);
    Ok((names, ptrs, identity))
}

/// The registry of a spec MEF whose drafter binds as loaded, under its
/// `draft.` names, beside the adapted target under `target.`. Checked against the spec MEF's weight
/// contract, which is required: the drafter's names are its checkpoint's, so
/// the contract is the only check that the export bound them all.
///
/// # Errors
/// A missing contract, or one the supplied weights disagree with.
pub(crate) fn contract_bound_spec_weights(
    spec_mef_path: &str,
    target: &[AdaptedWeight<'_>],
    draft: &WeightLoader,
    config: &Config,
) -> Result<SpecRegistry, String> {
    let entries: Vec<SpecWeight<'_>> = target
        .iter()
        .map(|w| adapted_entry("target.", w))
        .chain(loader_draft_entries(draft, "", |_| true))
        .collect();
    let declared = contract::read_weight_contract(spec_mef_path)?
        .ok_or("this block spec MEF requires a hash-bound weight-registry contract")?;
    let (supplied, residency) = registry_contract_inputs(&entries);
    validate_weight_contract(&declared, &supplied, &residency)?;
    let identity = bound_spec_identity(spec_mef_path, &declared, config);
    let (names, ptrs) = into_registry(entries);
    Ok((names, ptrs, Vec::new(), identity))
}

/// Moves the bytes an adaptation owns out of `adapted`. Their pointers stay
/// valid: moving a `Vec` keeps its heap buffer.
pub(crate) fn owned_bytes<'a>(
    adapted: impl IntoIterator<Item = AdaptedWeight<'a>>,
) -> Vec<Vec<u8>> {
    adapted
        .into_iter()
        .filter_map(|w| match w.bytes {
            std::borrow::Cow::Owned(bytes) => Some(bytes),
            std::borrow::Cow::Borrowed(_) => None,
        })
        .collect()
}

/// The checkpoint-to-registry rename `model`'s load applies: the entry's
/// prefix strip and rename table.
pub(crate) fn checkpoint_name_transform(model: &ModelParams) -> impl Fn(&str) -> String + use<> {
    let weight_name_prefixes = model.weight_name_prefixes.clone();
    let weight_name_replacements = model.weight_name_replacements.clone();
    move |name: &str| -> String {
        transform_weight_name(name, &weight_name_prefixes, &weight_name_replacements)
    }
}

/// Opens `model`'s target checkpoint under the registry's weight names and
/// refuses one its adaptation cannot port, before anything is adapted or
/// uploaded. The bridge's base load and every spec adapter that binds the
/// target itself read the checkpoint through this.
///
/// # Errors
/// Returns an error if the checkpoint cannot be read or fails adaptation validation.
pub(crate) fn load_target_checkpoint(
    config: &Config,
    model: &ModelParams,
) -> Result<WeightLoader, String> {
    let name_transform = checkpoint_name_transform(model);
    let loader = WeightLoader::load(&config.weights_path, name_transform)
        .map_err(|err| format!("failed to load weights from {}: {err}", config.weights_path))?;
    let paths: Vec<PathBuf> = loader.paths().map(Path::to_path_buf).collect();
    std::thread::spawn(move || {
        let start = Instant::now();
        match prefetch_files(&paths) {
            Ok(bytes) => info!(
                bytes,
                seconds = start.elapsed().as_secs_f64(),
                "prefetched the checkpoint into the page cache",
            ),
            Err(err) => warn!(%err, "checkpoint prefetch failed"),
        }
    });
    Ok(loader)
}

/// Build a MAX weights registry from the parallel `name_ptrs` / `data_ptrs`
/// arrays, initialize `compiled` against it, block until the model is ready,
/// and free the registry. Returns the initialized model handle.
///
/// Shared by [`RuntimeBridge::initialize`] (main model) and
/// [`RuntimeBridge::init_mef_with_weights`] (weighted secondary MEF). Aborts
/// the process on any C-API error, matching `initialize`'s fail-fast policy.
///
/// # Safety
///
/// `name_ptrs` must point at valid NUL-terminated C strings and `data_ptrs` at
/// valid weight buffers. GPU constants can be materialized during init, while
/// host-resident constants can keep borrowing their original pointers during
/// execution. Host buffers, device-resident external constants and the names
/// must remain valid for every use by the returned model, and the returned
/// registry must outlive the model.
unsafe fn init_model_with_registry(
    ctx: &RuntimeContextHandle,
    compiled: &CompiledModelHandle,
    name_ptrs: &mut [*const c_char],
    data_ptrs: &mut [*const c_void],
    status: &StatusHandle,
) -> (ModelHandle, WeightsRegistryHandle) {
    assert_eq!(
        name_ptrs.len(),
        data_ptrs.len(),
        "init_model_with_registry: name/data length mismatch",
    );
    // SAFETY: pointers are valid per the function contract; `status` is a
    // live handle owned by the caller.
    unsafe {
        let weights_registry = WeightsRegistryHandle::new(M_newWeightsRegistry(
            name_ptrs.as_mut_ptr(),
            data_ptrs.as_mut_ptr(),
            name_ptrs.len(),
            status.as_ptr(),
        ));
        check_status(status, "Failed to create weights registry");

        let model = ModelHandle::new(M_initModel(
            ctx.as_ptr(),
            compiled.as_ptr(),
            weights_registry.as_ptr(),
            status.as_ptr(),
        ));
        check_status(status, "Failed to init model");
        M_waitForModel(model.as_ptr(), status.as_ptr());
        check_status(status, "Model init failed");

        (model, weights_registry)
    }
}

/// Checks the C interface version first, so an incompatible libmax fails here.
fn open_driver(ordinals: &[usize]) -> Result<DriverDevices, DriverError> {
    driver::check_version()?;
    DriverDevices::open(ordinals)
}

/// Device 0's flags and gated-task worker; `None` without a device.
fn open_flags(ordinals: &[usize]) -> Result<Option<capi::Flags>, DriverError> {
    ordinals
        .first()
        .map(|&ordinal| capi::Flags::open(ordinal))
        .transpose()
}

fn open_flags_or_exit(ordinals: &[usize]) -> Option<capi::Flags> {
    open_flags(ordinals).unwrap_or_else(|err| {
        error!(%err, "cannot open completion flags on the driver C interface");
        engine_core::exit_now(1);
    })
}

/// `None` for a failed query or 0 bytes.
fn reported_max_single_allocation(result: Result<u64, DriverError>) -> Option<u64> {
    result.ok().filter(|&bytes| bytes > 0)
}

/// A failed query reads as 0 bytes, which the KV sizing treats as unknown.
fn allocator_memory_info(driver: &DriverDevices, index: usize) -> (u64, Option<u64>) {
    driver
        .device(index)
        .allocator_memory_info()
        .unwrap_or_else(|err| {
            warn!(index, %err, "no allocator memory figures");
            (0, Some(0))
        })
}

fn check_status(status: &StatusHandle, message: &str) {
    // SAFETY: `status.as_ptr()` is valid while `status` is alive.
    let is_error = unsafe { M_isError(status.as_ptr()) };
    if is_error == 0 {
        return;
    }
    report_status_and_exit(status, message);
}

/// The primary device's multiprocessor count -- SMs on NVIDIA, CUs on AMD --
/// from the driver's `MULTIPROCESSOR_COUNT` attribute. Falls back to
/// [`DEFAULT_GPU_SM_COUNT`] when the driver reports nothing.
///
/// NVIDIA makes the identical call it did before: `MULTIPROCESSOR_COUNT` is 16,
/// the CUDA attribute code, and `CUDADevice::getAttribute` passes the enum
/// straight to `cuDeviceGetAttribute`.
///
/// This is the split-K fan-out's only input from the hardware
/// (`engine_kv::dispatch`), so a wrong answer is silent: the model serves and
/// partitions badly. It used to `dlopen` libcuda and read
/// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` directly, which meant every
/// non-CUDA accelerator silently took the H100 fallback -- 132 against an
/// MI355X's 256 CUs, sized for roughly half the device.
fn query_multiprocessor_count(driver: &DriverDevices) -> usize {
    let count = driver
        .device(0)
        .multiprocessor_count()
        .unwrap_or_else(|err| {
            warn!(%err, "no multiprocessor count");
            0
        });
    multiprocessor_count_or_default(count)
}

fn multiprocessor_count_or_default(count: i64) -> usize {
    usize::try_from(count)
        .ok()
        .filter(|&count| count > 0)
        .unwrap_or(DEFAULT_GPU_SM_COUNT)
}

/// Runs `wait` when `source` is a host device, whose copy may still be queued.
fn wait_for_host_source(
    source: *mut M_Device,
    is_host: impl FnOnce(*mut M_Device) -> bool,
    wait: impl FnOnce(),
) {
    if !source.is_null() && is_host(source) {
        wait();
    }
}

mod capi;

#[cfg(test)]
mod gated_graph_gpu_tests;

#[cfg(test)]
mod host_region_gpu_tests;

#[cfg(test)]
mod peer_gpu_tests;

#[cfg(test)]
mod gpu_tests;

#[cfg(test)]
mod tests {
    // Fixtures build f32 weights from loop indices and i64 shapes from `.len()`.
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss
    )]

    use std::io::Read as _;

    use super::*;

    #[test]
    fn a_capture_that_runs_out_of_memory_names_what_to_lower() {
        let oom = "CUDA call failed: CUDA_ERROR_OUT_OF_MEMORY (out of memory)";
        let lower =
            "at decode batch size 44 of 64; re-export the artifact with --max-batch-size 43";
        assert_eq!(
            capture_failure_message("graph capture", oom, Some(lower)),
            "graph capture ran out of device memory at decode batch size 44 of 64; re-export the \
             artifact with --max-batch-size 43; or reboot with --no-device-graph-capture to \
             serve without capture",
        );
        // A hint with no flag to lower leaves capture off as the one remedy.
        let smallest = "at decode batch size 1, the smallest shape the warmup captures";
        assert_eq!(
            capture_failure_message("graph capture", oom, Some(smallest)),
            "graph capture ran out of device memory at decode batch size 1, the smallest shape \
             the warmup captures; reboot with --no-device-graph-capture to serve without capture",
        );
        assert_eq!(
            capture_failure_message("graph capture", "hipErrorOutOfMemory", None),
            "graph capture ran out of device memory; reboot with a lower --max-batch-size, or \
             with --no-device-graph-capture to serve without capture",
        );
        // MLRT's memory manager missing an allocation is a shortfall too,
        // whatever category it names, except a map refused mid-capture.
        let manager = "Memory manager cannot satisfy allocation (retained by graph capture): \
                       cuda[0] on [freeList]@0x0";
        assert_eq!(
            capture_failure_message("graph capture", manager, Some(lower)),
            capture_failure_message("graph capture", oom, Some(lower)),
        );
        assert!(is_out_of_memory(
            &manager.replace("retained by graph capture", "avoidable")
        ));
        let refused = "Memory manager cannot satisfy allocation (illegal during graph capture): \
                       cuda[0] on [freeList]@0x0";
        assert!(!is_out_of_memory(refused));
        // Any other failure has nothing to lower: the hint is not shown.
        assert_eq!(
            capture_failure_message("graph capture", "CUDA_ERROR_ILLEGAL_ADDRESS", Some("hint")),
            "graph capture failed; reboot with --no-device-graph-capture to serve without capture",
        );
    }

    #[test]
    fn a_copy_waits_only_when_its_source_is_a_host_device() {
        let device = std::ptr::NonNull::<M_Device>::dangling().as_ptr();
        let waits = |source: *mut M_Device, is_host: bool| {
            let mut count = 0;
            wait_for_host_source(source, |_| is_host, || count += 1);
            count
        };
        assert_eq!(waits(device, true), 1);
        assert_eq!(waits(device, false), 0);
        assert_eq!(waits(std::ptr::null_mut(), true), 0);
    }

    #[test]
    fn reachable_edges_lists_every_ordered_pair_when_all_reach() {
        for count in [2_usize, 3, 4] {
            let edges = reachable_edges(count, |_, _| Ok(true)).expect("queries succeed");
            let expected: Vec<(usize, usize)> = (0..count)
                .flat_map(|from| (0..count).map(move |to| (from, to)))
                .filter(|(from, to)| from != to)
                .collect();
            assert_eq!(edges, expected);
        }
    }

    #[test]
    fn reachable_edges_is_empty_when_none_reach() {
        for count in [2_usize, 3, 4] {
            let edges = reachable_edges(count, |_, _| Ok(false)).expect("queries succeed");
            assert!(edges.is_empty());
        }
    }

    #[test]
    fn reachable_edges_keeps_only_reachable_pairs() {
        // 0 and 1 reach each other, 2 reaches nobody.
        let edges = reachable_edges(3, |from, to| Ok(from < 2 && to < 2)).expect("queries succeed");
        assert_eq!(edges, vec![(0, 1), (1, 0)]);
    }

    #[test]
    fn reachable_edges_follows_an_asymmetric_matrix() {
        // Row `from`, column `to`.
        let reach = [
            [false, true, false, false],
            [false, false, false, true],
            [true, false, false, false],
            [false, true, false, false],
        ];
        let mut queried = Vec::new();
        let edges = reachable_edges(4, |from, to| {
            queried.push((from, to));
            Ok(reach[from][to])
        })
        .expect("queries succeed");
        assert_eq!(edges, vec![(0, 1), (1, 3), (2, 0), (3, 1)]);
        assert_eq!(queried.len(), 4 * 3);
        assert!(queried.iter().all(|(from, to)| from != to));
    }

    #[test]
    fn reachable_edges_propagates_a_query_failure() {
        let err = reachable_edges(2, |_, _| Err("query failed".to_owned()))
            .expect_err("a failing query must propagate");
        assert_eq!(err, "query failed");
    }

    #[test]
    fn should_enable_all_skips_only_when_no_pair_reaches() {
        let none = reachable_edges(4, |_, _| Ok(false)).expect("queries succeed");
        assert!(!should_enable_all(&none));
        let partial =
            reachable_edges(4, |from, to| Ok(from < 2 && to < 2)).expect("queries succeed");
        assert!(should_enable_all(&partial));
        let all = reachable_edges(4, |_, _| Ok(true)).expect("queries succeed");
        assert!(should_enable_all(&all));
    }

    #[test]
    fn peer_access_is_available_with_fewer_than_two_devices() {
        let none = DriverDevices::open(&[]).expect("opening no devices makes no calls");
        assert_eq!(configure_peer_access(&[], &none), Ok(true));
        assert_eq!(configure_peer_access(&[3], &none), Ok(true));
    }

    #[test]
    fn cgroup_headroom_discounts_reclaimable_file_cache() {
        // 100 GiB limit, 90 GiB charged of which 60 GiB is inactive file
        // cache: the headroom is 70 GiB, not the raw 10.
        let gib = 1usize << 30;
        let stat = format!("anon 1\ninactive_file {}\nactive_file 2\n", 60 * gib);
        assert_eq!(
            cgroup_headroom(
                &format!("{}\n", 100 * gib),
                &format!("{}\n", 90 * gib),
                &stat,
                "inactive_file",
            ),
            Some(70 * gib)
        );
        // No memory.stat: the raw charge stands.
        assert_eq!(cgroup_headroom("100", "90", "", "inactive_file"), Some(10));
        // An unlimited cgroup imposes nothing.
        assert_eq!(cgroup_headroom("max", "90", "", "inactive_file"), None);
    }

    fn gemma4_prefixes() -> Vec<String> {
        vec![
            "model.language_model.".to_string(),
            "model.vision_tower.".to_string(),
            "model.".to_string(),
        ]
    }

    #[test]
    fn contract_bound_spec_weights_bind_the_adapted_target_and_drafter() {
        let dir =
            std::env::temp_dir().join(format!("mach-block-spec-registry-{}", std::process::id()));
        let draft_dir = dir.join("dflash");
        std::fs::create_dir_all(&draft_dir).expect("temp dir");
        let header = serde_json::json!({
            "fc.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        })
        .to_string();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&1.0f32.to_le_bytes());
        std::fs::write(draft_dir.join("model.safetensors"), file).expect("drafter");
        let draft = WeightLoader::load(&draft_dir, |n| format!("draft.{n}")).expect("load");

        let (norm, down) = ([0u8; 8], [0u8; 8]);
        let target = [
            AdaptedWeight {
                name: "norm.weight".to_owned(),
                dtype: "BF16".to_owned(),
                shape: smallvec::smallvec![4],
                bytes: std::borrow::Cow::Borrowed(&norm),
            },
            AdaptedWeight {
                name: "layers.1.mlp.experts.0.down_proj.weight".to_owned(),
                dtype: "U8".to_owned(),
                shape: smallvec::smallvec![2, 4],
                bytes: std::borrow::Cow::Borrowed(&down),
            },
        ];
        let mef = dir.join("spec.mef");
        std::fs::write(&mef, b"SPEC").expect("mef");
        let mef = mef.to_str().expect("utf8 temp path");
        let contract_json = serde_json::json!({
            "mef_sha256": engine_core::mef_hash::mef_sha256(mef).expect("hash"),
            "weights": {
                "target.norm.weight": {"dtype": "bfloat16", "shape": [4], "device": "cpu"},
                "target.layers.1.mlp.experts.0.down_proj.weight":
                    {"dtype": "uint8", "shape": [2, 4], "device": "cpu"},
                "draft.fc.weight": {"dtype": "float32", "shape": [1], "device": "cpu"},
            },
        });
        std::fs::write(
            contract::weight_contract_path(mef),
            contract_json.to_string(),
        )
        .expect("contract");

        // A spec boot over the fixture, with the dKV tier configured so
        // the shard gate opens: the checkpoint the record names is the
        // drafter's directory, the one shard the loader opened above.
        let spec_config = engine_core::Config {
            weights_path: draft_dir.to_string_lossy().into_owned(),
            spec: engine_core::config::SpecDecodeConfig {
                enabled: true,
                spec_mef_path: mef.to_owned(),
                ..Default::default()
            },
            dkv_endpoint: Some("ipc:///tmp/mach-block-registry-dkv.sock".to_owned()),
            enable_prefix_caching: true,
            ..Default::default()
        };

        let (names, ptrs, _, identity) =
            contract_bound_spec_weights(mef, &target, &draft, &spec_config).expect("binds");
        assert_eq!(
            names,
            [
                "target.norm.weight",
                "target.layers.1.mlp.experts.0.down_proj.weight",
                "draft.fc.weight",
            ]
        );
        let draft_ptr = draft.iter().next().expect("drafter tensor").1.as_ptr();
        assert_eq!(ptrs, [norm.as_ptr(), down.as_ptr(), draft_ptr]);
        // The strict check keys the dKV target term: the identity the
        // verified contract carries. The sidecar above records no
        // shards, so its identity folds the unrecorded marker; one that
        // records the checkpoint's real digests — what a current export
        // writes — folds them instead and keys apart from it. The dKV
        // endpoint is configured, so the gate is on and the record's
        // digests verify against the bytes at `weights_path` (the
        // drafter's directory here, the one shard the record names).
        let unrecorded = identity;
        let draft_shard = draft_dir.join("model.safetensors");
        let mut draft_bytes = Vec::new();
        std::fs::File::open(&draft_shard)
            .expect("drafter shard")
            .read_to_end(&mut draft_bytes)
            .expect("drafter bytes");
        use sha2::{Digest, Sha256};
        let real = format!("{:x}", Sha256::digest(&draft_bytes));
        std::fs::write(
            contract::weight_contract_path(mef),
            serde_json::json!({
                "mef_sha256": engine_core::mef_hash::mef_sha256(mef).expect("hash"),
                "weights": {
                    "target.norm.weight": {"dtype": "bfloat16", "shape": [4], "device": "cpu"},
                    "target.layers.1.mlp.experts.0.down_proj.weight":
                        {"dtype": "uint8", "shape": [2, 4], "device": "cpu"},
                    "draft.fc.weight": {"dtype": "float32", "shape": [1], "device": "cpu"},
                },
                "checkpoint_weights_sha256": {"model.safetensors": real},
            })
            .to_string(),
        )
        .expect("contract");
        let recorded = contract_bound_spec_weights(mef, &target, &draft, &spec_config)
            .expect("binds")
            .3;
        assert_ne!(
            unrecorded, recorded,
            "a recorded checkpoint keys apart from an unrecorded export's"
        );

        // A published spec MEF replaced in place after its capability
        // snapshot resolved: the contract binds the NEW bytes
        // (`read_weight_contract` re-hashes them), the snapshot still
        // names the staged old ones, so the binding refuses the TIER
        // — the identity would key a MEF the engine is not serving,
        // and the driver skips it instead of keying the share. Without
        // the tier the same boot keeps main's behavior: serve, key
        // nothing.
        let quiet_config = engine_core::Config {
            weights_path: draft_dir.to_string_lossy().into_owned(),
            spec: engine_core::config::SpecDecodeConfig {
                enabled: true,
                spec_mef_path: mef.to_owned(),
                ..Default::default()
            },
            ..Default::default()
        };
        // Both snapshots resolve over the current (v1) bytes: the gated
        // config's already resolved through the calls above.
        let quiet_snapshot = quiet_config.spec_mef_capabilities().mef_sha256.clone();
        std::fs::write(std::path::Path::new(mef), b"SPEC-v2").expect("mef");
        std::fs::write(
            contract::weight_contract_path(mef),
            serde_json::json!({
                "mef_sha256": engine_core::mef_hash::mef_sha256(mef).expect("hash"),
                "weights": {
                    "target.norm.weight": {"dtype": "bfloat16", "shape": [4], "device": "cpu"},
                    "target.layers.1.mlp.experts.0.down_proj.weight":
                        {"dtype": "uint8", "shape": [2, 4], "device": "cpu"},
                    "draft.fc.weight": {"dtype": "float32", "shape": [1], "device": "cpu"},
                },
            })
            .to_string(),
        )
        .expect("contract");
        let v2 = contract::read_weight_contract(mef)
            .expect("the republished pair is self-consistent")
            .expect("bound sidecar");
        let engine_core::CheckpointIdentity::Refused(err) =
            bound_spec_identity(mef, &v2, &spec_config)
        else {
            panic!("a gated boot refuses a contract for other bytes");
        };
        assert!(err.contains("capability snapshot"), "{err}");
        assert_ne!(
            quiet_snapshot.as_deref(),
            Some(v2.mef_sha256.as_str()),
            "the republish must be visible at the published path"
        );
        assert_eq!(
            bound_spec_identity(mef, &v2, &quiet_config),
            engine_core::CheckpointIdentity::Unrecorded,
            "an ungated boot keeps main's serve-and-key-nothing"
        );
    }

    #[test]
    fn minimax_m3_dspark_spec_weights_bind_the_adapted_checkpoints() {
        let dir =
            std::env::temp_dir().join(format!("mach-m3-dspark-registry-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        fn weight<'a>(
            name: &str,
            dtype: &str,
            shape: &[usize],
            bytes: &'a [u8],
        ) -> AdaptedWeight<'a> {
            AdaptedWeight {
                name: name.to_owned(),
                dtype: dtype.to_owned(),
                shape: smallvec::SmallVec::from_slice(shape),
                bytes: std::borrow::Cow::Borrowed(bytes),
            }
        }
        let (norm, gate, fc) = ([0u8; 8], [0u8; 4], [0u8; 4]);
        let target = [
            weight("norm.weight", "BF16", &[4], &norm),
            weight(
                "layers.3.mlp.experts.0.gate_proj.weight",
                "U8",
                &[2, 2],
                &gate,
            ),
        ];
        let draft = [weight("fc.weight", "BF16", &[2], &fc)];
        let mef = dir.join("spec.mef");
        std::fs::write(&mef, b"M3-DSPARK").expect("mef");
        let mef = mef.to_str().expect("utf8 temp path");
        let write_contract = |expert_device: &str| {
            let contract_json = serde_json::json!({
                "mef_sha256": engine_core::mef_hash::mef_sha256(mef).expect("hash"),
                "weights": {
                    "target.norm.weight": {"dtype": "bfloat16", "shape": [4], "device": "cpu"},
                    "target.layers.3.mlp.experts.0.gate_proj.weight":
                        {"dtype": "uint8", "shape": [2, 2], "device": expert_device},
                    "draft.fc.weight": {"dtype": "bfloat16", "shape": [2], "device": "cpu"},
                },
            });
            std::fs::write(
                contract::weight_contract_path(mef),
                contract_json.to_string(),
            )
            .expect("contract");
        };
        write_contract("cpu");
        // Spec off in this Config: no staged snapshot to bind the contract
        // to and no dKV endpoint, so the identity keys over the recorded
        // (unverified) digests — the term's only consumer gates the pass.
        let config = engine_core::Config::default();
        let (names, ptrs, identity) =
            minimax_m3_dspark_spec_weights(mef, &target, &draft, &config).expect("registry binds");
        assert_eq!(
            names,
            [
                "target.norm.weight",
                "target.layers.3.mlp.experts.0.gate_proj.weight",
                "draft.fc.weight",
            ]
        );
        assert_eq!(ptrs, [norm.as_ptr(), gate.as_ptr(), fc.as_ptr()]);
        assert!(
            matches!(identity, engine_core::CheckpointIdentity::Verified { .. }),
            "a required sidecar keys the dKV target term's identity"
        );

        // A spec MEF exported with device-resident experts is refused.
        write_contract("gpu:1");
        assert!(minimax_m3_dspark_spec_weights(mef, &target, &draft, &config).is_err());
    }

    /// The driver reads the identity through the trait object, so the real
    /// bridge must answer through `dyn RuntimeBridge` and not only as an
    /// inherent method: a trait impl that missed the override once keyed
    /// every production base boot's dKV share on the unrecorded marker
    /// (DISTINF-815 review). The trait has no default to miss anymore;
    /// this pins the dispatch itself.
    #[test]
    fn the_bridge_answers_target_checkpoint_identity_through_the_trait_object() {
        let bridge = RuntimeBridge::new();
        let rt: &dyn engine_core::traits::RuntimeBridge = &bridge;
        // An uninitialized bridge captured nothing.
        assert_eq!(
            rt.target_checkpoint_identity(),
            engine_core::CheckpointIdentity::Unrecorded
        );
    }

    #[test]
    fn signal_buffer_host_init_sentinels_only_the_lamport_region() {
        let bytes = LAMPORT_REGION_OFFSET + LAMPORT_REGION_BYTES + 4096;
        let host = signal_buffer_host_init(bytes);
        assert_eq!(host.len(), bytes);
        assert!(host[..LAMPORT_REGION_OFFSET].iter().all(|&b| b == 0));
        assert!(
            host[LAMPORT_REGION_OFFSET + LAMPORT_REGION_BYTES..]
                .iter()
                .all(|&b| b == 0)
        );
        let sentinel = LAMPORT_SENTINEL_U32.to_ne_bytes();
        for chunk in host[LAMPORT_REGION_OFFSET..LAMPORT_REGION_OFFSET + LAMPORT_REGION_BYTES]
            .as_chunks::<4>()
            .0
        {
            assert_eq!(*chunk, sentinel);
        }
    }

    #[test]
    fn signal_buffer_host_init_clamps_when_smaller_than_region() {
        let bytes = LAMPORT_REGION_OFFSET + 16;
        let host = signal_buffer_host_init(bytes);
        assert_eq!(host.len(), bytes);
        let sentinel = LAMPORT_SENTINEL_U32.to_ne_bytes();
        for chunk in host[LAMPORT_REGION_OFFSET..].as_chunks::<4>().0 {
            assert_eq!(*chunk, sentinel);
        }
    }

    #[test]
    fn resolve_mojo_jit_libs_selects_one_root_atomically() {
        use std::fs;
        // Filesystem-only (no process-env mutation, so this is safe under the
        // parallel test harness). Unique temp dirs; both roots hold real files.
        let base = std::env::temp_dir().join(format!("mach_mojo_resolve_{}", std::process::id()));
        let loaded = base.join("loaded");
        let baked = base.join("baked");
        fs::create_dir_all(&loaded).unwrap();
        fs::create_dir_all(&baked).unwrap();
        let touch = |dir: &Path, name: &str| fs::write(dir.join(name), b"").unwrap();

        touch(&baked, MOJO_COMPILERRT.1);
        touch(&baked, MOJO_MGPRT.1);
        let baked_crt = baked.join(MOJO_COMPILERRT.1);
        let baked_mgprt = baked.join(MOJO_MGPRT.1);
        let call = |loaded: Option<&Path>| {
            resolve_mojo_jit_libs(loaded, baked_crt.to_str(), baked_mgprt.to_str())
        };

        // Loaded dir has neither → the baked pair (one root) wins.
        assert_eq!(
            call(Some(&loaded)),
            Some((baked_crt.clone(), baked_mgprt.clone()))
        );

        // Loaded dir has ONLY one lib → the root is rejected as a unit (no
        // mixing); the baked pair is used, both from one root.
        touch(&loaded, MOJO_COMPILERRT.1);
        assert_eq!(
            call(Some(&loaded)),
            Some((baked_crt.clone(), baked_mgprt.clone()))
        );

        // Loaded dir has BOTH → the single install root wins.
        touch(&loaded, MOJO_MGPRT.1);
        assert_eq!(
            call(Some(&loaded)),
            Some((loaded.join(MOJO_COMPILERRT.1), loaded.join(MOJO_MGPRT.1)))
        );

        // No loaded dir but a valid baked pair → baked wins.
        assert_eq!(call(None), Some((baked_crt.clone(), baked_mgprt.clone())));
        // Nothing resolves → None; a lone baked lib is not a valid root.
        assert_eq!(resolve_mojo_jit_libs(None, None, None), None);
        assert_eq!(resolve_mojo_jit_libs(None, baked_crt.to_str(), None), None);

        fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn transform_weight_name_strips_first_matching_prefix() {
        assert_eq!(
            transform_weight_name(
                "model.language_model.layers.0.self_attn.q_proj.weight",
                &gemma4_prefixes(),
                &[],
            ),
            "layers.0.self_attn.q_proj.weight",
        );
        assert_eq!(
            transform_weight_name("model.embed_tokens.weight", &gemma4_prefixes(), &[]),
            "embed_tokens.weight",
        );
        assert_eq!(
            transform_weight_name("layers.0.weight", &gemma4_prefixes(), &[]),
            "layers.0.weight",
        );
    }

    #[test]
    fn transform_weight_name_applies_replacements_after_prefix_strip() {
        let replacements = vec![(".linear.".to_string(), ".".to_string())];
        assert_eq!(
            transform_weight_name(
                "model.vision_tower.encoder.blocks.0.proj.linear.weight",
                &gemma4_prefixes(),
                &replacements,
            ),
            "encoder.blocks.0.proj.weight",
        );
    }

    /// A max single allocation of 0 reads as `None`, as the shim's failure
    /// value does.
    #[test]
    fn a_zero_max_single_allocation_reads_as_none() {
        assert_eq!(reported_max_single_allocation(Ok(0)), None);
        assert_eq!(reported_max_single_allocation(Ok(1 << 30)), Some(1 << 30));
        assert_eq!(
            reported_max_single_allocation(Err(DriverError::Call {
                call: "x",
                status: 0,
                message: String::new()
            })),
            None
        );
    }

    #[test]
    fn new_yields_null_handles_and_default_sm_count() {
        let rt = RuntimeBridge::new();
        let runtime = &rt.inner.runtime;
        assert!(runtime.devices.cpu.is_null());
        // Default holds exactly one (null) accelerator; the primary-device
        // accessor resolves it without panicking.
        assert_eq!(runtime.devices.gpus.len(), 1);
        assert!(runtime.devices.gpu_at(0).is_null());
        assert!(runtime.ctx.is_null());
        assert!(rt.inner.compiled.is_null());
        assert!(rt.inner.model.is_null());
        assert!(runtime.status.is_null());
        assert_eq!(runtime.devices.sm_count, DEFAULT_GPU_SM_COUNT);
    }

    #[test]
    fn devices_default_indexed_access_yields_primary_handle() {
        // N=1 invariant: the single-device default exposes exactly one
        // accelerator, and `gpu_at(0)` returns it (the primary device every
        // single-GPU deref routes through).
        let devices = Devices::default();
        assert_eq!(devices.gpus.len(), 1);
        assert!(devices.gpu_at(0).is_null());
    }

    #[test]
    fn drop_on_default_bridge_does_not_panic() {
        let _rt = RuntimeBridge::default();
    }

    #[test]
    fn multiprocessor_count_falls_back_on_an_unreported_count() {
        // The count must degrade to the fallback rather than to zero, which
        // would make every split-K fan-out a division by the device's SM
        // count fail.
        assert_eq!(multiprocessor_count_or_default(0), DEFAULT_GPU_SM_COUNT);
        assert_eq!(multiprocessor_count_or_default(-1), DEFAULT_GPU_SM_COUNT);
        assert_eq!(multiprocessor_count_or_default(256), 256);
    }

    #[test]
    fn duplicate_ordinal_detects_repeats() {
        assert_eq!(duplicate_ordinal(&[0]), None);
        assert_eq!(duplicate_ordinal(&[0, 1, 2, 3]), None);
        assert_eq!(duplicate_ordinal(&[0, 1, 0]), Some(0));
        assert_eq!(duplicate_ordinal(&[2, 2]), Some(2));
    }

    /// Compile-time check that [`RuntimeBridge`] satisfies the
    /// engine-core trait surface.
    #[test]
    fn implements_engine_core_runtime_bridge_trait() {
        fn assert_trait<T: engine_core::traits::RuntimeBridge>() {}
        assert_trait::<RuntimeBridge>();
    }

    /// Compile-time check that the bridge is `Send + Sync`. The
    /// rationale lives on the `unsafe impl Sync for RuntimeBridge`
    /// block above.
    #[test]
    fn is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<RuntimeBridge>();
        // The async/event tokens are moved (not shared) across the
        // launch→retire boundary, so they are `Send` but intentionally not
        // `Sync` (unique ownership of the opaque C allocation).
        fn assert_send<T: Send>() {}
        assert_send::<AsyncExecToken>();
        assert_send::<DeviceEventToken>();
    }

    /// The async shim functions null-guard their pointer inputs (the
    /// FFI-boundary convention): they return a recognizable failure value
    /// rather than dereferencing null. Exercises the guard paths only — no
    /// live runtime needed since each returns before touching MLRT.
    #[test]
    fn async_shim_null_guards() {
        use std::ptr::{null, null_mut};
        // SAFETY: every call hits the null-guard early-return; no pointer is
        // dereferenced.
        unsafe {
            assert!(
                m_ext_execute_model_async(null(), null_mut(), null_mut(), null_mut()).is_null()
            );
            // A refused launch still names the check that stopped it, so a
            // caller holding only its null handle can say why.
            assert_eq!(last_launch_error(), "null context, model or input map");
            assert!(m_ext_await_async_results(null(), null_mut()).is_null());
            // The chained launch borrows its (null) prior and returns null.
            assert!(
                m_ext_execute_chained_async_keep(
                    null(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null(),
                    null()
                )
                .is_null()
            );
            // The chained launches record their reason too, in place of the
            // model launch's.
            assert_eq!(last_launch_error(), "null args");
            // So does the multi-input variant, whose fail path used to be
            // silent.
            assert!(
                m_ext_execute_chained_async_multi(
                    null(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null(),
                    null(),
                    0
                )
                .is_null()
            );
            assert_eq!(
                last_launch_error(),
                "null context, model, inputs, priors or names"
            );
            m_ext_async_exec_free(null_mut()); // no-op, must not crash
        }
    }

    /// Smoke test against a real `M_ACCELERATOR` device. Requires
    /// `libmax.{so,dylib}`, the `max-sys-internal` shim, a CUDA-
    /// capable host, and two env vars pointing at a test MEF and its
    /// weights directory.
    ///
    /// Run manually:
    ///
    /// ```text
    /// ./bazelw build //max/lib/max_license:max //max/mach/crates/max-sys-internal:max_sys_internal_shim
    /// MACH_TEST_MEF_PATH=/path/to/model.maxgraph \
    /// MACH_TEST_WEIGHTS_PATH=/path/to/weights/dir \
    /// cargo test -p engine-rt -- --ignored runtime_bridge::tests::initialize_smoke
    /// ```
    #[test]
    #[ignore = "requires a CUDA device + a test MEF; run manually with MACH_TEST_MEF_PATH + MACH_TEST_WEIGHTS_PATH"]
    fn initialize_smoke() {
        let model_path = std::env::var("MACH_TEST_MEF_PATH")
            .expect("MACH_TEST_MEF_PATH must point at a .maxgraph file");
        let weights_path = std::env::var("MACH_TEST_WEIGHTS_PATH")
            .expect("MACH_TEST_WEIGHTS_PATH must point at a safetensors directory");
        let mut config = Config::default();
        config.model_path = model_path;
        config.weights_path = weights_path;
        let model = ModelParams::default();

        let mut rt = RuntimeBridge::new();
        rt.initialize(&config, &model);
        assert!(rt.gpu_sm_count() > 0);
        assert!(rt.free_gpu_memory_bytes() > 0);
        // Every accelerator exposes a nonzero compute stream here; 0 would mean
        // a CPU/virtual device, which this GPU path never hits.
        assert!(
            rt.compute_stream_handle(0) != 0,
            "expected a nonzero compute-stream handle on a CUDA device"
        );
    }
}
