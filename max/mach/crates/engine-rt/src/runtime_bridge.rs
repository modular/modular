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
//! [`RuntimeBridge`] owns the MAX C handles for the devices, runtime
//! context, main model, and the per-execution status object, and makes
//! most calls into MAX / MLRT internals through [`max_sys_internal`].
//!
//! Handles are grouped into nested layers ([`Devices`] → [`Runtime`] →
//! [`Loaded`] → `RuntimeBridge`) that mirror the MAX teardown
//! dependency graph: model handles freed before runtime context, runtime
//! context before its devices. Rust drops struct fields top-to-bottom,
//! so the layering type-encodes the destruction order.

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
    ffi::{CStr, CString, c_char, c_int, c_void},
    path::{Path, PathBuf},
};

use engine_core::{
    AsyncExecToken, CompileConfigHandle, CompiledModelHandle, DeclaredDevice, DeclaredTensor,
    DeviceEventToken, DeviceFence, DeviceHandle, Dtype, HostPadToken, HostRegionToken, HostTask,
    ModelHandle, PeerCopyEngine, RuntimeContextHandle, StatusHandle, TensorHandle, TensorMapHandle,
    TensorRangeCopy, TensorSide, TensorSpecHandle, WeightsRegistryHandle,
};
use max_sys::{
    M_AsyncCompiledModel, M_Device, M_DeviceType, M_borrowTensorInto, M_captureModelSync,
    M_compileModelSync, M_copyTensorToDevice, M_executeModelSync, M_getDeviceId, M_getDimAt,
    M_getError, M_getRank, M_getTensorByNameFrom, M_getTensorData, M_getTensorDevice,
    M_getTensorNumElements, M_getTensorSpec, M_getTensorType, M_initModel, M_isError,
    M_isHostDevice, M_newAsyncTensorMap, M_newCompileConfig, M_newDevice, M_newRuntimeConfig,
    M_newRuntimeContext, M_newStatus, M_newTensorSpec, M_newWeightsRegistry, M_replayModelSync,
    M_runtimeConfigAddDevice, M_setModelPath, M_synchronizeDevice, M_tensorFromDriverBuffer,
    M_waitForModel,
};
use max_sys_internal::{
    MExtAsyncExec, MExtDeviceKind, MExtTensorDecl, MExtTensorSide, m_ext_async_exec_free,
    m_ext_await_async_results, m_ext_device_alloc_tensor, m_ext_execute_chained_async_keep,
    m_ext_execute_model_async, m_ext_free_raw_input_array, m_ext_last_launch_error,
    m_ext_map_init_input_slots, m_ext_map_populate_capture_outputs, m_ext_map_to_raw_input_array,
    m_ext_map_wire_scalar_borrowed, m_ext_map_wire_slot, m_ext_model_device_refs,
    m_ext_model_spec_input_info, m_ext_model_tensor_decls, m_ext_tensor_create_view,
    m_ext_tensor_create_view_at,
};
use tracing::{error, warn};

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

/// Fallback used when the device reports no multiprocessor count. It is an
/// H100 figure: it stands in for a failed query, not for a vendor.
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
/// rather than relying on `RuntimeBridge::open`, which runs on a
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
// Drop order produced (top-to-bottom): `Loaded.secondary_registries →
// Runtime.flags → Runtime.ctx → Runtime.status → Runtime.driver
// → Devices.gpus → Devices.cpu`. `status` is an independent error-code
// workspace; its mid-list position is functionally irrelevant. `driver`
// holds its own context refcounts, so its position is convention only.

struct Devices {
    /// Accelerator handles in registration order. `gpus[0]` is the primary
    /// device every single-GPU deref routes through; extra entries are the
    /// TP devices. Always holds at least one entry (`Default` and
    /// `open` both guarantee it).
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
    /// The runtime computes on the host: `gpus` holds one handle to the CPU
    /// device and `ordinals` is empty.
    host: bool,
}

impl Devices {
    /// Index 0 is the primary device used by every single-GPU path; higher
    /// indices are the extra TP devices. Valid for `index < gpus.len()`
    /// post-`open`.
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
            host: false,
        }
    }
}

/// Where a cgroup keeps its memory figures: v2's unified files, or v1's
/// memory controller.
struct CgroupMemory {
    root: &'static str,
    /// The limit's file.
    max: &'static str,
    /// The charge's file.
    current: &'static str,
    /// The reclaimable file cache's key in `memory.stat`.
    reclaimable_key: &'static str,
}

const CGROUP_MEMORY: [CgroupMemory; 2] = [
    CgroupMemory {
        root: "/sys/fs/cgroup",
        max: "memory.max",
        current: "memory.current",
        reclaimable_key: "inactive_file",
    },
    CgroupMemory {
        root: "/sys/fs/cgroup/memory",
        max: "memory.limit_in_bytes",
        current: "memory.usage_in_bytes",
        reclaimable_key: "total_inactive_file",
    },
];

/// The process's memory limit: the smallest cgroup limit set, `None` when
/// none is (`max`, or no cgroup files). The host runtime's total, so the
/// memory utilization is a fraction of what the process may use, not of the
/// node.
fn host_memory_limit_bytes() -> Option<usize> {
    let proc_self_cgroup = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    min_cgroup_limit(&proc_self_cgroup, |path| std::fs::read_to_string(path).ok())
}

/// The smallest memory limit over the cgroups that bound a process whose
/// `/proc/self/cgroup` reads `proc_self_cgroup`: the mount roots (a
/// container's own cgroup) and every level of the process's path below them,
/// since Slurm caps a job's cgroup above its tasks' and systemd's
/// `MemoryMax=` sits on a slice above a unit. `read` reads a cgroup file.
fn min_cgroup_limit(
    proc_self_cgroup: &str,
    read: impl Fn(&str) -> Option<String>,
) -> Option<usize> {
    let [unified, legacy] = &CGROUP_MEMORY;
    // (limit file, the v1 use_hierarchy file of an ancestor level).
    let mut limits = vec![
        (format!("{}/{}", unified.root, unified.max), None),
        (format!("{}/{}", legacy.root, legacy.max), None),
    ];
    for line in proc_self_cgroup.lines() {
        let mut fields = line.splitn(3, ':');
        let (Some(hierarchy), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let cgroup = if hierarchy.trim() == "0" {
            unified
        } else if controllers.split(',').any(|c| c.trim() == "memory") {
            legacy
        } else {
            continue;
        };
        let segments: Vec<&str> = path.trim().split('/').filter(|s| !s.is_empty()).collect();
        let mut directory = cgroup.root.to_owned();
        for (level, segment) in segments.iter().enumerate() {
            directory = format!("{directory}/{segment}");
            // A v1 ancestor with use_hierarchy 0 does not charge its
            // children, so its limit does not bind the process.
            let hierarchy = (cgroup.root == legacy.root && level + 1 < segments.len())
                .then(|| format!("{directory}/memory.use_hierarchy"));
            limits.push((format!("{directory}/{}", cgroup.max), hierarchy));
        }
    }
    limits
        .into_iter()
        .filter_map(|(limit, hierarchy)| {
            if let Some(hierarchy) = hierarchy
                && read(&hierarchy).is_some_and(|flag| flag.trim() == "0")
            {
                return None;
            }
            read(&limit)?.trim().parse::<usize>().ok()
        })
        .min()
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
    for CgroupMemory {
        root,
        max,
        current,
        reclaimable_key,
    } in CGROUP_MEMORY
    {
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
    /// Before `ctx`, so its drop drains the device while MAX still runs it.
    flags: Option<capi::Flags>,
    ctx: RuntimeContextHandle,
    status: StatusHandle,
    /// `None` only before `open`.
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
    /// `None` before `open` opens the driver C interface.
    fn handles(&self) -> Option<capi::Handles<'_>> {
        self.driver.as_ref().map(|driver| capi::Handles {
            driver,
            ordinals: &self.devices.ordinals,
            host: self.devices.host,
        })
    }

    /// Exits the process if called before `open`.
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

/// The registries of the models built on the runtime, owning the
/// [`Runtime`].
#[derive(Default)]
struct Loaded {
    /// Registries of the models built on the runtime, with the names they
    /// borrow.
    #[allow(dead_code)]
    secondary_registries: Vec<(WeightsRegistryHandle, Vec<CString>)>,
    runtime: Runtime,
}

/// Owns the MAX C handles and dispatches every C-API call the engine
/// makes against the runtime.
pub struct RuntimeBridge {
    inner: Loaded,
    /// What a capture that runs out of memory reports
    /// ([`engine_core::RuntimeBridge::set_capture_hint`]).
    capture_hint: Option<String>,
}

impl RuntimeBridge {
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
    /// [`open`](Self::open) replaces both.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Loaded::default(),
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
    /// [`engine_core::traits::RuntimeBridge::load_mef`] and binds its weights.
    ///
    /// # Errors
    /// No ordinal, a repeated one, or peer access MAX cannot enable between
    /// the GPUs.
    pub fn open(ordinals: &[usize]) -> Result<Self, String> {
        let mut bridge = Self::new();
        bridge.open_devices(ordinals)?;
        Ok(bridge)
    }

    /// A runtime that computes on the host, for graphs exported for the CPU,
    /// with no model loaded. The CPU device stands where a GPU runtime's
    /// primary device does, so device index 0 names it.
    ///
    /// # Errors
    /// A libmax whose driver C interface this build cannot use.
    pub fn open_host() -> Result<Self, String> {
        let mut bridge = Self::new();
        if !bridge.inner.runtime.ctx.is_null() {
            return Err("runtime is already initialized".into());
        }
        let status = StatusHandle::new(unsafe { M_newStatus() });
        let cpu =
            DeviceHandle::new(unsafe { M_newDevice(M_DeviceType::M_HOST, 0, status.as_ptr()) });
        check_status(&status, "Failed to create CPU device");
        // A second handle to the same device: the compute slot the
        // single-device paths read.
        let compute =
            DeviceHandle::new(unsafe { M_newDevice(M_DeviceType::M_HOST, 0, status.as_ptr()) });
        check_status(&status, "Failed to create CPU device");
        let config = unsafe { M_newRuntimeConfig() };
        unsafe { M_runtimeConfigAddDevice(config, cpu.as_ptr()) };
        let ctx =
            RuntimeContextHandle::new(unsafe { M_newRuntimeContext(config, status.as_ptr()) });
        check_status(&status, "Failed to create runtime context");
        driver::check_version().map_err(|err| err.to_string())?;
        let driver = DriverDevices::open_host().map_err(|err| err.to_string())?;
        bridge.inner = Loaded {
            runtime: Runtime {
                device_resident_bytes: None,
                no_peer_access: false,
                flags: None,
                ctx,
                status,
                driver: Some(driver),
                devices: Devices {
                    gpus: vec![compute],
                    cpu,
                    ordinals: Vec::new(),
                    sm_count: DEFAULT_GPU_SM_COUNT,
                    host: true,
                },
            },
            ..Loaded::default()
        };
        Ok(bridge)
    }

    /// Whether the runtime computes on the host ([`Self::open_host`]).
    #[must_use]
    pub fn on_host(&self) -> bool {
        self.inner.runtime.devices.host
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
                flags: open_flags(ordinals).map_err(|err| err.to_string())?,
                ctx,
                status,
                driver: Some(driver),
                devices: Devices {
                    gpus,
                    cpu,
                    ordinals: ordinals.to_vec(),
                    sm_count,
                    host: false,
                },
            },
            ..Loaded::default()
        };
        Ok(())
    }

    /// The attention kernels' decode dispatch on the first accelerator. Every
    /// device of an engine is one model of GPU, so one answers for all.
    /// `None` when no accelerator is registered or the driver hands out no
    /// address for its context.
    ///
    /// # Errors
    /// The driver fails to open the device or to hand out the address.
    pub fn attn_dispatch_resolver(&self) -> Result<Option<crate::KernelAttnDispatch>, String> {
        if self.on_host() {
            return crate::KernelAttnDispatch::host();
        }
        let Some(ordinal) = self.inner.runtime.devices.ordinals.first() else {
            return Ok(None);
        };
        let ordinal = i64::try_from(*ordinal).map_err(|e| e.to_string())?;
        crate::KernelAttnDispatch::accelerator(ordinal)
    }

    /// The C interface's devices in registration order; `None` before
    /// `open`.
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
    /// ordered after the `execute_model_with` launches that wrote it. The
    /// chained execute paths are untested.
    ///
    /// # Errors
    /// [`DriverError::View`] before `open`, or for a null, host,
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
        tensor_view(
            runtime.driver.as_ref(),
            &runtime.devices.ordinals,
            runtime.devices.host,
            tensor,
        )
    }

    /// Runs `query` on the C interface's device at registration index
    /// `index`; `None` before `open`.
    fn on_driver_device<T>(
        &self,
        index: usize,
        query: impl FnOnce(&driver::Device) -> T,
    ) -> Option<T> {
        let driver = self.inner.runtime.driver.as_ref()?;
        Some(query(driver.device(index)))
    }

    /// A 1-D `uint8` tensor of `bytes` on accelerator `device_index` over
    /// `buffer`, which takes its own reference to the buffer.
    fn bytes_tensor(
        &self,
        name: &str,
        buffer: &Buffer,
        bytes: i64,
        device_index: usize,
    ) -> Result<TensorHandle, String> {
        let c_name = CString::new(name).map_err(|e| e.to_string())?;
        // SAFETY: `gpu` is initialized post-`open`; `bytes` and `c_name`
        // outlive the calls; `buffer` is live, and the tensor takes its own
        // reference to it.
        unsafe {
            let status = StatusHandle::new(M_newStatus());
            let spec = TensorSpecHandle::new(M_newTensorSpec(
                &raw const bytes,
                1,
                Dtype::Uint8.to_m_dtype(),
                c_name.as_ptr(),
                self.inner.runtime.devices.gpu_at(device_index).as_ptr(),
            ));
            let ptr = M_tensorFromDriverBuffer(buffer.as_raw(), spec.as_ptr(), status.as_ptr());
            if ptr.is_null() || M_isError(status.as_ptr()) != 0 {
                return Err(format!("{name}: {}", status_error_text(&status)));
            }
            Ok(TensorHandle::new(ptr))
        }
    }

    /// The driver C API's handle to the accelerator at registration index
    /// `index`, which shares the memory manager MAX allocates from.
    fn reserving_device(&self, index: usize) -> Result<driver::Device, String> {
        let ordinal = (self.inner.runtime.devices.ordinals.get(index))
            .ok_or_else(|| format!("no accelerator at index {index}"))?;
        let ordinal = i64::try_from(*ordinal).map_err(|e| e.to_string())?;
        driver::Device::accelerator(ordinal).map_err(|e| e.to_string())
    }

    fn compile_mef(&mut self, mef_path: &str) -> Result<CompiledModelHandle, String> {
        let path_cstr =
            CString::new(mef_path).map_err(|_| "the MEF path contains a NUL byte".to_owned())?;
        let ctx_ptr = self.inner.runtime.ctx.as_ptr();
        // SAFETY: `ctx` is initialized post-`open`;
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
// whose documented contract is reentrancy-safe for queries.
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
    /// Allocate a zero-initialized GPU tensor.
    ///
    /// `shape.iter().product() == 0` is allocated directly via the
    /// internal `createDeviceMemory` path because the public
    /// `M_borrowTensorInto` rejects empty data buffers; non-zero sizes
    /// take the upload path with a zero-filled CPU buffer.
    fn alloc_gpu_tensor(&mut self, name: &str, shape: &[i64], dtype: Dtype) -> TensorHandle {
        self.alloc_gpu_tensor_on(name, shape, dtype, 0)
    }

    /// Device-aware [`alloc_gpu_tensor`](Self::alloc_gpu_tensor): place the new
    /// tensor on accelerator `device_index` (registration order). `device_index
    /// == 0` is byte-identical to `alloc_gpu_tensor`.
    // Element count is a non-negative i64 product narrowed to usize for the host
    // zero-fill buffer.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn alloc_gpu_tensor_on(
        &mut self,
        name: &str,
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        let num_elements: usize = shape.iter().product::<i64>().max(0) as usize;
        if num_elements == 0 {
            // SAFETY: `gpu` is initialized post-`open`; the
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
        // SAFETY: `gpu` is initialized post-`open`; `shape` is live for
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
        // SAFETY: `gpu` is initialized post-`open`; `shape` is live for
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

    /// Allocates a signal buffer with zeroed barriers and `-0.0` Lamport sentinels.
    // Byte count is a non-negative i64 narrowed to usize for the host init buffer.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn alloc_signal_buffer_on(
        &mut self,
        name: &str,
        bytes: i64,
        device_index: usize,
    ) -> TensorHandle {
        let host = signal_buffer_host_init(bytes.max(0) as usize);
        self.upload_to_gpu_on(name, &host, &[bytes], Dtype::Uint8, device_index)
    }

    /// Allocate a `CompletionFlag` (pinned host memory mapped to the GPU) for
    /// the fused MTP spec graph's grammar-bitmask host-wait gate. Returns the
    /// `CompletionFlag` object pointer the graph's `wait_host_value` op expects
    /// (the wait-payload address), or null on failure and before `open`.
    /// Lives as long as the runtime, which destroys it after draining the
    /// device on drop. Allocate once per executor.
    fn alloc_completion_flag(&mut self) -> *mut core::ffi::c_void {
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
    // intended public API.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    fn signal_completion_flag(&mut self, flag: *mut core::ffi::c_void, value: u64) {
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
    fn enqueue_gated_host_task(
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

    /// Upload `bytes` to a new GPU tensor named `name`.
    ///
    /// # Panics
    ///
    /// Panics if `bytes` is shorter than
    /// `shape.iter().product() * dtype.size_bytes()`.
    fn upload_to_gpu(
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
    fn upload_to_gpu_on(
        &mut self,
        name: &str,
        bytes: &[u8],
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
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
        // On the CPU device `M_borrowTensorInto` borrows `bytes` in place
        // rather than staging a copy, and the caller may free them on return,
        // so a host runtime's tensor gets storage of its own.
        if self.inner.runtime.devices.host {
            let tensor = self.alloc_gpu_tensor_uninitialized_on(name, shape, dtype, device_index);
            if needed > 0 {
                // SAFETY: the new tensor's storage is host memory of at least
                // `needed` bytes that nothing else references yet, and `bytes`
                // holds `needed` bytes (the assert above).
                unsafe {
                    let dst = M_getTensorData(tensor.as_ptr()).cast::<u8>().cast_mut();
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, needed);
                }
            }
            return tensor;
        }
        let runtime = &self.inner.runtime;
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

    /// Create a view of `src` with a new shape and dtype. Shares the
    /// underlying GPU memory — no copy.
    fn create_view(&self, src: &TensorHandle, new_shape: &[i64], dtype: Dtype) -> TensorHandle {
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
    fn create_view_at(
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
    fn copy_to_tensor(&mut self, tensor: &TensorHandle, src: &[u8]) {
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
    unsafe fn copy_to_tensor_range(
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
    /// `false` before `open`.
    fn copy_host_pad_to_tensor_range(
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
    fn zero_tensor_range(&mut self, tensor: &TensorHandle, byte_offset: usize, byte_len: usize) {
        let handles = self.inner.runtime.initialized_handles("zero_tensor_range");
        if let Err(err) = handles.zero_range(tensor, byte_offset, byte_len) {
            panic!("zero_tensor_range: [{byte_offset}, {byte_offset}+{byte_len}): {err}");
        }
    }

    /// Copy `byte_len` bytes from `src[src_offset..]` into `dst[dst_offset..]`.
    ///
    /// Enqueued on the destination's context, so it is stream-ordered against
    /// the forward that reads the destination.
    fn copy_tensor_range(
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
    fn copy_tensor_ranges(&mut self, copies: &[TensorRangeCopy<'_>]) {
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

    /// Native compute-stream handle (CUDA `CUstream` / HIP `hipStream_t`) of
    /// the accelerator at ordinal `index` (0 is primary, higher are TP
    /// devices), as an integer: the stream `event_record` enqueues on. Returns
    /// 0 when the device is uninitialized, has no GPU context, or is a
    /// CPU/virtual device. Owned by the context; do not destroy.
    fn compute_stream_handle(&self, index: usize) -> u64 {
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

    /// Create an empty tensor map pre-sized for `num_slots` inputs.
    ///
    /// Slots are pre-registered under names `"input0".."inputN-1"`
    /// pointing at indices `0..N-1`; the tensor vector is sized to
    /// `num_slots` empty entries. Callers populate slots via
    /// [`wire_slot`](Self::wire_slot) /
    /// [`wire_scalar_slot`](Self::wire_scalar_slot).
    fn create_input_map(&mut self, num_slots: usize) -> TensorMapHandle {
        // SAFETY: `ctx` is initialized post-`open`; the shim
        // no-ops on null inputs.
        let map = unsafe { M_newAsyncTensorMap(self.inner.runtime.ctx.as_ptr()) };
        unsafe { m_ext_map_init_input_slots(map, num_slots) };
        TensorMapHandle::new(map)
    }

    /// Point the tensor at slot `slot_idx` of `map` to the GPU storage
    /// owned by `tensor`. No-op if `slot_idx` is out of range.
    fn wire_slot(&mut self, map: &mut TensorMapHandle, slot_idx: usize, tensor: &TensorHandle) {
        // SAFETY: `map` and `tensor` are valid handles; the shim
        // guards slot bounds and null inputs.
        unsafe { m_ext_map_wire_slot(map.as_ptr(), slot_idx, tensor.as_ptr()) };
    }

    /// Wire a CPU-borrowed scalar into slot `slot_idx` of `map`. The
    /// CPU pointer is borrowed, not copied; it must remain valid until
    /// the slot is rewired or the map is dropped. The caller may
    /// continue to write to the buffer between dispatches (this is how
    /// the input set updates CPU scalars in place); only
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
    unsafe fn wire_scalar_slot(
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

    /// Run `model`'s forward pass against `input_map`.
    ///
    /// `_batch_id` is threaded through so a future CUPTI correlation-id
    /// push/pop can bracket the call below; unused until then.
    fn execute_model_with(
        &mut self,
        _batch_id: u64,
        model: &ModelHandle,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        let runtime = &self.inner.runtime;
        // SAFETY: `model` is a borrowed valid handle; `ctx` and `status` are
        // live once the runtime is open; `input_map` is borrowed exclusively
        // for the call.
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

    /// Capture a device graph of `model` for the current input state under
    /// `key`. Returns borrowed output buffers updated in place by later
    /// [`replay_graph_with`](Self::replay_graph_with) calls. Consume them
    /// after replay and before another ordered dispatch can overwrite their
    /// storage. A capture that fails ends the process ([`capture_failed`]).
    ///
    /// `_batch_id`: see [`execute_model_with`](Self::execute_model_with).
    fn capture_graph_with(
        &mut self,
        _batch_id: u64,
        model: &ModelHandle,
        key: u64,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        let hint = self.capture_hint.as_deref();
        capture_model_sync(&self.inner.runtime, model, key, input_map)
            .unwrap_or_else(|err| capture_failed(key, "graph capture", &err, hint))
    }

    fn set_capture_hint(&mut self, hint: Option<String>) {
        self.capture_hint = hint;
    }

    /// Replay a previously captured device graph of `model` against
    /// `input_map`. The graph's output tensors are updated in place.
    ///
    /// `_batch_id`: see [`execute_model_with`](Self::execute_model_with).
    fn replay_graph_with(
        &mut self,
        _batch_id: u64,
        model: &ModelHandle,
        key: u64,
        input_map: &mut TensorMapHandle,
    ) {
        let runtime = &self.inner.runtime;
        let mut input_count: usize = 0;
        // SAFETY: same as `capture_model_sync`.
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
    fn get_tensor_from_map(&mut self, map: &mut TensorMapHandle, name: &str) -> TensorHandle {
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
    fn copy_tensor_to_host(&mut self, tensor: &TensorHandle) -> TensorHandle {
        // SAFETY: `tensor` is a valid handle; `cpu` is initialized
        // post-`open`; `status` is freshly allocated.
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
        // SAFETY: `tensor` is a valid handle.
        Dtype::from_m_dtype(unsafe { M_getTensorType(tensor.as_ptr()) })
    }

    fn tensor_num_elements(&self, tensor: &TensorHandle) -> usize {
        // SAFETY: `tensor` is a valid handle.
        unsafe { M_getTensorNumElements(tensor.as_ptr()) }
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

    /// Return a raw read-only pointer into the tensor's storage.
    ///
    /// # Safety
    ///
    /// The returned pointer is valid only while `tensor` exists and
    /// no other call mutates the underlying storage. Callers must
    /// not dereference it past either event.
    unsafe fn tensor_data(&self, tensor: &TensorHandle) -> *const u8 {
        // SAFETY: `tensor` is a valid handle.
        let ptr = unsafe { M_getTensorData(tensor.as_ptr()) };
        ptr.cast::<u8>()
    }

    /// Compile (load) a secondary MEF from disk and return its
    /// compiled-model handle. Used for non-main models such as the GPU
    /// sampler MEF.
    fn load_mef(&mut self, mef_path: &str) -> CompiledModelHandle {
        let compiled = self
            .compile_mef(mef_path)
            .unwrap_or_else(|why| panic!("load_mef failed for {mef_path}: {why}"));
        self.check_compiled_device_refs(mef_path, compiled.as_ptr());
        compiled
    }

    /// Initialize a compiled MEF with no weights and block until ready.
    /// Used to materialize a secondary MEF after [`load_mef`](Self::load_mef).
    fn init_mef(&mut self, compiled: &CompiledModelHandle) -> ModelHandle {
        self.try_init_mef(compiled)
            .unwrap_or_else(|why| panic!("init_mef: {why}"))
    }

    /// [`Self::load_mef`], returning a MEF that does not compile or that
    /// names devices this context did not register as an error.
    fn try_load_mef(&mut self, mef_path: &str) -> Result<CompiledModelHandle, String> {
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

    /// [`Self::init_mef`], returning a failed initialization as an error.
    fn try_init_mef(&mut self, compiled: &CompiledModelHandle) -> Result<ModelHandle, String> {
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
    /// must be supplied at init time.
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
    unsafe fn init_mef_with_weights(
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

        // SAFETY: `ctx` is initialized post-`open`; `name_ptrs` borrow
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

    fn submodel_tensors(
        &self,
        compiled: &CompiledModelHandle,
        model_name: Option<&str>,
        side: TensorSide,
    ) -> Option<Vec<DeclaredTensor>> {
        compiled_tensor_decls(compiled, model_name, side)
    }

    /// Return the cached multiprocessor count -- SMs on NVIDIA, CUs on AMD --
    /// queried during [`open`](Self::open). Falls back to
    /// [`DEFAULT_GPU_SM_COUNT`] when the backend doesn't report the attribute.
    fn gpu_sm_count(&self) -> usize {
        self.inner.runtime.devices.sm_count
    }

    #[allow(clippy::cast_possible_truncation)]
    fn free_gpu_memory_bytes_on(&self, index: usize) -> usize {
        let runtime = &self.inner.runtime;
        let mut bytes = runtime.driver.as_ref().map_or(0, |driver| {
            allocator_memory_info(driver, index).1.unwrap_or(0)
        });
        // The CPU device reports the node's memory; the container may have
        // less, and the process shares it with everything else on the host.
        if runtime.devices.host
            && let Ok(available) = available_host_bytes()
        {
            bytes = bytes.min(available as u64);
        }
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

    #[allow(clippy::cast_possible_truncation)]
    fn total_gpu_memory_bytes_on(&self, index: usize) -> usize {
        let runtime = &self.inner.runtime;
        let bytes = runtime
            .driver
            .as_ref()
            .map_or(0, |driver| allocator_memory_info(driver, index).0)
            as usize;
        // The CPU device reports the node's memory; cap it at the
        // container's, as the free reading is, so the resident figure
        // (total - free) is this container's and the utilization margin a
        // fraction of it.
        if runtime.devices.host
            && let Some(limit) = host_memory_limit_bytes()
        {
            return bytes.min(limit);
        }
        bytes
    }

    /// The MLRT memory manager's allocation statistics on the accelerator at
    /// registration index `index`; `None` before `open`, or when the
    /// driver keeps none, as in a HAL device context build.
    fn alloc_stats_on(&self, index: usize) -> Option<engine_core::memory_ledger::AllocStats> {
        self.on_driver_device(index, |device| device.allocator_stats().ok())
            .flatten()
    }

    fn reset_alloc_peaks_on(&self, index: usize) {
        self.on_driver_device(index, |device| {
            let _ = device.reset_allocator_peaks();
        });
    }

    /// See [`engine_core::RuntimeBridge::allocator_headroom_on`].
    fn allocator_headroom_on(&self, index: usize) -> Option<u64> {
        self.on_driver_device(index, |device| device.allocator_headroom().ok())
            .flatten()
    }

    /// The largest single contiguous allocation, in bytes, the accelerator
    /// at registration index `index` supports, or `None` before `open`
    /// and when the runtime cannot report it.
    fn max_single_allocation_bytes_on(&self, index: usize) -> Option<u64> {
        let driver = self.inner.runtime.driver.as_ref()?;
        reported_max_single_allocation(driver.device(index).max_single_allocation_bytes())
    }

    /// Whether the accelerator at registration index `index` can allocate a
    /// growable tensor: false before `open` and when its memory manager
    /// is off, runs without its VMM arena, or cannot hand memory back (HIP).
    fn supports_growable_on(&self, index: usize) -> bool {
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
    fn alloc_gpu_tensor_growable_on(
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
        let tensor = self.bytes_tensor(name, &buffer, shape, device_index)?;
        let committed =
            usize::try_from(committed_bytes.min(total_bytes)).map_err(|e| e.to_string())?;
        if committed > 0 {
            Self::zero_tensor_range(self, &tensor, 0, committed);
        }
        Ok(tensor)
    }

    /// See [`engine_core::RuntimeBridge::wrap_device_memory_on`]. The tensor
    /// holds a driver buffer over the range, which the driver never frees.
    ///
    /// # Safety
    /// As the trait method: the range is memory on accelerator
    /// `device_index` that outlives the tensor.
    ///
    /// # Errors
    /// The driver's refusal, including a wrap that holds no memory.
    unsafe fn wrap_device_memory_on(
        &mut self,
        name: &str,
        address: u64,
        bytes: u64,
        device_index: usize,
    ) -> Result<TensorHandle, String> {
        let shape = i64::try_from(bytes).map_err(|e| format!("{name}: {e}"))?;
        let address = usize::try_from(address).map_err(|e| format!("{name}: {e}"))?;
        let device = self
            .reserving_device(device_index)
            .map_err(|e| format!("{name}: {e}"))?;
        // SAFETY: this method's caller guarantees the range is memory on this
        // device that outlives the tensor.
        let buffer = unsafe { Buffer::wrap_device(&device, address as *mut c_void, bytes) }
            .map_err(|e| format!("{name}: {e}"))?;
        self.bytes_tensor(name, &buffer, shape, device_index)
    }

    /// See [`engine_core::RuntimeBridge::grow_tensor`].
    ///
    /// # Errors
    /// The memory manager's refusal; the tensor keeps what it had.
    fn grow_tensor(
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

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// Holds `resident_bytes` as every device's resident figure, warning
    /// once with the driver reading it replaces.
    #[allow(clippy::cast_precision_loss)] // a log line, in GiB
    fn set_device_resident_bytes(&mut self, resident_bytes: u64) {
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

    // ---- Async (dispatch-before-commit) execution + device events ----------
    //
    // The FFI returns opaque `MExt*` pointers; we hand them to engine-core
    // tokens with a free *thunk* so engine-core never references the shim
    // symbol directly (its test binary can't link the shim). The launch and
    // await calls abort the process on failure, matching `execute_model_with`'s
    // fail-fast (a panic on the loop thread would poison its mutexes).

    fn execute_model_async_with(
        &mut self,
        model: &ModelHandle,
        input_map: &mut TensorMapHandle,
    ) -> AsyncExecToken {
        let ctx = self.inner.runtime.ctx.as_ptr();
        // SAFETY: ctx is initialized post-`open`; `model` and `input_map`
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
        // SAFETY: ctx is initialized post-`open`; `model` and `input_map`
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
        capi::event(event).is_ready().unwrap_or_else(|err| {
            error!(%err, "event_is_ready");
            engine_core::exit_now(1);
        })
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

/// Abort the process with an error log, through
/// [`flush_telemetry_and_exit`] so the
/// spans and metrics recorded before the failure are not dropped. Many of this
/// file's other exits call `engine_core::exit_now(1)` directly, often before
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

/// Build a MAX weights registry from the parallel `name_ptrs` / `data_ptrs`
/// arrays, initialize `compiled` against it, and block until the model is
/// ready. Returns the initialized model handle and the registry it reads.
///
/// Used by [`RuntimeBridge::init_mef_with_weights`]. Aborts the process on
/// any C-API error.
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
/// This is the split-K fan-out's only input from the hardware
/// (`engine_kv::dispatch`), so a wrong answer is silent: the model serves and
/// partitions badly.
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

    use engine_core::traits::RuntimeBridge as _;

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

    /// A limit below the mount roots binds the process too: a systemd slice
    /// above the unit's scope (v2), or a Slurm job above its task (v1).
    #[test]
    fn the_host_limit_walks_the_process_cgroup_and_its_ancestors() {
        let files = |entries: &[(&str, &str)]| {
            let files: std::collections::HashMap<String, String> = entries
                .iter()
                .map(|&(path, value)| (path.to_owned(), value.to_owned()))
                .collect();
            move |path: &str| files.get(path).cloned()
        };
        // v2: the root is unlimited, the slice caps 16, the scope 32.
        let unified = files(&[
            ("/sys/fs/cgroup/memory.max", "max\n"),
            ("/sys/fs/cgroup/user.slice/memory.max", "16\n"),
            ("/sys/fs/cgroup/user.slice/run.scope/memory.max", "32\n"),
        ]);
        assert_eq!(
            min_cgroup_limit("0::/user.slice/run.scope\n", &unified),
            Some(16)
        );
        // Nothing below the roots: the roots' own limit, as in a container.
        let container = files(&[("/sys/fs/cgroup/memory.max", "64\n")]);
        assert_eq!(min_cgroup_limit("0::/\n", &container), Some(64));
        assert_eq!(min_cgroup_limit("", &container), Some(64));
        assert_eq!(min_cgroup_limit("0::/\n", files(&[])), None);
        // v1: the job caps 8 above its task; another controller's line is
        // not the memory hierarchy.
        let legacy = files(&[
            (
                "/sys/fs/cgroup/memory/slurm/job_1/memory.limit_in_bytes",
                "8\n",
            ),
            (
                "/sys/fs/cgroup/memory/slurm/job_1/task_0/memory.limit_in_bytes",
                "99\n",
            ),
            (
                "/sys/fs/cgroup/cpu/slurm/job_1/memory.limit_in_bytes",
                "1\n",
            ),
        ]);
        let proc_self = "4:cpu,cpuacct:/slurm/job_1\n7:memory:/slurm/job_1/task_0\n";
        assert_eq!(min_cgroup_limit(proc_self, &legacy), Some(8));
        // A v1 ancestor that does not charge its children binds nothing.
        let flat = files(&[
            (
                "/sys/fs/cgroup/memory/slurm/job_1/memory.limit_in_bytes",
                "8\n",
            ),
            (
                "/sys/fs/cgroup/memory/slurm/job_1/memory.use_hierarchy",
                "0\n",
            ),
            (
                "/sys/fs/cgroup/memory/slurm/job_1/task_0/memory.limit_in_bytes",
                "99\n",
            ),
        ]);
        assert_eq!(min_cgroup_limit(proc_self, &flat), Some(99));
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

    #[test]
    fn implements_engine_core_runtime_bridge_trait() {
        fn assert_trait<T: engine_core::traits::RuntimeBridge>() {}
        assert_trait::<RuntimeBridge>();
    }

    /// `RuntimeBridge` must be `Send + Sync`; why it may be `Sync` is on the
    /// `unsafe impl Sync for RuntimeBridge` block above.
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
            m_ext_async_exec_free(null_mut()); // no-op, must not crash
        }
    }

    /// Reads a host runtime tensor's bytes.
    fn host_bytes(rt: &RuntimeBridge, tensor: &TensorHandle, len: usize) -> Vec<u8> {
        // SAFETY: a host runtime's tensors are host memory of at least `len`
        // bytes, and nothing writes them during the read.
        unsafe { std::slice::from_raw_parts(rt.tensor_data(tensor), len).to_vec() }
    }

    /// On the CPU, `M_borrowTensorInto` borrows its source and the driver
    /// queue copies later on a worker, so a host runtime must give an upload
    /// storage of its own and land each copy and fill before it returns. A
    /// source overwritten and freed right after the call shows either.
    #[test]
    fn a_host_runtime_owns_its_uploads_and_lands_its_copies() {
        const LEN: usize = 1 << 20;
        let shape = [LEN as i64];
        let mut rt = RuntimeBridge::open_host().expect("a host runtime");
        let mut source = vec![7u8; LEN];
        let uploaded = rt.upload_to_gpu_on("uploaded", &source, &shape, Dtype::Uint8, 0);
        source.fill(1);
        drop(source);
        assert!(host_bytes(&rt, &uploaded, LEN).iter().all(|&b| b == 7));

        let zeroed = rt.alloc_gpu_tensor_on("zeroed", &shape, Dtype::Uint8, 0);
        // The freed zeros' pages are likely reused by the next allocation.
        let reused = vec![9u8; LEN];
        assert!(host_bytes(&rt, &zeroed, LEN).iter().all(|&b| b == 0));
        drop(reused);

        let mut source = vec![3u8; LEN];
        rt.copy_to_tensor(&zeroed, &source);
        source.fill(1);
        drop(source);
        assert!(host_bytes(&rt, &zeroed, LEN).iter().all(|&b| b == 3));

        rt.copy_tensor_range(&uploaded, 0, &zeroed, 0, LEN / 2);
        let copied = host_bytes(&rt, &uploaded, LEN);
        assert!(copied[..LEN / 2].iter().all(|&b| b == 3));
        assert!(copied[LEN / 2..].iter().all(|&b| b == 7));

        rt.zero_tensor_range(&uploaded, 0, LEN);
        assert!(host_bytes(&rt, &uploaded, LEN).iter().all(|&b| b == 0));

        // The batched copy the KV arenas use: two pieces from `zeroed` (all 3)
        // into `uploaded` (all 0), read back at once.
        rt.copy_tensor_ranges(&[
            TensorRangeCopy {
                dst: &uploaded,
                dst_offset: 0,
                src: &zeroed,
                src_offset: 0,
                byte_len: 4096,
            },
            TensorRangeCopy {
                dst: &uploaded,
                dst_offset: LEN / 2,
                src: &zeroed,
                src_offset: LEN / 2,
                byte_len: 4096,
            },
        ]);
        let batched = host_bytes(&rt, &uploaded, LEN);
        assert!(batched[..4096].iter().all(|&b| b == 3));
        assert!(batched[4096..LEN / 2].iter().all(|&b| b == 0));
        assert!(batched[LEN / 2..LEN / 2 + 4096].iter().all(|&b| b == 3));

        // A pad round trip: tensor to pad, then pad to tensor, each landed
        // when the call returns.
        let pad = rt.alloc_host_pad(LEN, 0).expect("a host pad");
        assert!(rt.copy_tensor_to_host_pad_async(&zeroed, &pad));
        // SAFETY: the pad holds `LEN` bytes and its copy has landed.
        let padded = unsafe { std::slice::from_raw_parts(pad.host_ptr(), LEN) };
        assert!(padded.iter().all(|&b| b == 3));
        // SAFETY: as above; no copy reads the pad now.
        unsafe { std::ptr::write_bytes(pad.host_ptr(), 5, LEN) };
        assert!(rt.copy_host_pad_to_tensor_range(&uploaded, 0, &pad, 0, LEN));
        drop(pad);
        assert!(host_bytes(&rt, &uploaded, LEN).iter().all(|&b| b == 5));
    }

    /// Smoke test against a real `M_ACCELERATOR` device. Requires
    /// `libmax.{so,dylib}`, the `max-sys-internal` shim and a CUDA-capable
    /// host.
    ///
    /// Run manually:
    ///
    /// ```text
    /// ./bazelw build //max/lib/max_license:max //max/mach/crates/max-sys-internal:max_sys_internal_shim
    /// cargo test -p engine-rt -- --ignored runtime_bridge::tests::open_smoke
    /// ```
    #[test]
    #[ignore = "requires a CUDA device; run manually"]
    fn open_smoke() {
        let rt = RuntimeBridge::open(&[0]).expect("GPU 0 opens");
        assert!(rt.gpu_sm_count() > 0);
        assert!(rt.free_gpu_memory_bytes_on(0) > 0);
        // Every accelerator exposes a nonzero compute stream here; 0 would mean
        // a CPU/virtual device, which this GPU path never hits.
        assert!(
            rt.compute_stream_handle(0) != 0,
            "expected a nonzero compute-stream handle on a CUDA device"
        );
    }
}
