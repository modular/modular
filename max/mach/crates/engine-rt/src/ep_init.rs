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
//! One-time expert-parallel init handshake (`max/mach/docs/expert-parallelism.md`,
//! contract 1).
//!
//! The EP comm buffers (send / recv / recv-count) are not graph inputs Mach
//! can allocate by shape: they live on a symmetric heap allocated *inside*
//! the `ep_init` graph, which returns each device's buffer addresses as a
//! `uint64[EP_NUM_GROUPS, 3]` tensor. Mach runs that MEF exactly once at
//! startup, captures the addresses, and re-feeds them to the forward graph
//! every step as CPU `uint64[n_devices]` pointer tensors.
//!
//! The atomic sync counters are allocated HERE (zero-filled) and shared
//! between the init graph and the forward: `ep_init` writes its allocation
//! bookkeeping into them, so the forward must be wired to these exact
//! buffers, not fresh ones.

use engine_core::{Dtype, EP_NUM_GROUPS, RuntimeBridge, TensorHandle};
use smallvec::SmallVec;
use tracing::info;

use crate::expert_load_sampler::host_u64s;

/// Pointer-table count: 3 buffer types (send, recv, recv-count) double-
/// buffered across [`EP_NUM_GROUPS`].
pub const EP_NUM_POINTER_TABLES: usize = 3 * EP_NUM_GROUPS;

/// Result of the one-time ep-init handshake. Owns the GPU counter buffers the
/// forward's `EpAtomicCounters` slots borrow, so it must outlive the
/// `PersistentInputMap` that wires them.
pub struct EpHandshake {
    /// Zero-filled int32 sync-counter buffers, group-major
    /// (`EP_NUM_GROUPS * n_devices`; buffer `i` lives on device
    /// `i % n_devices`). Wired verbatim into the forward's counter slots.
    pub atomic_counters: Vec<TensorHandle>,
    /// The `EP_NUM_POINTER_TABLES` host pointer tables in forward-slot order:
    /// send×[`EP_NUM_GROUPS`], recv×[`EP_NUM_GROUPS`],
    /// recv-count×[`EP_NUM_GROUPS`]; each table holds one device pointer per
    /// device. Constant after the handshake.
    pub pointer_tables: SmallVec<[Box<[u64]>; EP_NUM_POINTER_TABLES]>,
    /// The EPLB expert-load tallies, one per device, when the forward counts;
    /// empty otherwise. Shared by every input set, like the counters.
    pub expert_load: Vec<TensorHandle>,
}

impl EpHandshake {
    /// Allocates the zero-filled tallies a counting forward adds to.
    pub fn alloc_expert_load(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        n_devices: usize,
        shape: engine_core::eplb::ExpertLoadShape,
    ) {
        self.expert_load = (0..n_devices)
            .map(|d| {
                rt.alloc_zeroed_gpu_tensor_on(
                    &format!("_eplb_expert_load_d{d}"),
                    &shape.dims(),
                    Dtype::Uint64,
                    d,
                )
            })
            .collect();
    }
}

/// Reason the ep-init handshake failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EpInitError {
    /// A device's pointer output had the wrong element count (expected
    /// `EP_NUM_GROUPS * 3` uint64s).
    BadPointerOutput {
        device: usize,
        expected: usize,
        got: usize,
    },
    /// A device's pointer output was not uint64.
    BadPointerDtype { device: usize, got: Dtype },
    /// The D2H copy of a device's pointer output failed
    /// (`copy_tensor_to_host` returns a null handle on failure).
    HostCopyFailed { device: usize },
    /// Every pointer a device returned was null — the handshake allocated
    /// nothing. Individual null entries are legitimate (the allreduce EP
    /// backend leaves unused a2a staging buffers unallocated) and are passed
    /// through verbatim, exactly as MAX Serve forwards `ep_init`'s output.
    AllPointersNull { device: usize },
}

impl std::fmt::Display for EpInitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadPointerOutput {
                device,
                expected,
                got,
            } => write!(
                f,
                "ep_init output for device {device} has {got} elements, expected {expected}",
            ),
            Self::BadPointerDtype { device, got } => write!(
                f,
                "ep_init output for device {device} has dtype {got:?}, expected Uint64",
            ),
            Self::HostCopyFailed { device } => write!(
                f,
                "ep_init pointer output for device {device} failed to copy to host",
            ),
            Self::AllPointersNull { device } => write!(
                f,
                "ep_init returned only null symmetric-heap pointers for device {device}",
            ),
        }
    }
}

impl std::error::Error for EpInitError {}

/// Run the ep-init handshake: allocate the zero-filled counter buffers, run
/// the `ep_init` MEF once with them, and reorganize the returned per-device
/// `[EP_NUM_GROUPS, 3]` pointer tensors into the forward's per-slot pointer
/// tables.
///
/// `counter_elems` is the int32 element count of one counter buffer
/// (`EPLocalSyncCounters` size), introspected from the forward MEF's counter
/// slots by the caller.
///
/// # Errors
/// See [`EpInitError`]. Load/execute failures inside the bridge follow the
/// bridge's own error convention (panic/abort), matching every other MEF load
/// at startup.
///
/// # Panics
/// If `n_devices == 0` or `counter_elems == 0` (gated upstream by
/// `Config::validate_ep_compatibility` and MEF introspection).
pub fn run_ep_init(
    rt: &mut dyn RuntimeBridge,
    ep_init_mef_path: &str,
    n_devices: usize,
    counter_elems: usize,
) -> Result<EpHandshake, EpInitError> {
    assert!(n_devices >= 1, "EP handshake requires registered devices");
    assert!(counter_elems >= 1, "counter size must be introspected");

    // Contract 2: plain zero fill (ep_init re-zeroes and then writes its
    // bookkeeping); group-major, buffer i on device i % n_devices.
    let n_counters = EP_NUM_GROUPS * n_devices;
    let mut atomic_counters: Vec<TensorHandle> = Vec::with_capacity(n_counters);
    let counter_shape = [i64::try_from(counter_elems).expect("counter size fits in i64")];
    for i in 0..n_counters {
        let name = format!("_ep_atomic_counters_{i}");
        atomic_counters.push(rt.alloc_zeroed_gpu_tensor_on(
            &name,
            &counter_shape,
            Dtype::Int32,
            i % n_devices,
        ));
    }

    info!(
        ep_init_mef_path,
        n_devices, counter_elems, "running EP init handshake"
    );
    let compiled = rt.load_mef(ep_init_mef_path);
    let model = rt.init_mef(&compiled);

    let mut input_map = rt.create_input_map(n_counters);
    for (i, counter) in atomic_counters.iter().enumerate() {
        rt.wire_slot(&mut input_map, i, counter);
    }
    // batch_id 0: the handshake runs before any batch exists.
    let mut output_map = rt.execute_model_with(0, &model, &mut input_map);
    // moccl's EFA doorbell proxy threads run this module's code until the
    // process exits, so it must never unload.
    std::mem::forget(model);
    std::mem::forget(compiled);

    // Outputs 0..n_devices are the per-device `[EP_NUM_GROUPS, 3]` pointer
    // tensors (each on its own GPU); output n_devices is `my_ranks`. Read
    // them back and reorganize by (buffer type, group):
    // table[t * EP_NUM_GROUPS + g][d] = out[d][g][t] — the forward's slot
    // order send×G, recv×G, recv-count×G.
    let expected = EP_NUM_GROUPS * 3;
    let mut per_device: Vec<Vec<u64>> = Vec::with_capacity(n_devices);
    for d in 0..n_devices {
        let name = format!("output{d}");
        let dev_tensor = rt.get_tensor_from_map(&mut output_map, &name);
        let host = rt.copy_tensor_to_host(&dev_tensor);
        // The bridge's D2H copy reports failure with a null handle, not a
        // panic; dereferencing it downstream would read a null tensor.
        if host.is_null() {
            return Err(EpInitError::HostCopyFailed { device: d });
        }
        let dtype = rt.tensor_dtype(&host);
        if dtype != Dtype::Uint64 {
            return Err(EpInitError::BadPointerDtype {
                device: d,
                got: dtype,
            });
        }
        let n = rt.tensor_num_elements(&host);
        if n != expected {
            return Err(EpInitError::BadPointerOutput {
                device: d,
                expected,
                got: n,
            });
        }
        let values = host_u64s(rt, &host);
        if values.iter().all(|&v| v == 0) {
            return Err(EpInitError::AllPointersNull { device: d });
        }
        per_device.push(values);
    }

    // Null entries pass through verbatim — Mach never interprets the
    // pointers (some are legitimately unallocated, e.g. the allreduce
    // backend's unused a2a staging); the all-zero case was rejected above.
    let mut pointer_tables: SmallVec<[Box<[u64]>; EP_NUM_POINTER_TABLES]> = SmallVec::new();
    for t in 0..3 {
        for g in 0..EP_NUM_GROUPS {
            let mut table = vec![0u64; n_devices].into_boxed_slice();
            for (d, values) in per_device.iter().enumerate() {
                table[d] = values[g * 3 + t];
            }
            pointer_tables.push(table);
        }
    }

    info!("EP init handshake complete: captured {EP_NUM_POINTER_TABLES} pointer tables");
    Ok(EpHandshake {
        atomic_counters,
        pointer_tables,
        expert_load: Vec::new(),
    })
}
