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
//! The shared test constructor (design 3.1, 8.3): a `UnifiedKvCache` over any
//! `pool::KvSpec` with opaque `uint8` leaf views on a `FakeBridge`.
//!
//! It is meant to replace the duplicated hand-written KV fakes of the
//! scheduler and executor tests over time. Leaves are named and sized by the
//! spec; views are `[blocks * rows_per_page, row_bytes]` bytes, so no model
//! configuration is needed. Use [`UnifiedKvCache::new`] with a registry
//! model for real shapes.

use engine_core::{Dtype, LeafDecl, LeafShape, LeafSource, ScratchInit as CoreInit};

use crate::{
    UnifiedKvCache,
    derive::{Derived, LeafDevice, decl_role},
    pool::{
        geometry::SearchBounds,
        spec::{KvSpec, LeafBinding, LeafClass, ScratchInit},
    },
};

/// A `Derived` over `spec` with opaque byte views on `n_devices` devices.
#[must_use]
pub fn opaque(spec: KvSpec, n_devices: usize) -> Derived {
    let (leaves, decls) = spec
        .leaves
        .iter()
        .map(|l| {
            let (layers, source) = match l.class.binding() {
                LeafBinding::Paged { group_index, .. } => (
                    1,
                    LeafSource::KvGroup {
                        group: group_index as usize,
                    },
                ),
                LeafBinding::RecurrentRows { layers, .. } => (layers, LeafSource::RecState),
                // An unbound leaf is the embedding leaf: its declaration
                // names the vision tower's rows, and its device side is the
                // page's raw bytes.
                LeafBinding::Unbound => (1, LeafSource::ImageEmbeddings),
            };
            let row =
                if layers > 1 || matches!(l.class.binding(), LeafBinding::RecurrentRows { .. }) {
                    l.data_bytes / u64::from(layers)
                } else {
                    l.data_bytes
                };
            let device = LeafDevice {
                dtype: Dtype::Uint8,
                tail: vec![i64::try_from(row).expect("row bytes")],
                rows_per_page: layers,
                page_bytes: l.data_bytes,
            };
            let decl = LeafDecl {
                name: l.name.to_owned(),
                shape: decl_shape(l.class, l.replicated_across_tp),
                role: decl_role(l.role),
                scratch_init: match l.scratch_init {
                    ScratchInit::None => CoreInit::None,
                    ScratchInit::Zero => CoreInit::Zero,
                },
                source,
            };
            (device, decl)
        })
        .unzip();
    Derived {
        replicas: spec.dp_degree.max(1) as usize,
        spec,
        leaves,
        decls,
        inputs: Vec::new(),
        input_sources: Vec::new(),
        n_devices,
        bounds: SearchBounds::default(),
    }
}

/// Multiprocessors the test caches size their split-K dispatch for: what
/// `engine_core::test_util::FakeBridge` reports, so a cache allocated on a
/// fresh fake agrees with its device.
pub const TEST_SM_COUNT: usize = 132;

#[cfg(any(test, feature = "test-util"))]
const _: () = assert!(TEST_SM_COUNT == engine_core::test_util::FakeBridge::SM_COUNT);

impl UnifiedKvCache {
    /// A cache over `spec` (one device per DP replica), sized for
    /// [`TEST_SM_COUNT`] multiprocessors, not yet allocated.
    ///
    /// # Panics
    /// When the planner refuses the spec for `pool_bytes`.
    #[must_use]
    pub fn for_test(spec: KvSpec, pool_bytes: u64) -> Self {
        Self::for_test_padded(spec, pool_bytes, 0.0)
    }

    /// [`for_test`](Self::for_test) planned with a pad budget of `fraction`.
    ///
    /// # Panics
    /// When the planner refuses the spec for `pool_bytes`.
    #[must_use]
    pub fn for_test_padded(spec: KvSpec, pool_bytes: u64, fraction: f64) -> Self {
        let n_devices = spec.dp_degree.max(1) as usize;
        Self::for_test_devices_padded(spec, pool_bytes, n_devices, fraction)
    }

    /// [`for_test`](Self::for_test) over `n_devices` devices: with DP, each
    /// replica spans `n_devices / dp_degree` of them (tensor parallelism).
    ///
    /// # Panics
    /// When the planner refuses the spec for `pool_bytes`.
    #[must_use]
    pub fn for_test_devices(spec: KvSpec, pool_bytes: u64, n_devices: usize) -> Self {
        Self::for_test_devices_padded(spec, pool_bytes, n_devices, 0.0)
    }

    fn for_test_devices_padded(
        spec: KvSpec,
        pool_bytes: u64,
        n_devices: usize,
        fraction: f64,
    ) -> Self {
        let derived = Derived {
            bounds: SearchBounds {
                max_padding_fraction: fraction,
                ..SearchBounds::default()
            },
            ..opaque(spec, n_devices)
        };
        Self::from_derived(derived, None, pool_bytes, TEST_SM_COUNT)
            .expect("the test spec plans in the test pool")
    }

    /// A cache for a scheduler test over `model`'s KV groups: one leaf per
    /// group (a window leaf for a sliding-window group, else a full leaf), one
    /// MiB per page, sized to `pages` pages or the smallest pool that boots a
    /// maximum-length request, whichever is larger. Seats and the context bound
    /// follow `config`, the DP degree follows `model`. A model with no KV groups
    /// gets a cache with no leaves.
    ///
    /// # Panics
    /// When the model has more than eight KV groups or the planner refuses.
    #[cfg(feature = "testing")]
    #[must_use]
    pub fn for_scheduler_test(
        config: &engine_core::Config,
        model: &engine_core::ModelParams,
        pages: u64,
    ) -> Self {
        use crate::pool::testing::TestSpec;
        const NAMES: [&str; 8] = ["kv0", "kv1", "kv2", "kv3", "kv4", "kv5", "kv6", "kv7"];
        let page = model.page_size.max(1);
        let mut ts = TestSpec::new()
            .page_size(u32::try_from(page).expect("page size"))
            .max_seq_len(u32::try_from(config.max_seq_len).expect("context bound"))
            .max_batch(u32::try_from(config.max_batch_size).expect("seat cap"));
        for (i, group) in model.kv_cache_configs.iter().enumerate() {
            ts = match group.sliding_window() {
                Some(w) => ts.window(NAMES[i], u32::try_from(w).expect("window"), 1),
                None => ts.full(NAMES[i], 1),
            };
        }
        let mut spec = ts.spec();
        spec.dp_degree = u32::try_from(model.data_parallel_degree()).expect("dp degree");
        if model.kv_cache_configs.is_empty() {
            return Self::for_test(spec, 0);
        }
        let needed = (config.max_seq_len.div_ceil(page) + 16) as u64;
        Self::for_test(spec, ts.pool_bytes(pages.max(needed)))
    }
}

/// A pool leaf's class as the registry declares it.
fn decl_shape(class: LeafClass, replicated: bool) -> LeafShape {
    match class {
        LeafClass::Full { sparse_offload, .. } => LeafShape::Full {
            sparse_offload,
            replicated,
        },
        LeafClass::Window { tokens, .. } => LeafShape::Window { tokens, replicated },
        LeafClass::Recurrent { couple, .. } => LeafShape::Recurrent {
            couple: couple.map(|c| c.0),
        },
        LeafClass::Scratch { carries_state, .. } => LeafShape::Scratch {
            carries_state,
            replicated,
        },
        LeafClass::PagedScratch { .. } => LeafShape::Scratch {
            carries_state: true,
            replicated,
        },
        LeafClass::Embedding => LeafShape::Embedding,
    }
}
