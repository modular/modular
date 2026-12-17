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
//! `KvSpec` derivation: today's registry configs become the pool's leaves
//! (design 3.3, 9.1 step 4).
//!
//! The registry declares leaves without sizing ([`engine_core::leaf_decls`]);
//! this module sizes each one from [`ModelParams`] for one device and builds
//! the [`pool::KvSpec`] the planner consumes, together with what the device
//! needs to bind the leaf: dtype and view shape. Rules:
//!
//! * a KV group is one paged leaf, `data_bytes` today's per-device
//!   `bytes_per_page_per_device`; a `sliding_window` makes it `Window`;
//! * a pooled state pool is the coupled pair `rec.conv` + `rec.state`
//!   (`data_bytes = num_layers * row_bytes`, each pool its own dtype);
//! * spec draft groups are draft leaves; the verify ring is a `Scratch` leaf
//!   with the page bytes of the pool it shadows, so it adds nothing to the
//!   LCM.

use std::{
    collections::HashSet,
    sync::{Mutex, OnceLock},
};

use engine_core::{
    Config, Dtype, KVCacheConfig, KvError, LeafDecl, LeafDeclCtx, LeafDeclKind, LeafRole,
    LeafShape, LeafSource, ModelParams, PageCaching, leaf_decls,
};
use smallvec::SmallVec;

use crate::{
    artifact::{InputSource, KvInput},
    attn_dispatch::KernelDispatch,
    dispatch::AttentionGeometry,
    pool::{
        geometry::{SearchBounds, lcm},
        spec::{
            Caching, CoupleId, KvSpec, LeafBinding, LeafClass, LeafKind, LeafRole as PoolRole,
            LeafSpec, RowTable, ScratchInit,
        },
    },
};

/// Everything `derive` needs about the run.
#[derive(Debug, Clone, Copy)]
pub struct DeriveInput<'a> {
    /// The model as the engine holds it: spec draft groups already appended.
    pub model: &'a ModelParams,
    pub ctx: LeafDeclCtx,
    pub max_seq_len: u32,
    pub max_batch_size: u32,
    pub prefix_caching: bool,
}

impl<'a> DeriveInput<'a> {
    /// The run `config` describes.
    #[must_use]
    pub fn for_config(config: &Config, model: &'a ModelParams) -> Self {
        Self {
            model,
            ctx: LeafDeclCtx::for_run(config, model),
            max_seq_len: u32::try_from(config.max_seq_len).unwrap_or(u32::MAX),
            max_batch_size: u32::try_from(config.max_batch_size).unwrap_or(u32::MAX),
            prefix_caching: config.enable_prefix_caching
                && !Config::prefix_caching_blocked_by(model),
        }
    }
}

/// A leaf's device side: what a graph input needs besides the planner's
/// bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafDevice {
    pub dtype: Dtype,
    /// View shape after the leading block dimension: `[arity, layers, page,
    /// heads, head_dim]` for a paged leaf, the row shape for a row leaf.
    pub tail: Vec<i64>,
    /// Rows one little page spans (layers for a row leaf, 1 for paged).
    pub rows_per_page: u32,
    /// Bytes of one little page on one device.
    pub page_bytes: u64,
}

impl LeafDevice {
    /// The view shape for `blocks` little pages.
    #[must_use]
    pub fn view_shape(&self, blocks: u64) -> Vec<i64> {
        let lead = blocks * u64::from(self.rows_per_page);
        let mut shape = Vec::with_capacity(self.tail.len() + 1);
        shape.push(i64::try_from(lead).expect("view rows fit in i64"));
        shape.extend_from_slice(&self.tail);
        shape
    }
}

/// A derived spec and what the device needs to bind it.
#[derive(Debug, Clone)]
pub struct Derived {
    pub spec: KvSpec,
    pub leaves: Vec<LeafDevice>,
    /// The registry's declaration of each leaf, in leaf order, by whose
    /// source a registry model's executors find their leaves; empty for a
    /// pipeline artifact's KV layout.
    pub decls: Vec<LeafDecl>,
    /// The graph inputs a cache laid out from a pipeline artifact's KV layout
    /// feeds, in the order MAX's KV manager hands them over; empty for the
    /// registry's, whose executors bind their own.
    pub inputs: Vec<KvInput>,
    /// Where each of [`Self::inputs`] comes from.
    pub input_sources: Vec<InputSource>,
    pub n_devices: usize,
    /// DP replicas, each with its own pool (identical plans).
    pub replicas: usize,
    /// The planner's search bounds ([`Config::kv_jenga_max_padding_fraction`]),
    /// set by [`UnifiedKvCache::new`](crate::UnifiedKvCache::new); the default
    /// plans the exact LCM.
    pub bounds: SearchBounds,
}

/// The interned `'static` copy of a leaf name: one allocation per distinct
/// name for the life of the process (a pipeline coordinator names the leaves it
/// read from the stages' capacity files the same way `derive` names its own).
#[must_use]
pub fn intern_name(s: &str) -> &'static str {
    intern(s)
}

fn intern(s: &str) -> &'static str {
    static NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mut set = NAMES
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .expect("name interner");
    if let Some(n) = set.get(s) {
        return n;
    }
    let leaked: &'static str = Box::leak(s.to_owned().into_boxed_str());
    set.insert(leaked);
    leaked
}

fn dim(n: usize) -> i64 {
    i64::try_from(n).expect("dimension fits in i64")
}

pub(crate) fn bytes(n: usize) -> u64 {
    u64::try_from(n).expect("byte count fits in u64")
}

/// A pool leaf's kind as the device binding names it.
pub(crate) fn decl_kind(k: LeafKind) -> LeafDeclKind {
    match k {
        LeafKind::Full => LeafDeclKind::Full,
        LeafKind::Window { tokens } => LeafDeclKind::Window { tokens },
        LeafKind::Recurrent => LeafDeclKind::Recurrent,
        LeafKind::Scratch => LeafDeclKind::Scratch,
        LeafKind::Embedding => LeafDeclKind::Embedding,
    }
}

/// A pool leaf's role as the device binding names it.
pub(crate) fn decl_role(r: PoolRole) -> LeafRole {
    match r {
        PoolRole::Target => LeafRole::Target,
        PoolRole::Draft => LeafRole::Draft,
    }
}

/// Size one paged group on one device of a `tp`-way attention replica.
///
/// A page holds `slots_per_page` storage slots -- `page_size / tokens_per_slot`
/// tokens each, or the ring group's own `ring_rows` override -- so the byte
/// count and the view's page dimension both follow the group's own
/// addressing, the same formula `KVCacheConfig::bytes_per_page_on_device`
/// states and `check_kv_block_shapes` asserts against the exported graph.
fn paged(kv: &KVCacheConfig, page_size: usize, tp: usize) -> (u64, u64, Vec<i64>) {
    let heads = kv.kv_heads_per_device(tp);
    let elem = bytes(kv.dtype.size_bytes());
    let row = bytes(heads) * bytes(kv.head_dim) * elem;
    let slots = kv.slots_per_page(page_size);
    let data = bytes(kv.arity) * bytes(kv.num_layers) * bytes(slots) * row;
    let tail = vec![
        dim(kv.arity),
        dim(kv.num_layers),
        dim(slots),
        dim(heads),
        dim(kv.head_dim),
    ];
    (data, row, tail)
}

/// What paged group `group`'s page stride must be a multiple of: its rows (a
/// page is addressed by row) and a kernel copy's 16-byte start. A scales group's also
/// includes its values' rows, MAX's `lcm(values alignment, scale row, 16)`.
/// Every paged kernel reads the leaf through a `page_stride` input, so every
/// paged leaf declares one.
fn stride_alignment(
    model: &ModelParams,
    group: usize,
    tp: usize,
    page_size: usize,
    row: u64,
) -> u64 {
    let values_row = model
        .kv_cache_configs
        .iter()
        .enumerate()
        .find(|(v, _)| model.input_slots.scales_group(*v) == Some(group))
        .map_or(1, |(_, kv)| paged(kv, page_size, tp).1);
    [values_row, 16].into_iter().fold(row, |a, b| {
        u64::try_from(lcm(u128::from(a), u128::from(b))).expect("row alignment fits u64")
    })
}

/// Derive the pool spec and device bindings for one run.
///
/// # Errors
/// [`KvError::Geometry`] when the registry declares something the device
/// cannot size (a ring without a ring geometry, PLE under tensor
/// parallelism, a zero page size).
#[allow(clippy::too_many_lines)] // one pass over the leaf kinds of design 3.3
pub fn derive(input: &DeriveInput<'_>) -> Result<Derived, KvError> {
    let model = input.model;
    let n_devices = input.ctx.n_devices.max(1);
    let tp = model.attention_tp_degree(n_devices);
    let replicas = model.data_parallel_degree().min(n_devices).max(1);
    let page_size = model.page_size.max(1);
    let decls = leaf_decls(model, &input.ctx);

    let state = model.state_pool.as_ref().map(|p| p.per_device(n_devices));

    let mut leaves = Vec::with_capacity(decls.len());
    let mut specs: SmallVec<[LeafSpec; 8]> = SmallVec::new();
    for (i, decl) in decls.iter().enumerate() {
        let mut alignment = None;
        let (data, row, tail, dtype, layers, binding) = match decl.source {
            LeafSource::KvGroup { group } => {
                let kv = &model.kv_cache_configs[group];
                kv.validate_for_page_size(page_size).map_err(|e| {
                    KvError::Geometry(format!("{}: KV group {group}: {e}", model.name))
                })?;
                let (data, row, tail) = paged(kv, page_size, tp);
                // A group that declares a `stride_alignment` (V4.1's index
                // and state records) carries its own padding constraint: its
                // kernels address `(block, row-in-block)` through the
                // runtime `page_stride` input, so the planner may pad its
                // pages by less than a row. Without a declaration the leaf
                // keeps the computed alignment: a whole number of its rows
                // (and the scales sidecar's, and 16), which a flat row
                // coordinate over the view requires.
                alignment = Some(
                    kv.stride_alignment
                        .unwrap_or(stride_alignment(model, group, tp, page_size, row)),
                );
                (
                    data,
                    row,
                    tail,
                    kv.dtype,
                    1u32,
                    LeafBinding::Paged {
                        group_index: u32::try_from(group).expect("group index"),
                    },
                )
            }
            LeafSource::RecLeaf { leaf } => {
                let leaf = model.recurrent_leaves[leaf].per_device(n_devices);
                let layers = u32::try_from(leaf.num_layers).expect("leaf layers");
                let row = bytes(leaf.bytes_per_row());
                (
                    bytes(leaf.num_layers) * row,
                    row,
                    leaf.row_shape.iter().map(|&d| dim(d)).collect(),
                    leaf.dtype,
                    layers,
                    LeafBinding::RecurrentRows {
                        pool: u32::try_from(i).expect("leaf index"),
                        layers,
                    },
                )
            }
            LeafSource::ImageEmbeddings => {
                // One bf16 row per image token, `hidden_size` wide. A page's
                // rows are split across the devices of a tensor-parallel
                // replica, so each device's cap is the 128-row page over the
                // device count; the planner may still hand the leaf a page
                // that holds fewer rows.
                let row = bytes(model.hidden_size) * 2;
                let rows = 128u64.div_ceil(bytes(n_devices));
                (
                    rows * row,
                    row,
                    // The leaf is no graph's input, so its device side exists
                    // only for the arena's one view per leaf: raw bytes, not
                    // bf16 rows, because the rows a page holds is the stride
                    // the planner picks. These bytes are the cap; the binding
                    // cuts the page to the stride it got.
                    vec![dim(usize::try_from(rows * row).expect("page bytes"))],
                    Dtype::Uint8,
                    1u32,
                    LeafBinding::Unbound,
                )
            }
            src @ (LeafSource::RecConv
            | LeafSource::RecState
            | LeafSource::RecTail
            | LeafSource::SpecRing) => {
                let p = state.as_ref().ok_or_else(|| {
                    KvError::Geometry(format!("{}: {} needs a state pool", model.name, decl.name))
                })?;
                // The tail ring rides the indexer's layers, not the KDA ones.
                let num_layers = match (src, p.tail) {
                    (LeafSource::RecTail, Some(ring)) => ring.num_layers,
                    _ => p.num_layers,
                };
                let layers = u32::try_from(num_layers).expect("state layers");
                let (row, tail, dtype) = match src {
                    LeafSource::RecConv => {
                        let elem = bytes(p.dtype.size_bytes());
                        (
                            bytes(p.conv_dim) * bytes(p.conv_span) * elem,
                            vec![dim(p.conv_dim), dim(p.conv_span)],
                            p.dtype,
                        )
                    }
                    LeafSource::RecState => {
                        let elem = bytes(p.dtype.size_bytes());
                        (
                            bytes(p.num_heads) * bytes(p.head_dim) * bytes(p.state_dim) * elem,
                            vec![dim(p.num_heads), dim(p.head_dim), dim(p.state_dim)],
                            p.dtype,
                        )
                    }
                    LeafSource::RecTail => {
                        let ring = p.tail.ok_or_else(|| {
                            KvError::Geometry(format!(
                                "{}: a tail ring leaf needs a tail geometry",
                                model.name
                            ))
                        })?;
                        (
                            bytes(ring.bytes_per_row()),
                            ring.row_shape().iter().map(|&d| dim(d)).collect(),
                            ring.dtype,
                        )
                    }
                    LeafSource::SpecRing => {
                        let ring = p.ring.ok_or_else(|| {
                            KvError::Geometry(format!(
                                "{}: a ring scratch leaf needs a ring geometry",
                                model.name
                            ))
                        })?;
                        (
                            bytes(ring.bytes_per_row(Dtype::Float32)),
                            vec![
                                dim(ring.num_key_heads),
                                dim(ring.ring_len),
                                dim(ring.record_stride),
                            ],
                            Dtype::Float32,
                        )
                    }
                    LeafSource::KvGroup { .. }
                    | LeafSource::RecLeaf { .. }
                    | LeafSource::ImageEmbeddings => {
                        unreachable!("matched above")
                    }
                };
                (
                    bytes(num_layers) * row,
                    row,
                    tail,
                    dtype,
                    layers,
                    LeafBinding::RecurrentRows {
                        pool: u32::try_from(i).expect("leaf index"),
                        layers,
                    },
                )
            }
        };
        let caching = match decl.source {
            LeafSource::KvGroup { group } => match model.kv_cache_configs[group].caching() {
                PageCaching::Shared => Caching::Shared,
                PageCaching::Uncached => Caching::Uncached,
                PageCaching::Private => Caching::Private,
            },
            _ => Caching::Shared,
        };
        let class = match (decl.shape, binding) {
            // Only a KV group can carry `sparse_offload`; `KVCacheConfig::validate`
            // keeps it to a full paged group.
            (LeafShape::Full { sparse_offload, .. }, LeafBinding::Paged { group_index }) => {
                LeafClass::Full {
                    group_index,
                    caching,
                    sparse_offload,
                }
            }
            (LeafShape::Window { tokens, .. }, LeafBinding::Paged { group_index }) => {
                LeafClass::Window {
                    tokens,
                    group_index,
                    caching,
                }
            }
            // A scratch decl from a KV group (the compressor state ring) is
            // one block a request, never cacheable whatever a stale
            // `prefix_cached` says.
            (LeafShape::Scratch { .. }, LeafBinding::Paged { group_index }) => {
                LeafClass::PagedScratch { group_index }
            }
            (LeafShape::Recurrent { couple }, LeafBinding::RecurrentRows { pool, layers }) => {
                LeafClass::Recurrent {
                    rows: Some(RowTable { pool, layers }),
                    couple: couple.map(CoupleId),
                }
            }
            (
                LeafShape::Scratch { carries_state, .. },
                LeafBinding::RecurrentRows { pool, layers },
            ) => LeafClass::Scratch {
                rows: Some(RowTable { pool, layers }),
                carries_state,
            },
            (LeafShape::Embedding, LeafBinding::Unbound) => LeafClass::Embedding,
            (kind, binding) => {
                return Err(KvError::Geometry(format!(
                    "{}: leaf {} is {kind:?} but binds {binding:?}",
                    model.name, decl.name
                )));
            }
        };
        specs.push(LeafSpec {
            name: intern(&decl.name),
            class,
            role: match decl.role {
                LeafRole::Target => PoolRole::Target,
                LeafRole::Draft => PoolRole::Draft,
            },
            scratch_init: match decl.scratch_init {
                engine_core::ScratchInit::None => ScratchInit::None,
                engine_core::ScratchInit::Zero => ScratchInit::Zero,
            },
            data_bytes: data,
            row_bytes: row,
            align_bytes: 16,
            stride_alignment: alignment,
            replicated_across_tp: decl.replicated_across_tp(),
        });
        leaves.push(LeafDevice {
            dtype,
            tail,
            rows_per_page: layers,
            page_bytes: data,
        });
    }

    let spec = KvSpec {
        page_size: u32::try_from(page_size).map_err(|_| {
            KvError::Geometry(format!("{}: page size {page_size} exceeds u32", model.name))
        })?,
        leaves: specs,
        max_seq_len: input.max_seq_len.max(1),
        max_batch_size: input.max_batch_size.max(1),
        prefix_caching: input.prefix_caching,
        dp_degree: u32::try_from(model.data_parallel_degree()).expect("dp degree"),
    };
    Ok(Derived {
        spec,
        leaves,
        decls,
        inputs: Vec::new(),
        input_sources: Vec::new(),
        n_devices,
        replicas,
        bounds: SearchBounds::default(),
    })
}

/// Each of `model`'s KV cache groups' attention geometry on `n_devices`.
#[must_use]
pub fn attention_geometry(model: &ModelParams, n_devices: usize) -> AttentionGeometry {
    AttentionGeometry {
        groups: model.kv_cache_configs.to_vec(),
        tp_degree: model.attention_tp_degree(n_devices),
        drafts: None,
        kernel: KernelDispatch::default(),
    }
}

#[cfg(test)]
mod tests {
    use engine_core::{Dcp, KvStorage};

    use super::*;

    #[test]
    fn private_window_pressure_preserves_a_shared_hit() {
        use crate::pool::{
            request::Release,
            spec::ReqId,
            testing::{Sim, TestSpec},
        };

        let spec = TestSpec::new()
            .window("private", 32, 2)
            .uncached()
            .full("shared", 1)
            .max_seq_len(512);
        let mut s = Sim::new(&spec, 52);
        let first = vec![900; 193];
        for n in 1..=8 {
            let tokens = if n == 1 {
                first.clone()
            } else {
                vec![900 + u32::try_from(n).unwrap(); 193]
            };
            s.admit(ReqId(n), &tokens, &[], 16).expect("admit");
            s.prefill(ReqId(n), 16).expect("prefill");
            s.release(ReqId(n), Release::Finish);
            s.drop_all_leases();
            s.check().expect("invariants");
        }
        let hit = s.admit(ReqId(9), &first, &[], 193).expect("shared hit");
        assert!(hit.cached_tokens >= 16);
        assert!(s.eng.usage().leaves[0].huge_pages <= 2);
    }

    /// A 52-layer hybrid of a 512-token window group and a full group, at
    /// hidden size 5,120 and 128-token pages.
    fn window_hybrid_model() -> engine_core::ModelParams {
        engine_core::ModelParams {
            name: "test/image-cache".into(),
            hidden_size: 5_120,
            page_size: 128,
            kv_cache_configs: smallvec::smallvec![
                engine_core::KVCacheConfig {
                    num_layers: 43,
                    num_kv_heads: 8,
                    head_dim: 128,
                    storage: KvStorage::window(512),
                    ..Default::default()
                },
                engine_core::KVCacheConfig {
                    num_layers: 9,
                    num_kv_heads: 8,
                    head_dim: 128,
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    }

    /// The embedding leaf is sized as bf16 rows of the hidden size, capped
    /// at the 128-row page over the devices of a tensor-parallel replica:
    /// each device holds its own shard of a page's rows.
    #[test]
    fn the_embedding_leaf_is_capped_at_the_128row_page_over_the_devices() {
        let model = window_hybrid_model();
        assert_eq!(model.hidden_size, 5_120);
        for (n_devices, rows) in [(1usize, 128u64), (2, 64)] {
            let derived = derive(&DeriveInput {
                model: &model,
                ctx: LeafDeclCtx {
                    n_devices,
                    draft_groups: 0,
                    scratch: engine_core::SpecScratch::None,
                    image_embeddings: true,
                },
                max_seq_len: 512,
                max_batch_size: 4,
                prefix_caching: true,
            })
            .expect("derives");
            let emb = derived.spec.leaves.last().expect("the embedding leaf");
            assert_eq!(emb.name, "img.embed");
            assert_eq!(emb.class.kind(), LeafKind::Embedding);
            assert_eq!(emb.row_bytes, 10_240, "bf16 rows of the hidden size");
            assert_eq!(
                emb.data_bytes,
                rows * 10_240,
                "the cap at {n_devices} devices"
            );
            assert_eq!(emb.align_bytes, 16);
            assert_eq!(emb.stride_alignment, None);
            assert!(!emb.class.cacheable());
            assert!(!emb.class.private_pages());
            assert_eq!(emb.class.binding(), LeafBinding::Unbound);
            assert_eq!(emb.class.couple(), None);
            // Raw bytes, not bf16 rows: the rows a page holds is the stride
            // the planner picks.
            let dev = derived.leaves.last().expect("the device side");
            assert_eq!(dev.dtype, Dtype::Uint8);
            assert_eq!(dev.page_bytes, rows * 10_240);
        }
    }

    /// The embedding leaf takes its stride from the huge page the other
    /// leaves set -- at most 128 rows of 10,240 bytes -- and never pushes
    /// that page up: the plan is the off plan's, plus the leaf.
    #[test]
    fn the_embedding_leaf_takes_its_stride_and_leaves_the_huge_page_alone() {
        let model = window_hybrid_model();
        let input = |image_embeddings| DeriveInput {
            model: &model,
            ctx: LeafDeclCtx {
                n_devices: 1,
                draft_groups: 0,
                scratch: engine_core::SpecScratch::None,
                image_embeddings,
            },
            max_seq_len: 512,
            max_batch_size: 4,
            prefix_caching: true,
        };
        let off = derive(&input(false)).expect("derives");
        let on = derive(&input(true)).expect("derives");
        let pool_bytes = 1 << 40;
        let off = crate::UnifiedKvCache::from_derived(off, None, pool_bytes, 0)
            .expect("the off run plans");
        let on =
            crate::UnifiedKvCache::from_derived(on, None, pool_bytes, 0).expect("the on run plans");
        let (off, on) = (off.arena_layout(), on.arena_layout());
        assert_eq!(on.huge_bytes, off.huge_bytes, "the leaf never pushes H up");
        let emb = on.leaves.last().expect("the embedding leaf's range");
        assert!(
            (10_240..=128 * 10_240).contains(&emb.stride),
            "a page holds whole rows, at most the 128-row page"
        );
        assert_eq!(emb.len % emb.stride, 0, "whole pages");
        let ratio = on.huge_bytes / emb.stride;
        assert_eq!(emb.len, u64::from(on.huge_pages) * ratio * emb.stride);
    }

    /// 10,752-byte rows do not tile the embedding stride, so the leaf keeps
    /// whole rows short of it. No graph reads that leaf, so the plan still
    /// does not pad, and a MEF without `page_stride_honored` boots with the
    /// switch on as with it off.
    #[test]
    fn an_embedding_leaf_short_of_its_stride_does_not_make_the_plan_pad() {
        let model = engine_core::ModelParams {
            hidden_size: 5_376,
            ..window_hybrid_model()
        };
        let derived = |image_embeddings| {
            let derived = derive(&DeriveInput {
                model: &model,
                ctx: LeafDeclCtx {
                    n_devices: 1,
                    draft_groups: 0,
                    scratch: engine_core::SpecScratch::None,
                    image_embeddings,
                },
                max_seq_len: 512,
                max_batch_size: 4,
                prefix_caching: true,
            })
            .expect("derives");
            crate::UnifiedKvCache::from_derived(derived, None, 1 << 40, 0).expect("plans")
        };
        let (off, on) = (derived(false), derived(true));
        let emb = on.arena_layout().leaves.last().copied().expect("the leaf");
        assert_ne!(
            emb.stride % 10_752,
            0,
            "the leaf keeps whole rows short of its stride"
        );
        assert!(!off.pads());
        assert!(
            !on.pads(),
            "the embedding leaf's stride is not graph padding"
        );
    }

    /// The flag a registry group declares reaches the pool's leaf and the
    /// plan the boot runs.
    #[test]
    fn a_sparse_offload_group_reaches_the_plan_leaf() {
        let mut model = engine_core::test_models::windowed_full_hybrid();
        // Leaf 0 is the sliding window, leaf 1 the full latent cache.
        model.kv_cache_configs[1].storage = KvStorage::Full {
            caching: PageCaching::Shared,
            sparse_offload: true,
            dcp: Dcp::Off,
        };
        let derived = derive(&DeriveInput {
            model: &model,
            ctx: LeafDeclCtx::plain(4),
            max_seq_len: 512,
            max_batch_size: 4,
            prefix_caching: true,
        })
        .expect("derives");
        assert!(matches!(
            derived.decls[1].shape,
            LeafShape::Full {
                sparse_offload: true,
                ..
            }
        ));
        assert!(!derived.spec.leaves[0].class.sparse_offload());
        assert!(derived.spec.leaves[1].class.sparse_offload());
        let plan = crate::pool::geometry::plan_with_bounds(
            &derived.spec,
            8 << 30,
            None,
            &SearchBounds::default(),
        )
        .expect("plans");
        assert!(plan.leaves[1].class.sparse_offload());
        assert!(!plan.leaves[0].class.sparse_offload());
    }

    #[test]
    fn interning_returns_one_pointer_per_name() {
        let a = intern("g0.full");
        let b = intern("g0.full");
        assert!(std::ptr::eq(a, b));
    }
}
