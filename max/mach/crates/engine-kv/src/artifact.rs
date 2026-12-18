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
//! `KvSpec` derivation from a pipeline artifact's KV layout alone, as MAX's
//! KV manager reads its KV params: every leaf the layout records becomes a
//! pool leaf of the bytes it records, laid out as its cache's record lays it
//! out, and the cache feeds a graph the inputs MAX's KV manager would
//! ([`KvInput`]). The pool holds every kind of cache alike; only the attention
//! dispatch reads an attention cache's heads beyond that.

use std::{
    collections::HashSet,
    num::{NonZeroU32, NonZeroUsize},
    sync::{Mutex, OnceLock},
};

use engine_core::{
    Dcp, Dtype, KVCacheConfig, KvAttn, KvError, KvQuant, KvStorage, LeafDeclKind, LeafId,
    PageCaching,
    config::{DispatchMetadataSchema, PartitionPolicy},
    pipeline_artifact::{
        CacheDispatch, ContextParallel, FixedKv, KVCache, KVCacheLayout, KVCacheQuantization,
        KVPoolGroup, KVPoolLeaf, MHAKVCache, MLAKVCache, RecurrentStateCache, RegionCheckpoint,
        SparseKvForm,
    },
};
use smallvec::SmallVec;

use crate::{
    attn_dispatch::{AttnDispatchDesc, KernelDispatch},
    dispatch::{AttentionGeometry, Drafts},
    pool::{
        geometry::{DECLARED_PADDING_FRACTION, SearchBounds},
        spec::{
            Caching, CoupleId, InForwardCheckpoint, KvSpec, LeafBinding, LeafClass, LeafKind,
            LeafRole, LeafSpec, RowTable, ScratchInit,
        },
    },
};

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
    /// The graph inputs the cache feeds, in the order MAX's KV manager hands
    /// them over.
    pub inputs: Vec<KvInput>,
    /// Where each of [`Self::inputs`] comes from.
    pub input_sources: Vec<InputSource>,
    pub n_devices: usize,
    /// DP replicas, each with its own pool (identical plans).
    pub replicas: usize,
    /// The planner's search bounds; the default plans the exact LCM.
    pub bounds: SearchBounds,
}

/// The interned `'static` copy of a leaf name: one allocation per distinct
/// name for the life of the process (a pipeline coordinator names the leaves
/// it read from the stages' capacity files the same way a layout names its
/// own).
#[must_use]
pub fn intern_name(s: &str) -> &'static str {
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
pub(crate) fn decl_role(r: LeafRole) -> engine_core::LeafRole {
    match r {
        LeafRole::Target => engine_core::LeafRole::Target,
        LeafRole::Draft => engine_core::LeafRole::Draft,
    }
}

/// What the pool is sized for besides its layout.
#[derive(Debug, Clone, Copy)]
pub struct LayoutBounds {
    pub n_devices: usize,
    /// The attention replicas the devices form, each with its own pool and
    /// an equal share of the devices.
    pub data_parallel_degree: usize,
    pub max_seq_len: usize,
    /// Rows across every replica.
    pub max_batch_size: usize,
    pub prefix_caching: bool,
    /// The bytes of one row of the decoder's image embeddings, when the
    /// arena holds the vision tower's rows (`--enable-device-vision-cache`);
    /// `None` declares no embedding leaf.
    pub image_row_bytes: Option<usize>,
    /// The query rows a speculative draft forward reads per request, which a
    /// cache the draft reads resolves its second dispatch record for; 0
    /// without speculative decoding.
    pub draft_query_len: usize,
}

/// One graph input a cache laid out from an artifact's KV layout feeds, in
/// the order MAX's KV manager hands its inputs to a graph
/// (`KVCacheParams.get_symbolic_inputs`): cache by cache, device by device,
/// and each cache's inputs in the order of its `paged_kv`
/// (`KVCacheInputsPerDevice`) or `recurrent_state` record. A device reads its
/// own attention replica's rows. A quantized cache's scales are paged as a
/// group of their own, the group after its values'.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvInput {
    /// Attention group `group`'s blocks on `device`.
    Blocks { group: usize, device: usize },
    /// The step's cache lengths in attention group `group`.
    CacheLengths { group: usize, device: usize },
    /// The step's page table of attention group `group`.
    LookupTable { group: usize, device: usize },
    /// The step's longest prompt, on the host.
    MaxPromptLength { device: usize },
    /// The step's longest cache, on the host.
    MaxCacheLength { device: usize },
    /// Attention group `group`'s page stride, on the host.
    PageStride { group: usize, device: usize },
    /// Scales group `group`'s blocks on `device`.
    Scales { group: usize, device: usize },
    /// Scales group `group`'s page stride, on the host.
    ScalesPageStride { group: usize, device: usize },
    /// The step's page table of scales group `group`.
    ScalesLookupTable { group: usize, device: usize },
    /// The step's dispatch record of attention group `group`.
    DispatchMetadata { group: usize, device: usize },
    /// The step's dispatch record of attention group `group` resolved for a
    /// speculative draft forward's query width, which a cache the draft
    /// reads takes after its own.
    DraftDispatchMetadata { group: usize, device: usize },
    /// The split-K partitions of attention group `group`'s MLA decode, which
    /// its dispatch record also holds, on the host.
    MlaNumPartitions { group: usize, device: usize },
    /// [`Self::MlaNumPartitions`] of the draft's dispatch record.
    DraftMlaNumPartitions { group: usize, device: usize },
    /// The step's mixed-step split record, on the host, which every paged
    /// cache declares last.
    MixedStepSplit { group: usize, device: usize },
    /// Recurrent leaf `leaf`'s pool on `device`.
    Pool { leaf: LeafId, device: usize },
    /// The step's rows of `leaf`'s pool, one per layer and request.
    LiveRowIds { leaf: LeafId, device: usize },
    /// The rows of `leaf`'s pool a step's forward writes each request's state
    /// into at the offsets [`Self::CheckpointTokens`] names, `[layers, batch,
    /// checkpoint_slots]`. Only a leaf whose region's checkpoint is
    /// `written` takes it.
    CheckpointRowIds { leaf: LeafId, device: usize },
    /// The step's in-forward checkpoint offsets, `[batch, checkpoint_slots]`
    /// int32: tokens of each row's query before the checkpoint, -1 for none.
    /// A recurrent cache with a leaf that takes [`Self::CheckpointRowIds`]
    /// declares it once, after its leaves.
    CheckpointTokens { device: usize },
}

/// Where a [`KvInput`] comes from: its cache, named by its path in MAX's KV
/// tree as the graph's group for it is named below `kv`, and the region of a
/// recurrent state's cache its input reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputSource {
    pub cache: String,
    pub region: Option<usize>,
}

/// The pool spec over `layout`'s leaves, each laid out as its cache's record
/// lays it out on one of the replica's devices, the inputs the cache feeds a
/// graph, and the attention geometry of the layout's attention caches.
///
/// The layout's recurrent leaves are one couple, as MAX's recurrent group
/// keeps them. A paged leaf keeps the `stride_alignment` the layout records
/// and pads as MAX's pool pads it; a leaf read by rows is packed, its rows
/// addressed `id * rows + row`.
///
/// # Errors
/// [`KvError::Geometry`] when the layout records a cache the engine does not
/// lay out yet or a record that disagrees with its leaf, a sliding window
/// leaf records no window, or a size exceeds `u32`.
pub fn derive_layout(
    layout: &KVCacheLayout,
    bounds: &LayoutBounds,
) -> Result<(Derived, AttentionGeometry), KvError> {
    let replicas = bounds.data_parallel_degree.max(1);
    if bounds.n_devices == 0 || !bounds.n_devices.is_multiple_of(replicas) {
        return Err(refusal(&format!(
            "{} devices do not form {replicas} equal attention replicas",
            bounds.n_devices
        )));
    }
    // A replica's devices split its heads as MAX's tensor parallel degree.
    let devices = bounds.n_devices / replicas;
    let split = context_parallel(layout, devices)?;
    // A scheduler page covers one device page of every rank of a DCP group.
    let page_size = layout.page_size * split.map_or(1, |cp| cp.degree);
    let mut groups = Vec::new();
    // Every group of a cache resolves the cache's one dispatch.
    let mut dispatch = Vec::new();
    // An index cache changes how `groups` sizes the latent cache.
    let msa_layout = layout
        .caches
        .iter()
        .any(|cache| matches!(cache, KVCache::MsaIndex(_)));
    // Per cache, whether its leaves are replicated across TP, as its groups
    // answer it. A recurrent state is not.
    let mut replicated = Vec::with_capacity(layout.caches.len());
    for cache in &layout.caches {
        let Some(attention) = Attention::of(cache) else {
            replicated.push(false);
            continue;
        };
        attention.validate_mha_geometry(devices)?;
        let of_cache = attention.groups(layout.page_size, page_size, devices, msa_layout)?;
        replicated.push(
            of_cache
                .first()
                .is_some_and(|values| values.replicated_across_tp(devices)),
        );
        dispatch.extend(std::iter::repeat_n(
            attention.dispatch.map(AttnDispatchDesc::from),
            of_cache.len(),
        ));
        groups.extend(of_cache);
    }
    let views = views(layout, devices)?;
    let records: Vec<_> = (layout.caches.iter().zip(replicated))
        .flat_map(|(cache, replicated)| {
            cache
                .leaves()
                .iter()
                .map(move |record| (record, replicated))
        })
        .collect();
    let recurrent = records
        .iter()
        .filter(|(r, _)| r.group == KVPoolGroup::Recurrent)
        .count();
    let mut specs: SmallVec<[LeafSpec; 8]> = SmallVec::new();
    let mut leaves = Vec::with_capacity(views.len());
    for (index, ((record, replicated), view)) in records.into_iter().zip(&views).enumerate() {
        let couple =
            (record.group == KVPoolGroup::Recurrent && recurrent > 1).then_some(CoupleId(0));
        let (spec, device) = leaf(index, record, view, couple, replicated)?;
        specs.push(spec);
        leaves.push(device);
    }
    if let Some(row) = bounds.image_row_bytes {
        let (spec, device) = embedding_leaf(row, devices)?;
        specs.push(spec);
        leaves.push(device);
    }
    let (inputs, input_sources) = inputs(layout, bounds.n_devices)?;
    let derived = Derived {
        spec: KvSpec {
            page_size: narrow(page_size)?,
            leaves: specs,
            max_seq_len: narrow(bounds.max_seq_len)?,
            max_batch_size: narrow(bounds.max_batch_size)?,
            prefix_caching: bounds.prefix_caching,
            dp_degree: narrow(replicas)?,
        },
        leaves,
        inputs,
        input_sources,
        n_devices: bounds.n_devices,
        replicas,
        // MAX pads a leaf that records a stride alignment by at most a tenth
        // of its page (`jenga_block_pool._MAX_PADDING_FRACTION`), so the pool
        // plans at the strides MAX's own would.
        bounds: SearchBounds {
            max_padding_fraction: DECLARED_PADDING_FRACTION,
            ..SearchBounds::default()
        },
    };
    let attention = AttentionGeometry {
        groups,
        tp_degree: devices,
        drafts: drafts(layout, bounds.draft_query_len)?,
        kernel: KernelDispatch::new(dispatch),
    };
    Ok((derived, attention))
}

/// How `layout`'s attention caches split token positions across a DCP group
/// of a replica's `devices` devices, or `None` when none splits them. The
/// pool pages every cache alike, so every attention cache must split them
/// the same way.
fn context_parallel(
    layout: &KVCacheLayout,
    devices: usize,
) -> Result<Option<ContextParallel>, KvError> {
    let mut caches = layout.caches.iter().filter_map(Attention::of);
    let Some(first) = caches.next() else {
        return Ok(None);
    };
    if let Some(other) = caches.find(|cache| cache.context_parallel != first.context_parallel) {
        return Err(refusal(&format!(
            "its {} and {} caches split token positions differently ({:?} and {:?})",
            first.name, other.name, first.context_parallel, other.context_parallel
        )));
    }
    let split = first.context_parallel;
    if let Some(cp) = split
        && (cp.degree < 2 || !devices.is_multiple_of(cp.degree))
    {
        return Err(refusal(&format!(
            "its caches split token positions across {} ranks, which do not tile a \
             replica's {devices} devices",
            cp.degree
        )));
    }
    Ok(split)
}

/// The pool plan at exactly the block counts and lookup widths a graph's
/// layouts pin, whatever the budget offered.
///
/// # Errors
/// [`KvError::Geometry`] when the fixed counts disagree with the layout
/// or the context bound a width cannot hold.
#[allow(clippy::too_many_lines)] // one linear pass over the fixed counts
pub fn fixed_plan(
    derived: &Derived,
    bounds: &LayoutBounds,
    fixed: &FixedKv,
) -> Result<crate::pool::Plan, KvError> {
    let page = derived.spec.page_size;
    let widths: Vec<u32> = fixed
        .widths
        .values()
        .map(|&w| u32::try_from(w).map_err(|_| refusal("a fixed lookup width does not fit u32")))
        .collect::<Result<_, _>>()?;
    let width = widths
        .first()
        .copied()
        .ok_or_else(|| refusal("the graphs pin no lookup_table width"))?;
    if widths.iter().any(|&w| w != width) {
        return Err(refusal(
            "the graphs pin lookup tables of different widths, but the pool's leaves share one",
        ));
    }
    // A request reads its pages through `width` columns, so one longer
    // than `width * page_size` tokens cannot be served.
    let reach = u64::from(width) * u64::from(page);
    if u64::try_from(bounds.max_seq_len).expect("the context bound fits u64") > reach {
        return Err(refusal(&format!(
            "the fixed lookup width {width} holds {reach} tokens, past the context bound {}",
            bounds.max_seq_len
        )));
    }
    // The arena every leaf tiles is the fixed block count times the
    // values leaf's page bytes, and the counts must agree on one arena.
    let mut arena: Option<u64> = None;
    for (input, source) in derived.inputs.iter().zip(&derived.input_sources) {
        if let KvInput::Blocks { group, .. } = input
            && let Some(&blocks) = fixed.blocks.get(&source.cache)
        {
            let blocks = u64::try_from(blocks)
                .map_err(|_| refusal("a fixed kv_blocks count does not fit u64"))?;
            if blocks == 0 {
                return Err(refusal(&format!(
                    "the {} cache pins a zero kv_blocks count",
                    source.cache
                )));
            }
            let leaf = (derived.spec.leaves.iter().zip(&derived.leaves))
                .find(|(spec, _)| {
                    matches!(spec.class.binding(), LeafBinding::Paged { group_index } if u64::from(group_index) == u64::try_from(*group).expect("group fits u64"))
                })
                .map(|(_, device)| device)
                .ok_or_else(|| refusal("the graphs pin a cache the layout does not hold"))?;
            let bytes = blocks
                .checked_mul(leaf.page_bytes)
                .ok_or_else(|| refusal("a fixed pool overflows 64 bits"))?;
            if let Some(arena) = arena {
                if arena != bytes {
                    return Err(refusal(&format!(
                        "the {} cache's fixed counts tile a {}-byte pool, another tiles {}",
                        source.cache, arena, bytes
                    )));
                }
            } else {
                arena = Some(bytes);
            }
        }
    }
    let arena = arena.ok_or_else(|| refusal("the graphs pin no kv_blocks count"))?;
    let mut huge = 1u128;
    for leaf in &derived.leaves {
        huge = crate::pool::geometry::lcm(huge, u128::from(leaf.page_bytes));
    }
    let huge = u64::try_from(huge)
        .map_err(|_| refusal("the layout's page bytes have no common tiling"))?;
    if arena % huge != 0 {
        return Err(refusal(&format!(
            "the fixed counts tile a {arena}-byte pool, not a whole number of {huge}-byte \
             huge pages"
        )));
    }
    let m = arena / huge;
    let mut leaves = Vec::with_capacity(derived.leaves.len());
    let mut bytes = Vec::with_capacity(derived.leaves.len());
    let mut rec_bytes = 0;
    let mut full_bytes = 0;
    for (i, (spec, device)) in derived.spec.leaves.iter().zip(&derived.leaves).enumerate() {
        let ratio = huge / device.page_bytes;
        let blocks = m * ratio;
        if blocks >= 1 << 32 {
            return Err(refusal(&format!(
                "the {} leaf's fixed {blocks} block ids do not fit u32",
                spec.name
            )));
        }
        if let LeafBinding::RecurrentRows { layers, .. } = spec.class.binding() {
            let rows = blocks * u64::from(layers);
            if rows > u64::from(u32::MAX) {
                return Err(refusal(&format!(
                    "the {} leaf's fixed {rows} rows do not fit u32",
                    spec.name
                )));
            }
        }
        if spec.role == LeafRole::Target {
            match spec.class.kind() {
                LeafKind::Recurrent => rec_bytes += device.page_bytes,
                LeafKind::Full => full_bytes += device.page_bytes,
                _ => {}
            }
        }
        leaves.push(crate::pool::geometry::PlanLeaf {
            id: crate::pool::spec::LeafId(u16::try_from(i).expect("validated leaf count")),
            name: spec.name,
            class: spec.class,
            role: spec.role,
            scratch_init: spec.scratch_init,
            ratio: u32::try_from(ratio).map_err(|_| {
                refusal(&format!(
                    "the {} leaf's huge-page ratio overflows",
                    spec.name
                ))
            })?,
            replicated_across_tp: spec.replicated_across_tp,
        });
        bytes.push(crate::pool::geometry::LeafBytes {
            stride: device.page_bytes,
            data_bytes: device.page_bytes,
            row_bytes: spec.row_bytes,
            align_bytes: spec.align_bytes,
        });
    }
    let plan = crate::pool::geometry::Plan {
        page_size: page,
        leaves,
        huge_pages: u32::try_from(m)
            .map_err(|_| refusal("the fixed pool's huge-page count overflows u32"))?,
        max_seq_len: derived.spec.max_seq_len,
        max_batch_size: derived.spec.max_batch_size,
        prefix_caching: derived.spec.prefix_caching,
        dp_degree: derived.spec.dp_degree,
        rung_period_pages: crate::pool::geometry::rung_period(rec_bytes, full_bytes),
        lut_width: Some(width),
        layout: Some(crate::pool::geometry::Layout {
            huge_bytes: huge,
            leaves: bytes,
        }),
    };
    crate::pool::geometry::boot_checks(&plan, "the fixed plan")
        .map_err(|e| refusal(&e.to_string()))?;
    Ok(plan)
}

/// The drafts `layout`'s caches are sized for, or `None` for an export
/// without speculative decoding. MAX stamps every cache of a speculative
/// export with its drafts, and marks the caches a draft forward reads, which
/// take a second dispatch record at the draft's `draft_query_len`.
fn drafts(layout: &KVCacheLayout, draft_query_len: usize) -> Result<Option<Drafts>, KvError> {
    let mut drafts: Option<Drafts> = None;
    for cache in layout.caches.iter().filter_map(Attention::of) {
        if cache.num_draft_tokens == 0 {
            continue;
        }
        let num_draft_tokens = narrow(cache.num_draft_tokens)?;
        let read_by_draft = if cache.speculative_method.is_some() {
            // The graph declares this cache's draft records, which only a
            // step with a draft width stages.
            if draft_query_len == 0 {
                return Err(refusal(&format!(
                    "a draft reads its {} cache, but the export records no draft_query_len",
                    cache.name
                )));
            }
            narrow(draft_query_len)?
        } else {
            0
        };
        let merged = match drafts {
            None => Drafts {
                num_draft_tokens,
                draft_query_len: read_by_draft,
            },
            Some(seen) if seen.num_draft_tokens != num_draft_tokens => {
                return Err(refusal(&format!(
                    "its {} cache is sized for {num_draft_tokens} drafts, another cache for {}",
                    cache.name, seen.num_draft_tokens
                )));
            }
            Some(seen) => Drafts {
                draft_query_len: seen.draft_query_len.max(read_by_draft),
                ..seen
            },
        };
        drafts = Some(merged);
    }
    Ok(drafts)
}

/// The inputs the cache feeds a graph over `devices` devices, and where each
/// comes from.
fn inputs(
    layout: &KVCacheLayout,
    devices: usize,
) -> Result<(Vec<KvInput>, Vec<InputSource>), KvError> {
    let mut inputs = Vec::new();
    let mut sources = Vec::new();
    let (mut group, mut first_leaf) = (0, 0);
    for cache in &layout.caches {
        let source = |region| InputSource {
            cache: cache.name().to_owned(),
            region,
        };
        let leaves = first_leaf..first_leaf + cache.leaves().len();
        let scaled = Attention::of(cache).is_some_and(|cache| cache.quantization().is_some());
        let drafted = Attention::of(cache).is_some_and(|cache| cache.speculative_method.is_some());
        for device in 0..devices {
            match cache {
                KVCache::Mha(_) | KVCache::Msa(_) | KVCache::MsaIndex(_) | KVCache::Mla(_) => {
                    inputs.extend([
                        KvInput::Blocks { group, device },
                        KvInput::CacheLengths { group, device },
                        KvInput::LookupTable { group, device },
                        KvInput::MaxPromptLength { device },
                        KvInput::MaxCacheLength { device },
                        KvInput::PageStride { group, device },
                    ]);
                    if scaled {
                        let group = group + 1;
                        inputs.extend([
                            KvInput::Scales { group, device },
                            KvInput::ScalesPageStride { group, device },
                            KvInput::ScalesLookupTable { group, device },
                        ]);
                    }
                    inputs.push(KvInput::DispatchMetadata { group, device });
                    if drafted {
                        inputs.push(KvInput::DraftDispatchMetadata { group, device });
                    }
                    if matches!(cache, KVCache::Mla(_)) {
                        inputs.push(KvInput::MlaNumPartitions { group, device });
                        if drafted {
                            inputs.push(KvInput::DraftMlaNumPartitions { group, device });
                        }
                    }
                    inputs.push(KvInput::MixedStepSplit { group, device });
                    sources.resize(inputs.len(), source(None));
                }
                KVCache::Recurrent(state) => {
                    let mut checkpoints = false;
                    for (region, leaf) in leaves.clone().enumerate() {
                        let leaf = u16::try_from(leaf)
                            .map(LeafId)
                            .map_err(|_| KvError::Geometry(format!("leaf {leaf} exceeds u16")))?;
                        inputs.extend([
                            KvInput::Pool { leaf, device },
                            KvInput::LiveRowIds { leaf, device },
                        ]);
                        if state.regions.get(region).is_some_and(|r| {
                            matches!(r.checkpoint, RegionCheckpoint::Written { .. })
                        }) {
                            inputs.push(KvInput::CheckpointRowIds { leaf, device });
                            checkpoints = true;
                        }
                        sources.resize(inputs.len(), source(Some(region)));
                    }
                    if checkpoints {
                        inputs.push(KvInput::CheckpointTokens { device });
                        sources.resize(inputs.len(), source(None));
                    }
                }
            }
        }
        group += usize::from(Attention::of(cache).is_some()) + usize::from(scaled);
        first_leaf = leaves.end;
    }
    Ok((inputs, sources))
}

/// The tensor one pool leaf is read as on one device, and how a graph
/// addresses its pages.
struct View {
    dtype: Dtype,
    /// The tensor's shape past its leading page or row dimension.
    tail: Vec<usize>,
    addressing: Addressing,
}

/// How a graph addresses a leaf's pages.
#[derive(Clone, Copy)]
enum Addressing {
    /// Through group `group`'s lookup table: a page is one block.
    Pages { group: usize },
    /// Through row ids: a page is `rows` consecutive rows. `checkpoint` is
    /// what the leaf holds at a page boundary inside a forward.
    Rows {
        rows: usize,
        checkpoint: InForwardCheckpoint,
    },
}

/// Each leaf's view on one of `devices` devices, cache by cache, from the
/// caches' records alone: an attention page as MAX's `shape_per_block` lays
/// it out, and a recurrent state's page its region's layers of `row_shape`
/// rows.
fn views(layout: &KVCacheLayout, devices: usize) -> Result<Vec<View>, KvError> {
    let mut views = Vec::new();
    let mut group = 0;
    for cache in &layout.caches {
        if let Some(attention) = Attention::of(cache) {
            let attention = attention.views(devices, group)?;
            group += attention.len();
            views.extend(attention);
        } else if let KVCache::Recurrent(cache) = cache {
            views.extend(state_views(cache)?);
        }
    }
    Ok(views)
}

/// Whether `cache`'s decode sizes its own split-K and reads no host count,
/// so its record carries [`PartitionPolicy::SelfSized`] and keys on the
/// batch size alone: sparse MLA over an FP8 cache of any form but NVFP4,
/// which MAX dispatches to `attention.mla.graph.decode.paged.fp8.sparse`,
/// or over a BF16 cache of plain form. Each op sizes the split itself on AMD
/// and caps it by the top-k mask on SM100 (`_amd_sparse_decode_partitions`).
/// An indexer cache records its MLA cache's form and follows it. An export
/// older than `sparse_kv_form` keeps the host count.
fn sparse_decode_self_sized(cache: &MLAKVCache) -> bool {
    cache.sparse_indices_stride.is_some()
        && match cache.dtype.as_str() {
            "float8_e4m3fn" | "float8_e4m3fnuz" => matches!(
                cache.sparse_kv_form,
                Some(SparseKvForm::Plain | SparseKvForm::ScaledFp8)
            ),
            "bfloat16" => cache.sparse_kv_form == Some(SparseKvForm::Plain),
            _ => false,
        }
}

/// An attention cache's record, MHA's (`MiniMax` Sparse Attention's among
/// them) or MLA's, as MAX's `KVCacheParams` reads it to lay out its pages.
struct Attention<'a> {
    name: &'a str,
    dtype: &'a str,
    num_layers: usize,
    head_dim: usize,
    v_head_dim: Option<usize>,
    window_size: Option<usize>,
    slots_per_page: usize,
    scratch: bool,
    quant: Option<&'a KVCacheQuantization>,
    speculative_method: Option<&'a str>,
    num_draft_tokens: usize,
    leaves: &'a [KVPoolLeaf],
    heads: Heads,
    /// Whether the graphs take MAX's `MSAAttnKey` record for the cache: the
    /// batch size and the step's cache length, on the device.
    msa_attn_key: bool,
    context_parallel: Option<ContextParallel>,
    /// What the cache's decode dispatch reads. The boot refuses a cache
    /// without it.
    dispatch: Option<&'a CacheDispatch>,
}

/// How an attention cache's heads lie on a replica's devices.
#[derive(Clone, Copy)]
enum Heads {
    /// MHA's `n_kv_heads` across every device, each device holding one when
    /// there are fewer heads than devices and `replicated` allows it.
    Kv {
        n_kv_heads: usize,
        replicated: bool,
        num_q_heads: Option<usize>,
        mask_window: Option<usize>,
    },
    /// The `MiniMax` Sparse Attention indexer's one key head, which every
    /// device holds whole (MAX's `MSAIndexKVCacheParams`). `n_kv_heads` is
    /// the record's count, which must be that one head.
    IndexKey { n_kv_heads: usize },
    /// MLA's one latent row, which every device holds whole, and the query
    /// heads across every device that read it. `self_sized` when its decode
    /// sizes its own split-K ([`sparse_decode_self_sized`]).
    Latent {
        num_q_heads: usize,
        self_sized: bool,
    },
}

impl<'a> Attention<'a> {
    /// `cache`'s record, or `None` for a cache that is not paged attention.
    fn of(cache: &'a KVCache) -> Option<Self> {
        let kv = |cache: &MHAKVCache, num_q_heads, mask_window| Heads::Kv {
            num_q_heads,
            mask_window,
            n_kv_heads: cache.n_kv_heads,
            replicated: cache.allow_kv_head_replication,
        };
        Some(match cache {
            KVCache::Mha(cache) => Self::mha(
                cache,
                kv(cache, cache.num_q_heads, cache.attention_mask_window),
                false,
            ),
            KVCache::Msa(cache) => Self::mha(cache, kv(cache, None, None), true),
            KVCache::MsaIndex(cache) => Self::mha(
                cache,
                Heads::IndexKey {
                    n_kv_heads: cache.n_kv_heads,
                },
                true,
            ),
            KVCache::Mla(cache) => Self {
                name: &cache.name,
                dtype: &cache.dtype,
                num_layers: cache.num_layers,
                head_dim: cache.head_dim,
                v_head_dim: cache.v_head_dim,
                window_size: cache.window_size,
                slots_per_page: cache.slots_per_page,
                scratch: cache.scratch,
                quant: cache.kvcache_quant_config.as_ref(),
                speculative_method: cache.speculative_method.as_deref(),
                num_draft_tokens: cache.num_draft_tokens,
                leaves: &cache.leaves,
                heads: Heads::Latent {
                    num_q_heads: cache.num_q_heads,
                    self_sized: sparse_decode_self_sized(cache),
                },
                msa_attn_key: false,
                context_parallel: cache.context_parallel,
                dispatch: cache.dispatch.as_ref(),
            },
            KVCache::Recurrent(_) => return None,
        })
    }

    /// An MHA record's cache, whose heads lie as `heads`.
    fn mha(cache: &'a MHAKVCache, heads: Heads, msa_attn_key: bool) -> Self {
        Self {
            name: &cache.name,
            dtype: &cache.dtype,
            num_layers: cache.num_layers,
            head_dim: cache.head_dim,
            v_head_dim: cache.v_head_dim,
            window_size: cache.window_size,
            slots_per_page: cache.slots_per_page,
            scratch: cache.scratch,
            quant: cache.kvcache_quant_config.as_ref(),
            speculative_method: cache.speculative_method.as_deref(),
            num_draft_tokens: cache.num_draft_tokens,
            leaves: &cache.leaves,
            heads,
            msa_attn_key,
            context_parallel: cache.context_parallel,
            dispatch: cache.dispatch.as_ref(),
        }
    }

    /// MAX's `is_nvfp4_kv_cache`: `uint8` values of two E2M1 elements each,
    /// with E4M3 scales, which a leaf that reads the one-byte scale as a
    /// byte states as `uint8`: the byte is the format, not the spelling.
    fn nvfp4(&self) -> bool {
        self.dtype == "uint8"
            && (self.quant)
                .is_some_and(|q| matches!(q.scale_dtype.as_str(), "float8_e4m3fn" | "uint8"))
    }

    /// How the values are quantized, when MAX's `quantized_kv_cache` holds:
    /// packed NVFP4, or FP8 or int8 values with float32, E8M0 or float16
    /// scales. Any other config, such as Kimi K2.5's int8 scales, leaves the
    /// values unscaled.
    fn quantization(&self) -> Option<&'a KVCacheQuantization> {
        self.quant.filter(|quant| {
            self.nvfp4()
                || (matches!(self.dtype, "float8_e4m3fn" | "float8_e4m3fnuz" | "int8")
                    && matches!(
                        quant.scale_dtype.as_str(),
                        "float32" | "float8_e8m0fnu" | "float16"
                    ))
        })
    }

    /// MAX's `_fp8_tail_dim`: the trailing elements of a packed NVFP4 row
    /// that stay unscaled FP8 bytes.
    fn fp8_tail_dim(&self) -> usize {
        match self.quant {
            Some(quant) if self.nvfp4() => quant.fp8_tail_dim,
            _ => 0,
        }
    }

    /// MAX's `has_split_head_dims`: the width of a value head that one row
    /// holds after a key head of another width.
    fn split_v_head_dim(&self) -> Option<usize> {
        self.v_head_dim.filter(|&v| v != self.head_dim)
    }

    /// MAX's `kv_dim`: a key and a value plane, or one plane when a row holds
    /// both, the cache holds keys only, or it is MLA's latent.
    fn kv_dim(&self) -> usize {
        match self.heads {
            Heads::Kv { .. } if self.split_v_head_dim().is_none() => 2,
            Heads::Kv { .. } | Heads::IndexKey { .. } | Heads::Latent { .. } => 1,
        }
    }

    /// MAX's `n_kv_heads_per_device` on one of a replica's `devices`
    /// devices: MLA's one latent, the indexer's one key head, or MHA's heads
    /// split across the devices or replicated one to a device.
    fn n_kv_heads_per_device(&self, devices: usize) -> Result<usize, KvError> {
        match self.heads {
            Heads::Latent { .. } | Heads::IndexKey { .. } => Ok(1),
            Heads::Kv { n_kv_heads, .. } if n_kv_heads.is_multiple_of(devices) => {
                Ok((n_kv_heads / devices).max(1))
            }
            Heads::Kv {
                n_kv_heads,
                replicated: true,
                ..
            } if devices.is_multiple_of(n_kv_heads) => Ok(1),
            Heads::Kv { n_kv_heads, .. } => Err(refusal(&format!(
                "its {} cache has {n_kv_heads} heads, which do not divide {devices} devices, \
                 and does not replicate them",
                self.name
            ))),
        }
    }

    fn validate_mha_geometry(&self, devices: usize) -> Result<(), KvError> {
        let name = self.name;
        let (n_kv_heads, num_q_heads, mask_window) = match self.heads {
            Heads::Kv {
                n_kv_heads,
                num_q_heads,
                mask_window,
                ..
            } => (n_kv_heads, num_q_heads, mask_window),
            // A replicated leaf is stored as one device's shard and broadcast,
            // which is only every device's bytes when there is one head.
            Heads::IndexKey { n_kv_heads } if n_kv_heads != 1 => {
                return Err(refusal(&format!(
                    "its {name} index cache records {n_kv_heads} key heads, but every \
                     device holds one key head whole"
                )));
            }
            Heads::IndexKey { .. } | Heads::Latent { .. } => return Ok(()),
        };
        let Some(q_heads) = num_q_heads else {
            if mask_window.is_some() {
                return Err(refusal(&format!(
                    "its {name} cache has a mask window without query heads"
                )));
            }
            return Ok(());
        };
        if mask_window == Some(0) {
            return Err(refusal(&format!("its {name} cache has a zero mask window")));
        }
        // The capture key sizes the split by the mask window alone.
        if self.window_size.is_some() && mask_window.is_none() {
            return Err(refusal(&format!(
                "its {name} cache has query heads and a storage window but no mask window"
            )));
        }
        if n_kv_heads == 0 {
            return Err(refusal(&format!("its {name} cache has zero KV heads")));
        }
        if q_heads == 0 || !q_heads.is_multiple_of(devices) {
            return Err(refusal(&format!(
                "its {name} cache cannot shard {q_heads} query heads over {devices} devices"
            )));
        }
        let local_kv = self.n_kv_heads_per_device(devices)?;
        if !(q_heads / devices).is_multiple_of(local_kv) {
            return Err(refusal(&format!(
                "its {name} cache cannot group {q_heads} query heads over {devices} devices with {local_kv} local KV heads each"
            )));
        }
        Ok(())
    }

    /// MAX's `storage_head_dim`: a row's width in elements of its dtype, two
    /// packed NVFP4 elements a byte before its FP8 tail, or a split row's
    /// key and value.
    fn storage_head_dim(&self) -> usize {
        if self.nvfp4() {
            let tail = self.fp8_tail_dim();
            self.head_dim.saturating_sub(tail) / 2 + tail
        } else {
            self.head_dim + self.split_v_head_dim().unwrap_or(0)
        }
    }

    /// The scales of one row, the last dimension of MAX's
    /// `shape_per_scale_block`: one per `quantization_granularity` elements
    /// of the row before its FP8 tail, which has none.
    fn scales_per_row(&self, quant: &KVCacheQuantization) -> usize {
        (self.head_dim.saturating_sub(self.fp8_tail_dim())).div_ceil(quant.quantization_granularity)
    }

    /// The cache as the attention groups the KV manager pages over a
    /// replica's `devices` devices with `device_page`-row device pages that
    /// `page_size`-token scheduler pages cover: its values, then a quantized
    /// cache's scales, which share their layers, planes and heads.
    fn groups(
        &self,
        device_page: usize,
        page_size: usize,
        devices: usize,
        msa_layout: bool,
    ) -> Result<Vec<KVCacheConfig>, KvError> {
        let refuse = |why: &str| self.refuse(why);
        if self.slots_per_page == 0 || !device_page.is_multiple_of(self.slots_per_page) {
            return Err(refusal(&format!(
                "its {} cache holds {} slots a page, which do not divide its \
                 {device_page}-token pages",
                self.name, self.slots_per_page
            )));
        }
        let (dcp_size, dcp_interleave) = self
            .context_parallel
            .map_or((1, 1), |cp| (cp.degree, cp.interleave));
        // A rank's page holds its share of the positions one slot a token.
        if dcp_size > 1 && (self.scratch || self.slots_per_page != device_page) {
            return Err(refuse("splits positions it does not keep one slot a token"));
        }
        let quant = self.quantization();
        let fp4 = match quant.filter(|_| self.nvfp4()) {
            Some(quant) => KvQuant::Fp4 {
                block: NonZeroUsize::new(quant.quantization_granularity)
                    .ok_or_else(|| refuse("scales blocks of zero elements"))?,
                fp8_tail: self.fp8_tail_dim(),
                prefill_convert_top_k: None,
            },
            None => KvQuant::None,
        };
        let dcp = Dcp::new(dcp_size, dcp_interleave)
            .map_err(|e| refuse(&format!("cannot split its positions: {e}")))?;
        // This `PageCaching` is not the pool's mode: `leaf` derives that from
        // the record's `request_private` and `replayed_window`.
        let storage = match (self.window_size, dcp) {
            // A scratch cache's slots are the rows of its per-request ring.
            _ if self.scratch => KvStorage::Ring {
                rows: u32::try_from(self.slots_per_page)
                    .ok()
                    .and_then(NonZeroU32::new)
                    .ok_or_else(|| refuse("has ring rows that do not fit u32"))?,
            },
            (None, dcp) => KvStorage::Full {
                caching: PageCaching::Shared,
                sparse_offload: false,
                dcp,
            },
            (Some(tokens), Dcp::Off) => KvStorage::Window {
                tokens: NonZeroUsize::new(tokens)
                    .ok_or_else(|| refuse("has a zero-token window"))?,
                caching: PageCaching::Shared,
            },
            // A window does not address its rows by position.
            (Some(_), Dcp::On { .. }) => {
                return Err(refuse("cannot split the positions of its window"));
            }
        };
        let mut values = KVCacheConfig {
            num_layers: self.num_layers,
            num_kv_heads: 1,
            head_dim: self.storage_head_dim(),
            arity: self.kv_dim(),
            dtype: dtype_of(self.name, self.dtype)?,
            tokens_per_slot: NonZeroUsize::new(device_page / self.slots_per_page)
                .ok_or_else(|| refuse("holds no token a slot"))?,
            storage,
            quant: fp4,
            ..KVCacheConfig::default()
        };
        values
            .validate_for_page_size(page_size)
            .map_err(|e| refuse(&format!("cannot page its split positions: {e}")))?;
        self.apply_heads(&mut values, devices, msa_layout)?;
        if self.msa_attn_key {
            values.dispatch_metadata = DispatchMetadataSchema::device_batch_cache_length();
        }
        if dcp_size > 1 {
            // Refuses a split of positions on a group that does not address
            // its rows one slot per position.
            values
                .validate()
                .map_err(|e| refuse(&format!("cannot split its positions: {e}")))?;
        }
        let scales = match quant {
            Some(quant) => Some(KVCacheConfig {
                head_dim: self.scales_per_row(quant),
                dtype: dtype_of(self.name, &quant.scale_dtype)?,
                quant: KvQuant::Scales,
                ..values.clone()
            }),
            None => None,
        };
        Ok([values].into_iter().chain(scales).collect())
    }

    /// The head fields of `values` its head kind decides: an MHA record's
    /// query heads and window, an MSA index key's mark, or an MLA latent's
    /// dispatch record, which refuses a split its devices cannot serve.
    fn apply_heads(
        &self,
        values: &mut KVCacheConfig,
        devices: usize,
        msa_layout: bool,
    ) -> Result<(), KvError> {
        let refuse = |why: &str| self.refuse(why);
        match self.heads {
            Heads::Kv {
                n_kv_heads,
                num_q_heads,
                mask_window,
                ..
            } => {
                // `validate_mha_geometry` refused zero query heads or a zero
                // mask window.
                values.attn = KvAttn::Mha {
                    q_heads: num_q_heads.and_then(NonZeroUsize::new),
                    mask_window: mask_window.and_then(NonZeroUsize::new),
                };
                values.num_kv_heads = n_kv_heads;
                // MAX's `resolve_attn_key`: a split row's decode kernel
                // launches exactly the record's count, which MAX takes from
                // `mha_split_kv_decode_num_partitions`.
                if self.split_v_head_dim().is_some() {
                    values.dispatch_metadata.partition_policy = PartitionPolicy::Ladder512;
                }
            }
            Heads::IndexKey { .. } => values.attn = KvAttn::MsaIndex,
            Heads::Latent {
                num_q_heads,
                self_sized,
            } => {
                if !num_q_heads.is_multiple_of(devices) {
                    return Err(refuse(&format!(
                        "splits {num_q_heads} query heads unevenly over {devices} devices"
                    )));
                }
                values.attn = KvAttn::Mla {
                    q_heads: NonZeroUsize::new(num_q_heads)
                        .ok_or_else(|| refuse("has zero query heads"))?,
                };
                values.dispatch_metadata = DispatchMetadataSchema::mla();
                // An MSA layout's latent cache is attended by
                // `m3p.sparse_attention`, which sizes its own split whatever
                // the export's sparse fields say.
                if self_sized || msa_layout {
                    values.dispatch_metadata.partition_policy = PartitionPolicy::SelfSized;
                }
            }
        }
        Ok(())
    }

    /// The refusal a cache's own geometry errors share: its name and the
    /// fact the engine does not serve what it records.
    fn refuse(&self, why: &str) -> KvError {
        refusal(&format!(
            "its {} cache {why}, which the engine does not serve",
            self.name
        ))
    }

    /// The views of the cache's leaves on one of a replica's `devices`
    /// devices: its values as attention group `group`, MAX's
    /// `shape_per_block`, `[kv_dim, num_layers, slots_per_page,
    /// n_kv_heads_per_device, storage_head_dim]`, then a quantized cache's
    /// scales as group `group + 1`, MAX's `shape_per_scale_block`.
    fn views(&self, devices: usize, group: usize) -> Result<Vec<View>, KvError> {
        let quant = self.quantization();
        let (values, scales) = page_leaves(
            self.name,
            self.window_size,
            self.scratch,
            self.leaves,
            quant.is_some(),
        )?;
        let tail = vec![
            self.kv_dim(),
            self.num_layers,
            self.slots_per_page,
            self.n_kv_heads_per_device(devices)?,
            self.storage_head_dim(),
        ];
        let mut views = vec![page_view(
            self.name,
            self.dtype,
            values,
            tail.clone(),
            group,
        )?];
        if let (Some(quant), Some(scales)) = (quant, scales) {
            let mut tail = tail;
            tail[4] = self.scales_per_row(quant);
            views.push(page_view(
                self.name,
                &quant.scale_dtype,
                scales,
                tail,
                group + 1,
            )?);
        }
        Ok(views)
    }
}

/// The dtype MAX names `dtype`, which cache `name` stores its values in.
fn dtype_of(name: &str, dtype: &str) -> Result<Dtype, KvError> {
    Dtype::from_max_name(dtype).ok_or_else(|| {
        refusal(&format!(
            "its {name} cache stores {dtype}, which the engine does not serve"
        ))
    })
}

/// Cache `name`'s pool leaves as its one `full`, `sliding_window` or
/// `scratch` page leaf and, when `quantized`, the leaf of its scales, which
/// MAX names after it (`_scales_leaf_id`).
fn page_leaves<'a>(
    name: &str,
    window_size: Option<usize>,
    scratch: bool,
    leaves: &'a [KVPoolLeaf],
    quantized: bool,
) -> Result<(&'a KVPoolLeaf, Option<&'a KVPoolLeaf>), KvError> {
    let group = match window_size {
        _ if scratch => KVPoolGroup::Scratch,
        Some(_) => KVPoolGroup::SlidingWindow,
        None => KVPoolGroup::Full,
    };
    let in_group = |leaf: &KVPoolLeaf| leaf.group == group && leaf.window_size == window_size;
    match leaves {
        [values] if !quantized && in_group(values) => Ok((values, None)),
        [values, scales]
            if quantized
                && in_group(values)
                && in_group(scales)
                && scales.leaf_id == format!("{}/scales", values.leaf_id) =>
        {
            Ok((values, Some(scales)))
        }
        _ => Err(refusal(&format!(
            "its {name} cache records pool leaves other than its {group:?} pages{}",
            if quantized { " and their scales" } else { "" }
        ))),
    }
}

/// The view of cache `name`'s page `leaf` as `dtype` pages of `tail`, as
/// group `group`, checked against the bytes the leaf records.
fn page_view(
    name: &str,
    dtype: &str,
    leaf: &KVPoolLeaf,
    tail: Vec<usize>,
    group: usize,
) -> Result<View, KvError> {
    let dtype = dtype_of(name, dtype)?;
    let bytes = tail.iter().product::<usize>() * dtype.size_bytes();
    if bytes != leaf.bytes_per_page {
        return Err(refusal(&format!(
            "its {name} cache lays a page out in {bytes} bytes on a device, but its {} leaf \
             records {}",
            leaf.leaf_id, leaf.bytes_per_page
        )));
    }
    Ok(View {
        dtype,
        tail,
        addressing: Addressing::Pages { group },
    })
}

/// Each of `cache`'s leaves' views: its region's `row_shape` rows,
/// `num_layers` a page.
fn state_views(cache: &RecurrentStateCache) -> Result<Vec<View>, KvError> {
    if cache.regions.len() != cache.leaves.len()
        || (cache.regions.iter())
            .zip(&cache.leaves)
            .any(|(region, leaf)| region.leaf_id != leaf.leaf_id)
    {
        return Err(refusal(&format!(
            "its {} cache's regions are not its pool leaves, in order",
            cache.name
        )));
    }
    let written = (cache.regions.iter())
        .any(|region| matches!(region.checkpoint, RegionCheckpoint::Written { .. }));
    if written != (cache.checkpoint_slots > 0) {
        return Err(refusal(&format!(
            "its {} cache declares {} checkpoint slots, but {} region is written",
            cache.name,
            cache.checkpoint_slots,
            if written { "a" } else { "no" }
        )));
    }
    (cache.regions.iter())
        .zip(&cache.leaves)
        .map(|(region, leaf)| {
            let refuse = |why: String| refusal(&format!("its {} leaf {why}", leaf.leaf_id));
            let dtype = Dtype::from_max_name(&region.dtype).ok_or_else(|| {
                refuse(format!(
                    "stores {}, which the engine does not serve",
                    region.dtype
                ))
            })?;
            let group = if region.scratch {
                KVPoolGroup::Scratch
            } else {
                KVPoolGroup::Recurrent
            };
            if leaf.group != group {
                return Err(refuse(format!(
                    "is in the {:?} group, but its region is {group:?}",
                    leaf.group
                )));
            }
            if region.scratch && region.checkpoint != RegionCheckpoint::None {
                return Err(refuse(
                    "is scratch, which is never published, but declares a checkpoint".into(),
                ));
            }
            let checkpoint = match region.checkpoint {
                RegionCheckpoint::None => InForwardCheckpoint::None,
                RegionCheckpoint::EmptyAtPageBoundary => InForwardCheckpoint::EmptyAtPageBoundary,
                RegionCheckpoint::Written { granularity } => InForwardCheckpoint::Written {
                    granularity: narrow(granularity)?,
                    slots: cache.checkpoint_slots,
                },
            };
            let bytes =
                region.num_layers * region.row_shape.iter().product::<usize>() * dtype.size_bytes();
            if bytes != leaf.bytes_per_page {
                return Err(refuse(format!(
                    "records {}-byte pages, but its region lays one out in {bytes}",
                    leaf.bytes_per_page
                )));
            }
            Ok(View {
                dtype,
                tail: region.row_shape.clone(),
                addressing: Addressing::Rows {
                    rows: region.num_layers,
                    checkpoint,
                },
            })
        })
        .collect()
}

/// Refuses a page policy `record`'s group cannot keep: only a sliding window
/// can be request-private or replayed (not both), and only a full-attention
/// leaf keeps every page a host mirror can hold.
fn check_page_policy(record: &KVPoolLeaf) -> Result<(), KvError> {
    if (record.request_private || record.replayed_window)
        && record.group != KVPoolGroup::SlidingWindow
    {
        return Err(refusal(&format!(
            "the {} leaf is request-private or replayed, but only a sliding window can be either",
            record.leaf_id
        )));
    }
    if record.request_private && record.replayed_window {
        return Err(refusal(&format!(
            "the {} leaf is both request-private and a replayed window",
            record.leaf_id
        )));
    }
    if record.sparse_offload && record.group != KVPoolGroup::Full {
        return Err(refusal(&format!(
            "the {} leaf offloads to a host mirror, but only a full-attention leaf can",
            record.leaf_id
        )));
    }
    Ok(())
}

/// Pool leaf `index`: `record` viewed as `view`.
fn leaf(
    index: usize,
    record: &KVPoolLeaf,
    view: &View,
    couple: Option<CoupleId>,
    replicated: bool,
) -> Result<(LeafSpec, LeafDevice), KvError> {
    let elem = view.dtype.size_bytes();
    check_page_policy(record)?;
    // A window MAX records as request-private rebuilds on a hit, so it is
    // outside the prefix cache and every tier; a replayed one keeps only its
    // prompt-end and generation-end windows and no tier holds it. Every other
    // paged leaf shares its pages through prefix caching.
    let caching = if record.request_private {
        Caching::Private
    } else if record.replayed_window {
        Caching::Replayed
    } else {
        Caching::Shared
    };
    let (row, rows_per_page, class) = match view.addressing {
        Addressing::Pages { group } => {
            // A paged view is `[planes, layers, slots, heads, head_dim]`, and a
            // page is addressed by its rows of one slot's heads.
            let &[.., heads, head_dim] = view.tail.as_slice() else {
                return Err(refusal(&format!(
                    "the {} leaf is viewed as {:?}, not paged blocks",
                    record.leaf_id, view.tail
                )));
            };
            let group_index = narrow(group)?;
            let class = match record.group {
                KVPoolGroup::Full => LeafClass::Full {
                    group_index,
                    caching,
                    sparse_offload: record.sparse_offload,
                },
                KVPoolGroup::SlidingWindow => LeafClass::Window {
                    tokens: window(record)?,
                    group_index,
                    caching,
                },
                // A scratch cache read through its own LUT (V4.1's
                // compressor state) carries state, as a row scratch does.
                KVPoolGroup::Scratch => LeafClass::PagedScratch { group_index },
                KVPoolGroup::Recurrent => {
                    return Err(refusal(&format!(
                        "the {} leaf is a {:?} leaf viewed as paged blocks",
                        record.leaf_id, record.group
                    )));
                }
            };
            (bytes(heads * head_dim * elem), 1, class)
        }
        Addressing::Rows { rows, checkpoint } => {
            let layers = narrow(rows)?;
            let rows = Some(RowTable {
                pool: narrow(index)?,
                layers,
            });
            let class = match record.group {
                KVPoolGroup::Recurrent => LeafClass::Recurrent {
                    rows,
                    couple,
                    checkpoint,
                },
                // A scratch cache is a compressor ring: per-request state a
                // decode resumes from.
                KVPoolGroup::Scratch => LeafClass::Scratch {
                    rows,
                    carries_state: true,
                },
                KVPoolGroup::Full | KVPoolGroup::SlidingWindow => {
                    return Err(refusal(&format!(
                        "the {} leaf is a {:?} leaf viewed as rows",
                        record.leaf_id, record.group
                    )));
                }
            };
            (
                bytes(view.tail.iter().product::<usize>() * elem),
                layers,
                class,
            )
        }
    };
    let data = bytes(record.bytes_per_page);
    let spec = LeafSpec {
        name: intern_name(&record.leaf_id),
        class,
        role: LeafRole::Target,
        scratch_init: ScratchInit::None,
        data_bytes: data,
        row_bytes: row,
        align_bytes: 16,
        stride_alignment: match view.addressing {
            Addressing::Pages { .. } => record.stride_alignment.map(bytes),
            Addressing::Rows { .. } => None,
        },
        replicated_across_tp: replicated,
    };
    let device = LeafDevice {
        dtype: view.dtype,
        tail: view
            .tail
            .iter()
            .map(|&d| i64::try_from(d).expect("dimension fits i64"))
            .collect(),
        rows_per_page,
        page_bytes: data,
    };
    Ok((spec, device))
}

/// The leaf that holds the vision tower's rows, `row` bytes each: a page's
/// rows are split across a replica's `devices`, so each device's cap is the
/// 128-row page over them. The leaf is keyed by content, not by request, so
/// it is never cacheable, and no graph reads it: its device side is the
/// page's raw bytes, which the binding cuts to the stride the planner gives
/// it.
fn embedding_leaf(row: usize, devices: usize) -> Result<(LeafSpec, LeafDevice), KvError> {
    let row = bytes(row);
    let data = 128u64.div_ceil(bytes(devices)) * row;
    let spec = LeafSpec {
        name: intern_name("img.embed"),
        class: LeafClass::Embedding,
        role: LeafRole::Target,
        scratch_init: ScratchInit::None,
        data_bytes: data,
        row_bytes: row,
        align_bytes: 16,
        stride_alignment: None,
        replicated_across_tp: false,
    };
    let device = LeafDevice {
        dtype: Dtype::Uint8,
        tail: vec![i64::try_from(data).map_err(|_| refusal("the embedding page exceeds i64"))?],
        rows_per_page: 1,
        page_bytes: data,
    };
    Ok((spec, device))
}

/// The tokens a sliding window `record` slides.
fn window(record: &KVPoolLeaf) -> Result<NonZeroU32, KvError> {
    let window = record.window_size.ok_or_else(|| {
        refusal(&format!(
            "the {} leaf slides a window it does not record",
            record.leaf_id
        ))
    })?;
    NonZeroU32::new(narrow(window)?).ok_or_else(|| {
        refusal(&format!(
            "the {} leaf slides a window of zero tokens",
            record.leaf_id
        ))
    })
}

fn refusal(why: &str) -> KvError {
    KvError::Geometry(format!("the artifact's KV layout: {why}"))
}

fn narrow(n: usize) -> Result<u32, KvError> {
    u32::try_from(n).map_err(|_| KvError::Geometry(format!("{n} exceeds u32")))
}

#[cfg(test)]
mod tests {
    use engine_core::{LeafGraph, pipeline_artifact::test_support::mha_cache};
    use serde_json::json;

    use super::*;
    use crate::UnifiedKvCache;

    /// A cache over an attention cache's pages and a recurrent cache's two
    /// leaves.
    fn hybrid() -> UnifiedKvCache {
        hybrid_with(&json!("none"), &json!("none"), 0).expect("cache")
    }

    /// [`hybrid`], its conv and recurrent regions declaring the checkpoints
    /// `conv` and `recurrent` and its cache `slots` checkpoint slots.
    fn hybrid_with(
        conv: &serde_json::Value,
        recurrent: &serde_json::Value,
        slots: u32,
    ) -> Result<UnifiedKvCache, KvError> {
        let region = |id: &str, row_shape: &[usize], dtype: &str, checkpoint| {
            json!({"leaf_id": id, "num_layers": 4, "row_shape": row_shape,
                "dtype": dtype, "scratch": false, "checkpoint": checkpoint})
        };
        let layout: KVCacheLayout = serde_json::from_value(json!({
            "page_size": 128,
            "caches": [mha_cache("attn", 2), {"kind": "recurrent", "name": "state",
                "checkpoint_slots": slots,
                "regions": [region("conv", &[8, 3], "bfloat16", conv),
                            region("recurrent", &[2, 4, 4], "float32", recurrent)],
                "leaves": [
                    {"leaf_id": "conv", "group": "recurrent", "window_size": null,
                     "bytes_per_page": 4 * 8 * 3 * 2, "stride_alignment": null},
                    {"leaf_id": "recurrent", "group": "recurrent", "window_size": null,
                     "bytes_per_page": 4 * 2 * 4 * 4 * 4, "stride_alignment": null}
                ]}]
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        UnifiedKvCache::from_layout(&layout, &bounds, 64 << 20, 148)
    }

    /// A full cache beside a 256-token window cache whose leaf sets each of
    /// the `cachings` record fields.
    fn windowed(cachings: &[&str]) -> Result<UnifiedKvCache, KvError> {
        let mut window = mha_cache("swa", 2);
        window["window_size"] = 256.into();
        window["attention_mask_window"] = 256.into();
        window["num_q_heads"] = 32.into();
        window["leaves"][0]["leaf_id"] = "swa.sliding_window_group(256)".into();
        window["leaves"][0]["group"] = "sliding_window".into();
        window["leaves"][0]["window_size"] = 256.into();
        for &field in cachings {
            window["leaves"][0][field] = true.into();
        }
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [mha_cache("attn", 2), window],
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        UnifiedKvCache::from_layout(&layout, &bounds, 64 << 20, 148)
    }

    /// A request-private window rebuilds its pages on a hit, so a hit replays
    /// the window below itself; a shared or replayed window replays nothing,
    /// and a window takes one mode.
    #[test]
    fn a_private_window_sets_the_prefix_replay_window() {
        let private = windowed(&["request_private"]).expect("cache");
        let flags: Vec<_> = (private.plan().leaves.iter())
            .map(|leaf| {
                (
                    leaf.name,
                    leaf.class.private_pages(),
                    leaf.class.cacheable(),
                )
            })
            .collect();
        assert_eq!(
            flags,
            [
                ("attn.full_group", false, true),
                ("swa.sliding_window_group(256)", true, false),
            ]
        );
        let fabric: Vec<_> = (private.fabric_layout().leaves.iter())
            .map(|leaf| leaf.cacheable)
            .collect();
        assert_eq!(fabric, [true, false], "a private window is no tier unit");
        assert_eq!(private.prefix_replay_window(), Some(256));
        assert_eq!(windowed(&[]).expect("cache").prefix_replay_window(), None);
        // A drafter's replayed window shares its pages, though no tier holds
        // them.
        let replayed = windowed(&["replayed_window"]).expect("cache");
        let window = &replayed.plan().leaves[1];
        assert!(window.class.cacheable() && !window.class.private_pages());
        assert!(!replayed.fabric_layout().leaves[1].cacheable);
        assert_eq!(replayed.prefix_replay_window(), None);
        let err = windowed(&["request_private", "replayed_window"])
            .err()
            .expect("one mode a window");
        assert!(
            err.to_string()
                .contains("both request-private and a replayed window")
        );
    }

    /// A request-private window never reaches a tier: a request saves only
    /// the shared leaf, and a tier hit restores only it, so the hit's window
    /// comes from fresh pages the replay below the hit writes, never from a
    /// page written for another request's suffix.
    #[test]
    fn a_request_private_window_never_reaches_a_tier() {
        use crate::pool::{
            Engine, EngineConfig,
            request::Release,
            spec::{LeafId, ReqId},
            testing::Sim,
        };

        let cache = windowed(&["request_private"]).expect("cache");
        let cfg = EngineConfig {
            record_events: true,
            ..EngineConfig::default()
        };
        let mut s = Sim::with_engine(Engine::new(cache.plan().clone(), cfg));
        s.attach_tier();
        let (shared, window) = (LeafId(0), LeafId(1));
        let tokens: Vec<u32> = (0..5 * 128 + 3).collect();
        s.admit(ReqId(1), &tokens, &[], 128).expect("admit");
        s.prefill(ReqId(1), 128).expect("prefill");
        let saves = s.saves_in_flight();
        assert!(!saves.is_empty());
        assert!(saves.iter().all(|save| save.leaf == shared), "{saves:?}");
        s.finish_saves(true);
        s.release(ReqId(1), Release::Finish);
        s.drop_all_leases();
        s.finish_saves(true);
        assert!(s.tier.store.keys().all(|(leaf, _)| *leaf == shared));
        s.reset();

        let hit = s.admit(ReqId(2), &tokens, &[], 128).expect("a tier hit");
        assert_eq!(hit.cached_tokens, 5 * 128);
        let load = hit.load.expect("the shared leaf restores");
        assert!(load.items.iter().all(|item| item.leaf == shared));
        // The replay starts one 256-token window below the 640-token hit:
        // pages 3 on are fresh, none of them a landing page.
        let pages = &s.eng.request(ReqId(2)).expect("admitted").slots[window.index()].pages;
        assert!(pages[3..6].iter().all(|page| !page.is_null()));
        s.finish_loads(true);
        s.check().expect("invariants");
    }

    /// Only a sliding window can be request-private or replayed.
    #[test]
    fn a_full_leaf_that_is_private_or_replayed_is_refused() {
        for field in ["request_private", "replayed_window"] {
            let mut full = mha_cache("attn", 2);
            full["leaves"][0][field] = true.into();
            let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
                "page_size": 128,
                "caches": [full],
            }))
            .expect("layout");
            let bounds = LayoutBounds {
                n_devices: 1,
                data_parallel_degree: 1,
                max_seq_len: 1024,
                max_batch_size: 4,
                prefix_caching: true,
                image_row_bytes: None,
                draft_query_len: 0,
            };
            let err = UnifiedKvCache::from_layout(&layout, &bounds, 64 << 20, 148)
                .err()
                .expect("a private or replayed full leaf");
            assert!(
                err.to_string().contains("only a sliding window"),
                "{field}: {err}"
            );
        }
    }

    /// A leaf MAX marks for the host mirror is the plan's one sparse leaf.
    #[test]
    fn a_sparse_offload_leaf_reaches_the_plan() {
        let mut sparse = mha_cache("latent", 2);
        sparse["leaves"][0]["sparse_offload"] = true.into();
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [mha_cache("attn", 2), sparse],
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let cache = UnifiedKvCache::from_layout(&layout, &bounds, 64 << 20, 148).expect("cache");
        let flags: Vec<_> = (cache.plan().leaves.iter())
            .map(|leaf| (leaf.name, leaf.class.sparse_offload()))
            .collect();
        assert_eq!(
            flags,
            [("attn.full_group", false), ("latent.full_group", true)]
        );
    }

    /// Only a full-attention leaf keeps every page a mirror can hold.
    #[test]
    fn a_sparse_offload_window_is_refused() {
        let mut window = mha_cache("swa", 2);
        window["window_size"] = 256.into();
        window["attention_mask_window"] = 256.into();
        window["num_q_heads"] = 32.into();
        window["leaves"][0]["leaf_id"] = "swa.sliding_window_group(256)".into();
        window["leaves"][0]["group"] = "sliding_window".into();
        window["leaves"][0]["window_size"] = 256.into();
        window["leaves"][0]["sparse_offload"] = true.into();
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [window],
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let err = UnifiedKvCache::from_layout(&layout, &bounds, 64 << 20, 148)
            .err()
            .expect("a sparse window");
        assert!(
            err.to_string().contains("only a full-attention leaf"),
            "{err}"
        );
    }

    /// Each leaf is laid out by its own cache's record.
    #[test]
    fn every_leaf_of_a_layout_is_a_pool_leaf_its_record_lays_out() {
        let cache = hybrid();
        let leaves: Vec<_> = (cache.derived().spec.leaves.iter())
            .map(|leaf| {
                (
                    leaf.name,
                    leaf.class.kind(),
                    leaf.row_bytes,
                    leaf.class.couple(),
                )
            })
            .collect();
        assert_eq!(
            leaves,
            [
                ("attn.full_group", LeafKind::Full, 8 * 128 * 2, None),
                ("conv", LeafKind::Recurrent, 8 * 3 * 2, Some(CoupleId(0))),
                (
                    "recurrent",
                    LeafKind::Recurrent,
                    2 * 4 * 4 * 4,
                    Some(CoupleId(0))
                ),
            ]
        );
        let views: Vec<_> = (cache.leaf_bindings().iter())
            .map(|binding| (binding.graph, binding.dtype, binding.shape[1..].to_vec()))
            .collect();
        assert_eq!(
            views,
            [
                (
                    LeafGraph::Paged { group_index: 0 },
                    engine_core::Dtype::Bfloat16,
                    vec![2, 2, 128, 8, 128]
                ),
                (
                    LeafGraph::Rows { layers: 4 },
                    engine_core::Dtype::Bfloat16,
                    vec![8, 3]
                ),
                (
                    LeafGraph::Rows { layers: 4 },
                    engine_core::Dtype::Float32,
                    vec![2, 4, 4]
                ),
            ]
        );
        let attention = cache.attention().expect("attention");
        assert_eq!(attention.tp_degree, 1);
        assert_eq!(
            (
                attention.groups[0].num_kv_heads,
                attention.groups[0].head_dim
            ),
            (8, 128)
        );
    }

    /// The cache feeds a graph's KV inputs as MAX's KV manager orders them:
    /// the attention cache's `paged_kv` record, its mixed-step split last,
    /// then each recurrent leaf's pool and row ids.
    #[test]
    fn a_layout_cache_feeds_its_inputs_in_max_order() {
        let (group, device) = (0, 0);
        let (conv, recurrent) = (LeafId(1), LeafId(2));
        assert_eq!(
            hybrid().inputs(),
            [
                KvInput::Blocks { group, device },
                KvInput::CacheLengths { group, device },
                KvInput::LookupTable { group, device },
                KvInput::MaxPromptLength { device },
                KvInput::MaxCacheLength { device },
                KvInput::PageStride { group, device },
                KvInput::DispatchMetadata { group, device },
                KvInput::MixedStepSplit { group, device },
                KvInput::Pool { leaf: conv, device },
                KvInput::LiveRowIds { leaf: conv, device },
                KvInput::Pool {
                    leaf: recurrent,
                    device
                },
                KvInput::LiveRowIds {
                    leaf: recurrent,
                    device
                },
            ]
        );
    }

    /// A region that takes in-forward checkpoints adds its checkpoint rows
    /// after its live rows, and the cache adds the offsets once, after every
    /// leaf: the flatten order of MAX's recurrent inputs.
    #[test]
    fn checkpoint_inputs_follow_each_leaf_and_the_offsets_follow_the_leaves() {
        let device = 0;
        let (conv, recurrent) = (LeafId(1), LeafId(2));
        let written = json!({"written": {"granularity": 32}});
        let cache = hybrid_with(&written, &written, 2).expect("cache");
        let inputs = cache.inputs();
        assert_eq!(
            inputs[8..],
            [
                KvInput::Pool { leaf: conv, device },
                KvInput::LiveRowIds { leaf: conv, device },
                KvInput::CheckpointRowIds { leaf: conv, device },
                KvInput::Pool {
                    leaf: recurrent,
                    device
                },
                KvInput::LiveRowIds {
                    leaf: recurrent,
                    device
                },
                KvInput::CheckpointRowIds {
                    leaf: recurrent,
                    device
                },
                KvInput::CheckpointTokens { device },
            ]
        );
        assert_eq!(cache.plan().checkpoint_slots(), 2);
    }

    /// Boot refuses a checkpoint declaration the pool could not publish from:
    /// slots that disagree with the regions, a group that writes one leaf's
    /// state but has nothing to publish for another, or a granularity a page
    /// boundary does not land on.
    #[test]
    fn boot_refuses_checkpoints_it_cannot_publish() {
        let refusal =
            |conv: &serde_json::Value, recurrent: &serde_json::Value, slots| match hybrid_with(
                conv, recurrent, slots,
            ) {
                Ok(_) => panic!("{conv} {recurrent} {slots} booted"),
                Err(e) => e.to_string(),
            };
        let (none, empty) = (json!("none"), json!("empty_at_page_boundary"));
        let written = |g: u32| json!({"written": {"granularity": g}});
        let why = refusal(&written(32), &written(32), 0);
        assert!(
            why.contains("declares 0 checkpoint slots, but a region"),
            "{why}"
        );
        let why = refusal(&none, &none, 2);
        assert!(
            why.contains("declares 2 checkpoint slots, but no region"),
            "{why}"
        );
        let why = refusal(&written(32), &none, 2);
        assert!(why.contains("both have and lack"), "{why}");
        // 48-token chunks do not land on a 128-token page boundary.
        let why = refusal(&written(48), &written(48), 2);
        assert!(why.contains("does not divide a 128-token page"), "{why}");
        // A leaf empty at a page boundary sits beside a written one, and
        // granularities may differ while each divides the page.
        let cache = hybrid_with(&written(1), &empty, 2).expect("cache");
        assert_eq!(cache.plan().checkpoint_slots(), 2);
        hybrid_with(&written(1), &written(64), 1).expect("cache");
        assert!(
            serde_json::from_value::<RegionCheckpoint>(json!("sometimes")).is_err(),
            "an unknown checkpoint"
        );
    }

    /// A cache with fewer heads than devices holds one on each device, as
    /// MAX's `n_kv_heads_per_device` lays them out, when its record replicates
    /// them.
    #[test]
    fn fewer_heads_than_devices_are_replicated_one_to_a_device() {
        let layout = |replicate: bool| -> KVCacheLayout {
            let mut cache = mha_cache("attn", 2);
            cache["n_kv_heads"] = 2.into();
            cache["allow_kv_head_replication"] = replicate.into();
            cache["leaves"][0]["bytes_per_page"] = (2 * 2 * 128 * 128 * 2).into();
            serde_json::from_value(serde_json::json!({"page_size": 128, "caches": [cache]}))
                .expect("layout")
        };
        let replicated = views(&layout(true), 4).expect("views");
        assert_eq!(replicated[0].tail, [2, 2, 128, 1, 128]);
        assert!(views(&layout(false), 4).is_err());
    }

    /// A split cache's row holds its 192-wide key then its 128-wide value in
    /// one plane, and its decode dispatch takes the split kernel's partition
    /// ladder, as MAX's `has_split_head_dims` routes it.
    #[test]
    fn a_split_cache_packs_key_and_value_in_one_row_on_the_split_ladder() {
        let mut cache = mha_cache("attn", 2);
        cache["n_kv_heads"] = 4.into();
        cache["head_dim"] = 192.into();
        cache["v_head_dim"] = 128.into();
        cache["leaves"][0]["bytes_per_page"] = (2 * 128 * 2 * 320 * 2).into();
        let layout: KVCacheLayout =
            serde_json::from_value(serde_json::json!({"page_size": 128, "caches": [cache]}))
                .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 2,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 8,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let (derived, attention) = derive_layout(&layout, &bounds).expect("derived");
        assert_eq!(derived.leaves[0].tail, [1, 2, 128, 2, 320]);
        let group = &attention.groups[0];
        assert_eq!((group.arity, group.head_dim), (1, 320));
        assert_eq!(
            group.dispatch_metadata.partition_policy,
            PartitionPolicy::Ladder512
        );
    }

    /// A scratch cache (a compressor ring) is per-request state a decode
    /// resumes from, so disaggregated serving hands it from prefill to
    /// decode, and it is never prefix-cached.
    #[test]
    fn a_scratch_cache_carries_state_and_is_not_cached() {
        let mut cache = mha_cache("ring", 2);
        cache["scratch"] = true.into();
        cache["leaves"][0]["group"] = "scratch".into();
        let slots_per_page =
            u32::try_from(cache["slots_per_page"].as_u64().expect("slots per page"))
                .expect("slots per page fit u32");
        let layout: KVCacheLayout =
            serde_json::from_value(serde_json::json!({"page_size": 128, "caches": [cache]}))
                .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 8,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let (derived, attention) = derive_layout(&layout, &bounds).expect("derived");
        let leaf = &derived.spec.leaves[0];
        assert!(
            leaf.class.carries_state() && !leaf.class.cacheable(),
            "{leaf:?}"
        );
        assert_eq!(attention.groups[0].ring_rows(), Some(slots_per_page));
    }

    /// A recurrent cache's scratch region, as DeepSeek-V4.1 records its
    /// lookback history, is a scratch leaf that carries state: a P/D hand-off
    /// sends its row (`FabricLeaf::handoff_row`), and no prefix hit keys on it.
    #[test]
    fn a_scratch_state_region_carries_state_and_is_not_cached() {
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [mha_cache("attn", 2), {"kind": "recurrent", "name": "lookback_history",
                "checkpoint_slots": 0, "regions": [{"leaf_id": "lookback_history", "num_layers": 1, "row_shape": [16],
                             "dtype": "int64", "scratch": true, "checkpoint": "none"}],
                "leaves": [{"leaf_id": "lookback_history", "group": "scratch",
                            "window_size": null, "bytes_per_page": 16 * 8,
                            "stride_alignment": null}]}]
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 8,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let (derived, _) = derive_layout(&layout, &bounds).expect("derived");
        let leaf = (derived.spec.leaves.iter())
            .find(|leaf| leaf.name == "lookback_history")
            .expect("the history leaf");
        assert_eq!(leaf.class.kind(), LeafKind::Scratch);
        assert!(
            leaf.class.carries_state() && !leaf.class.cacheable(),
            "{leaf:?}"
        );
    }

    /// A cache a draft forward reads declares draft records that only a
    /// step with a draft width stages, so an export that records none is
    /// refused rather than served with records nothing writes.
    #[test]
    fn a_draft_read_cache_without_a_draft_width_is_refused() {
        let mut cache = mha_cache("attn", 4);
        cache["speculative_method"] = "dspark".into();
        cache["num_draft_tokens"] = 7.into();
        let layout: KVCacheLayout =
            serde_json::from_value(serde_json::json!({"page_size": 128, "caches": [cache]}))
                .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 8,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let err = derive_layout(&layout, &bounds).expect_err("must refuse");
        assert!(err.to_string().contains("no draft_query_len"), "{err}");
    }

    /// A block drafter's export reserves its block on both caches and records
    /// the draft's window; no cache is draft-read, so each takes one dispatch.
    #[test]
    fn a_dspine_export_lays_out_as_the_engine_reads_it() {
        // The golden lives with the Python export test that regenerates it
        // (the OSS tree has no `max/mach/`); read it the way the fixture tests
        // outside this crate do.
        let text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/tests/integration/architectures/dspine_modulev3/testdata/",
            "dspine_tiny_tp1_kv_layout.json"
        ))
        .expect("the dspine layout fixture");
        let layout: KVCacheLayout =
            serde_json::from_str(&text).expect("the export's own layout parses");
        let attention_cache = |name: &str| {
            layout
                .caches
                .iter()
                .find_map(|cache| match cache {
                    KVCache::Mha(mha) if mha.name == name => Some(mha),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("the export records an MHA {name} cache"))
        };
        let draft = attention_cache("draft");
        let target = attention_cache("target.attn");
        assert_eq!(
            (draft.num_draft_tokens, target.num_draft_tokens),
            (16, 16),
            "both caches reserve the block the drafter writes"
        );
        assert_eq!(draft.speculative_method, None);
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 128,
            max_batch_size: 2,
            prefix_caching: true,
            image_row_bytes: None,
            // The engine config's draft query width, one less than the block.
            draft_query_len: draft.num_draft_tokens - 1,
        };
        let (derived, geometry) = derive_layout(&layout, &bounds).expect("derived");
        assert_eq!(
            geometry.drafts,
            Some(Drafts {
                num_draft_tokens: 16,
                draft_query_len: 0,
            })
        );
        let dtype = Dtype::from_max_name(&draft.dtype).expect("the export's dtype");
        let leaf = |name: &str| {
            derived
                .spec
                .leaves
                .iter()
                .zip(&derived.leaves)
                .find(|(spec, _)| spec.name == name)
                .map_or_else(
                    || panic!("the layout has a {name} leaf"),
                    |(spec, device)| (spec.class.kind(), device.dtype),
                )
        };
        let window = draft.window_size.expect("the draft's window");
        assert_eq!(
            leaf(&draft.leaves[0].leaf_id),
            (
                LeafKind::Window {
                    tokens: window.try_into().expect("fits u32"),
                },
                dtype,
            )
        );
        assert_eq!(leaf(&target.leaves[0].leaf_id), (LeafKind::Full, dtype));

        // The pairing resolves fp32 state pools, so the record holds twice the
        // bf16 geometry the engine must not be handed.
        let state = layout
            .caches
            .iter()
            .find_map(|cache| match cache {
                KVCache::Recurrent(state) if state.name == "target.state" => Some(state),
                _ => None,
            })
            .expect("the export records the target's state cache");
        let region = |leaf_id: &str| {
            state
                .regions
                .iter()
                .find(|region| region.leaf_id == leaf_id)
                .unwrap_or_else(|| panic!("the state cache has a {leaf_id} region"))
        };
        let state_leaf = |leaf_id: &str| {
            state
                .leaves
                .iter()
                .find(|leaf| leaf.leaf_id == leaf_id)
                .unwrap_or_else(|| panic!("the state cache has a {leaf_id} leaf"))
        };
        for region_leaf in [
            "linear_attn/conv",
            "linear_attn/recurrent",
            "linear_attn/ring",
        ] {
            assert_eq!(region(region_leaf).dtype, "float32");
            assert_eq!(leaf(region_leaf).1, Dtype::Float32);
        }
        assert_eq!(state_leaf("linear_attn/conv").bytes_per_page, 9_216);
        assert_eq!(state_leaf("linear_attn/recurrent").bytes_per_page, 131_072);
    }

    /// `MiniMax` Sparse Attention's cache splits its heads as MHA's does, its
    /// indexer's one key head lies whole on every device, and both take MAX's
    /// `MSAAttnKey` record on the device, then the draft forward's, as
    /// MiniMax-M3.1's speculative export records them.
    #[test]
    fn msa_and_its_indexer_lay_out_as_max_records_them() {
        let msa = |name: &str, kind: &str, n_kv_heads: usize, bytes_per_page: usize| {
            let mut cache = mha_cache(name, 60);
            cache["kind"] = kind.into();
            cache["n_kv_heads"] = n_kv_heads.into();
            cache["allow_kv_head_replication"] = true.into();
            cache["speculative_method"] = "dspark".into();
            cache["num_draft_tokens"] = 7.into();
            cache["leaves"][0]["bytes_per_page"] = bytes_per_page.into();
            cache
        };
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [
                msa("sparse", "msa", 4, 2 * 60 * 128 * 2 * 128 * 2),
                msa("sparse_indexer", "msa_index", 1, 60 * 128 * 128 * 2),
            ]
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 2,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 8,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 7,
        };
        let (derived, attention) = derive_layout(&layout, &bounds).expect("derived");
        assert_eq!(derived.leaves[0].tail, [2, 60, 128, 2, 128]);
        assert_eq!(derived.leaves[1].tail, [1, 60, 128, 1, 128]);
        let record = DispatchMetadataSchema::device_batch_cache_length();
        let groups: Vec<_> = (attention.groups.iter())
            .map(|group| (group.num_kv_heads, group.arity, &group.dispatch_metadata))
            .collect();
        assert_eq!(groups, [(4, 2, &record), (1, 1, &record)]);
        assert_eq!(
            attention.drafts,
            Some(Drafts {
                num_draft_tokens: 7,
                draft_query_len: 7
            })
        );
        let inputs = |group, device| {
            [
                KvInput::Blocks { group, device },
                KvInput::CacheLengths { group, device },
                KvInput::LookupTable { group, device },
                KvInput::MaxPromptLength { device },
                KvInput::MaxCacheLength { device },
                KvInput::PageStride { group, device },
                KvInput::DispatchMetadata { group, device },
                KvInput::DraftDispatchMetadata { group, device },
                KvInput::MixedStepSplit { group, device },
            ]
        };
        assert_eq!(
            derived.inputs,
            [(0, 0), (0, 1), (1, 0), (1, 1)]
                .into_iter()
                .flat_map(|(group, device)| inputs(group, device))
                .collect::<Vec<_>>()
        );
    }

    /// An MLA cache over two replicas of two devices: each device holds the
    /// whole latent, the replica's two devices split its query heads, and
    /// every device's record carries the MLA partition count before its
    /// mixed-step split.
    #[test]
    fn an_mla_cache_lays_out_one_latent_per_device_of_each_replica() {
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [{"kind": "mla", "name": "", "dtype": "bfloat16", "num_layers": 3,
                "num_q_heads": 64, "head_dim": 576, "v_head_dim": null, "window_size": null,
                "slots_per_page": 128, "sparse_indices_stride": null,
                "stride_alignment": null, "scratch": false, "kvcache_quant_config": null,
                "speculative_method": null, "num_draft_tokens": 0,
                "leaves": [{"leaf_id": "full_group", "group": "full", "window_size": null,
                    "bytes_per_page": 3 * 128 * 576 * 2, "stride_alignment": null}]}]
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 4,
            data_parallel_degree: 2,
            max_seq_len: 1024,
            max_batch_size: 8,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let (derived, attention) = derive_layout(&layout, &bounds).expect("derived");
        assert_eq!((derived.replicas, derived.spec.dp_degree), (2, 2));
        assert_eq!(derived.leaves[0].tail, [1, 3, 128, 1, 576]);
        assert_eq!(attention.tp_degree, 2);
        assert_eq!(attention.groups[0].q_heads_per_device(2), Some(32));
        let group = 0;
        let record = |device| {
            [
                KvInput::Blocks { group, device },
                KvInput::CacheLengths { group, device },
                KvInput::LookupTable { group, device },
                KvInput::MaxPromptLength { device },
                KvInput::MaxCacheLength { device },
                KvInput::PageStride { group, device },
                KvInput::DispatchMetadata { group, device },
                KvInput::MlaNumPartitions { group, device },
                KvInput::MixedStepSplit { group, device },
            ]
        };
        assert_eq!(derived.inputs, (0..4).flat_map(record).collect::<Vec<_>>());
    }

    /// An FP8 cache's scales are paged as the group after its latents', and
    /// their three inputs follow the latents' page stride, as GLM's indexer
    /// records them.
    #[test]
    fn a_quantized_mla_cache_pages_its_scales_as_a_group_of_their_own() {
        let leaf = |id: &str, bytes: usize| {
            serde_json::json!({"leaf_id": id, "group": "full", "window_size": null,
                "bytes_per_page": bytes, "stride_alignment": null})
        };
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [{"kind": "mla", "name": "indexer", "dtype": "float8_e4m3fn",
                "num_layers": 21, "num_q_heads": 64, "head_dim": 128, "v_head_dim": null,
                "window_size": null, "slots_per_page": 128, "sparse_indices_stride": 2048,
                "stride_alignment": null, "scratch": false,
                "kvcache_quant_config": {"scale_dtype": "float32",
                    "quantization_granularity": 128, "fp8_tail_dim": 0},
                "speculative_method": null, "num_draft_tokens": 0,
                "leaves": [leaf("indexer.full_group", 21 * 128 * 128),
                    leaf("indexer.full_group/scales", 21 * 128 * 4)]}]
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 8,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let (derived, attention) = derive_layout(&layout, &bounds).expect("derived");
        assert_eq!(derived.leaves[0].tail, [1, 21, 128, 1, 128]);
        assert_eq!(
            (derived.leaves[1].dtype, &derived.leaves[1].tail[..]),
            (Dtype::Float32, &[1, 21, 128, 1, 1][..])
        );
        assert!(
            attention.groups[0].quant != KvQuant::Scales
                && attention.groups[1].quant == KvQuant::Scales
        );
        assert_eq!(
            derived.spec.leaves[1].class.binding(),
            LeafBinding::Paged { group_index: 1 }
        );
        let (group, scales, device) = (0, 1, 0);
        assert_eq!(
            derived.inputs,
            [
                KvInput::Blocks { group, device },
                KvInput::CacheLengths { group, device },
                KvInput::LookupTable { group, device },
                KvInput::MaxPromptLength { device },
                KvInput::MaxCacheLength { device },
                KvInput::PageStride { group, device },
                KvInput::Scales {
                    group: scales,
                    device
                },
                KvInput::ScalesPageStride {
                    group: scales,
                    device
                },
                KvInput::ScalesLookupTable {
                    group: scales,
                    device
                },
                KvInput::DispatchMetadata { group, device },
                KvInput::MlaNumPartitions { group, device },
                KvInput::MixedStepSplit { group, device },
            ]
        );
    }

    /// A sparse MLA cache stored in FP8, or in BF16 of plain form, decodes at
    /// a split the kernel sizes itself, so its record keys on the batch size
    /// alone; its scales group follows. An NVFP4 form, dense MLA, or an export
    /// that records no form keeps the host count.
    #[test]
    fn a_sparse_fp8_or_bf16_mla_cache_sizes_its_own_split() {
        let derive = |dtype: &str, stride: Option<usize>, form: Option<&str>| {
            let bytes_per_element = if dtype == "bfloat16" { 2 } else { 1 };
            let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
                "page_size": 128,
                "caches": [{"kind": "mla", "name": "mla", "dtype": dtype,
                    "num_layers": 2, "num_q_heads": 64, "head_dim": 576, "v_head_dim": null,
                    "window_size": null, "slots_per_page": 128,
                    "sparse_indices_stride": stride, "sparse_kv_form": form,
                    "stride_alignment": null, "scratch": false,
                    "kvcache_quant_config": null,
                    "speculative_method": null, "num_draft_tokens": 0,
                    "leaves": [{"leaf_id": "mla.full_group", "group": "full",
                        "window_size": null, "bytes_per_page": 2 * 128 * 576 * bytes_per_element,
                        "stride_alignment": null}]}]
            }))
            .expect("layout");
            let bounds = LayoutBounds {
                n_devices: 1,
                data_parallel_degree: 1,
                max_seq_len: 1024,
                max_batch_size: 8,
                prefix_caching: true,
                image_row_bytes: None,
                draft_query_len: 0,
            };
            let (_, attention) = derive_layout(&layout, &bounds).expect("derived");
            attention.groups[0].dispatch_metadata.partition_policy
        };
        assert_eq!(
            derive("float8_e4m3fn", Some(2048), Some("plain")),
            PartitionPolicy::SelfSized
        );
        assert_eq!(
            derive("float8_e4m3fn", Some(2048), Some("scaled_fp8")),
            PartitionPolicy::SelfSized
        );
        assert_eq!(
            derive("bfloat16", Some(2048), Some("plain")),
            PartitionPolicy::SelfSized
        );
        for (dtype, stride, form) in [
            ("float8_e4m3fn", Some(2048), Some("nvfp4")),
            ("float8_e4m3fn", Some(2048), None),
            ("float8_e4m3fn", None, None),
            ("bfloat16", Some(2048), None),
            ("bfloat16", None, Some("plain")),
        ] {
            assert_eq!(
                derive(dtype, stride, form),
                PartitionPolicy::Legacy,
                "{dtype} {stride:?} {form:?}"
            );
        }
    }

    /// GLM's packed NVFP4 latent stores two E2M1 elements a byte before its
    /// 64 FP8 rope elements, a 320-byte row, with an E4M3 scale per 16 of
    /// the 512 packed elements.
    #[test]
    fn an_nvfp4_mla_cache_packs_its_latents_and_pages_their_scales() {
        let leaf = |id: &str, bytes: usize| {
            serde_json::json!({"leaf_id": id, "group": "full", "window_size": null,
                "bytes_per_page": bytes, "stride_alignment": null})
        };
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [{"kind": "mla", "name": "mla", "dtype": "uint8",
                "num_layers": 78, "num_q_heads": 64, "head_dim": 576, "v_head_dim": null,
                "window_size": null, "slots_per_page": 128, "sparse_indices_stride": 4096,
                "stride_alignment": null, "scratch": false,
                "kvcache_quant_config": {"scale_dtype": "float8_e4m3fn",
                    "quantization_granularity": 16, "fp8_tail_dim": 64},
                "speculative_method": null, "num_draft_tokens": 0,
                "leaves": [leaf("mla.full_group", 78 * 128 * 320),
                    leaf("mla.full_group/scales", 78 * 128 * 32)]}]
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 8,
            data_parallel_degree: 8,
            max_seq_len: 1024,
            max_batch_size: 64,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let (derived, attention) = derive_layout(&layout, &bounds).expect("derived");
        let views: Vec<_> = (derived.leaves.iter())
            .map(|leaf| (leaf.dtype, &leaf.tail[..]))
            .collect();
        assert_eq!(
            views,
            [
                (Dtype::Uint8, &[1, 78, 128, 1, 320][..]),
                (Dtype::Float8E4M3fn, &[1, 78, 128, 1, 32][..])
            ]
        );
        let [values, scales] = &attention.groups[..] else {
            panic!("a values and a scales group");
        };
        assert!(values.is_packed_fp4() && scales.quant == KvQuant::Scales);
        assert!(derived.inputs.contains(&KvInput::Scales {
            group: 1,
            device: 7
        }));
    }

    /// An index cache with a `uint8` scale dtype is read as the packed
    /// NVFP4 cache MAX's `is_nvfp4_kv_cache` expects: its values stay two
    /// elements a byte and its scales page beside them, rather than reading
    /// as leaves of an unquantized cache.
    #[test]
    fn a_uint8_scale_spells_the_nvfp4_index_cache_maxim_quantizes() {
        let leaf = |id: &str, bytes: usize| {
            serde_json::json!({"leaf_id": id, "group": "full", "window_size": null,
                "bytes_per_page": bytes, "stride_alignment": null})
        };
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [{"kind": "msa_index", "name": "index", "dtype": "uint8",
                "num_layers": 17, "n_kv_heads": 1, "head_dim": 128, "v_head_dim": null,
                "window_size": null, "slots_per_page": 32,
                "allow_kv_head_replication": false,
                "stride_alignment": null, "scratch": false,
                "kvcache_quant_config": {"scale_dtype": "uint8",
                    "quantization_granularity": 16, "fp8_tail_dim": 0},
                "speculative_method": null, "num_draft_tokens": 0,
                "leaves": [leaf("index.full_group", 17 * 32 * 64),
                    leaf("index.full_group/scales", 17 * 32 * 8)]}]
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 2,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 8,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let (derived, attention) = derive_layout(&layout, &bounds).expect("derived");
        let views: Vec<_> = (derived.leaves.iter())
            .map(|leaf| (leaf.dtype, &leaf.tail[..]))
            .collect();
        assert_eq!(
            views,
            [
                (Dtype::Uint8, &[1, 17, 32, 1, 64][..]),
                (Dtype::Uint8, &[1, 17, 32, 1, 8][..])
            ]
        );
        let [values, scales] = &attention.groups[..] else {
            panic!("a values and a scales group");
        };
        assert!(values.is_packed_fp4() && scales.quant == KvQuant::Scales);
    }

    /// An `mla` cache beside an `msa_index` cache, with neither sparse field
    /// set, is `SelfSized`.
    #[test]
    fn an_msa_layout_sizes_its_mla_cache_itself() {
        let leaf = |id: &str, bytes: usize| {
            serde_json::json!({"leaf_id": id, "group": "full", "window_size": null,
                "bytes_per_page": bytes, "stride_alignment": null})
        };
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [
                {"kind": "mla", "name": "main", "dtype": "float8_e4m3fn",
                    "num_layers": 17, "num_q_heads": 128, "head_dim": 576,
                    "v_head_dim": null, "window_size": null, "slots_per_page": 128,
                    "sparse_indices_stride": null, "sparse_kv_form": null,
                    "stride_alignment": null, "scratch": false,
                    "kvcache_quant_config": null, "speculative_method": null,
                    "num_draft_tokens": 0,
                    "leaves": [leaf("main.full_group", 17 * 128 * 576)]},
                {"kind": "msa_index", "name": "index", "dtype": "uint8",
                    "num_layers": 17, "n_kv_heads": 1, "head_dim": 128,
                    "v_head_dim": null, "window_size": null, "slots_per_page": 32,
                    "allow_kv_head_replication": false, "stride_alignment": null,
                    "scratch": false,
                    "kvcache_quant_config": {"scale_dtype": "uint8",
                        "quantization_granularity": 16, "fp8_tail_dim": 0},
                    "speculative_method": null, "num_draft_tokens": 0,
                    "leaves": [leaf("index.full_group", 17 * 32 * 64),
                        leaf("index.full_group/scales", 17 * 32 * 8)]}
            ]
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 8,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let (_, attention) = derive_layout(&layout, &bounds).expect("derived");
        let main = &attention.groups[0];
        assert_eq!(main.num_q_heads(), Some(128));
        assert_eq!(
            main.dispatch_metadata.partition_policy,
            PartitionPolicy::SelfSized
        );
        assert_eq!(
            crate::dispatch::num_partitions_for(main, 1, 148, 4, 4096, 1),
            1
        );
    }

    /// GLM-5.3 NVFP4's latent and indexer caches, each split by position
    /// across DCP groups of its `degree` ranks, one position each.
    fn dcp_layout(degree: Option<usize>, indexer_degree: Option<usize>) -> KVCacheLayout {
        let leaf = |id: &str, bytes: usize| {
            serde_json::json!({"leaf_id": id, "group": "full", "window_size": null,
                "bytes_per_page": bytes, "stride_alignment": null})
        };
        let split = |degree: Option<usize>| {
            degree.map(|degree| serde_json::json!({"degree": degree, "interleave": 1}))
        };
        serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [
                {"kind": "mla", "name": "mla", "dtype": "uint8", "num_layers": 78,
                    "num_q_heads": 64, "head_dim": 576, "v_head_dim": null,
                    "window_size": null, "slots_per_page": 128, "sparse_indices_stride": 4096,
                    "stride_alignment": null, "scratch": false,
                    "kvcache_quant_config": {"scale_dtype": "float8_e4m3fn",
                        "quantization_granularity": 16, "fp8_tail_dim": 64},
                    "speculative_method": null, "num_draft_tokens": 0,
                    "leaves": [leaf("mla.full_group", 78 * 128 * 320),
                        leaf("mla.full_group/scales", 78 * 128 * 32)],
                    "context_parallel": split(degree)},
                {"kind": "mla", "name": "indexer", "dtype": "float8_e4m3fn", "num_layers": 21,
                    "num_q_heads": 64, "head_dim": 128, "v_head_dim": null,
                    "window_size": null, "slots_per_page": 128, "sparse_indices_stride": 4096,
                    "stride_alignment": null, "scratch": false,
                    "kvcache_quant_config": {"scale_dtype": "float32",
                        "quantization_granularity": 128, "fp8_tail_dim": 0},
                    "speculative_method": null, "num_draft_tokens": 0,
                    "leaves": [leaf("indexer.full_group", 21 * 128 * 128),
                        leaf("indexer.full_group/scales", 21 * 128 * 4)],
                    "context_parallel": split(indexer_degree)},
            ]
        }))
        .expect("layout")
    }

    fn eight_devices() -> LayoutBounds {
        LayoutBounds {
            n_devices: 8,
            data_parallel_degree: 1,
            max_seq_len: 4096,
            max_batch_size: 64,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        }
    }

    /// DCP4 over eight devices: a scheduler page covers each of the group's
    /// four 128-row device pages, every group splits its positions four ways,
    /// and a device attends its group's 32 query heads.
    #[test]
    fn a_dcp_layout_shards_each_group_by_position() {
        let (derived, attention) =
            derive_layout(&dcp_layout(Some(4), Some(4)), &eight_devices()).expect("derived");
        assert_eq!(derived.spec.page_size, 512);
        assert_eq!(derived.leaves[0].tail, [1, 78, 128, 1, 320]);
        assert_eq!(attention.groups.len(), 4);
        for group in &attention.groups {
            assert_eq!((group.dcp().size(), group.dcp().interleave()), (4, 1));
            assert_eq!(group.slots_per_page(512), 128);
            assert_eq!(group.q_heads_per_device(8), Some(32));
        }
    }

    /// The pool pages every cache alike, so caches that split positions
    /// differently, or a split that does not tile a replica, are refused.
    #[test]
    fn a_dcp_layout_refuses_mixed_or_untiled_splits() {
        let refused = |layout: &KVCacheLayout, bounds: &LayoutBounds| {
            derive_layout(layout, bounds)
                .expect_err("must refuse")
                .to_string()
        };
        let err = refused(&dcp_layout(Some(4), None), &eight_devices());
        assert!(err.contains("split token positions differently"), "{err}");
        let err = refused(&dcp_layout(Some(3), Some(3)), &eight_devices());
        assert!(err.contains("do not tile"), "{err}");
    }

    /// Every device of a replica holds an MLA cache's pages whole, so its
    /// leaves are replicated across TP. One
    /// device, a DCP split (each rank its own positions) and MHA heads are
    /// not.
    #[test]
    fn an_mla_cache_is_replicated_across_a_replicas_devices() {
        let replicated = |layout: &KVCacheLayout, bounds: &LayoutBounds| -> Vec<bool> {
            let (derived, _) = derive_layout(layout, bounds).expect("derived");
            (derived.spec.leaves.iter())
                .map(|leaf| leaf.replicated_across_tp)
                .collect()
        };
        let one_device = LayoutBounds {
            data_parallel_degree: 8,
            ..eight_devices()
        };
        assert_eq!(
            replicated(&dcp_layout(None, None), &eight_devices()),
            [true; 4]
        );
        assert_eq!(replicated(&dcp_layout(None, None), &one_device), [false; 4]);
        assert_eq!(
            replicated(&dcp_layout(Some(4), Some(4)), &eight_devices()),
            [false; 4]
        );
        // One of the cache's eight KV heads on each of the eight devices.
        let mut cache = mha_cache("attn", 2);
        cache["leaves"][0]["bytes_per_page"] = (2 * 2 * 128 * 128 * 2).into();
        let mha: KVCacheLayout =
            serde_json::from_value(serde_json::json!({"page_size": 128, "caches": [cache]}))
                .expect("layout");
        assert_eq!(replicated(&mha, &eight_devices()), [false]);
    }

    /// MiniMax-M3.1's MSA cache and its indexer's key cache, NVFP4 values
    /// and scales each, over replicas of `devices` devices. Both turn
    /// `allow_kv_head_replication` off (M3's exports record it on), so the
    /// index cache's replication cannot come from it. `cp` splits both
    /// caches' positions across that many ranks.
    fn msa_layout(devices: usize, cp: Option<usize>) -> KVCacheLayout {
        let split = cp.map(|degree| serde_json::json!({"degree": degree, "interleave": 1}));
        let cache = |kind: &str, planes: usize, heads: usize, heads_per_device: usize| {
            let leaf = |id: String, row: usize| {
                serde_json::json!({"leaf_id": id, "group": "full", "window_size": null,
                    "bytes_per_page": planes * 2 * 128 * heads_per_device * row,
                    "stride_alignment": null})
            };
            serde_json::json!({"kind": kind, "name": kind, "dtype": "uint8",
                "num_layers": 2, "n_kv_heads": heads, "head_dim": 128, "v_head_dim": null,
                "window_size": null, "slots_per_page": 128,
                "allow_kv_head_replication": false, "stride_alignment": null,
                "scratch": false,
                "kvcache_quant_config": {"scale_dtype": "uint8",
                    "quantization_granularity": 16, "fp8_tail_dim": 0},
                "speculative_method": null, "num_draft_tokens": 0,
                "context_parallel": split.clone(),
                "leaves": [leaf(format!("{kind}.full_group"), 64),
                    leaf(format!("{kind}.full_group/scales"), 8)]})
        };
        serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [cache("msa", 2, 4, 4 / devices), cache("msa_index", 1, 1, 1)],
        }))
        .expect("layout")
    }

    /// MAX's `MSAIndexKVCacheParams` puts the indexer's one key head whole
    /// on every device of a replica, so the index cache's values and scales
    /// are replicated across TP, as MAX's dKV connector stores them. The MSA
    /// cache beside it splits its heads and is not. One device per replica
    /// and a DCP split (each rank its own positions) replicate nothing.
    #[test]
    fn an_msa_index_cache_is_replicated_across_a_replicas_devices() {
        let derived = |devices: usize, replicas: usize, cp: Option<usize>| {
            let bounds = LayoutBounds {
                n_devices: devices * replicas,
                data_parallel_degree: replicas,
                max_seq_len: 1024,
                max_batch_size: 8,
                prefix_caching: true,
                image_row_bytes: None,
                draft_query_len: 0,
            };
            derive_layout(&msa_layout(devices, cp), &bounds).expect("derived")
        };
        let replicated = |devices: usize, replicas: usize, cp: Option<usize>| -> Vec<bool> {
            let (derived, _) = derived(devices, replicas, cp);
            (derived.spec.leaves.iter())
                .map(|leaf| leaf.replicated_across_tp)
                .collect()
        };
        // EP8/DP2: two replicas of four devices.
        assert_eq!(replicated(4, 2, None), [false, false, true, true]);
        // EP8/DP8: one device a replica.
        assert_eq!(replicated(1, 8, None), [false; 4]);
        assert_eq!(replicated(4, 1, Some(4)), [false; 4]);
        // The index cache's groups carry the mark too, so a caller that reads
        // the groups' configs decides replication the same way.
        let (_, attention) = derived(4, 2, None);
        let marked: Vec<bool> = (attention.groups.iter())
            .map(|kv| kv.attn == engine_core::KvAttn::MsaIndex)
            .collect();
        assert_eq!(marked, [false, false, true, true]);
    }

    /// The index cache is replicated because every device holds its one key
    /// head whole, so a record of more heads is refused rather than stored as
    /// one device's shard and broadcast over the others.
    #[test]
    fn an_msa_index_cache_of_several_key_heads_is_refused() {
        let mut layout = msa_layout(4, None);
        let Some(KVCache::MsaIndex(index)) = layout.caches.get_mut(1) else {
            panic!("the layout's second cache is its index cache");
        };
        index.n_kv_heads = 2;
        let bounds = LayoutBounds {
            n_devices: 8,
            data_parallel_degree: 2,
            max_seq_len: 1024,
            max_batch_size: 8,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let err = derive_layout(&layout, &bounds)
            .expect_err("must refuse")
            .to_string();
        assert!(err.contains("records 2 key heads"), "{err}");
    }

    /// A quant config MAX does not scale with, Kimi K2.5's int8 one, leaves
    /// the cache one unscaled latent leaf, as MAX's `quantized_kv_cache` does.
    #[test]
    fn a_quant_config_max_does_not_scale_with_leaves_the_latents_unscaled() {
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [{"kind": "mla", "name": "", "dtype": "float8_e4m3fn",
                "num_layers": 61, "num_q_heads": 64, "head_dim": 576, "v_head_dim": null,
                "window_size": null, "slots_per_page": 128, "sparse_indices_stride": null,
                "stride_alignment": null, "scratch": false,
                "kvcache_quant_config": {"scale_dtype": "int8",
                    "quantization_granularity": 32, "fp8_tail_dim": 0},
                "speculative_method": null, "num_draft_tokens": 0,
                "leaves": [{"leaf_id": "full_group", "group": "full", "window_size": null,
                    "bytes_per_page": 61 * 128 * 576, "stride_alignment": null}]}]
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 8,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 8,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let (derived, attention) = derive_layout(&layout, &bounds).expect("derived");
        assert_eq!((derived.leaves.len(), attention.groups.len()), (1, 1));
        assert!(!(derived.inputs.iter()).any(|input| matches!(input, KvInput::Scales { .. })));
    }

    /// An image row width declares the embedding leaf after the layout's
    /// own: 128 rows a page over a replica's devices, keyed by content so
    /// never cached, and read by no graph. The planned cache answers its
    /// image layout, which a cache without the leaf does not.
    #[test]
    fn an_image_row_width_declares_the_embedding_leaf_after_the_layouts() {
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [mha_cache("attn", 2)]
        }))
        .expect("layout");
        let bounds = |image_row_bytes| LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: true,
            image_row_bytes,
            draft_query_len: 0,
        };
        let (derived, _) = derive_layout(&layout, &bounds(Some(10_240))).expect("derived");
        assert_eq!(
            derived.spec.leaves.len(),
            2,
            "the layout's leaf, then the embedding leaf"
        );
        let emb = derived.spec.leaves.last().expect("the embedding leaf");
        assert_eq!(emb.name, "img.embed");
        assert_eq!(emb.class.kind(), LeafKind::Embedding);
        assert_eq!(emb.row_bytes, 10_240);
        assert_eq!(emb.data_bytes, 128 * 10_240);
        assert!(!emb.class.cacheable());
        assert_eq!(emb.class.binding(), LeafBinding::Unbound);
        let dev = derived.leaves.last().expect("its device side");
        assert_eq!((dev.dtype, dev.page_bytes), (Dtype::Uint8, 128 * 10_240));
        let cache = UnifiedKvCache::from_layout(&layout, &bounds(Some(10_240)), 1 << 30, 148)
            .expect("cache");
        let image = cache.image_layout().expect("the leaf's layout");
        assert_eq!(image.devices, 1);
        assert_eq!(cache.leaf_bindings()[image.leaf.index()].name, "img.embed");
        let cache =
            UnifiedKvCache::from_layout(&layout, &bounds(None), 1 << 30, 148).expect("cache");
        assert_eq!(cache.image_layout(), None);

        // Two devices of a replica each hold half a page's rows.
        let (spec, dev) = embedding_leaf(10_240, 2).expect("the leaf");
        assert_eq!(
            (spec.data_bytes, dev.page_bytes),
            (64 * 10_240, 64 * 10_240)
        );
    }

    /// A one-cache MHA layout and the bounds its pool plans under.
    fn mha_layout() -> (KVCacheLayout, LayoutBounds) {
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [mha_cache("", 2)],
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        (layout, bounds)
    }

    /// The fixed counts of one cache holding `blocks` pages of `width`
    /// lookup columns.
    fn fixed(blocks: i64, width: i64) -> FixedKv {
        FixedKv {
            blocks: [("", blocks)]
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect(),
            widths: [("", width)]
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect(),
        }
    }

    /// A fixed plan holds exactly the declared block count and lookup
    /// width, whatever pool bytes the budget offered.
    #[test]
    fn a_fixed_plan_holds_exactly_the_declared_rows_and_width() {
        let (layout, bounds) = mha_layout();
        let (derived, _) = derive_layout(&layout, &bounds).expect("derived");
        let page = derived.leaves[0].page_bytes;
        let blocks: u64 = 33;
        let plan = fixed_plan(&derived, &bounds, &fixed(33, 24)).expect("plan");
        assert_eq!(plan.block_count(crate::pool::spec::LeafId(0)), blocks);
        assert_eq!(plan.pool_bytes(), Some(blocks * page));
        assert_eq!(plan.lut_width, Some(24));
        // The budgeted plan for the same layout ignores the pin.
        let budgeted =
            crate::pool::geometry::plan_with_bounds(&derived.spec, 64 << 20, None, &derived.bounds)
                .expect("budgeted plan");
        assert_ne!(budgeted.block_count(crate::pool::spec::LeafId(0)), blocks);
        assert_eq!(budgeted.lut_width, None);
    }

    /// A context bound past `width * page_size` tokens is refused.
    #[test]
    fn a_fixed_plan_refuses_a_context_bound_past_the_widths_reach() {
        let (layout, mut bounds) = mha_layout();
        bounds.max_seq_len = 4096;
        let (derived, _) = derive_layout(&layout, &bounds).expect("derived");
        // 24 columns of 128 tokens hold 3072, short of the 4096 bound.
        let err = fixed_plan(&derived, &bounds, &fixed(33, 24)).expect_err("must refuse");
        assert!(err.to_string().contains("past the context bound"), "{err}");
    }

    /// Two caches whose fixed counts tile different pools are refused.
    #[test]
    fn a_fixed_plan_refuses_counts_that_tile_different_pools() {
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [mha_cache("sliding_attention", 2), mha_cache("full_attention", 4)],
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let (derived, _) = derive_layout(&layout, &bounds).expect("derived");
        // The sliding cache's pages are half the full one's, so equal block
        // counts tile pools of different bytes.
        let sliding_page = derived.leaves[0].page_bytes;
        let full_page = derived.leaves[1].page_bytes;
        assert_eq!(full_page, 2 * sliding_page);
        let counts = FixedKv {
            blocks: [
                ("sliding_attention".to_owned(), 64),
                ("full_attention".to_owned(), 64),
            ]
            .into_iter()
            .collect(),
            widths: [
                ("sliding_attention".to_owned(), 24),
                ("full_attention".to_owned(), 24),
            ]
            .into_iter()
            .collect(),
        };
        let err = fixed_plan(&derived, &bounds, &counts).expect_err("must refuse");
        assert!(err.to_string().contains("another tiles"), "{err}");
    }

    /// Counts whose arena is not a whole number of huge pages are refused.
    #[test]
    fn a_fixed_plan_refuses_a_count_the_pages_do_not_tile() {
        // The conv state's pages carry a factor of three, so a block count
        // that is not a multiple of three leaves a fraction of a huge page.
        let region = |id: &str, row_shape: &[usize], dtype: &str| {
            serde_json::json!({"leaf_id": id, "num_layers": 4, "row_shape": row_shape,
                "dtype": dtype, "scratch": false, "checkpoint": "none"})
        };
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [mha_cache("", 2), {"kind": "recurrent", "name": "state",
                "checkpoint_slots": 0, "regions": [region("conv", &[8, 3], "bfloat16")],
                "leaves": [
                    {"leaf_id": "conv", "group": "recurrent", "window_size": null,
                     "bytes_per_page": 4 * 8 * 3 * 2, "stride_alignment": null}]}]
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let (derived, _) = derive_layout(&layout, &bounds).expect("derived");
        let err = fixed_plan(&derived, &bounds, &fixed(32, 24)).expect_err("must refuse");
        assert!(err.to_string().contains("huge pages"), "{err}");
    }

    /// MAX's static KV pages plan as MAX allocates them. The fixture holds a
    /// sliding and a full cache's export record, the block counts and lookup
    /// widths their graphs declare, and the pool bytes MAX's own manager
    /// allocates for them.
    #[test]
    fn a_fixed_plan_holds_the_static_pages_max_declares() {
        // The fixture lives with the Python test that regenerates it.
        let text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/tests/tests/kv_cache/testdata/static_kv_pages.json"
        ))
        .expect("the static KV pages fixture");
        let fixture: serde_json::Value = serde_json::from_str(&text).expect("the fixture parses");
        let layout: KVCacheLayout =
            serde_json::from_value(fixture["kv_cache"].clone()).expect("the export's layout");
        let by_cache = |key: &str| -> std::collections::BTreeMap<String, i64> {
            serde_json::from_value(fixture[key].clone()).expect("counts by cache")
        };
        let fixed = FixedKv {
            blocks: by_cache("kv_blocks"),
            widths: by_cache("lookup_table_width"),
        };
        let count = |key: &str| fixture[key].as_u64().expect("a count");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: usize::try_from(count("max_seq_len")).expect("fits usize"),
            max_batch_size: usize::try_from(count("max_batch_size")).expect("fits usize"),
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        // As the boot builds a fixed pool, short of allocating it.
        let pool = UnifiedKvCache::from_layout_fixed(&layout, &bounds, &fixed, 148).expect("pool");
        let plan = pool.plan();
        assert_eq!(plan.pool_bytes(), Some(count("pool_bytes")));
        let widths: Vec<_> = fixed.widths.values().copied().collect();
        assert_eq!(
            plan.lut_width.map(i64::from),
            widths.first().copied(),
            "one lookup width for every cache"
        );
        let mut seen = 0;
        for cache in &layout.caches {
            let KVCache::Mha(mha) = cache else {
                panic!("the fixture records MHA caches")
            };
            for leaf in &mha.leaves {
                let index = pool
                    .leaf_bindings()
                    .iter()
                    .position(|binding| binding.name == leaf.leaf_id)
                    .expect("the pool binds the leaf");
                let id = crate::pool::spec::LeafId(u16::try_from(index).expect("a leaf index"));
                assert_eq!(
                    plan.block_count(id),
                    u64::try_from(fixed.blocks[&mha.name]).expect("a count"),
                    "the {} leaf holds the pages its graph declares",
                    leaf.leaf_id
                );
                seen += 1;
            }
        }
        assert_eq!(seen, 2, "a sliding and a full leaf");
    }

    /// A layout whose graphs pin nothing keeps the budgeted plan.
    #[test]
    fn a_symbolic_layout_keeps_the_budgeted_plan() {
        let (layout, bounds) = mha_layout();
        let (derived, _) = derive_layout(&layout, &bounds).expect("derived");
        let budgeted =
            crate::pool::geometry::plan_with_bounds(&derived.spec, 64 << 20, None, &derived.bounds)
                .expect("budgeted plan");
        assert!(FixedKv::default().blocks.is_empty());
        assert_eq!(budgeted.lut_width, None);
    }

    /// A reserved stand-in reserves the reference arena and backs only its
    /// pinned huge pages; sizing it in place backs the sized pool
    /// under the same views, and refuses a pool the boot check rejects
    /// without touching the reservation.
    #[test]
    fn a_reserved_stand_in_grows_in_place_under_the_same_views() {
        const PAGE: u64 = 4096;
        let round = |bytes: u64| bytes.div_ceil(PAGE) * PAGE;
        let (layout, bounds) = mha_layout();
        let mut rt = engine_core::test_util::FakeBridge::new();
        rt.set_growable_page_bytes(&[PAGE]);
        let stand = UnifiedKvCache::growable_stand_in_from_layout(&layout, &bounds, 64 << 20, 148)
            .expect("stand-in");
        assert!(stand.is_growable() && stand.is_stand_in());
        stand.allocate(&mut rt).expect("reserved arena");
        let reference = stand.arena_layout().clone();
        let huge = reference.huge_bytes;
        let pinned = stand.plan().leaves.len() as u64 * huge;
        assert_eq!(reference.pool_bytes, pinned, "the pinned huge pages");
        assert!(reference.total_bytes > reference.pool_bytes);
        let root = rt.sentinel_id_of(stand.arena_tensor(0)).expect("fake root");
        assert_eq!(
            rt.reservations().get(&root).copied(),
            Some((round(reference.total_bytes), round(pinned)))
        );
        let view = rt
            .sentinel_id_of(stand.leaf_view(LeafId(0), 0))
            .expect("view");

        let min = stand.min_pool_bytes().expect("a stand-in");
        // SAFETY: nothing borrows the stand-in's arena or is in flight.
        let short = unsafe { stand.sized_in_place(&mut rt, pinned - huge, false) };
        assert!(short.is_err(), "a pool below one page per leaf is refused");
        assert!(stand.is_allocated() && rt.grows().is_empty());

        let pool = min + 2 * huge;
        // SAFETY: as above.
        let sized = unsafe { stand.sized_in_place(&mut rt, pool, false) }.expect("sized");
        assert!(!stand.is_allocated(), "the arena moved to the sized cache");
        assert!(sized.is_growable() && !sized.is_stand_in());
        assert_eq!(sized.plan().huge_pages, u32::try_from(pool / huge).unwrap());
        assert_eq!(sized.arena_layout().pool_bytes, pool);
        assert_eq!(sized.arena_layout().leaves, reference.leaves);
        assert_eq!(rt.sentinel_id_of(sized.arena_tensor(0)), Some(root));
        assert_eq!(rt.sentinel_id_of(sized.leaf_view(LeafId(0), 0)), Some(view));
        assert_eq!(rt.grows(), [(root, round(pool))]);
        // Fabrics and tiers move only the backed pool, never the reservation's
        // unbacked tail the views span.
        let fabric = sized.fabric_layout();
        assert_eq!(fabric.arena(0).len, usize::try_from(pool).unwrap());
        for (leaf, planned) in fabric.leaves.iter().zip(&sized.plan().leaves) {
            assert!(leaf.offset + leaf.len <= pool, "{leaf:?}");
            assert_eq!(leaf.blocks, sized.plan().block_count(planned.id));
        }
    }

    /// Sized below one maximum-length request, a layout stand-in cuts
    /// `max_seq_len` to whole pages the pool holds, at the uncut lookup-table
    /// width, where a cache planned strictly at that size is refused.
    #[test]
    fn a_layout_stand_in_sized_below_one_request_cuts_its_context() {
        let (layout, mut bounds) = mha_layout();
        bounds.max_seq_len = 1 << 16;
        let stand =
            UnifiedKvCache::stand_in_from_layout(&layout, &bounds, 1 << 30, 148).expect("stand-in");
        assert_eq!(
            stand.plan().max_seq_len,
            1 << 16,
            "the offer holds one request"
        );
        let huge = stand.plan().layout.as_ref().expect("bytes").huge_bytes;
        let short = stand.min_pool_bytes().expect("a stand-in") - huge;
        let sized = stand.sized_for(short).expect("cut, not refused");
        let plan = sized.plan();
        assert!(plan.max_seq_len < 1 << 16, "{}", plan.max_seq_len);
        assert_eq!(plan.max_seq_len % plan.page_size, 0);
        assert_eq!(sized.lut_width(), stand.lut_width());
        assert!(UnifiedKvCache::from_layout(&layout, &bounds, short, 148).is_err());
    }

    /// Only a reserved stand-in grows in place.
    #[test]
    fn a_plain_stand_in_is_not_sized_in_place() {
        let (layout, bounds) = mha_layout();
        let mut rt = engine_core::test_util::FakeBridge::new();
        let stand = UnifiedKvCache::stand_in_from_layout(&layout, &bounds, 64 << 20, 148)
            .expect("stand-in");
        stand.allocate(&mut rt).expect("arena");
        // SAFETY: nothing borrows the stand-in's arena or is in flight.
        let Err(err) = (unsafe { stand.sized_in_place(&mut rt, 16 << 20, false) }) else {
            panic!("a plain stand-in was sized in place");
        };
        assert!(err.to_string().contains("reserved"), "{err}");
        assert!(rt.reservations().is_empty());
    }

    /// A one-cache layout whose run keeps `image_row_bytes`-byte vision rows
    /// in the arena, planned for a terabyte.
    fn with_image_rows(image_row_bytes: Option<usize>) -> UnifiedKvCache {
        let layout: KVCacheLayout = serde_json::from_value(serde_json::json!({
            "page_size": 128,
            "caches": [mha_cache("attn", 2)]
        }))
        .expect("layout");
        let bounds = LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 512,
            max_batch_size: 4,
            prefix_caching: true,
            image_row_bytes,
            draft_query_len: 0,
        };
        UnifiedKvCache::from_layout(&layout, &bounds, 1 << 40, 148).expect("plans")
    }

    /// The embedding leaf takes its stride from the huge page the other
    /// leaves set -- at most 128 rows of 10,240 bytes -- and never pushes
    /// that page up: the plan is the off plan's, plus the leaf.
    #[test]
    fn the_embedding_leaf_takes_its_stride_and_leaves_the_huge_page_alone() {
        let (off, on) = (with_image_rows(None), with_image_rows(Some(10_240)));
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
    /// does not pad.
    #[test]
    fn an_embedding_leaf_short_of_its_stride_does_not_make_the_plan_pad() {
        let (off, on) = (with_image_rows(None), with_image_rows(Some(10_752)));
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

    #[test]
    fn interning_returns_one_pointer_per_name() {
        let a = intern_name("g0.full");
        let b = intern_name("g0.full");
        assert!(std::ptr::eq(a, b));
    }
}
