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
//! The KV cache tree a pipeline artifact records, as MAX's params tree lays it
//! out (`max/python/max/nn/kv_cache/cache_params.py`: `CacheLeafParamInterface`
//! and `MultiKVCacheParams`).
//!
//! Every leaf resolves its own attention dispatch key for a batch shape and
//! names the cache lengths worth probing at capture; [`KvTree`] composes them
//! into a [`MultiAttnKey`]. This module is the only place outside the
//! dispatch heuristics that tells one attention kind from another: the
//! executor keys, probes and stages through the tree alone.

use std::{collections::BTreeMap, fmt, ops::Range, sync::Arc};

use engine_core::{
    KVCacheConfig, KvError, KvQuant,
    config::DcpSlot,
    kv_manager::DispatchFields,
    pipeline_artifact::{KVCache, KVCacheLayout, KVPoolLeaf},
};
use smallvec::SmallVec;

use crate::{
    attn_dispatch::KernelDispatch,
    dispatch::{AttentionGeometry, build_per_group_metadata},
};

/// The upper-bound shape a step prepares its attention dispatch for: MAX's
/// `BatchCharacteristics`. Under capture the cache length is aligned up to
/// a probed one, and every data-parallel replica runs the same shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BatchCharacteristics {
    /// Rows in one replica's batch.
    pub batch_size: usize,
    /// The widest row's query tokens: 1 for plain decode, `1 + w` for a
    /// verify of `w` drafts.
    pub max_prompt_length: usize,
    /// The furthest any row's attention reads.
    pub max_cache_valid_length: usize,
}

/// One leaf's resolved dispatch shape: what its kernels launch with at a
/// step's shape, decode (`q` of 1 or a verify width) or prefill (`q` a token
/// count), so two steps with equal keys run the same graph. MAX's
/// `MHAAttnKey`, `MLAAttnKey` and `MSAAttnKey` all fit it; a leaf zeroes what
/// its kernels do not key on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AttnKey {
    pub batch_size: u32,
    pub max_prompt_length: u32,
    pub num_partitions: u32,
    /// What tells apart two launches with one split, as the kernels number
    /// it (MAX's `MLAAttnKey.kernel_variant`); 0 where they name none.
    pub variant: u32,
}

/// The tree's keys by leaf path, in path order: MAX's `MultiAttnKey`. A
/// recurrent leaf, which no attention kernel reads, contributes none.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MultiAttnKey(pub SmallVec<[(Arc<str>, AttnKey); 4]>);

impl fmt::Display for MultiAttnKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("{")?;
        for (i, (path, key)) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(
                f,
                "{path}: b{} q{} np{}",
                key.batch_size, key.max_prompt_length, key.num_partitions
            )?;
        }
        f.write_str("}")
    }
}

/// What every child of a cache tree contributes: its dispatch key and probe
/// lengths, the attention groups whose dispatch records it stages, its pool
/// leaves, and where a token position lives.
pub trait CacheLeaf: fmt::Debug + Send + Sync {
    /// The leaf's path in the tree, its child keys joined by `.`.
    fn path(&self) -> &str;

    /// The leaf's dispatch key at `chars`, decode or prefill alike, or `None`
    /// for a leaf whose kernels launch the same at every shape.
    fn resolve_attn_key(&self, chars: BatchCharacteristics) -> Option<AttnKey>;

    /// The cache lengths at or below `max_cache_length` where the leaf's key
    /// can change, for a capture warmup at query width `q`, ascending.
    fn probe_cache_lengths(&self, max_cache_length: usize, q: usize) -> Vec<usize>;

    /// The attention groups (values, then a quantized cache's scales) whose
    /// dispatch records the leaf stages, as indices into the geometry.
    fn groups(&self) -> Range<usize>;

    /// The pool leaves the cache occupies.
    fn pool_leaves(&self) -> &[KVPoolLeaf];

    /// Which decode context parallel rank stores token position `pos`, and
    /// where; `None` when every rank holds the leaf whole.
    fn dcp_slot(&self, pos: usize) -> Option<DcpSlot>;
}

/// The cache lengths MAX's `_filter_tiny_cache_lengths` keeps: a probe must
/// hold a verify's query and drafts.
fn filter_tiny(lengths: impl IntoIterator<Item = usize>, num_draft_tokens: usize) -> Vec<usize> {
    let min = 1 + 2 * num_draft_tokens;
    let mut lengths: Vec<usize> = lengths.into_iter().filter(|&len| len >= min).collect();
    lengths.sort_unstable();
    lengths.dedup();
    lengths
}

/// `[1, granularity, 2 * granularity, ..) + [max_cache_length]`, below
/// `grid_end`.
fn grid(granularity: usize, grid_end: usize, max_cache_length: usize) -> Vec<usize> {
    std::iter::once(1)
        .chain((granularity..grid_end).step_by(granularity))
        .chain(std::iter::once(max_cache_length))
        .collect()
}

/// What a paged attention leaf shares, whatever its kernel.
#[derive(Debug)]
struct Paged {
    path: String,
    groups: Range<usize>,
    /// The values group, which the key is resolved for.
    values: KVCacheConfig,
    page_size: usize,
    num_draft_tokens: usize,
    leaves: Vec<KVPoolLeaf>,
    /// The kernels' dispatch of the tree's groups.
    kernel: KernelDispatch,
}

impl Paged {
    /// The key of a leaf whose launch the kernels pick without reading its
    /// dispatch record, which then is all that keeps two launches apart;
    /// `None` when the kernels do not resolve the leaf or stage a record for
    /// it.
    fn recordless_key(&self, chars: BatchCharacteristics) -> Option<AttnKey> {
        let resolved = self.kernel.resolve(
            self.groups.start,
            chars.batch_size,
            chars.max_prompt_length,
            chars.max_cache_valid_length,
        )?;
        let narrow = |n: i64| u32::try_from(n).unwrap_or(u32::MAX);
        resolved.metadata.is_empty().then(|| AttnKey {
            batch_size: u32::try_from(chars.batch_size).unwrap_or(u32::MAX),
            max_prompt_length: u32::try_from(chars.max_prompt_length).unwrap_or(u32::MAX),
            num_partitions: 1,
            variant: resolved.key.first().map_or(0, |&variant| narrow(variant)),
        })
    }

    /// The split and the launch variant the kernels resolve for the values
    /// group at `chars`; one unvaried launch for an empty shape and for a
    /// cache the kernels were never asked about.
    fn launch(&self, chars: BatchCharacteristics) -> (u32, u32) {
        let narrow = |n: i64| u32::try_from(n).unwrap_or(u32::MAX);
        self.kernel
            .resolve(
                self.groups.start,
                chars.batch_size,
                chars.max_prompt_length,
                chars.max_cache_valid_length,
            )
            .map_or((1, 0), |resolved| {
                (
                    resolved.key.first().map_or(1, |&np| narrow(np)),
                    resolved.key.get(1).map_or(0, |&variant| narrow(variant)),
                )
            })
    }

    fn dcp_slot(&self, pos: usize) -> Option<DcpSlot> {
        (self.values.dcp().size() > 1).then(|| self.values.dcp_slot_of(pos, self.page_size))
    }
}

/// Multi-head attention (MAX's `MHAKVCacheParams`): keyed on the batch, the
/// query width and the split-K fan-out its decode launches.
#[derive(Debug)]
pub struct MhaLeaf(Paged);

impl MhaLeaf {
    fn paged(&self) -> &Paged {
        &self.0
    }
}

impl CacheLeaf for MhaLeaf {
    fn path(&self) -> &str {
        &self.paged().path
    }

    fn resolve_attn_key(&self, chars: BatchCharacteristics) -> Option<AttnKey> {
        let (num_partitions, variant) = self.paged().launch(chars);
        Some(AttnKey {
            batch_size: u32::try_from(chars.batch_size).unwrap_or(u32::MAX),
            max_prompt_length: u32::try_from(chars.max_prompt_length).unwrap_or(u32::MAX),
            num_partitions,
            variant,
        })
    }

    fn probe_cache_lengths(&self, max_cache_length: usize, _q: usize) -> Vec<usize> {
        // The split-K count moves only at a multiple of its chunk; MAX
        // probes every 256 keys.
        filter_tiny(
            grid(256, max_cache_length, max_cache_length),
            self.paged().num_draft_tokens,
        )
    }

    fn groups(&self) -> Range<usize> {
        self.paged().groups.clone()
    }

    fn pool_leaves(&self) -> &[KVPoolLeaf] {
        &self.paged().leaves
    }

    fn dcp_slot(&self, pos: usize) -> Option<DcpSlot> {
        self.paged().dcp_slot(pos)
    }
}

/// Sparse attention whose decode has one launch shape (MAX's
/// `MSAKVCacheParams` and the indexer's `MSAIndexKVCacheParams`): keyed on
/// the batch alone.
#[derive(Debug)]
pub struct MsaLeaf(Paged);
impl MsaLeaf {
    fn paged(&self) -> &Paged {
        &self.0
    }
}

impl CacheLeaf for MsaLeaf {
    fn path(&self) -> &str {
        &self.paged().path
    }

    fn resolve_attn_key(&self, chars: BatchCharacteristics) -> Option<AttnKey> {
        Some(AttnKey {
            batch_size: u32::try_from(chars.batch_size).unwrap_or(u32::MAX),
            ..AttnKey::default()
        })
    }

    fn probe_cache_lengths(&self, max_cache_length: usize, _q: usize) -> Vec<usize> {
        // One launch shape: the longest cache stands for every one.
        filter_tiny([1, max_cache_length], self.paged().num_draft_tokens)
    }

    fn groups(&self) -> Range<usize> {
        self.paged().groups.clone()
    }

    fn pool_leaves(&self) -> &[KVPoolLeaf] {
        &self.paged().leaves
    }

    fn dcp_slot(&self, pos: usize) -> Option<DcpSlot> {
        self.paged().dcp_slot(pos)
    }
}

/// The cache length past which a sparse MLA key stops changing (MAX's
/// `_SPARSE_MLA_KEY_SATURATION`).
const SPARSE_MLA_KEY_SATURATION: usize = 8192;

/// Multi-head latent attention (MAX's `MLAKVCacheParams`), dense or sparse,
/// windowed, compressed or scratch: keyed on the batch, the query width and
/// the split its decode launches, which a sparse decode that sizes its own
/// split holds at one. A cache whose kernels read no dispatch record keys on
/// what they resolve for it alone.
#[derive(Debug)]
pub struct MlaLeaf {
    paged: Paged,
    /// The cache rows sparse MLA selects per token; `None` for dense MLA.
    sparse_indices_stride: Option<usize>,
}

impl MlaLeaf {
    fn paged(&self) -> &Paged {
        &self.paged
    }

    /// Whether a kernel reads the leaf's dispatch record.
    fn reads_its_record(&self) -> bool {
        let paged = self.paged();
        !paged.kernel.stages_no_record(paged.groups.start)
    }
}

impl CacheLeaf for MlaLeaf {
    fn path(&self) -> &str {
        &self.paged().path
    }

    fn resolve_attn_key(&self, chars: BatchCharacteristics) -> Option<AttnKey> {
        if !self.reads_its_record() {
            return self.paged().recordless_key(chars);
        }
        let (num_partitions, variant) = self.paged().launch(chars);
        Some(AttnKey {
            batch_size: u32::try_from(chars.batch_size).unwrap_or(u32::MAX),
            max_prompt_length: u32::try_from(chars.max_prompt_length).unwrap_or(u32::MAX),
            num_partitions,
            variant,
        })
    }

    fn probe_cache_lengths(&self, max_cache_length: usize, q: usize) -> Vec<usize> {
        if !self.reads_its_record() {
            // A key the kernels resolve for it changes where they say: the
            // tree bisects between these two for it (`key_boundaries`).
            let keyed = self.paged().recordless_key(BatchCharacteristics {
                batch_size: 1,
                max_prompt_length: q,
                max_cache_valid_length: max_cache_length,
            });
            return keyed.map_or_else(Vec::new, |_| {
                filter_tiny([1, max_cache_length], self.paged().num_draft_tokens)
            });
        }
        // A sparse key stops changing once the cache covers the index stride
        // and the split policy's cache-length rules.
        let grid_end = self
            .sparse_indices_stride
            .map_or(max_cache_length, |stride| {
                max_cache_length.min(stride.max(SPARSE_MLA_KEY_SATURATION) + 1)
            });
        filter_tiny(
            grid(64, grid_end, max_cache_length),
            self.paged().num_draft_tokens,
        )
    }

    fn groups(&self) -> Range<usize> {
        self.paged().groups.clone()
    }

    fn pool_leaves(&self) -> &[KVPoolLeaf] {
        &self.paged().leaves
    }

    fn dcp_slot(&self, pos: usize) -> Option<DcpSlot> {
        self.paged().dcp_slot(pos)
    }
}

/// Recurrent state (MAX's `RecurrentStateParams`): one fixed-size entry per
/// request. Its launches do not change with a step's shape beyond the rows
/// and tokens a capture key already holds, so it has no key and no probes.
#[derive(Debug)]
pub struct RecurrentLeaf {
    path: String,
    leaves: Vec<KVPoolLeaf>,
}

impl CacheLeaf for RecurrentLeaf {
    fn path(&self) -> &str {
        &self.path
    }

    fn resolve_attn_key(&self, _chars: BatchCharacteristics) -> Option<AttnKey> {
        None
    }

    fn probe_cache_lengths(&self, _max_cache_length: usize, _q: usize) -> Vec<usize> {
        Vec::new()
    }

    fn groups(&self) -> Range<usize> {
        0..0
    }

    fn pool_leaves(&self) -> &[KVPoolLeaf] {
        &self.leaves
    }

    fn dcp_slot(&self, _pos: usize) -> Option<DcpSlot> {
        None
    }
}

/// A node of the tree: a leaf, or children keyed by name (MAX's
/// `MultiKVCacheParams`, which nests).
#[derive(Debug)]
pub enum KvNode {
    Leaf(Box<dyn CacheLeaf>),
    Multi(BTreeMap<String, KvNode>),
}

impl KvNode {
    fn leaves<'a>(&'a self, out: &mut Vec<&'a dyn CacheLeaf>) {
        match self {
            Self::Leaf(leaf) => out.push(leaf.as_ref()),
            Self::Multi(children) => {
                for child in children.values() {
                    child.leaves(out);
                }
            }
        }
    }

    /// Inserts `leaf` at the dotted `path` under this node.
    fn insert(&mut self, path: &[&str], leaf: Box<dyn CacheLeaf>) -> Result<(), KvError> {
        let Self::Multi(children) = self else {
            return Err(tree_refusal(&format!(
                "{} is both a cache and a cache tree",
                leaf.path()
            )));
        };
        match path {
            [] => Err(tree_refusal("a cache with an empty name inside a tree")),
            [name] => {
                if children.contains_key(*name) {
                    return Err(tree_refusal(&format!("two caches named {}", leaf.path())));
                }
                children.insert((*name).to_owned(), Self::Leaf(leaf));
                Ok(())
            }
            [name, rest @ ..] => children
                .entry((*name).to_owned())
                .or_insert_with(|| Self::Multi(BTreeMap::new()))
                .insert(rest, leaf),
        }
    }
}

/// The KV cache tree: the leaves an artifact's `kv_cache` records, nested by
/// their dotted names, over the attention geometry the pool derived.
#[derive(Debug)]
pub struct KvTree {
    root: KvNode,
    attention: AttentionGeometry,
}

impl KvTree {
    /// The tree of `layout`'s caches, each over its groups in `attention`
    /// (`derive_layout`'s).
    ///
    /// # Errors
    /// Names that do not form a tree, or groups that do not match the
    /// layout's attention caches.
    pub fn new(layout: &KVCacheLayout, attention: &AttentionGeometry) -> Result<Self, KvError> {
        let mut leaves: Vec<Box<dyn CacheLeaf>> = Vec::with_capacity(layout.caches.len());
        let mut next_group = 0;
        for cache in &layout.caches {
            let paged = |next_group: &mut usize, cache_name: &str| -> Result<Paged, KvError> {
                let scaled = usize::from(
                    (attention.groups.get(*next_group + 1))
                        .is_some_and(|kv| kv.quant == KvQuant::Scales),
                );
                let groups = *next_group..*next_group + 1 + scaled;
                let values = attention.groups.get(*next_group).cloned().ok_or_else(|| {
                    tree_refusal(&format!("no attention group for the {cache_name} cache"))
                })?;
                *next_group = groups.end;
                // A scheduler page covers one device page of every DCP rank.
                let page_size = layout.page_size * values.dcp().size();
                Ok(Paged {
                    path: cache_name.to_owned(),
                    groups,
                    values,
                    page_size,
                    num_draft_tokens: 0,
                    leaves: cache.leaves().to_vec(),
                    kernel: attention.kernel.clone(),
                })
            };
            let leaf: Box<dyn CacheLeaf> = match cache {
                KVCache::Mha(mha) => Box::new(MhaLeaf(Paged {
                    num_draft_tokens: mha.num_draft_tokens,
                    ..paged(&mut next_group, &mha.name)?
                })),
                KVCache::Msa(mha) | KVCache::MsaIndex(mha) => Box::new(MsaLeaf(Paged {
                    num_draft_tokens: mha.num_draft_tokens,
                    ..paged(&mut next_group, &mha.name)?
                })),
                KVCache::Mla(mla) => Box::new(MlaLeaf {
                    paged: Paged {
                        num_draft_tokens: mla.num_draft_tokens,
                        ..paged(&mut next_group, &mla.name)?
                    },
                    sparse_indices_stride: mla.sparse_indices_stride,
                }),
                KVCache::Recurrent(state) => Box::new(RecurrentLeaf {
                    path: state.name.clone(),
                    leaves: state.leaves.clone(),
                }),
            };
            leaves.push(leaf);
        }
        if next_group != attention.groups.len() {
            return Err(tree_refusal(&format!(
                "its attention caches lay out {next_group} groups, the geometry {}",
                attention.groups.len()
            )));
        }
        let root = match leaves.as_slice() {
            [only] if only.path().is_empty() => KvNode::Leaf(leaves.pop().expect("one leaf")),
            _ => {
                let mut root = KvNode::Multi(BTreeMap::new());
                for leaf in leaves {
                    let path: Vec<String> = leaf.path().split('.').map(str::to_owned).collect();
                    let path: Vec<&str> = path.iter().map(String::as_str).collect();
                    root.insert(&path, leaf)?;
                }
                root
            }
        };
        Ok(Self {
            root,
            attention: attention.clone(),
        })
    }

    #[must_use]
    pub fn root(&self) -> &KvNode {
        &self.root
    }

    /// Every leaf, in path order.
    #[must_use]
    pub fn leaves(&self) -> Vec<&dyn CacheLeaf> {
        let mut out = Vec::new();
        self.root.leaves(&mut out);
        out
    }

    /// The attention geometry the leaves' groups index.
    #[must_use]
    pub fn attention(&self) -> &AttentionGeometry {
        &self.attention
    }

    /// The tree's key at `chars`: each attention leaf's, in path order.
    #[must_use]
    pub fn resolve_attn_key(&self, chars: BatchCharacteristics) -> MultiAttnKey {
        MultiAttnKey(
            self.leaves()
                .into_iter()
                .filter_map(|leaf| {
                    let key = leaf.resolve_attn_key(chars)?;
                    Some((Arc::from(leaf.path()), key))
                })
                .collect(),
        )
    }

    /// The union of every leaf's probe lengths, ascending; `[max_cache_length]`
    /// for a tree whose leaves name none.
    #[must_use]
    pub fn probe_cache_lengths(&self, max_cache_length: usize, q: usize) -> Vec<usize> {
        let mut lengths: Vec<usize> = (self.leaves().into_iter())
            .flat_map(|leaf| leaf.probe_cache_lengths(max_cache_length, q))
            .filter(|&len| len <= max_cache_length)
            .collect();
        if lengths.is_empty() {
            lengths.push(max_cache_length);
        }
        lengths.sort_unstable();
        lengths.dedup();
        lengths
    }

    /// The last cache length of each key the kernels resolve between two
    /// neighbors of `lengths` (ascending), for steps of `q` query rows at any
    /// row count up to `max_rows`. The key here is the one a captured graph
    /// holds: the tree's at `q` and, with `draft_q`, at the draft's width
    /// too. A step aligns up to a probed length and replays the graph
    /// captured for that length's key, so with these among the probes a step
    /// replays the launch the kernels pick for its own length. Without them a
    /// step just under a change of key aligns past it, onto a graph of the
    /// next launch.
    ///
    /// Empty for a cache the kernels were never asked about, the scheduler
    /// simulator's, which captures nothing.
    #[must_use]
    pub fn key_boundaries(
        &self,
        max_rows: usize,
        q: usize,
        draft_q: Option<usize>,
        lengths: &[usize],
    ) -> Vec<usize> {
        if !self.attention.kernel.has_resolver() {
            return Vec::new();
        }
        let mut boundaries = Vec::new();
        for rows in 1..=max_rows {
            let at_width = |width: usize, len: usize| {
                self.resolve_attn_key(BatchCharacteristics {
                    batch_size: rows,
                    max_prompt_length: width,
                    max_cache_valid_length: len,
                })
            };
            let key = |len: usize| (at_width(q, len), draft_q.map(|width| at_width(width, len)));
            let mut below = None;
            for &len in lengths {
                let at = key(len);
                if let Some((mut low, mut low_key)) = below.take() {
                    // Each pass finds the last length of `low`'s key, then
                    // starts over one past it, so every change between the
                    // two probes gets a boundary. A key that comes back
                    // after it gave way is found again as a new one.
                    while low_key != at {
                        let mut high = len;
                        while high - low > 1 {
                            let mid = low + (high - low) / 2;
                            if key(mid) == low_key {
                                low = mid;
                            } else {
                                high = mid;
                            }
                        }
                        boundaries.push(low);
                        low = high;
                        low_key = key(low);
                    }
                }
                below = Some((len, at));
            }
        }
        boundaries.sort_unstable();
        boundaries.dedup();
        boundaries
    }

    /// The dispatch record of every attention group at `chars`, which a step
    /// aligned to `chars` stages (MAX's `runtime_inputs(batch_characteristics
    /// =...)`), so a replay reads the records its capture recorded.
    #[must_use]
    pub fn dispatch_records(&self, chars: BatchCharacteristics) -> SmallVec<[DispatchFields; 2]> {
        let narrow = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let dims = vec![
            (
                narrow(chars.max_prompt_length),
                narrow(chars.max_cache_valid_length)
            );
            self.attention.groups.len()
        ];
        build_per_group_metadata(&self.attention, chars.batch_size, &dims, None)
    }
}

fn tree_refusal(why: &str) -> KvError {
    KvError::Geometry(format!("the artifact's KV cache tree: {why}"))
}

#[cfg(test)]
pub(crate) mod tests {
    use engine_core::pipeline_artifact::test_support::mha_cache;
    use serde_json::{Value, json};

    use super::*;
    use crate::{LayoutBounds, artifact::derive_layout};

    /// A bfloat16 MLA cache record of 512-wide latents over `slots` slots a
    /// 128-token page, in `group` (`full`, `sliding_window` or `scratch`).
    pub(crate) fn mla_cache(name: &str, slots: usize, group: &str, window: Option<usize>) -> Value {
        let scratch = group == "scratch";
        json!({
            "kind": "mla", "name": name, "dtype": "bfloat16", "num_layers": 2,
            "num_q_heads": 64, "head_dim": 512, "v_head_dim": null, "window_size": window,
            "slots_per_page": slots, "sparse_indices_stride": null, "sparse_kv_form": null,
            "stride_alignment": null, "scratch": scratch, "kvcache_quant_config": null,
            "speculative_method": null, "num_draft_tokens": 0,
            "leaves": [{
                "leaf_id": format!("{name}.pages"), "group": group, "window_size": window,
                "bytes_per_page": 2 * slots * 512 * 2, "stride_alignment": null,
            }],
        })
    }

    pub(crate) fn recurrent_cache(name: &str) -> Value {
        json!({"kind": "recurrent", "name": name,
            "checkpoint_slots": 0, "regions": [{"leaf_id": format!("{name}.conv"), "num_layers": 2,
                         "row_shape": [8, 3], "dtype": "bfloat16",
                           "scratch": false, "checkpoint": "none"}],
            "leaves": [{"leaf_id": format!("{name}.conv"), "group": "recurrent",
                        "window_size": null, "bytes_per_page": 2 * 8 * 3 * 2,
                        "stride_alignment": null}]})
    }

    pub(crate) fn bounds(devices: usize, dp: usize) -> LayoutBounds {
        LayoutBounds {
            n_devices: devices,
            data_parallel_degree: dp,
            max_seq_len: 8192,
            max_batch_size: 8 * dp,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        }
    }

    pub(crate) fn tree_of(caches: &[Value], bounds: &LayoutBounds) -> KvTree {
        let layout: KVCacheLayout =
            serde_json::from_value(json!({"page_size": 128, "caches": caches})).expect("layout");
        let (_, attention) = derive_layout(&layout, bounds).expect("derive");
        KvTree::new(&layout, &attention).expect("tree")
    }

    /// A compressed-latent multi tree, as a sliding-window + compressed +
    /// indexer + scratch export records it, nests by its dotted names and keys
    /// one entry per attention leaf, in path order.
    #[test]
    fn a_dotted_multi_tree_nests_and_keys_every_attention_leaf() {
        let tree = tree_of(
            &[
                mla_cache("target.swa", 128, "sliding_window", Some(128)),
                mla_cache("target.c2a", 64, "full", None),
                mla_cache("target.c2a_state", 128, "scratch", None),
                mla_cache("target.idx_c2a", 32, "full", None),
                recurrent_cache("target.state"),
                mha_cache("draft", 2),
            ],
            &bounds(1, 1),
        );
        let paths: Vec<&str> = tree.leaves().iter().map(|leaf| leaf.path()).collect();
        assert_eq!(
            paths,
            [
                "draft",
                "target.c2a",
                "target.c2a_state",
                "target.idx_c2a",
                "target.state",
                "target.swa"
            ]
        );
        let KvNode::Multi(root) = tree.root() else {
            panic!("a multi tree");
        };
        assert!(matches!(root["target"], KvNode::Multi(_)));
        let chars = BatchCharacteristics {
            batch_size: 4,
            max_prompt_length: 1,
            max_cache_valid_length: 4000,
        };
        let key = tree.resolve_attn_key(chars);
        assert_eq!(key.0.len(), 5, "the state leaf keys nothing: {key}");
        assert_eq!(key, tree.resolve_attn_key(chars), "stable");
        assert_eq!(
            tree.dispatch_records(chars).len(),
            tree.attention().groups.len()
        );
        let probes = tree.probe_cache_lengths(8191, 1);
        assert_eq!(probes.first(), Some(&1));
        assert_eq!(probes.last(), Some(&8191));
        assert!(probes.is_sorted());
    }

    /// The KV layout a contract v2 export records for a data-parallel,
    /// compressed-latent model with a block draft (sliding-window, two
    /// compressions, a scratch state, an indexer and a draft cache), as the
    /// exporter wrote it: it derives at dp 4 and every attention leaf keys.
    #[test]
    fn the_exported_compressed_latent_layout_builds_a_tree_at_every_dp() {
        let layout: KVCacheLayout = serde_json::from_str(EXPORTED_LAYOUT).expect("layout");
        for dp in [1, 2, 4] {
            let bounds = LayoutBounds {
                draft_query_len: 7,
                ..bounds(4, dp)
            };
            let (_, attention) = derive_layout(&layout, &bounds).expect("derive");
            let tree = KvTree::new(&layout, &attention).expect("tree");
            assert_eq!(tree.leaves().len(), 6);
            let chars = BatchCharacteristics {
                batch_size: 8,
                max_prompt_length: 8,
                max_cache_valid_length: 3000,
            };
            assert_eq!(tree.resolve_attn_key(chars).0.len(), 6, "dp {dp}");
            assert_eq!(tree.dispatch_records(chars).len(), attention.groups.len());
            let probes = tree.probe_cache_lengths(65535, 8);
            assert_eq!(probes.last(), Some(&65535));
            assert!(
                probes.iter().all(|&len| len >= 15),
                "tiny probes filtered: {probes:?}"
            );
        }
    }

    /// Every topology the artifact contract records (data, tensor and decode
    /// context parallel) over every cache kind a tree holds: a lone MHA
    /// cache, a compressed-latent multi tree, a recurrent hybrid and a
    /// target/draft speculative tree. Each builds, keys one entry per
    /// attention leaf (a recurrent leaf keys none), keys the same shape the
    /// same way twice, and stages a dispatch record per attention group.
    #[test]
    fn every_topology_builds_and_keys_every_cache_kind() {
        // An MHA cache's page holds one device's heads; under decode context
        // parallelism its record splits positions across the ranks, each
        // rank's page one device page of slots.
        let mha = |name: &str, tp: usize, dcp: usize| {
            let mut cache = mha_cache(name, 2);
            cache["leaves"][0]["bytes_per_page"] = (2 * 2 * 128 * (8 / tp) * 128 * 2).into();
            if dcp > 1 {
                cache["context_parallel"] = json!({"degree": dcp, "interleave": 1});
            }
            cache
        };
        let exported: KVCacheLayout = serde_json::from_str(EXPORTED_LAYOUT).expect("layout");
        for (dp, tp) in [
            (1, 1),
            (1, 2),
            (1, 4),
            (2, 1),
            (2, 2),
            (2, 4),
            (4, 1),
            (4, 2),
            (8, 1),
        ] {
            for dcp in [1, 2].into_iter().filter(|dcp| tp % dcp == 0) {
                let mut layouts: Vec<(&str, KVCacheLayout, usize)> = vec![
                    ("mha", layout(&[mha("", tp, dcp)]), 1),
                    (
                        "hybrid",
                        layout(&[mha("attn", tp, dcp), recurrent_cache("state")]),
                        1,
                    ),
                    (
                        "spec",
                        layout(&[mha("target", tp, dcp), mha("draft", tp, dcp)]),
                        2,
                    ),
                ];
                // The exported page bytes are one context-parallel rank's.
                if dcp == 1 {
                    layouts.push(("latent", exported.clone(), 6));
                }
                for (kind, layout, attention_leaves) in layouts {
                    let what = format!("{kind} dp{dp} tp{tp} dcp{dcp}");
                    let bounds = LayoutBounds {
                        draft_query_len: 3,
                        ..bounds(dp * tp, dp)
                    };
                    let (_, attention) =
                        derive_layout(&layout, &bounds).unwrap_or_else(|e| panic!("{what}: {e}"));
                    let tree =
                        KvTree::new(&layout, &attention).unwrap_or_else(|e| panic!("{what}: {e}"));
                    for q in [1, 4] {
                        let chars = BatchCharacteristics {
                            batch_size: 8,
                            max_prompt_length: q,
                            max_cache_valid_length: 3000,
                        };
                        let key = tree.resolve_attn_key(chars);
                        assert_eq!(key.0.len(), attention_leaves, "{what}: {key}");
                        assert_eq!(key, tree.resolve_attn_key(chars), "{what}: stable");
                        assert_eq!(
                            tree.dispatch_records(chars).len(),
                            attention.groups.len(),
                            "{what}"
                        );
                        let probes = tree.probe_cache_lengths(8191, q);
                        assert!(probes.is_sorted() && probes.last() == Some(&8191), "{what}");
                    }
                }
            }
        }
    }

    fn layout(caches: &[Value]) -> KVCacheLayout {
        serde_json::from_value(json!({"page_size": 128, "caches": caches})).expect("layout")
    }

    const EXPORTED_LAYOUT: &str = r#"{"caches": [{"dtype": "bfloat16", "head_dim": 512, "kind": "mla", "kvcache_quant_config": null, "leaves": [{"bytes_per_page": 5505024, "group": "sliding_window", "leaf_id": "target.swa.sliding_window_group(128)", "stride_alignment": null, "window_size": 128}], "name": "target.swa", "num_draft_tokens": 7, "num_layers": 21, "num_q_heads": 64, "scratch": false, "slots_per_page": 256, "sparse_indices_stride": null, "sparse_kv_form": null, "speculative_method": "block_draft", "stride_alignment": null, "v_head_dim": null, "window_size": 128}, {"dtype": "bfloat16", "head_dim": 512, "kind": "mla", "kvcache_quant_config": null, "leaves": [{"bytes_per_page": 1376256, "group": "full", "leaf_id": "target.c4a.full_group", "stride_alignment": null, "window_size": null}], "name": "target.c4a", "num_draft_tokens": 7, "num_layers": 21, "num_q_heads": 64, "scratch": false, "slots_per_page": 64, "sparse_indices_stride": null, "sparse_kv_form": null, "speculative_method": "block_draft", "stride_alignment": null, "v_head_dim": null, "window_size": null}, {"dtype": "bfloat16", "head_dim": 512, "kind": "mla", "kvcache_quant_config": null, "leaves": [{"bytes_per_page": 40960, "group": "full", "leaf_id": "target.c128a.full_group", "stride_alignment": null, "window_size": null}], "name": "target.c128a", "num_draft_tokens": 7, "num_layers": 20, "num_q_heads": 64, "scratch": false, "slots_per_page": 2, "sparse_indices_stride": null, "sparse_kv_form": null, "speculative_method": "block_draft", "stride_alignment": null, "v_head_dim": null, "window_size": null}, {"dtype": "bfloat16", "head_dim": 1024, "kind": "mla", "kvcache_quant_config": null, "leaves": [{"bytes_per_page": 11010048, "group": "scratch", "leaf_id": "target.c4a_state.scratch_group", "stride_alignment": null, "window_size": null}], "name": "target.c4a_state", "num_draft_tokens": 7, "num_layers": 21, "num_q_heads": 64, "scratch": true, "slots_per_page": 256, "sparse_indices_stride": null, "sparse_kv_form": null, "speculative_method": "block_draft", "stride_alignment": null, "v_head_dim": null, "window_size": null}, {"allow_kv_head_replication": true, "dtype": "bfloat16", "head_dim": 128, "kind": "msa_index", "kvcache_quant_config": null, "leaves": [{"bytes_per_page": 344064, "group": "full", "leaf_id": "target.idx_c4a.full_group", "stride_alignment": null, "window_size": null}], "n_kv_heads": 1, "name": "target.idx_c4a", "num_draft_tokens": 7, "num_layers": 21, "scratch": false, "slots_per_page": 64, "speculative_method": "block_draft", "stride_alignment": null, "v_head_dim": null, "window_size": null}, {"dtype": "bfloat16", "head_dim": 512, "kind": "mla", "kvcache_quant_config": null, "leaves": [{"bytes_per_page": 262144, "group": "full", "leaf_id": "draft.full_group", "stride_alignment": null, "window_size": null}], "name": "draft", "num_draft_tokens": 7, "num_layers": 1, "num_q_heads": 64, "scratch": false, "slots_per_page": 256, "sparse_indices_stride": null, "sparse_kv_form": null, "speculative_method": "block_draft", "stride_alignment": null, "v_head_dim": null, "window_size": null}], "page_size": 256}"#;

    /// A batch-keyed sparse leaf keys on the batch alone and probes only the
    /// longest cache.
    #[test]
    fn an_msa_leaf_keys_on_the_batch_alone() {
        let mut msa = mha_cache("msa", 2);
        msa["kind"] = "msa".into();
        let tree = tree_of(&[msa], &bounds(1, 1));
        let key = |len| {
            tree.resolve_attn_key(BatchCharacteristics {
                batch_size: 3,
                max_prompt_length: 4,
                max_cache_valid_length: len,
            })
        };
        assert_eq!(key(10), key(8000));
        assert_eq!(key(10).0[0].1.batch_size, 3);
        assert_eq!(tree.probe_cache_lengths(8191, 1), [1, 8191]);
    }

    /// An MHA leaf's split moves with the cache length, and a prefill-wide
    /// query keys apart from decode.
    #[test]
    fn an_mha_leaf_keys_on_its_split_and_query_width() {
        use crate::attn_dispatch::ThousandsResolver;

        let mut cache = mha_cache("", 2);
        cache["dispatch"] = json!({"kind": "mha", "num_kv_heads": 2});
        let layout = layout(&[cache]);
        let (_, mut attention) = derive_layout(&layout, &bounds(1, 1)).expect("derive");
        (attention.kernel)
            .set_resolver(Arc::new(ThousandsResolver))
            .expect("the kernels resolve the record");
        let tree = KvTree::new(&layout, &attention).expect("tree");
        let key = |q, len| {
            tree.resolve_attn_key(BatchCharacteristics {
                batch_size: 1,
                max_prompt_length: q,
                max_cache_valid_length: len,
            })
        };
        assert_ne!(key(1, 100), key(1, 8000), "the split grows with the cache");
        assert_ne!(key(1, 100), key(512, 100), "prefill keys apart from decode");
        let probes = tree.probe_cache_lengths(1000, 1);
        assert_eq!(probes, [1, 256, 512, 768, 1000]);
    }

    /// A cache whose record describes its dispatch keys on the kernels'
    /// launch, split and variant, and stages the kernels' split.
    #[test]
    fn a_described_leaf_keys_and_sizes_its_record_from_the_kernels() {
        use crate::attn_dispatch::ThousandsResolver;

        let mut cache = mla_cache("", 128, "full", None);
        cache["dispatch"] = json!({"kind": "mla", "num_q_heads": 64});
        let layout = layout(&[cache]);
        let (_, mut attention) = derive_layout(&layout, &bounds(1, 1)).expect("derive");
        let chars = BatchCharacteristics {
            batch_size: 2,
            max_prompt_length: 1,
            max_cache_valid_length: 5000,
        };
        // Without a resolver the kernels were never asked: one partition.
        let own = KvTree::new(&layout, &attention)
            .expect("tree")
            .resolve_attn_key(chars);

        (attention.kernel)
            .set_resolver(Arc::new(ThousandsResolver))
            .expect("the kernels resolve the record");
        let tree = KvTree::new(&layout, &attention).expect("tree");
        let key = tree.resolve_attn_key(chars);
        assert_eq!(
            key.0[0].1,
            AttnKey {
                batch_size: 2,
                max_prompt_length: 1,
                num_partitions: 5,
                variant: 7,
            }
        );
        assert_ne!(key, own);
        let record = &tree.dispatch_records(chars)[0];
        assert_eq!(tree.attention().num_partitions(0, record), Some(5));
    }

    /// Where the kernels' key changes between two probes, the last length of
    /// the lower key joins the probes; a tree without a resolver adds none.
    #[test]
    fn the_kernels_key_changes_become_probe_lengths() {
        use crate::attn_dispatch::ThousandsResolver;

        let mut cache = mla_cache("", 128, "full", None);
        cache["dispatch"] = json!({"kind": "mla", "num_q_heads": 64});
        let layout = layout(&[cache]);
        let (_, mut attention) = derive_layout(&layout, &bounds(1, 1)).expect("derive");
        let probes = [1, 640, 1920, 2560, 4096];
        let own = KvTree::new(&layout, &attention).expect("tree");
        assert!(own.key_boundaries(2, 1, None, &probes).is_empty());

        (attention.kernel)
            .set_resolver(Arc::new(ThousandsResolver))
            .expect("the kernels resolve the record");
        let tree = KvTree::new(&layout, &attention).expect("tree");
        // The stand-in's key moves at each multiple of 1,000 from 2,000 on:
        // once between 1,920 and 2,560, and twice between 2,560 and 4,096.
        assert_eq!(tree.key_boundaries(2, 1, None, &probes), [1999, 2999, 3999]);
        // Its key moves a query row early at a width of 4, so a graph that
        // also holds the draft's key at that width changes there too.
        assert_eq!(
            tree.key_boundaries(1, 1, Some(4), &[1920, 2560]),
            [1996, 1999]
        );
    }

    /// A leaf keys under the engine's own rule until the kernels resolve
    /// it. Once they do and read no dispatch record of it, it keys on what
    /// they resolve, and the last cache length of the key is a probe.
    #[test]
    fn a_recordless_leaf_keys_on_what_the_kernels_resolve() {
        use crate::attn_dispatch::ThousandsResolver;

        let mut cache = mla_cache("", 128, "full", None);
        cache["dispatch"] = json!({"kind": "recordless"});
        let layout = layout(&[cache]);
        let (_, mut attention) = derive_layout(&layout, &bounds(1, 1)).expect("derive");
        let chars = |q, len| BatchCharacteristics {
            batch_size: 1,
            max_prompt_length: q,
            max_cache_valid_length: len,
        };
        let own = KvTree::new(&layout, &attention).expect("tree");
        assert_eq!(own.resolve_attn_key(chars(1, 100)).0[0].1.variant, 0);

        (attention.kernel)
            .set_resolver(Arc::new(ThousandsResolver))
            .expect("the kernels resolve the record");
        let tree = KvTree::new(&layout, &attention).expect("tree");
        assert_eq!(tree.resolve_attn_key(chars(4, 2044)).0[0].1.variant, 1);
        assert_eq!(tree.resolve_attn_key(chars(4, 2045)).0[0].1.variant, 0);
        // The record still stages one partition: no kernel reads it.
        let record = &tree.dispatch_records(chars(4, 5000))[0];
        assert_eq!(tree.attention().num_partitions(0, record), Some(1));

        let probes = tree.probe_cache_lengths(8192, 4);
        assert_eq!(probes, [1, 8192]);
        assert_eq!(tree.key_boundaries(2, 4, None, &probes), [2044]);
    }

    /// An MLA cache of more query heads on a device than one 64-head group
    /// derives: the kernels split it, not a rule of the engine's.
    #[test]
    fn an_mla_cache_wider_than_one_head_group_derives() {
        use crate::attn_dispatch::ThousandsResolver;

        let mut cache = mla_cache("", 128, "full", None);
        cache["num_q_heads"] = 128.into();
        cache["dispatch"] = json!({"kind": "mla", "num_q_heads": 128});
        let (_, mut attention) =
            derive_layout(&layout(&[cache]), &bounds(1, 1)).expect("the cache derives");
        assert_eq!(attention.kernel.undescribed_group(), None);
        (attention.kernel)
            .set_resolver(Arc::new(ThousandsResolver))
            .expect("the kernels resolve the record");
        assert!(attention.kernel.has_resolver());
    }

    /// Under decode context parallelism a split leaf maps each position to
    /// its rank's slot, as the cache's record splits it; a cache that does
    /// not split alike beside it is refused.
    #[test]
    fn dcp_shards_split_positions_inside_the_leaf() {
        let mut full = mha_cache("full", 2);
        full["context_parallel"] = json!({"degree": 2, "interleave": 1});
        // Each rank holds half the heads on a device page of 128 slots.
        full["leaves"][0]["bytes_per_page"] = (2 * 2 * 128 * 4 * 128 * 2).into();
        let tree = tree_of(&[full.clone()], &bounds(2, 1));
        let leaves = tree.leaves();
        let full_leaf = leaves.iter().find(|l| l.path() == "full").expect("full");
        let slot = full_leaf.dcp_slot(5).expect("sharded");
        assert_eq!((slot.rank, slot.local_slot), (1, 2));
        let swa = mla_cache("swa", 128, "sliding_window", Some(256));
        let layout: KVCacheLayout =
            serde_json::from_value(json!({"page_size": 128, "caches": [full, swa]}))
                .expect("layout");
        assert!(derive_layout(&layout, &bounds(2, 1)).is_err());
    }
}
