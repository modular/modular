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
//! The `kv_cache` section: the KV cache the graphs were exported for. The KV
//! cache lays its pool out from it alone (`engine-kv`'s
//! `UnifiedKvCache::from_layout`).

use serde::Deserialize;

use super::ParallelConfig;

/// The KV cache the graphs were exported for: the `kv_cache` section, which
/// MAX copies from the pipeline's KV cache parameters
/// (`max/python/max/_artifact/kv_cache.py`).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KVCacheLayout {
    /// Tokens one page holds, which every cache shares.
    pub page_size: usize,
    /// The caches, in the order the graphs take them as inputs.
    pub caches: Vec<KVCache>,
}

/// The `kv_cache` section of an artifact of a decoder cut into pipeline
/// stages: each stage's caches, which share one page size.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StageCaches {
    pub(super) page_size: usize,
    pub(super) stage_caches: Vec<Vec<KVCache>>,
}

/// One cache the graphs read, by the `kind` MAX records, with every parameter
/// its graphs were built with and the pool leaves it occupies.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum KVCache {
    Mha(MHAKVCache),
    /// `MiniMax` Sparse Attention's cache, as MAX's `MSAKVCacheParams` records
    /// it: an MHA record whose graphs take MAX's `MSAAttnKey` dispatch record.
    Msa(#[serde(deserialize_with = "deserialize_sparse_cache")] MHAKVCache),
    /// The index-K cache that `MiniMax` Sparse Attention's indexer reads, as
    /// MAX's `MSAIndexKVCacheParams` records it: an MHA record of one key head
    /// on every device.
    #[serde(rename = "msa_index")]
    MsaIndex(#[serde(deserialize_with = "deserialize_sparse_cache")] MHAKVCache),
    Mla(MLAKVCache),
    Recurrent(RecurrentStateCache),
}

fn deserialize_sparse_cache<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<MHAKVCache, D::Error> {
    let record = serde_json::Value::deserialize(deserializer)?;
    for field in ["num_q_heads", "attention_mask_window"] {
        if record.get(field).is_some() {
            return Err(serde::de::Error::custom(format!(
                "unexpected field {field} on sparse cache"
            )));
        }
    }
    serde_json::from_value(record).map_err(serde::de::Error::custom)
}

/// A multi-head attention cache, as MAX's `MHAKVCacheParams` records it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MHAKVCache {
    /// The cache's path in MAX's cache tree, its child keys joined by `.`;
    /// empty for a cache that isn't in a tree.
    pub name: String,
    /// The dtype the cache stores its values in, as MAX names it.
    pub dtype: String,
    pub num_layers: usize,
    /// On a pipeline stage whose `num_layers` pads to the widest stage's, the
    /// layers the stage holds, in its first slots; `None` when every slot
    /// holds a layer.
    #[serde(default)]
    pub held_layers: Option<usize>,
    /// Key-value heads across every device.
    pub n_kv_heads: usize,
    #[serde(default)]
    pub num_q_heads: Option<usize>,
    #[serde(default)]
    pub attention_mask_window: Option<usize>,
    /// The width of one key head.
    pub head_dim: usize,
    /// The width of one value head when it differs from `head_dim`.
    pub v_head_dim: Option<usize>,
    /// The sliding window in tokens; `None` for full attention.
    pub window_size: Option<usize>,
    /// Whether a head is replicated across devices when there are more
    /// devices than heads.
    pub allow_kv_head_replication: bool,
    /// Storage slots one page holds, fewer than the page size when the
    /// attention compresses tokens.
    pub slots_per_page: usize,
    /// What a padded page stride must be a multiple of; `None` when the
    /// cache's readers need packed pages.
    pub stride_alignment: Option<usize>,
    /// Whether the cache is one block per request that is never published.
    pub scratch: bool,
    pub kvcache_quant_config: Option<KVCacheQuantization>,
    /// The speculative-decoding method whose draft forward reads the cache,
    /// which then takes a second dispatch record sized for the draft's
    /// query width; `None` without speculative decoding.
    pub speculative_method: Option<String>,
    /// The drafts a step writes past its verify, which every forward's cache
    /// reach covers; 0 without speculative decoding.
    pub num_draft_tokens: usize,
    /// The pool leaves the cache occupies.
    pub leaves: Vec<KVPoolLeaf>,
    /// How the cache splits token positions across a decode context
    /// parallel group; `None` when every rank of a replica holds them all.
    pub context_parallel: Option<ContextParallel>,
    /// What the cache's decode dispatch reads, which the engine's boot
    /// requires.
    pub dispatch: Option<CacheDispatch>,
}

/// A multi-head latent attention cache, as MAX's `MLAKVCacheParams` records
/// it: one latent row per token, which every device of a replica holds whole.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MLAKVCache {
    /// The cache's path in MAX's cache tree, its child keys joined by `.`;
    /// empty for a cache that isn't in a tree.
    pub name: String,
    /// The dtype the cache stores its values in, as MAX names it.
    pub dtype: String,
    pub num_layers: usize,
    /// On a pipeline stage whose `num_layers` pads to the widest stage's, the
    /// layers the stage holds, in its first slots; `None` when every slot
    /// holds a layer.
    #[serde(default)]
    pub held_layers: Option<usize>,
    /// Query heads across every device, which MLA decode's dispatch reads.
    pub num_q_heads: usize,
    /// The width of one latent row.
    pub head_dim: usize,
    pub v_head_dim: Option<usize>,
    pub window_size: Option<usize>,
    pub slots_per_page: usize,
    /// The cache rows sparse MLA selects per token; `None` for dense MLA.
    pub sparse_indices_stride: Option<usize>,
    /// The latent form sparse MLA decode dispatches on, as MAX resolves it
    /// (`MLAKVCacheParams.resolved_sparse_kv_form`). An indexer cache
    /// records its MLA cache's form, whose capture key it follows. `None` for
    /// dense MLA.
    pub sparse_kv_form: Option<SparseKvForm>,
    pub stride_alignment: Option<usize>,
    pub scratch: bool,
    pub kvcache_quant_config: Option<KVCacheQuantization>,
    pub speculative_method: Option<String>,
    pub num_draft_tokens: usize,
    pub leaves: Vec<KVPoolLeaf>,
    pub context_parallel: Option<ContextParallel>,
    /// What the cache's decode dispatch reads, which the engine's boot
    /// requires.
    pub dispatch: Option<CacheDispatch>,
}

/// What a cache's decode dispatch reads, as MAX's `AttnDispatchDesc` records
/// it. The engine hands it to the kernels' dispatch entry
/// (`M_attnDispatchResolve`) as it is and never reads `kind` itself. A field
/// the cache's attention does not set is absent.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheDispatch {
    /// The attention family whose policy resolves the dispatch.
    pub kind: String,
    /// Query heads on one device.
    #[serde(default)]
    pub num_q_heads: Option<i64>,
    /// Key-value heads on one device.
    #[serde(default)]
    pub num_kv_heads: Option<i64>,
    /// The cache row width the dispatch assumes.
    #[serde(default)]
    pub head_dim: Option<i64>,
    #[serde(default)]
    pub page_size: Option<i64>,
    #[serde(default)]
    pub window_size: Option<i64>,
    /// The cache rows a sparse decode selects per token.
    #[serde(default)]
    pub sparse_indices_stride: Option<i64>,
    /// The storage class of the values, as the kernels number it.
    #[serde(default)]
    pub kv_dtype: Option<i32>,
    /// The sparse cache form, as the kernels number it.
    #[serde(default)]
    pub kv_form: Option<i32>,
    /// The yes-or-no facts, as the kernels' bitset.
    #[serde(default)]
    pub flags: u32,
}

/// How a cache splits each request's token positions, as MAX's
/// `KVCacheContextParallel` records it: across `degree` consecutive ranks of
/// a replica's tensor-parallel group, position `p` on rank
/// `(p / interleave) % degree`. The cache's `slots_per_page` and its leaves'
/// `bytes_per_page` stay one device's page, so one logical page spans
/// `page_size * degree` positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextParallel {
    pub degree: usize,
    pub interleave: usize,
}

/// A sparse MLA cache's form, as MAX's `MLASparseKVForm` names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SparseKvForm {
    /// Unit-scale FP8, or BF16.
    Plain,
    /// FP8 with block scales.
    ScaledFp8,
    /// Packed NVFP4.
    Nvfp4,
}

/// A cache of recurrent states, as MAX's `RecurrentStateParams` records it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecurrentStateCache {
    pub name: String,
    /// The states one request occupies, one per pool leaf, in the order of
    /// `leaves`.
    pub regions: Vec<StateRegion>,
    pub leaves: Vec<KVPoolLeaf>,
    /// The checkpoints a forward can write per row into the leaves whose
    /// regions are [`RegionCheckpoint::Written`]: the last dimension of the
    /// graph's `checkpoint_tokens` and `checkpoint_row_ids` inputs. 0 when no
    /// region is written.
    pub checkpoint_slots: u32,
}

/// One kind of recurrent state, as MAX's `RecurrentStateRegion` records it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateRegion {
    /// The pool leaf the state occupies.
    pub leaf_id: String,
    /// The layers the state holds: a page of the leaf is one row per layer.
    pub num_layers: usize,
    /// On a pipeline stage whose `num_layers` pads to the widest stage's, the
    /// layers the stage holds, in its first slots; `None` when every slot
    /// holds a layer.
    #[serde(default)]
    pub held_layers: Option<usize>,
    /// The shape of one layer's state on one device.
    pub row_shape: Vec<usize>,
    /// The dtype the state is stored in, as MAX names it.
    pub dtype: String,
    /// Whether the state is per-request scratch rather than a checkpoint.
    pub scratch: bool,
    /// What the state holds at a page boundary inside a forward.
    pub checkpoint: RegionCheckpoint,
}

/// What a recurrent state holds at a page boundary a forward runs past, as
/// MAX's `RegionCheckpoint` records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum RegionCheckpoint {
    /// Nothing the engine can publish: only a forward that ends at the
    /// boundary leaves the state there.
    None,
    /// Nothing at all, such as an indexer's tail ring, which a page boundary
    /// empties: a zeroed page is the state there.
    EmptyAtPageBoundary,
    /// The leaf takes `checkpoint_row_ids` after its live rows, and every
    /// graph path that runs a prompt row writes the state into them at the
    /// offsets the step's `checkpoint_tokens` name, each a multiple of
    /// `granularity` tokens from the row's start.
    Written { granularity: usize },
}

/// How a cache's values are quantized, as MAX's `KVCacheQuantizationConfig`
/// records it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KVCacheQuantization {
    pub scale_dtype: String,
    pub quantization_granularity: usize,
    pub fp8_tail_dim: usize,
}

/// One region of the cache pool a cache occupies, as MAX's `KVLeafRegion`
/// records it, which the engine sizes its pool from.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KVPoolLeaf {
    /// The id the pool keys the leaf's pages by.
    pub leaf_id: String,
    pub group: KVPoolGroup,
    /// The sliding window in tokens of a `SlidingWindow` leaf.
    pub window_size: Option<usize>,
    /// Bytes one page of the leaf holds on one device.
    pub bytes_per_page: usize,
    /// What a padded page stride must be a multiple of; `None` when the
    /// leaf's readers need packed pages.
    pub stride_alignment: Option<usize>,
    /// A prefix hit rebuilds this `SlidingWindow` leaf's pages by replaying
    /// the window below it, instead of sharing them. Absent in an artifact
    /// recorded before the field, which shares every window's pages.
    #[serde(default)]
    pub request_private: bool,
    /// This `SlidingWindow` leaf is a drafter's window, which a prefix hit
    /// needs only from the prompt end on. Absent when false.
    #[serde(default)]
    pub replayed_window: bool,
    /// A decoding request may give up this leaf's older pages to a pinned
    /// host mirror (Hybrid `HiSparse`). Absent in an artifact exported
    /// without `--hisparse-offload`.
    #[serde(default)]
    pub sparse_offload: bool,
}

/// How the pool reuses and evicts a leaf's pages, as MAX's `KVCacheGroupId`
/// names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KVPoolGroup {
    Full,
    SlidingWindow,
    Recurrent,
    Scratch,
}

impl KVCache {
    /// The cache's path in MAX's cache tree.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Mha(cache) | Self::Msa(cache) | Self::MsaIndex(cache) => &cache.name,
            Self::Mla(cache) => &cache.name,
            Self::Recurrent(cache) => &cache.name,
        }
    }

    /// The pool leaves the cache occupies, in the order its graph inputs read
    /// them.
    #[must_use]
    pub fn leaves(&self) -> &[KVPoolLeaf] {
        match self {
            Self::Mha(cache) | Self::Msa(cache) | Self::MsaIndex(cache) => &cache.leaves,
            Self::Mla(cache) => &cache.leaves,
            Self::Recurrent(cache) => &cache.leaves,
        }
    }

    /// How an attention cache splits token positions across a decode
    /// context parallel group: `Some(None)` for an attention cache every
    /// rank holds whole, `None` for a recurrent state, which has no positions.
    #[must_use]
    pub fn context_parallel(&self) -> Option<Option<ContextParallel>> {
        match self {
            Self::Mha(cache) | Self::Msa(cache) | Self::MsaIndex(cache) => {
                Some(cache.context_parallel)
            }
            Self::Mla(cache) => Some(cache.context_parallel),
            Self::Recurrent(_) => None,
        }
    }
}

impl KVCacheLayout {
    /// The records that decide what a block of these caches holds, as text
    /// in a fixed order, for `PipelineArtifact::kv_share_digest`. It writes
    /// every recorded field except a cache's `name`, which is a label, and
    /// its `dispatch`, which says how the kernels read the cache and not
    /// what it holds. The patterns name every field, so a new field does not
    /// compile until its author writes it here or skips it. A change to this
    /// text rekeys every share, so bump the digest's tag with it.
    pub(super) fn share_key(&self) -> String {
        let mut key = ShareKey::default();
        key.field("page_size", self.page_size);
        key.field("caches", self.caches.len());
        for cache in &self.caches {
            match cache {
                KVCache::Mha(cache) => key.mha("mha", cache),
                KVCache::Msa(cache) => key.mha("msa", cache),
                KVCache::MsaIndex(cache) => key.mha("msa_index", cache),
                KVCache::Mla(cache) => key.mla(cache),
                KVCache::Recurrent(cache) => key.recurrent(cache),
            }
        }
        key.0
    }

    /// Why the caches' context parallel records disagree with the engine
    /// config's `parallel` topology, if they do. Every attention cache
    /// splits its positions across the decode context parallel ranks with
    /// their interleave when `parallel.dcp` is above 1, and none splits them
    /// otherwise.
    ///
    /// # Errors
    /// The first attention cache whose record does not match.
    pub fn check_context_parallel(&self, parallel: &ParallelConfig) -> Result<(), String> {
        let expected = (parallel.dcp > 1).then_some(ContextParallel {
            degree: parallel.dcp,
            interleave: parallel.dcp_interleave,
        });
        for cache in &self.caches {
            if let Some(split) = cache.context_parallel()
                && split != expected
            {
                return Err(format!(
                    "its {:?} cache splits token positions as {split:?}, but parallel dcp {} \
                     with interleave {} needs {expected:?}",
                    cache.name(),
                    parallel.dcp,
                    parallel.dcp_interleave
                ));
            }
        }
        Ok(())
    }
}

/// The text [`KVCacheLayout::share_key`] builds, with one `name=value` line
/// per field and `-` for an absent one.
#[derive(Default)]
struct ShareKey(String);

impl ShareKey {
    fn field(&mut self, name: &str, value: impl std::fmt::Display) {
        use std::fmt::Write as _;
        let _ = writeln!(self.0, "{name}={value}");
    }

    fn optional(&mut self, name: &str, value: Option<impl std::fmt::Display>) {
        match value {
            Some(value) => self.field(name, value),
            None => self.field(name, "-"),
        }
    }

    fn mha(&mut self, kind: &str, cache: &MHAKVCache) {
        let MHAKVCache {
            name: _,
            dtype,
            num_layers,
            held_layers,
            n_kv_heads,
            num_q_heads,
            attention_mask_window,
            head_dim,
            v_head_dim,
            window_size,
            allow_kv_head_replication,
            slots_per_page,
            stride_alignment,
            scratch,
            kvcache_quant_config,
            speculative_method,
            num_draft_tokens,
            leaves,
            context_parallel,
            dispatch: _,
        } = cache;
        self.field("kind", kind);
        self.field("dtype", dtype);
        self.field("num_layers", num_layers);
        self.optional("held_layers", *held_layers);
        self.field("n_kv_heads", n_kv_heads);
        self.optional("num_q_heads", *num_q_heads);
        self.optional("attention_mask_window", *attention_mask_window);
        self.field("head_dim", head_dim);
        self.optional("v_head_dim", *v_head_dim);
        self.optional("window_size", *window_size);
        self.field("allow_kv_head_replication", allow_kv_head_replication);
        self.field("slots_per_page", slots_per_page);
        self.optional("stride_alignment", *stride_alignment);
        self.field("scratch", scratch);
        self.quantization(kvcache_quant_config.as_ref());
        self.optional("speculative_method", speculative_method.as_deref());
        self.field("num_draft_tokens", num_draft_tokens);
        self.context_parallel(*context_parallel);
        self.leaves(leaves);
    }

    fn mla(&mut self, cache: &MLAKVCache) {
        let MLAKVCache {
            name: _,
            dtype,
            num_layers,
            held_layers,
            num_q_heads,
            head_dim,
            v_head_dim,
            window_size,
            slots_per_page,
            sparse_indices_stride,
            sparse_kv_form,
            stride_alignment,
            scratch,
            kvcache_quant_config,
            speculative_method,
            num_draft_tokens,
            leaves,
            context_parallel,
            dispatch: _,
        } = cache;
        self.field("kind", "mla");
        self.field("dtype", dtype);
        self.field("num_layers", num_layers);
        self.optional("held_layers", *held_layers);
        self.field("num_q_heads", num_q_heads);
        self.field("head_dim", head_dim);
        self.optional("v_head_dim", *v_head_dim);
        self.optional("window_size", *window_size);
        self.field("slots_per_page", slots_per_page);
        self.optional("sparse_indices_stride", *sparse_indices_stride);
        self.optional(
            "sparse_kv_form",
            sparse_kv_form.map(|form| match form {
                SparseKvForm::Plain => "plain",
                SparseKvForm::ScaledFp8 => "scaled_fp8",
                SparseKvForm::Nvfp4 => "nvfp4",
            }),
        );
        self.optional("stride_alignment", *stride_alignment);
        self.field("scratch", scratch);
        self.quantization(kvcache_quant_config.as_ref());
        self.optional("speculative_method", speculative_method.as_deref());
        self.field("num_draft_tokens", num_draft_tokens);
        self.context_parallel(*context_parallel);
        self.leaves(leaves);
    }

    fn recurrent(&mut self, cache: &RecurrentStateCache) {
        let RecurrentStateCache {
            name: _,
            regions,
            leaves,
            checkpoint_slots,
        } = cache;
        self.field("kind", "recurrent");
        self.field("regions", regions.len());
        for region in regions {
            let StateRegion {
                leaf_id,
                num_layers,
                held_layers,
                row_shape,
                dtype,
                scratch,
                checkpoint,
            } = region;
            self.field("region.leaf_id", leaf_id);
            self.field("region.num_layers", num_layers);
            self.optional("region.held_layers", *held_layers);
            let shape: Vec<String> = row_shape.iter().map(ToString::to_string).collect();
            self.field("region.row_shape", shape.join("x"));
            self.field("region.dtype", dtype);
            self.field("region.scratch", scratch);
            match checkpoint {
                RegionCheckpoint::None => self.field("region.checkpoint", "none"),
                RegionCheckpoint::EmptyAtPageBoundary => {
                    self.field("region.checkpoint", "empty_at_page_boundary");
                }
                RegionCheckpoint::Written { granularity } => {
                    self.field("region.checkpoint", "written");
                    self.field("region.checkpoint.granularity", granularity);
                }
            }
        }
        self.field("checkpoint_slots", checkpoint_slots);
        self.leaves(leaves);
    }

    fn quantization(&mut self, quantization: Option<&KVCacheQuantization>) {
        match quantization {
            Some(KVCacheQuantization {
                scale_dtype,
                quantization_granularity,
                fp8_tail_dim,
            }) => {
                self.field("quantization.scale_dtype", scale_dtype);
                self.field("quantization.granularity", quantization_granularity);
                self.field("quantization.fp8_tail_dim", fp8_tail_dim);
            }
            None => self.field("quantization", "-"),
        }
    }

    fn context_parallel(&mut self, split: Option<ContextParallel>) {
        match split {
            Some(ContextParallel { degree, interleave }) => {
                self.field("context_parallel.degree", degree);
                self.field("context_parallel.interleave", interleave);
            }
            None => self.field("context_parallel", "-"),
        }
    }

    fn leaves(&mut self, leaves: &[KVPoolLeaf]) {
        self.field("leaves", leaves.len());
        for leaf in leaves {
            let KVPoolLeaf {
                leaf_id,
                group,
                window_size,
                bytes_per_page,
                stride_alignment,
                request_private,
                replayed_window,
                sparse_offload,
            } = leaf;
            self.field("leaf.leaf_id", leaf_id);
            self.field(
                "leaf.group",
                match group {
                    KVPoolGroup::Full => "full",
                    KVPoolGroup::SlidingWindow => "sliding_window",
                    KVPoolGroup::Recurrent => "recurrent",
                    KVPoolGroup::Scratch => "scratch",
                },
            );
            self.optional("leaf.window_size", *window_size);
            self.field("leaf.bytes_per_page", bytes_per_page);
            self.optional("leaf.stride_alignment", *stride_alignment);
            self.field("leaf.request_private", request_private);
            self.field("leaf.replayed_window", replayed_window);
            self.field("leaf.sparse_offload", sparse_offload);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        ARTIFACT_FILE, PipelineArtifact,
        test_support::{self, graphs, temp_artifact, write_artifact},
    };

    /// A cache kind MAX does not record is a malformed section, and an
    /// artifact without the section must be re-exported.
    #[test]
    fn rejects_a_missing_or_malformed_kv_cache() {
        let mut ssm = test_support::mha_cache("sliding_attention", 50);
        ssm["slots_per_page"] = 256.into();
        ssm["kind"] = "ssm".into();
        let dir = write_artifact(
            &temp_artifact("kv-cache-ssm"),
            &graphs(),
            &serde_json::json!({"kv_cache": {"page_size": 256, "caches": [ssm]}}),
        );
        let err = PipelineArtifact::load(&dir).expect_err("an unknown kind must refuse");
        assert!(err.contains("malformed kv_cache section"), "{err}");

        // An artifact exported before MAX wrote the section.
        let path = dir.join(ARTIFACT_FILE);
        let raw = std::fs::read_to_string(&path).expect("read sections");
        let mut sections: serde_json::Value = serde_json::from_str(&raw).expect("parse sections");
        sections
            .as_object_mut()
            .expect("sections object")
            .remove("kv_cache");
        std::fs::write(&path, sections.to_string()).expect("write sections");
        let names = [ARTIFACT_FILE, "decoder/model.mef", "sampler/model.mef"].map(String::from);
        test_support::write_metadata(&dir, &names);
        let err = PipelineArtifact::load(&dir).expect_err("no kv_cache must refuse");
        assert!(
            err.contains("no kv_cache section; re-export the artifact"),
            "{err}"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn reads_optional_mha_graph_geometry() {
        use super::KVCache;
        let mut value = test_support::mha_cache("attention", 1);
        for expected in [(None, None), (Some(128), Some(2048))] {
            if let (Some(heads), Some(window)) = expected {
                value["num_q_heads"] = heads.into();
                value["attention_mask_window"] = window.into();
            }
            let KVCache::Mha(cache) = serde_json::from_value(value.clone()).expect("cache") else {
                panic!("expected MHA");
            };
            assert_eq!((cache.num_q_heads, cache.attention_mask_window), expected);
        }
        value["unknown"] = 1.into();
        assert!(serde_json::from_value::<KVCache>(value).is_err());
    }

    #[test]
    fn sparse_records_reject_mha_geometry() {
        for (kind, field, value) in [
            ("msa", "num_q_heads", serde_json::json!(128)),
            (
                "msa_index",
                "attention_mask_window",
                serde_json::Value::Null,
            ),
        ] {
            let mut record = test_support::mha_cache("attention", 1);
            record["kind"] = kind.into();
            serde_json::from_value::<super::KVCache>(record.clone()).expect("sparse cache");
            record[field] = value;
            let err = serde_json::from_value::<super::KVCache>(record).expect_err("MHA-only field");
            assert!(err.to_string().contains(field), "{err}");
        }
    }

    /// A cache's context parallel record reads as MAX writes it, and `null`
    /// reads as unsplit.
    #[test]
    fn reads_the_context_parallel_record() {
        use super::{ContextParallel, KVCache};
        let mut mha = test_support::mha_cache("attn", 2);
        let read = |value: &serde_json::Value| -> KVCache {
            serde_json::from_value(value.clone()).expect("parse the cache")
        };
        let KVCache::Mha(cache) = read(&mha) else {
            panic!("an mha cache");
        };
        assert_eq!(cache.context_parallel, None);

        mha["context_parallel"] = serde_json::json!({"degree": 4, "interleave": 128});
        let KVCache::Mha(cache) = read(&mha) else {
            panic!("an mha cache");
        };
        assert_eq!(
            cache.context_parallel,
            Some(ContextParallel {
                degree: 4,
                interleave: 128
            })
        );

        mha["context_parallel"]["bogus"] = 1.into();
        assert!(serde_json::from_value::<KVCache>(mha).is_err());
    }

    /// A cache's dispatch record reads as MAX writes it: a field the
    /// attention kind does not set is absent.
    #[test]
    fn reads_the_dispatch_record() {
        use super::{CacheDispatch, KVCache};
        let mut mha = test_support::mha_cache("attn", 2);
        let read = |value: &serde_json::Value| -> KVCache {
            serde_json::from_value(value.clone()).expect("parse the cache")
        };
        let KVCache::Mha(cache) = read(&mha) else {
            panic!("an mha cache");
        };
        assert_eq!(cache.dispatch, None);

        mha["dispatch"] = serde_json::json!({
            "kind": "mha",
            "num_kv_heads": 4,
            "head_dim": 192,
            "page_size": 128,
            "flags": 1,
        });
        let KVCache::Mha(cache) = read(&mha) else {
            panic!("an mha cache");
        };
        assert_eq!(
            cache.dispatch,
            Some(CacheDispatch {
                kind: "mha".into(),
                num_kv_heads: Some(4),
                head_dim: Some(192),
                page_size: Some(128),
                flags: 1,
                ..CacheDispatch::default()
            })
        );

        mha["dispatch"]["bogus"] = 1.into();
        assert!(serde_json::from_value::<KVCache>(mha).is_err());
    }
}
