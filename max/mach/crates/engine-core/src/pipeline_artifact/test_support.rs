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
//! Writes artifacts in the Python exporter's format, for tests here and in
//! dependent crates.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    path::{Path, PathBuf},
};

use super::{
    ARTIFACT_FILE, CaptureConfig, CapturedHostInput, ContextParallel, DeviceSpec, DeviceType,
    EngineConfig, EngineSamplingConfig, HostInputMode, KVCache, KVCacheLayout, KVCacheQuantization,
    KVPoolGroup, KVPoolLeaf, LICENSE_FILE, METADATA_FILE, MHAKVCache, MLAKVCache, ParallelConfig,
    PipelineArtifact, RecurrentStateCache, RegionCheckpoint, SparseKvForm, StateRegion,
};
use crate::{Dtype, mef_hash::mef_sha256};

/// The `engine_config` section [`write_artifact`] writes unless told
/// otherwise: one GPU, the plain sampler, no speculative decoding.
#[must_use]
pub fn engine_config() -> serde_json::Value {
    serde_json::json!({
        "max_batch_size": 16,
        "max_length": 4096,
        "max_batch_input_tokens": 8192,
        "prefill_token_budget": 8192,
        "max_batch_total_tokens": null,
        "devices": [{"type": "gpu", "id": 0}],
        "parallel": parallel(1, 1),
        "capture": {"prefill_max_tokens": 0, "host_inputs": {}},
        "prefix_caching": true,
        "sampling": {
            "needs_bitmask_constraints": false,
            "enable_variable_logits": false,
            "enable_penalties": false,
            "enable_min_tokens": false,
            "label_scores": false,
        },
        "speculative": null,
    })
}

/// The typed [`engine_config`]: one GPU, the plain sampler, no speculative
/// decoding, and no captured host input.
#[must_use]
pub fn engine() -> EngineConfig {
    EngineConfig {
        max_batch_size: 16,
        max_length: 4096,
        max_batch_input_tokens: 8192,
        prefill_token_budget: Some(8192),
        max_batch_total_tokens: None,
        devices: vec![gpu(0)],
        parallel: ParallelConfig {
            dp: 1,
            tp: 1,
            ep: 1,
            dcp: 1,
            pcp: 1,
            dcp_interleave: 1,
        },
        capture: CaptureConfig {
            prefill_max_tokens: 0,
            host_inputs: BTreeMap::new(),
        },
        sampling: EngineSamplingConfig {
            needs_bitmask_constraints: false,
            enable_variable_logits: false,
            enable_penalties: false,
            enable_min_tokens: false,
            label_scores: false,
        },
        speculative: None,
        prefill_context_parallel: None,
        prefix_caching: true,
        step_limits: None,
        pipeline_partition: None,
        watermark: None,
    }
}

/// GPU `id`, as `devices` lists it.
#[must_use]
pub fn gpu(id: i64) -> DeviceSpec {
    DeviceSpec {
        device_type: DeviceType::Gpu,
        id,
    }
}

/// The typed [`mha_cache`]: a bfloat16 multi-head attention cache with the
/// one pool leaf a full-attention cache occupies.
#[must_use]
pub fn mha(name: &str, num_layers: usize) -> MHAKVCache {
    let prefix = if name.is_empty() {
        String::new()
    } else {
        format!("{name}.")
    };
    MHAKVCache {
        name: name.into(),
        dtype: "bfloat16".into(),
        num_layers,
        held_layers: None,
        n_kv_heads: 8,
        num_q_heads: None,
        attention_mask_window: None,
        head_dim: 128,
        v_head_dim: None,
        window_size: None,
        allow_kv_head_replication: false,
        slots_per_page: 128,
        stride_alignment: None,
        scratch: false,
        kvcache_quant_config: None,
        speculative_method: None,
        num_draft_tokens: 0,
        leaves: vec![KVPoolLeaf {
            leaf_id: format!("{prefix}full_group"),
            group: KVPoolGroup::Full,
            window_size: None,
            bytes_per_page: 2 * num_layers * 128 * 8 * 128 * 2,
            stride_alignment: None,
            request_private: false,
            replayed_window: false,
            sparse_offload: false,
        }],
        context_parallel: None,
        dispatch: None,
    }
}

/// A KV layout of `page_size`-token pages with one bfloat16 multi-head
/// attention cache per `(num_layers, window)` entry of `groups`, named
/// `g<i>`, each layer 8 KV heads at 128. A cache holds the last `w` tokens
/// for `Some(w)` in its leaf `g<i>.window`, and every token for `None` in
/// `g<i>.full`.
#[must_use]
pub fn kv_layout(page_size: usize, groups: &[(usize, Option<usize>)]) -> KVCacheLayout {
    let caches = (groups.iter().enumerate())
        .map(|(i, &(num_layers, window))| {
            let mut cache = mha(&format!("g{i}"), num_layers);
            cache.slots_per_page = page_size;
            cache.window_size = window;
            let leaf = &mut cache.leaves[0];
            leaf.bytes_per_page =
                2 * num_layers * page_size * cache.n_kv_heads * cache.head_dim * 2;
            leaf.leaf_id = format!("g{i}.full");
            if let Some(w) = window {
                leaf.leaf_id = format!("g{i}.window");
                leaf.group = KVPoolGroup::SlidingWindow;
                leaf.window_size = Some(w);
            }
            KVCache::Mha(cache)
        })
        .collect();
    KVCacheLayout { page_size, caches }
}

/// A windowed-plus-full attention hybrid shaped like Laguna S-2.1: 36
/// sliding-window layers at a 512-token window, then 12 full ones, on
/// 128-token pages. The windowed cache leads, as the graph's KV tree orders
/// it.
#[must_use]
pub fn windowed_full_hybrid() -> KVCacheLayout {
    kv_layout(128, &[(36, Some(512)), (12, None)])
}

/// A full-attention leaf of `bytes_per_page`.
fn full_leaf(leaf_id: String, bytes_per_page: usize) -> KVPoolLeaf {
    KVPoolLeaf {
        leaf_id,
        group: KVPoolGroup::Full,
        window_size: None,
        bytes_per_page,
        stride_alignment: None,
        request_private: false,
        replayed_window: false,
        sparse_offload: false,
    }
}

/// An MLA cache `g<i>` of `num_layers` rows of `row_bytes` per token on
/// `slots`-slot pages, at 64 query heads, in leaf `g<i>.full`.
fn mla_cache(
    i: usize,
    dtype: &str,
    num_layers: usize,
    head_dim: usize,
    row_bytes: usize,
) -> MLAKVCache {
    MLAKVCache {
        name: format!("g{i}"),
        dtype: dtype.into(),
        num_layers,
        held_layers: None,
        num_q_heads: 64,
        head_dim,
        v_head_dim: None,
        window_size: None,
        slots_per_page: 128,
        sparse_indices_stride: None,
        sparse_kv_form: None,
        stride_alignment: None,
        scratch: false,
        kvcache_quant_config: None,
        speculative_method: None,
        num_draft_tokens: 0,
        leaves: vec![full_leaf(
            format!("g{i}.full"),
            num_layers * 128 * row_bytes,
        )],
        context_parallel: None,
        dispatch: None,
    }
}

/// Adds `cache`'s per-token scales, `scale_bytes` a token of `scale_dtype`
/// over `granularity` elements, as a `/scales` leaf beside its values.
fn with_scales(
    cache: &mut MLAKVCache,
    scale_dtype: &str,
    granularity: usize,
    tail: usize,
    scale_bytes: usize,
) {
    cache.kvcache_quant_config = Some(KVCacheQuantization {
        scale_dtype: scale_dtype.into(),
        quantization_granularity: granularity,
        fp8_tail_dim: tail,
    });
    let values = cache.leaves[0].clone();
    cache.leaves.push(KVPoolLeaf {
        leaf_id: format!("{}/scales", values.leaf_id),
        bytes_per_page: cache.num_layers * 128 * scale_bytes,
        ..values
    });
}

/// GLM-5.3 NVFP4's decoder: 78 MLA layers with a DSA lightning indexer, on
/// 128-token device pages. The latent `g0` packs 512 E2M1 elements two a
/// byte with an E4M3 scale per 16 and keeps its 64 rope dims FP8; the
/// indexer `g1` holds 21 layers of FP8 keys at 128 with one `float32` scale
/// per token. With `dcp` above 1 every cache shards its positions over `dcp`
/// ranks, `interleave` consecutive positions a rank.
#[must_use]
pub fn glm_5_3_nvfp4(dcp: usize, interleave: usize) -> KVCacheLayout {
    let mut latent = mla_cache(0, "uint8", 78, 576, (576 - 64) / 2 + 64);
    with_scales(&mut latent, "float8_e4m3fn", 16, 64, (576 - 64) / 16);
    let mut indexer = mla_cache(1, "float8_e4m3fn", 21, 128, 128);
    with_scales(&mut indexer, "float32", 128, 0, 4);
    let mut caches = [latent, indexer];
    if dcp > 1 {
        for cache in &mut caches {
            cache.context_parallel = Some(ContextParallel {
                degree: dcp,
                interleave,
            });
        }
    }
    KVCacheLayout {
        page_size: 128,
        caches: caches.into_iter().map(KVCache::Mla).collect(),
    }
}

/// GLM-5.3-Flash NVFP4's decoder on `n_devices` devices: 11 sparse-MLA
/// layers (a bf16 latent `g0` at 576 and a k-pooled indexer `g1` of FP8 keys
/// at 32 with a `float32` scale per token, both self-sized) and the state of
/// 34 KDA layers: the conv pool `rec.conv`, the recurrent pool `rec.state`,
/// the k-pool tail ring `rec.tail` over the sparse layers and the fused MTP
/// graph's verify ring `rec.ring`. The KDA heads split over the devices.
#[must_use]
pub fn glm_5_3_flash_nvfp4(n_devices: usize) -> KVCacheLayout {
    let self_sized = |mut cache: MLAKVCache| {
        cache.sparse_indices_stride = Some(2048);
        cache.sparse_kv_form = Some(SparseKvForm::Plain);
        cache
    };
    let latent = self_sized(mla_cache(0, "bfloat16", 11, 576, 576 * 2));
    let mut indexer = self_sized(mla_cache(1, "float8_e4m3fn", 11, 32, 32));
    with_scales(&mut indexer, "float32", 32, 0, 4);
    let mut regions = Vec::new();
    let mut leaves = Vec::new();
    let mut region =
        |leaf_id: &str, num_layers: usize, row_shape: Vec<usize>, dtype: Dtype, scratch: bool| {
            leaves.push(KVPoolLeaf {
                group: if scratch {
                    KVPoolGroup::Scratch
                } else {
                    KVPoolGroup::Recurrent
                },
                ..full_leaf(
                    leaf_id.into(),
                    num_layers * row_shape.iter().product::<usize>() * dtype.size_bytes(),
                )
            });
            regions.push(StateRegion {
                leaf_id: leaf_id.into(),
                num_layers,
                held_layers: None,
                row_shape,
                dtype: dtype.max_dtype_name().expect("a named dtype").into(),
                scratch,
                checkpoint: RegionCheckpoint::None,
            });
        };
    region(
        "rec.conv",
        34,
        vec![24_576 / n_devices, 3],
        Dtype::Float32,
        false,
    );
    region(
        "rec.state",
        34,
        vec![64 / n_devices, 128, 128],
        Dtype::Float32,
        false,
    );
    region("rec.tail", 11, vec![2, 4, 128], Dtype::Bfloat16, false);
    region(
        "rec.ring",
        34,
        vec![64 / n_devices, 4, 384],
        Dtype::Float32,
        true,
    );
    KVCacheLayout {
        page_size: 128,
        caches: vec![
            KVCache::Mla(latent),
            KVCache::Mla(indexer),
            KVCache::Recurrent(RecurrentStateCache {
                name: "rec".into(),
                regions,
                leaves,
                checkpoint_slots: 0,
            }),
        ],
    }
}

/// MiniMax-M3.1's decoder on `n_devices` devices: 60 MSA layers of 4 KV
/// heads at 128, their K/V packed NVFP4 (16 elements an E4M3 scale) in
/// `g0`, and the K-only bf16 indexer `g1`, replicated on every device, on
/// 128-token pages.
#[must_use]
pub fn minimax_m3_1(n_devices: usize) -> KVCacheLayout {
    let heads = (4 / n_devices).max(1);
    let mut sparse = mha("g0", 60);
    sparse.dtype = "uint8".into();
    sparse.n_kv_heads = 4;
    sparse.allow_kv_head_replication = !4usize.is_multiple_of(n_devices);
    sparse.leaves[0] = full_leaf("g0.full".into(), 2 * 60 * 128 * heads * 64);
    sparse.kvcache_quant_config = Some(KVCacheQuantization {
        scale_dtype: "float8_e4m3fn".into(),
        quantization_granularity: 16,
        fp8_tail_dim: 0,
    });
    sparse.leaves.push(full_leaf(
        "g0.full/scales".into(),
        2 * 60 * 128 * heads * (128 / 16),
    ));
    let mut indexer = mha("g1", 60);
    indexer.n_kv_heads = 1;
    indexer.leaves[0] = full_leaf("g1.full".into(), 60 * 128 * 128 * 2);
    KVCacheLayout {
        page_size: 128,
        caches: vec![KVCache::Mha(sparse), KVCache::MsaIndex(indexer)],
    }
}

/// Builds a full-storage cache for depth-64 capture tests.
#[must_use]
pub fn d64_mha(name: &str, kv_heads: usize, tp: usize, dtype: Dtype) -> MHAKVCache {
    let mut cache = mha(name, 1);
    cache.head_dim = 64;
    cache.dtype = dtype.max_dtype_name().expect("a named cache dtype").into();
    cache.n_kv_heads = kv_heads;
    cache.num_q_heads = Some(8 * kv_heads);
    cache.allow_kv_head_replication = kv_heads < tp;
    cache.leaves[0].bytes_per_page = 2
        * cache.num_layers
        * cache.slots_per_page
        * kv_heads.div_ceil(tp)
        * cache.head_dim
        * dtype.size_bytes();
    cache
}

/// An artifact holding one fake MEF per `(role, bytes)`, with the typed
/// `engine` and `kv_cache` sections in place of the defaults, checked as
/// [`PipelineArtifact::load`] checks the engine config.
///
/// # Panics
/// On a filesystem error or an engine config the loader would refuse: this
/// is test scaffolding.
#[must_use]
pub fn artifact_with(
    test: &str,
    graphs: &[(&str, &[u8])],
    engine: EngineConfig,
    kv_cache: KVCacheLayout,
) -> PipelineArtifact {
    if let Err(why) = engine.validate() {
        panic!("the fixture's engine config: {why}");
    }
    let dir = write_artifact(&temp_artifact(test), graphs, &serde_json::json!({}));
    let mut artifact = PipelineArtifact::load(&dir).expect("the default artifact loads");
    std::fs::remove_dir_all(&dir).expect("remove the artifact dir");
    artifact.engine_config = engine;
    artifact.kv_cache = kv_cache;
    artifact
}

/// The `capture.host_inputs` MAX's exporter records for a graph that takes
/// every group kind it lists (`CAPTURED_HOST_INPUTS` in
/// `max/python/max/_artifact/export.py`).
#[must_use]
pub fn captured_host_inputs() -> BTreeMap<String, CapturedHostInput> {
    let how = |mode, value: Option<serde_json::Number>| CapturedHostInput { mode, value };
    let shape = [
        "paged_kv.max_prompt_length",
        "paged_kv.max_cache_length",
        "paged_kv.page_stride",
        "paged_kv.scales_page_stride",
        "paged_kv.attention_dispatch_metadata",
        "paged_kv.draft_attention_dispatch_metadata",
        "paged_kv.mla_num_partitions",
        "paged_kv.draft_mla_num_partitions",
        "paged_kv.mixed_step_split",
        "batch_context.length",
        "batch_context.total_length",
        "ragged_batch.data_parallel_splits",
        "ragged_batch.host_row_offsets",
        "ragged_batch.host_input_row_offsets",
        "ragged_batch.return_n_logits",
        "ragged_batch.logit_rows",
    ]
    .map(|name| (name.to_owned(), how(HostInputMode::Shape, None)));
    let bitmask = how(HostInputMode::Staged, None);
    let max_k = how(HostInputMode::Pinned, Some((-1).into()));
    let min_top_p = serde_json::Number::from_f64(1.0).expect("finite");
    let min_top_p = how(HostInputMode::Pinned, Some(min_top_p));
    shape
        .into_iter()
        .chain([
            ("token_bitmask.pinned_bitmask".into(), bitmask),
            ("spec_decode.max_k".into(), max_k),
            ("spec_decode.min_top_p".into(), min_top_p),
        ])
        .collect()
}

/// A `parallel` record of `dp` replicas of `tp` devices, with no expert or
/// context parallelism.
#[must_use]
pub fn parallel(dp: usize, tp: usize) -> serde_json::Value {
    serde_json::json!({"dp": dp, "tp": tp, "ep": 1, "dcp": 1, "pcp": 1, "dcp_interleave": 1})
}

/// `count` GPU devices, ids `0..count`, as `devices` lists them.
#[must_use]
pub fn gpus(count: usize) -> serde_json::Value {
    (0..count)
        .map(|id| serde_json::json!({"type": "gpu", "id": id}))
        .collect()
}

/// The `sampling_defaults` section [`write_artifact`] writes unless told
/// otherwise: greedy.
#[must_use]
pub fn sampling_defaults() -> serde_json::Value {
    serde_json::json!({
        "temperature": 0.0,
        "top_k": null,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
    })
}

/// A `speculative` section drafting with `proposal` and accepting by
/// `acceptance`.
#[must_use]
pub fn speculative(acceptance: &str, proposal: &str) -> serde_json::Value {
    serde_json::json!({
        "speculative_method": "mtp",
        "num_speculative_tokens": 3,
        "draft_query_len": 1,
        "proposer": "sequential",
        "verify_widths": [3],
        "draft_proposal": proposal,
        "acceptance_mode": acceptance,
        "reasoning_parser": null,
        "verify_takes_prefill_rows": false,
        "verify_commits_long_rows": false,
        "successor_replay": false,
    })
}

/// The `kv_cache` section [`write_artifact`] writes unless told
/// otherwise: one cache that isn't in a tree.
#[must_use]
pub fn kv_cache() -> serde_json::Value {
    serde_json::json!({"page_size": 128, "caches": [mha_cache("", 32)]})
}

/// A bfloat16 multi-head attention cache of the `kv_cache` section, with the
/// one pool leaf a full-attention cache occupies.
#[must_use]
pub fn mha_cache(name: &str, num_layers: usize) -> serde_json::Value {
    let prefix = if name.is_empty() {
        String::new()
    } else {
        format!("{name}.")
    };
    serde_json::json!({
        "name": name,
        "kind": "mha",
        "dtype": "bfloat16",
        "num_layers": num_layers,
        "n_kv_heads": 8,
        "head_dim": 128,
        "v_head_dim": null,
        "window_size": null,
        "allow_kv_head_replication": false,
        "slots_per_page": 128,
        "stride_alignment": null,
        "scratch": false,
        "kvcache_quant_config": null,
        "speculative_method": null,
        "num_draft_tokens": 0,
        "leaves": [{
            "leaf_id": format!("{prefix}full_group"),
            "group": "full",
            "window_size": null,
            "bytes_per_page": 2 * num_layers * 128 * 8 * 128 * 2,
            "stride_alignment": null,
        }],
        "context_parallel": null,
        "dispatch": null,
    })
}

/// A fresh path for `test`'s artifact, unique to the process and thread.
#[must_use]
pub fn temp_artifact(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "pipeline-artifact-{test}-{}-{:?}.m",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// The graphs most tests serve: a decoder and a sampler.
#[must_use]
pub fn graphs() -> [(&'static str, &'static [u8]); 2] {
    [("decoder", b"decoder mef"), ("sampler", b"sampler mef")]
}

/// Writes an artifact at `dir` holding one fake MEF per `(role, bytes)`,
/// and returns the directory. `extra_sections` are added to
/// `artifact.json` beside `model`, [`engine_config`], [`kv_cache`] and
/// [`sampling_defaults`], replacing the latter three if they name them.
///
/// # Panics
/// On any filesystem error: this is test scaffolding.
#[must_use]
pub fn write_artifact(
    dir: &Path,
    graphs: &[(&str, &[u8])],
    extra_sections: &serde_json::Value,
) -> PathBuf {
    std::fs::create_dir_all(dir).expect("create artifact dir");
    let mut compiled = serde_json::Map::new();
    let mut names = vec![ARTIFACT_FILE.to_string()];
    for (role, bytes) in graphs {
        let name = format!("{role}/model.mef");
        std::fs::create_dir_all(dir.join(role)).expect("create role dir");
        std::fs::write(dir.join(&name), bytes).expect("write fake mef");
        compiled.insert(
            (*role).to_string(),
            serde_json::json!({
                "mef": {"$file": name},
                "in_layouts": default_layouts(role),
                "in_tree": default_in_tree(role),
                "out_layouts": [],
                "out_tree": {"kind": "tuple", "children": []},
            }),
        );
        names.push(name);
    }
    let mut sections = serde_json::json!({
        "model": compiled,
        "engine_config": engine_config(),
        "kv_cache": kv_cache(),
        "sampling_defaults": sampling_defaults(),
    });
    if let (Some(map), Some(extra)) = (sections.as_object_mut(), extra_sections.as_object()) {
        map.extend(extra.clone());
    }
    std::fs::write(
        dir.join(ARTIFACT_FILE),
        serde_json::to_string_pretty(&sections).expect("encode sections"),
    )
    .expect("write artifact.json");
    write_metadata(dir, &names);
    dir.to_path_buf()
}

/// Writes an artifact at `dir` whose `decoder` role declares the counted
/// batch inputs of `tokens` and `rows`, a `logit_rows` input, a static
/// `logits` output of `vocab` columns, and a `weight_loader` entry naming
/// the `target` checkpoint. The MEFs are placeholders. Returns the
/// directory.
///
/// # Panics
/// On any filesystem error: this is test scaffolding.
#[must_use]
pub fn write_serving_decoder(dir: &Path, tokens: i64, rows: i64, vocab: i64) -> PathBuf {
    let graph = serving_graph(tokens, rows, vocab);
    write_serving_artifact(
        dir,
        &serde_json::json!({
            "mef": {"$file": "decoder/model.mef"},
            "in_layouts": graph["in_layouts"],
            "in_tree": graph["in_tree"],
            "out_layouts": graph["out_layouts"],
            "out_tree": graph["out_tree"],
        }),
    )
}

/// One servable decoder graph: the counted batch inputs, the logit-rows
/// input every `ragged_batch` group must name, and a static
/// `logits` output of `vocab` columns.
fn serving_graph(tokens: i64, rows: i64, vocab: i64) -> serde_json::Value {
    let inputs = vec![
        static_layout("int64", &[tokens], "gpu"),
        static_layout("uint32", &[rows], "gpu"),
        static_layout("int32", &[rows], "cpu"),
    ];
    let keys = vec!["tokens", "row_offsets", "logit_rows"];
    let leaves = vec![leaf(), leaf(), leaf()];
    serde_json::json!({
        "in_layouts": inputs,
        "in_tree": {
            "kind": "tuple", "children": [
                {"kind": "tuple", "children": [
                    {"kind": "ordered_dict", "keys": ["batch"], "children": [
                        {"kind": "node", "type": "ragged_batch", "keys": keys, "children": leaves},
                    ]},
                ]},
                {"kind": "dict", "keys": [], "children": []},
            ]
        },
        "out_layouts": [static_layout("float32", &[rows, vocab], "gpu")],
        "out_tree": {
            "kind": "node", "type": "decoder_outputs", "keys": ["logits"], "children": [
                {"kind": "node", "type": "logits", "keys": ["logits"], "children": [
                    {"kind": "leaf"},
                ]},
            ]
        },
    })
}

fn leaf() -> serde_json::Value {
    serde_json::json!({"kind": "leaf"})
}

/// Writes the artifact holding `decoder`'s section, with the sampler role
/// and the `weight_loader` entry a served decoder needs beside it.
fn write_serving_artifact(dir: &Path, decoder: &serde_json::Value) -> PathBuf {
    std::fs::create_dir_all(dir).expect("create artifact dir");
    std::fs::create_dir_all(dir.join("decoder")).expect("create role dir");
    std::fs::write(dir.join("decoder/model.mef"), b"decoder mef").expect("write fake mef");
    std::fs::create_dir_all(dir.join("sampler")).expect("create role dir");
    std::fs::write(dir.join("sampler/model.mef"), b"sampler mef").expect("write fake mef");
    let sections = serde_json::json!({
        "model": {"decoder": decoder, "sampler": {
            "mef": {"$file": "sampler/model.mef"},
            "in_layouts": sampler_layouts(false),
            "in_tree": default_in_tree("sampler"),
            "out_layouts": [],
            "out_tree": {"kind": "tuple", "children": []},
        }},
        "engine_config": engine_config(),
        "kv_cache": kv_cache(),
        "sampling_defaults": sampling_defaults(),
        "weight_loader": {"decoder": [{"checkpoint": "target", "rules": []}]},
    });
    std::fs::write(
        dir.join(ARTIFACT_FILE),
        serde_json::to_string_pretty(&sections).expect("encode sections"),
    )
    .expect("write artifact.json");
    write_metadata(
        dir,
        &[
            ARTIFACT_FILE.to_string(),
            "decoder/model.mef".to_string(),
            "sampler/model.mef".to_string(),
        ],
    );
    dir.to_path_buf()
}

/// Writes one safetensors file at `dir/model.safetensors` holding
/// `tensors`: each entry's dtype, shape and raw bytes. Returns the
/// directory, which [`WeightLoader`](engine_core::safetensors::WeightLoader)
/// reads as a checkpoint.
///
/// # Panics
/// On any filesystem error: this is test scaffolding.
#[must_use]
pub fn write_checkpoint(dir: &Path, tensors: &[(&str, &str, &[i64], &[u8])]) -> PathBuf {
    std::fs::create_dir_all(dir).expect("create checkpoint dir");
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + bytes.len()],
            }),
        );
        offset += bytes.len();
    }
    let header = serde_json::to_vec(&serde_json::Value::Object(header)).expect("encode header");
    let mut file = Vec::with_capacity(8 + header.len() + offset);
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(&header);
    for &(_, _, _, bytes) in tensors {
        file.extend_from_slice(bytes);
    }
    std::fs::write(dir.join("model.safetensors"), file).expect("write checkpoint");
    dir.to_path_buf()
}

/// [`layout`] at the static `shape`, on `device`.
fn static_layout(dtype: &str, shape: &[i64], device: &str) -> serde_json::Value {
    let mut layout = layout(dtype, 0, false);
    layout["shape"] = serde_json::json!(shape);
    layout["mesh"]["devices"] = serde_json::json!([{"type": device, "id": 0}]);
    layout
}

/// The layout of one fake graph input of `rank` dimensions.
#[must_use]
pub fn layout(dtype: &str, rank: usize, buffer: bool) -> serde_json::Value {
    let shape: Vec<String> = (0..rank).map(|i| format!("d{i}")).collect();
    serde_json::json!({
        "buffer": buffer,
        "dtype": dtype,
        "shape": shape,
        "mesh": {
            "devices": [{"type": "gpu", "id": 0}],
            "shape": [1],
            "axis_names": ["_"],
        },
        "placements": [{"type": "replicated"}],
    })
}

/// The inputs of MAX's GPU sampler, plus the grammar bitmask if asked.
#[must_use]
pub fn sampler_layouts(bitmask: bool) -> Vec<serde_json::Value> {
    let mut layouts = vec![
        layout("float32", 2, true),
        layout("int64", 2, false),
        layout("int64", 1, false),
        layout("int64", 0, false),
        layout("float32", 1, false),
        layout("float32", 1, false),
        layout("float32", 0, false),
        layout("float32", 1, false),
        layout("uint64", 1, false),
    ];
    if bitmask {
        layouts.push(layout("int32", 2, false));
    }
    layouts
}

/// [`sampler_layouts`] with every input on the host.
#[must_use]
pub fn host_sampler_layouts(bitmask: bool) -> Vec<serde_json::Value> {
    let on_host = |mut layout: serde_json::Value| {
        layout["mesh"]["devices"] = serde_json::json!([{"type": "cpu", "id": 0}]);
        layout
    };
    sampler_layouts(bitmask).into_iter().map(on_host).collect()
}

fn default_layouts(role: &str) -> Vec<serde_json::Value> {
    match role {
        "sampler" => sampler_layouts(false),
        "sampler_bitmask" => sampler_layouts(true),
        _ => vec![layout("int64", 1, false)],
    }
}

/// A decoder takes its one input as a named `batch.tokens`; other roles
/// take theirs positionally.
fn default_in_tree(role: &str) -> serde_json::Value {
    let leaf = serde_json::json!({"kind": "leaf"});
    let args = if role == "decoder" {
        vec![
            serde_json::json!({"kind": "ordered_dict", "keys": ["batch"], "children": [
                {"kind": "node", "type": "ragged_batch", "keys": ["tokens"], "children": [leaf]},
            ]}),
        ]
    } else {
        vec![leaf; default_layouts(role).len()]
    };
    serde_json::json!({"kind": "tuple", "children": [
        {"kind": "tuple", "children": args},
        {"kind": "dict", "keys": [], "children": []},
    ]})
}

/// Replaces the input layouts of `role` in the artifact at `dir`.
///
/// # Panics
/// On any filesystem error: this is test scaffolding.
pub fn set_in_layouts(dir: &Path, role: &str, layouts: &[serde_json::Value]) {
    edit_graph(dir, role, |graph| {
        graph["in_layouts"] = serde_json::Value::Array(layouts.to_vec());
    });
}

/// Replaces the output layouts of `role` in the artifact at `dir`, returned
/// as a tuple.
///
/// # Panics
/// On any filesystem error: this is test scaffolding.
pub fn set_out_layouts(dir: &Path, role: &str, layouts: &[serde_json::Value]) {
    let leaves = vec![serde_json::json!({"kind": "leaf"}); layouts.len()];
    edit_graph(dir, role, |graph| {
        graph["out_layouts"] = serde_json::Value::Array(layouts.to_vec());
        graph["out_tree"] = serde_json::json!({"kind": "tuple", "children": leaves});
    });
}

/// Names the inputs of `role`'s graph in the artifact at `dir`, with `tree`.
///
/// # Panics
/// On any filesystem error: this is test scaffolding.
pub fn set_in_tree(dir: &Path, role: &str, tree: &serde_json::Value) {
    edit_graph(dir, role, |graph| graph["in_tree"] = tree.clone());
}

/// Rewrites `role`'s graph with `edit`, then re-hashes the file it changed.
fn edit_graph(dir: &Path, role: &str, edit: impl FnOnce(&mut serde_json::Value)) {
    let path = dir.join(ARTIFACT_FILE);
    let raw = std::fs::read_to_string(&path).expect("read sections");
    let mut sections: serde_json::Value = serde_json::from_str(&raw).expect("parse sections");
    edit(&mut sections["model"][role]);
    std::fs::write(&path, sections.to_string()).expect("write sections");
    let raw = std::fs::read_to_string(dir.join(METADATA_FILE)).expect("read metadata");
    let metadata: serde_json::Value = serde_json::from_str(&raw).expect("parse metadata");
    let names: Vec<String> = metadata["files"]
        .as_object()
        .expect("files object")
        .keys()
        .cloned()
        .collect();
    write_metadata(dir, &names);
}

/// Adds `config` to the artifact at `dir` as its `vision_config.json`,
/// named by the `vision` section as `max export` writes it.
///
/// # Panics
/// On any filesystem error: this is test scaffolding.
pub fn write_vision_config(dir: &Path, config: &serde_json::Value) {
    const NAME: &str = "vision_config.json";
    std::fs::write(dir.join(NAME), config.to_string()).expect("write vision_config.json");
    let path = dir.join(ARTIFACT_FILE);
    let mut sections: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read artifact.json"))
            .expect("parse artifact.json");
    sections["vision"] = serde_json::json!({"config": {"$file": NAME}});
    std::fs::write(&path, sections.to_string()).expect("write artifact.json");
    let metadata: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join(METADATA_FILE)).expect("read metadata.json"),
    )
    .expect("parse metadata.json");
    let mut names: Vec<String> = metadata["files"]
        .as_object()
        .expect("files")
        .keys()
        .cloned()
        .collect();
    names.push(NAME.to_owned());
    write_metadata(dir, &names);
}

/// A checkpoint's tensors, `(name, dtype, dims)` each.
pub type CensusTensors<'a> = &'a [(&'a str, &'a str, &'a [usize])];

/// Writes the default artifact at `dir`, as [`write_artifact`] over
/// [`graphs`], with a `weight_census` section recording each `(role,
/// tensors)` checkpoint's `(name, dtype, dims)` tensors, as MAX's exporter
/// writes it, and returns the directory.
///
/// # Panics
/// On any filesystem error: this is test scaffolding.
#[must_use]
pub fn write_artifact_with_census(
    dir: &Path,
    checkpoints: &[(&str, CensusTensors<'_>)],
) -> PathBuf {
    let mut names: Vec<String> = graphs()
        .iter()
        .map(|(role, _)| format!("{role}/model.mef"))
        .collect();
    names.push(ARTIFACT_FILE.to_string());
    let mut section = serde_json::Map::new();
    std::fs::create_dir_all(dir.join("weight_census")).expect("create the census dir");
    for (role, tensors) in checkpoints {
        let mut rows = tensors.to_vec();
        rows.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let mut text = String::new();
        for (name, dtype, dims) in &rows {
            let dims: Vec<String> = dims.iter().map(usize::to_string).collect();
            writeln!(text, "{name}\t{dtype}\t{}", dims.join(",")).expect("write to a String");
        }
        let file = format!("weight_census/{role}.tsv");
        std::fs::write(dir.join(&file), text).expect("write the census");
        section.insert(
            (*role).to_owned(),
            serde_json::json!({
                "sha256": super::census_sha256(tensors.iter().copied()),
                "tensors": {"$file": file},
            }),
        );
        names.push(file);
    }
    let dir = write_artifact(
        dir,
        &graphs(),
        &serde_json::json!({ "weight_census": section }),
    );
    write_metadata(&dir, &names);
    dir
}

/// Rewrites `metadata.json` with the current sha256 of each named file and
/// of `LICENSE`, which it writes when absent, as every export does.
///
/// # Panics
/// On any filesystem error: this is test scaffolding.
pub fn write_metadata(dir: &Path, names: &[String]) {
    let license = dir.join(LICENSE_FILE);
    if !license.is_file() {
        std::fs::write(&license, "MAX License\n").expect("write LICENSE");
    }
    let files: serde_json::Map<String, serde_json::Value> = names
        .iter()
        .map(String::as_str)
        .chain(std::iter::once(LICENSE_FILE))
        .map(|name| {
            let path = dir.join(name);
            let digest = mef_sha256(path.to_str().expect("utf-8 path")).expect("hash file");
            (name.to_owned(), serde_json::Value::String(digest))
        })
        .collect();
    let metadata = serde_json::json!({
        "artifact_version": super::ARTIFACT_VERSION,
        "model_sources": [
            {"repo_id": "google/gemma-4-31B-it", "revision": "a".repeat(40), "path": null},
        ],
        "max_version": "26.7.0",
        "export_time": "2026-10-13T00:00:00+00:00",
        "host": {"system": "Linux", "machine": "x86_64"},
        "files": files,
    });
    std::fs::write(
        dir.join(METADATA_FILE),
        serde_json::to_string_pretty(&metadata).expect("encode metadata"),
    )
    .expect("write metadata.json");
}
