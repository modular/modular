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
//! A data-parallel block-draft artifact over sparse target caches and a
//! dense draft cache, its KV pool, decoder plan and capture runner, built
//! from typed contract sections. Shared by the capture, input-set and
//! executor tests.

use engine_batch::{Dim, Group, Item, Node, Tensor};
use engine_core::{
    pipeline_artifact::{
        DraftProposal, EngineSpeculativeConfig, KVCache, KVCacheLayout, KVCacheQuantization,
        MHAKVCache, ParallelConfig, PipelineArtifact, Proposer, test_support,
    },
    test_util::FakeBridge,
};
use engine_kv::{KvTree, UnifiedKvCache, artifact::LayoutBounds};
use engine_rt::kv_leaves::UnifiedKv;

use crate::artifact::{
    capture::CaptureRunner,
    decoder_plan::{DecoderPlan, Resources},
};

/// The fixture artifact without quantized caches.
pub(crate) fn artifact(dp: usize, max_batch: usize, max_length: usize) -> PipelineArtifact {
    artifact_with_quantization(dp, max_batch, max_length, false)
}

/// An 8-GPU block-draft artifact of `dp` replicas holding `max_batch` rows
/// together, over an MSA target cache (FP8 with scales when `quantized`),
/// its MSA index cache and an MHA draft cache.
pub(crate) fn artifact_with_quantization(
    dp: usize,
    max_batch: usize,
    max_length: usize,
    quantized: bool,
) -> PipelineArtifact {
    let rows = max_batch.div_ceil(dp);
    let mut engine = test_support::engine();
    engine.max_batch_size = rows;
    engine.max_length = max_length;
    engine.devices = (0..8).map(test_support::gpu).collect();
    engine.parallel = ParallelConfig {
        dp,
        tp: 8 / dp,
        ep: 8,
        ..engine.parallel
    };
    engine.capture.host_inputs = test_support::captured_host_inputs();
    engine.speculative = Some(EngineSpeculativeConfig {
        speculative_method: "block_draft".into(),
        num_speculative_tokens: 7,
        draft_query_len: 7,
        proposer: Proposer::Block,
        verify_widths: vec![7],
        mixed_verify_width: None,
        draft_proposal: DraftProposal::Argmax,
        acceptance_mode: engine_core::config::SpecAcceptanceMode::Greedy,
        reasoning_parser: None,
        verify_takes_prefill_rows: false,
        verify_commits_long_rows: false,
        successor_replay: false,
        per_row_verify: false,
        adaptive_verify_widths: None,
        adaptive_verify_min_batch_size: None,
        drafter_checkpoint: false,
        synthetic_acceptance_length: None,
    });
    let block_draft = |mut cache: MHAKVCache, heads: usize, arity: usize| {
        cache.n_kv_heads = heads;
        cache.speculative_method = Some("block_draft".into());
        cache.num_draft_tokens = 7;
        cache.leaves[0].bytes_per_page = arity * 128 * heads.div_ceil(8 / dp) * 128 * 2;
        cache
    };
    let mut target = block_draft(test_support::mha("target", 1), 8, 2);
    let mut index = block_draft(test_support::mha("index", 1), 1, 1);
    index.allow_kv_head_replication = true;
    let mut draft = block_draft(test_support::mha("draft", 1), 4, 2);
    draft.allow_kv_head_replication = true;
    if quantized {
        target.dtype = "float8_e4m3fn".into();
        target.kvcache_quant_config = Some(KVCacheQuantization {
            scale_dtype: "float32".into(),
            quantization_granularity: 128,
            fp8_tail_dim: 0,
        });
        let bytes = target.leaves[0].bytes_per_page / 2;
        target.leaves[0].bytes_per_page = bytes;
        let mut scales = target.leaves[0].clone();
        scales.leaf_id = "target.full_group/scales".into();
        scales.bytes_per_page = bytes / 128 * 4;
        target.leaves.push(scales);
    }
    let kv_cache = KVCacheLayout {
        page_size: 128,
        caches: vec![
            KVCache::Msa(target),
            KVCache::MsaIndex(index),
            KVCache::Mha(draft),
        ],
    };
    test_support::artifact_with(
        "capture-policy",
        &[("spec_decoder", b"spec")],
        engine,
        kv_cache,
    )
}

/// `artifact`'s KV pool, allocated on `rt`.
pub(crate) fn cache(artifact: &PipelineArtifact, rt: &mut FakeBridge) -> UnifiedKv {
    let engine = &artifact.engine_config;
    let bounds = LayoutBounds {
        n_devices: engine.devices.len(),
        data_parallel_degree: engine.parallel.dp,
        max_seq_len: engine.max_length,
        max_batch_size: engine.total_max_batch_size(),
        prefix_caching: false,
        image_row_bytes: None,
        draft_query_len: (engine.speculative.as_ref()).map_or(0, |spec| spec.draft_query_len),
    };
    let cache =
        UnifiedKvCache::from_layout(&artifact.kv_cache, &bounds, 256 << 20).expect("layout");
    cache.allocate(rt).expect("arena");
    UnifiedKv::new(cache)
}

fn tensor(name: &str, dtype: &str, shape: Vec<Dim>, device: &str, buffer: bool) -> Item {
    Item::Tensor(Tensor {
        name: Some(name.into()),
        dtype: dtype.into(),
        shape,
        device: device.into(),
        buffer,
    })
}

fn group(name: &str, kind: &str, children: Node) -> Item {
    Item::Group(Group {
        name: name.into(),
        kind: Some(kind.into()),
        children,
    })
}

fn sym(name: &str) -> Dim {
    Dim::Symbolic(name.into())
}

/// One cache's `paged_kv` group: its inputs on each of 8 devices, `dp`
/// replicas splitting them.
fn paged_kv(cache: &KVCache, dp: usize) -> Item {
    let (cache, arity, dispatch) = match cache {
        KVCache::Mha(c) => (c, 2, 4),
        KVCache::Msa(c) => (c, 2, 2),
        KVCache::MsaIndex(c) => (c, 1, 2),
        _ => unreachable!(),
    };
    let heads = i64::try_from(cache.n_kv_heads.div_ceil(8 / dp)).expect("heads fit");
    let pages = |last: i64| {
        let head = [sym("pages"), Dim::Static(arity), Dim::Static(1)];
        head.into_iter()
            .chain([Dim::Static(128), Dim::Static(heads), Dim::Static(last)])
            .collect()
    };
    let host = |name: &str, dtype: &str, len: i64| {
        tensor(name, dtype, vec![Dim::Static(len)], "cpu:0", false)
    };
    let rows = || vec![sym("batch_size")];
    let table = || vec![sym("batch_size"), sym("max_pages")];
    let devices = (0..8)
        .map(|d| {
            let gpu = format!("gpu:{d}");
            let mut inputs = vec![
                tensor("kv_blocks", &cache.dtype, pages(128), &gpu, true),
                tensor("cache_lengths", "uint32", rows(), &gpu, false),
                tensor("lookup_table", "uint32", table(), &gpu, false),
                host("max_prompt_length", "uint32", 1),
                host("max_cache_length", "uint32", 1),
                host("page_stride", "int64", 1),
            ];
            if cache.kvcache_quant_config.is_some() {
                inputs.extend([
                    tensor("kv_scales", "float32", pages(1), &gpu, true),
                    host("scales_page_stride", "int64", 1),
                    tensor("scales_lookup_table", "uint32", table(), &gpu, false),
                ]);
            }
            inputs.extend([
                host("attention_dispatch_metadata", "int64", dispatch),
                host("draft_attention_dispatch_metadata", "int64", dispatch),
                host("mixed_step_split", "uint32", 7),
            ]);
            Item::Node(inputs)
        })
        .collect();
    group(&format!("kv.{}", cache.name), "paged_kv", devices)
}

/// A sampled proposal's `spec_decode` group: the drafts, their
/// distributions, and each row's sampling inputs.
fn spec_decode() -> Item {
    let rows =
        |name: &str, dtype: &str| tensor(name, dtype, vec![sym("batch_size")], "gpu:0", false);
    let drafts = |name: &str, dtype: &str, shape: &[i64]| {
        let shape = [sym("batch_size")]
            .into_iter()
            .chain(shape.iter().map(|&d| Dim::Static(d)));
        tensor(name, dtype, shape.collect(), "gpu:0", false)
    };
    let bound = |name: &str, dtype: &str| tensor(name, dtype, Vec::new(), "cpu:0", false);
    group(
        "spec",
        "spec_decode",
        vec![
            drafts("draft_probs_full", "float32", &[7, 1]),
            drafts("draft_tokens", "int64", &[7]),
            rows("seed", "uint64"),
            rows("temperature", "float32"),
            rows("top_k", "int64"),
            bound("max_k", "int64"),
            rows("top_p", "float32"),
            bound("min_top_p", "float32"),
        ],
    )
}

/// The `vision_merge` group: image embeddings and the tokens they replace.
fn vision_merge() -> Item {
    let rows = || sym("image_rows");
    group(
        "vision",
        "vision_merge",
        vec![
            tensor(
                "image_embeddings",
                "bfloat16",
                vec![rows(), Dim::Static(64)],
                "gpu:0",
                false,
            ),
            tensor("image_token_indices", "int32", vec![rows()], "gpu:0", false),
        ],
    )
}

/// The decoder plan of `artifact`'s speculative graph: each cache's
/// `paged_kv` inputs on every device, the sampling inputs of a sampled
/// proposal, and, with `vision`, the image merge inputs.
pub(crate) fn capture_plan_with(artifact: &PipelineArtifact, vision: bool) -> DecoderPlan {
    capture_plan_with_groups(artifact, vision, Vec::new())
}

/// [`capture_plan_with`], with `extra` input groups after the fixture's own.
/// Every symbolic dimension bounds at 4096.
pub(crate) fn capture_plan_with_groups(
    artifact: &PipelineArtifact,
    vision: bool,
    extra: Vec<serde_json::Value>,
) -> DecoderPlan {
    let dp = artifact.engine_config.parallel.dp;
    let mut groups: Node = (artifact.kv_cache.caches.iter())
        .map(|cache| paged_kv(cache, dp))
        .collect();
    let sampled = (artifact.engine_config.speculative.as_ref())
        .is_some_and(|spec| spec.draft_proposal == DraftProposal::Sampled);
    if sampled {
        groups.push(spec_decode());
    }
    if vision {
        groups.push(vision_merge());
    }
    groups.extend(
        (extra.into_iter()).map(|group| serde_json::from_value(group).expect("extra group")),
    );
    let dims = [
        "pages",
        "batch_size",
        "max_pages",
        "image_rows",
        "merged_seq_len",
        "decoder_rows",
        "replay_kept_rows_0",
        "replay_kept_rows_1",
        "replay_kept_bounds_0",
        "replay_kept_bounds_1",
        "replay_longest_0",
        "replay_longest_1",
    ]
    .into_iter()
    .map(|n| (n.to_owned(), 4096))
    .collect();
    let resources = Resources {
        data_parallel_degree: dp,
        n_devices: 8,
        compute: engine_batch::Compute::Gpus,
    };
    DecoderPlan::new(&groups, None, &dims, &resources).expect("plan")
}

/// The capture runner over `kv`'s tree at `artifact`'s speculative widths.
pub(crate) fn runner(artifact: &PipelineArtifact, kv: &UnifiedKv) -> CaptureRunner {
    let engine = &artifact.engine_config;
    let cache = kv.cache();
    let tree =
        KvTree::new(&artifact.kv_cache, cache.attention().expect("attention")).expect("tree");
    let spec = engine.speculative.as_ref().expect("speculative");
    CaptureRunner::new(
        tree,
        engine.replicas(),
        engine.max_batch_size,
        spec.verify_widths.clone(),
        Some(spec.draft_query_len),
        engine.max_length,
    )
}

/// A `collective_regions` input group over `devices` devices: each field one
/// rank-1 buffer of `dtype` per device, field-major, with one symbolic size
/// per field. Leaf `i` of each field lives on `gpu:{device_of(i)}`.
pub(crate) fn collective_regions_group(
    devices: usize,
    dtype: &str,
    device_of: impl Fn(usize) -> usize,
) -> serde_json::Value {
    let field = |name: &str| {
        let dim = format!("collective_regions_{name}_bytes");
        let leaves: Vec<_> = (0..devices)
            .map(|i| {
                let device = format!("gpu:{}", device_of(i));
                serde_json::json!({"dtype": dtype, "shape": [dim], "device": device})
            })
            .collect();
        serde_json::json!({"name": name, "children": leaves})
    };
    serde_json::json!({"name": "collective_regions", "kind": "collective_regions", "children": [
        field("data"), field("signal"), field("tcm")
    ]})
}

/// Installs a `collective_init` output on `rt` for each of `devices` devices:
/// data, signal and tcm regions of 4096, 64 and 256 bytes at distinct
/// addresses per device.
pub(crate) fn install_collective_init_outputs(rt: &FakeBridge, devices: usize) {
    install_collective_init_words(rt, devices, |d| {
        let base = 0x10_0000_0000_i64 * (i64::try_from(d).expect("device fits i64") + 1);
        [base, 4096, base + 0x1000, 64, base + 0x2000, 256]
    });
}

/// Installs the all-zero `collective_init` outputs of devices whose
/// collectives set up no group with regions.
pub(crate) fn install_collective_init_without_group(rt: &FakeBridge, devices: usize) {
    install_collective_init_words(rt, devices, |_| [0; 6]);
}

fn install_collective_init_words(
    rt: &FakeBridge,
    devices: usize,
    words: impl Fn(usize) -> [i64; 6],
) {
    for d in 0..devices {
        let id = 9_000 + u32::try_from(d).expect("device fits u32");
        let words = words(d);
        rt.set_map_lookup(&format!("output{d}"), id);
        rt.set_tensor_meta(
            id,
            engine_core::test_util::FakeTensorMeta {
                dtype: engine_core::Dtype::Int64,
                num_elements: words.len(),
                data: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            },
        );
    }
}
