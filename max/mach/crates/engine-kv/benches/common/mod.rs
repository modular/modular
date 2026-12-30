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
//! What the `engine-kv` micro-benchmarks share: the model plans they run
//! over, statistics, and the `--json` records
//! `internal/tools/kv-bench-compare` reads.
//! Included by each bench with `#[path]`, so an item one bench does not use is
//! expected.
#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use engine_core::pipeline_artifact::{
    KVCache, KVCacheLayout, KVPoolGroup, KVPoolLeaf, MHAKVCache, MLAKVCache, RecurrentStateCache,
    RegionCheckpoint, StateRegion, test_support,
};
use engine_kv::{
    LayoutBounds,
    artifact::derive_layout,
    pool::{
        Admit, AdmitCtx, Engine, KvSpec, LeafKind, Release, ReqId,
        geometry::{Plan, plan},
        recurrent::{Phase, Stamp},
        spec::{Caching, InForwardCheckpoint, LeafClass, RowTable},
    },
};

pub const GIB: u64 = 1 << 30;

/// The 1x pool per device; the gate compares it with twice this.
pub const POOL_BYTES: u64 = 64 * GIB;

pub const SMOKE_POOL_BYTES: u64 = 16 * GIB;

pub const MAX_SEQ_LEN: u32 = 32_768;

pub struct Model {
    pub name: &'static str,
    pub spec: KvSpec,
    /// The 1x pool, sized so its cache holds about a hundred requests: a
    /// plan with little KV per token needs far less than `POOL_BYTES`.
    pub pool_bytes: u64,
    pub smoke_pool_bytes: u64,
    /// Tokens a hit recomputes before its end to rebuild private state
    /// (bounded replay): `pool_shapes` counts them as missed.
    pub replay_tokens: u32,
}

impl Model {
    #[must_use]
    pub fn new(name: &'static str, spec: KvSpec) -> Self {
        Model {
            name,
            spec,
            pool_bytes: POOL_BYTES,
            smoke_pool_bytes: SMOKE_POOL_BYTES,
            replay_tokens: 0,
        }
    }
}

/// `layout`'s leaves on one device with prefix caching on, with the
/// embedding leaf of `hidden_size` bf16 rows when `images`.
fn model_spec_in(layout: &KVCacheLayout, images: Option<usize>) -> KvSpec {
    let bounds = LayoutBounds {
        prefix_caching: true,
        image_row_bytes: images.map(|hidden_size| hidden_size * 2),
        ..LayoutBounds::for_test(MAX_SEQ_LEN as usize, 8)
    };
    derive_layout(layout, &bounds)
        .expect("the model's layout derives")
        .0
        .spec
}

/// A leaf of `bytes_per_page` in `group`.
fn leaf(leaf_id: &str, group: KVPoolGroup, bytes_per_page: usize) -> KVPoolLeaf {
    KVPoolLeaf {
        leaf_id: leaf_id.into(),
        group,
        window_size: None,
        bytes_per_page,
        stride_alignment: None,
        request_private: false,
        replayed_window: false,
        sparse_offload: false,
    }
}

/// A recurrent state region `leaf_id` of `num_layers` rows of `row_shape`
/// bf16, and its leaf.
fn bf16_region(
    leaf_id: &str,
    num_layers: usize,
    row_shape: Vec<usize>,
) -> (StateRegion, KVPoolLeaf) {
    let bytes = num_layers * row_shape.iter().product::<usize>() * 2;
    (
        StateRegion {
            leaf_id: leaf_id.into(),
            num_layers,
            held_layers: None,
            row_shape,
            dtype: "bfloat16".into(),
            scratch: false,
            checkpoint: RegionCheckpoint::None,
        },
        leaf(leaf_id, KVPoolGroup::Recurrent, bytes),
    )
}

/// Qwen3.8-27B's cache geometry: 16 full-attention layers of 4 KV heads at
/// head dim 256 on 256-token pages, beside 48 gated-DeltaNet layers' conv
/// and recurrent state.
fn qwen38_layout() -> KVCacheLayout {
    let attention = MHAKVCache {
        n_kv_heads: 4,
        head_dim: 256,
        slots_per_page: 256,
        leaves: vec![leaf(
            "g0.full",
            KVPoolGroup::Full,
            2 * 16 * 256 * 4 * 256 * 2,
        )],
        ..test_support::mha("g0", 16)
    };
    let (regions, leaves) = [
        bf16_region("rec.conv", 48, vec![10_240, 3]),
        bf16_region("rec.state", 48, vec![48, 128, 128]),
    ]
    .into_iter()
    .unzip();
    KVCacheLayout {
        page_size: 256,
        caches: vec![
            KVCache::Mha(attention),
            KVCache::Recurrent(RecurrentStateCache {
                name: "rec".into(),
                regions,
                leaves,
                checkpoint_slots: 0,
            }),
        ],
    }
}

/// Qwen3.8-27B's hidden size, the width of an embedding row.
const QWEN38_HIDDEN: usize = 5_120;

/// M3.1's leaves as the packed NVFP4 KV format lays them out: each target
/// values leaf shrinks to two E2M1 elements per byte and gains an E4M3 scales
/// leaf (one per 16 elements), inserted ahead of the drafter's leaf. `div` is
/// per target leaf: (values divisor, scales divisor) of its unpacked bytes;
/// the sparse cache is fp8 and the indexer bf16.
// TODO(anikitin): derive this from an NVFP4 artifact's KV layout; until then
// it can drift.
pub fn pack_fp4(mut spec: KvSpec, div: &[(u64, u64)]) -> KvSpec {
    const SCALES: [&str; 2] = ["g0.scales", "g1.scales"];
    let mut scales = Vec::new();
    for (i, &(values, per_scale)) in div.iter().enumerate() {
        let leaf = &mut spec.leaves[i];
        let mut s = leaf.clone();
        s.name = SCALES[i];
        s.data_bytes = leaf.data_bytes / per_scale;
        s.row_bytes = leaf.row_bytes / per_scale;
        leaf.data_bytes /= values;
        leaf.row_bytes /= values;
        scales.push(s);
    }
    for (k, s) in scales.into_iter().enumerate() {
        spec.leaves.insert(div.len() + k, s);
    }
    for (i, leaf) in spec.leaves.iter_mut().enumerate() {
        if let LeafClass::Full { group_index, .. }
        | LeafClass::Window { group_index, .. }
        | LeafClass::PagedScratch { group_index } = &mut leaf.class
        {
            *group_index = i as u32;
        }
    }
    spec
}

pub fn models() -> Vec<Model> {
    vec![Model::new(
        "windowed-hybrid",
        model_spec_in(&test_support::windowed_full_hybrid(), None),
    )]
}

/// The plans with per-request state beside their KV: Qwen3.8-27B's recurrent
/// state, and DeepSeek-V4.1-Flash's compressor ring under both ways of
/// rebuilding it on a hit.
pub fn hybrid_models() -> Vec<Model> {
    vec![qwen38(), dsv41_replay(), dsv41_recurrent()]
}

/// Qwen3.8-27B: gated-DeltaNet recurrent state beside full attention.
pub fn qwen38() -> Model {
    Model::new("qwen38-27b", model_spec_in(&qwen38_layout(), None))
}

/// Qwen3.8-27B with `--enable-device-vision-cache`: its plan plus the
/// embedding leaf, which holds 128 rows a page at TP1.
pub fn qwen38_images() -> Model {
    Model::new(
        "qwen38-27b+img",
        model_spec_in(&qwen38_layout(), Some(QWEN38_HIDDEN)),
    )
}

/// Whether `spec` declares the embedding leaf, which only image traffic uses.
pub fn has_images(spec: &KvSpec) -> bool {
    spec.leaves
        .iter()
        .any(|l| l.class.kind() == LeafKind::Embedding)
}

/// DeepSeek-V4.1-Flash's cache geometry: six MLA-shaped leaves in the graph's
/// order (`swa`, `c2a`, `c2a_state`, `idx_c2a`, `c1a`, `idx_c1a`) at their raw
/// record pitches (528-byte MXFP8 window, 288-byte NVFP4 zones, 68-byte MXFP4
/// index keys), the request-private 128-token window, and the compressor's
/// 8-row fp32 state ring. The index keys and the ring opt into 16-byte stride
/// alignment.
fn dsv41_layout() -> KVCacheLayout {
    // One MLA-shaped record `g<i>` of `num_layers` rows of `row_bytes` a
    // slot, `slots` slots a 128-token page.
    let packed = |i: usize, num_layers: usize, row_bytes: usize, slots: usize| {
        let id = format!("g{i}.full");
        MLAKVCache {
            name: format!("g{i}"),
            dtype: "uint8".into(),
            num_layers,
            held_layers: None,
            num_q_heads: 64,
            head_dim: row_bytes,
            v_head_dim: None,
            window_size: None,
            slots_per_page: slots,
            sparse_indices_stride: None,
            sparse_kv_form: None,
            stride_alignment: None,
            scratch: false,
            kvcache_quant_config: None,
            speculative_method: None,
            num_draft_tokens: 0,
            leaves: vec![leaf(&id, KVPoolGroup::Full, num_layers * slots * row_bytes)],
            context_parallel: None,
            dispatch: None,
        }
    };
    let aligned = |mut cache: MLAKVCache| {
        cache.stride_alignment = Some(16);
        cache.leaves[0].stride_alignment = Some(16);
        cache
    };
    // The request-private 128-token window.
    let mut window = packed(0, 43, 528, 128);
    window.window_size = Some(128);
    window.leaves[0] = KVPoolLeaf {
        leaf_id: "g0.window".into(),
        group: KVPoolGroup::SlidingWindow,
        window_size: Some(128),
        request_private: true,
        ..window.leaves[0].clone()
    };
    // The compressor's 8-row fp32 state ring.
    let mut ring = aligned(packed(2, 3, 2 * 512, 8));
    ring.dtype = "float32".into();
    ring.scratch = true;
    ring.leaves[0] = KVPoolLeaf {
        leaf_id: "g2.ring".into(),
        group: KVPoolGroup::Scratch,
        bytes_per_page: 3 * 8 * 2 * 512 * 4,
        ..ring.leaves[0].clone()
    };
    KVCacheLayout {
        page_size: 128,
        caches: [
            window,
            packed(1, 3, 288, 64),
            ring,
            aligned(packed(3, 3, 68, 64)),
            packed(4, 1, 288, 128),
            aligned(packed(5, 1, 68, 128)),
        ]
        .into_iter()
        .map(KVCache::Mla)
        .collect(),
    }
}

/// DeepSeek-V4.1-Flash as served DP4 attention with EP4 experts: one TP1
/// replica's 128-token sliding window beside compressed zones and their index
/// keys, under 1 KB of KV per token outside the window, and the compressor's
/// 8-row state ring.
fn dsv41_flash(name: &'static str) -> Model {
    // About 13 MB per 8K-token request (two window pages and 7 MB of zone
    // pages), so 1.25 GiB caches about a hundred, as 64 GiB does for the
    // others.
    Model {
        pool_bytes: 5 * GIB / 4,
        smoke_pool_bytes: GIB,
        ..Model::new(name, model_spec_in(&dsv41_layout(), None))
    }
}

/// DeepSeek-V4.1-Flash with bounded replay: the window and the state ring are
/// request-private, so a hit is the compressed pages alone and the request
/// recomputes the window's 128 tokens before it to rebuild both.
pub fn dsv41_replay() -> Model {
    let mut m = dsv41_flash("dsv41-replay");
    for l in &mut m.spec.leaves {
        if let LeafClass::Window { caching, .. } = &mut l.class
            && *caching == Caching::Shared
        {
            *caching = Caching::Private;
        }
    }
    m.replay_tokens = 128;
    m
}

/// DeepSeek-V4.1-Flash without bounded replay: the window is shared and the
/// state ring is checkpointed as recurrent state, so a hit ends on a rung and
/// recomputes nothing.
pub fn dsv41_recurrent() -> Model {
    let mut m = dsv41_flash("dsv41-rec");
    for (i, l) in m.spec.leaves.iter_mut().enumerate() {
        if let LeafClass::Window { caching, .. } = &mut l.class {
            *caching = Caching::Shared;
        }
        if let LeafClass::PagedScratch { .. } = l.class {
            // One ring a row: the pool's rows are the ring's three layers.
            l.class = LeafClass::Recurrent {
                rows: Some(RowTable {
                    pool: u32::try_from(i).expect("leaf index"),
                    layers: 3,
                }),
                couple: None,
                checkpoint: InForwardCheckpoint::None,
            };
        }
    }
    m
}

/// Huge pages one request of `tokens` tokens holds, summed over leaves.
pub fn huge_per_request(p: &Plan, tokens: u32) -> f64 {
    let pages = tokens.div_ceil(p.page_size);
    p.leaves
        .iter()
        .map(|l| {
            let n = match l.class.kind() {
                LeafKind::Full => pages,
                LeafKind::Window { tokens: w } => pages.min(w.div_ceil(p.page_size) + 1),
                LeafKind::Recurrent | LeafKind::Scratch => 2,
                LeafKind::Embedding => 0,
            };
            f64::from(n) / f64::from(l.ratio)
        })
        .sum()
}

/// A plan of `spec` to read page geometry from, never allocated. Boot check B
/// needs the pool to hold one maximum-length request, which a drafter's leaf at
/// 1M tokens does not in `POOL_BYTES`: take the smallest multiple that plans.
pub fn probe_plan(spec: &KvSpec) -> Plan {
    let mut last = None;
    for scale in [1, 2, 4] {
        match plan(spec, scale * POOL_BYTES) {
            Ok(p) => return p,
            Err(e) => last = Some(e),
        }
    }
    panic!("plan: {}", last.expect("a plan was tried"));
}

pub fn plan_for(spec: &KvSpec, pool_bytes: u64, rows: usize) -> Plan {
    let mut p = plan(spec, pool_bytes).unwrap_or_else(|e| panic!("plan: {e}"));
    p.max_batch_size = p.max_batch_size.max(rows as u32 + 1);
    p
}

#[derive(Clone, Copy)]
pub struct Stat {
    pub mean: f64,
    pub p50: f64,
    pub p99: f64,
}

pub fn stat(v: &[u64]) -> Stat {
    let mut v = v.to_vec();
    v.sort_unstable();
    let mean = v.iter().sum::<u64>() as f64 / v.len().max(1) as f64;
    let at = |q: f64| {
        v.get(((v.len() as f64 * q) as usize).min(v.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0) as f64
    };
    Stat {
        mean,
        p50: at(0.5),
        p99: at(0.99),
    }
}

/// Measurements for `--json`, read by `internal/tools/kv-bench-compare`. A
/// record is one operation of one configuration; times are nanoseconds.
#[derive(Default)]
pub struct Records(Vec<serde_json::Value>);

impl Records {
    pub fn samples(&mut self, config: &str, op: &str, v: &[u64]) {
        let s = stat(v);
        self.0.push(serde_json::json!({
            "config": config, "op": op, "n": v.len(),
            "mean_ns": s.mean, "p50_ns": s.p50, "p99_ns": s.p99,
        }));
    }

    /// A single best-of-rounds value, which has no distribution.
    pub fn value(&mut self, config: &str, op: &str, n: u64, ns: f64) {
        self.0.push(serde_json::json!({
            "config": config, "op": op, "n": n, "mean_ns": ns,
        }));
    }

    pub fn write(&self, path: &str, bench: &str) {
        let doc = serde_json::json!({ "schema": 1, "bench": bench, "records": self.0 });
        std::fs::write(
            path,
            serde_json::to_string_pretty(&doc).expect("serializes"),
        )
        .unwrap_or_else(|e| panic!("write {path}: {e}"));
    }
}

pub fn fresh_admit(id: ReqId, tokens: &[u32]) -> Admit<'_> {
    Admit {
        id,
        tokens,
        media: &[],
        through: tokens.len() as u32,
        presence: None,
        peer: None,
    }
}

/// Admit `tokens` with no prefix hit, as a decoder's import does, publish
/// them and release the request: its pages over an already cached prefix are
/// duplicates and free, the rest hang below that prefix's chain.
pub fn import_and_finish(eng: &mut Engine, id: ReqId, tokens: &[u32]) {
    eng.try_admit(&fresh_admit(id, tokens), AdmitCtx::import(false))
        .unwrap_or_else(|e| panic!("admit {id:?}: {e}"));
    let end = tokens.len() as u32;
    eng.stamp(&Stamp {
        id,
        forward: id.0,
        start_tokens: 0,
        end_tokens: end,
        phase: Phase::Prefill,
        speculative: false,
    });
    std::hint::black_box(eng.take_ops());
    eng.retire(id, id.0, tokens, end);
    if let Some(l) = eng.release(id, Release::Finish) {
        eng.drop_lease(l);
    }
}

/// Wall time of each operation kind, in nanoseconds.
#[derive(Default)]
pub struct Samples {
    /// `try_admit` of a fresh prompt: hit, allocation, eviction.
    pub admit: Vec<u64>,
    /// The prefill forward's stamp and retire: publishing the prompt.
    pub commit: Vec<u64>,
    /// One decode step over every row, divided by the rows: step grant,
    /// grows, stamps, step metadata, retires.
    pub decode_row: Vec<u64>,
    /// `release` plus dropping its lease: the pages turn cached.
    pub release: Vec<u64>,
}

pub const OPS: [&str; 4] = ["admit", "commit", "decode/row", "release"];

pub fn ops(s: &Samples) -> [&[u64]; 4] {
    [&s.admit, &s.commit, &s.decode_row, &s.release]
}
