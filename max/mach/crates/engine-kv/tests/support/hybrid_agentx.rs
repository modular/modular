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
//! Registry-backed byte-cost and divergence-depth `AgentX`-like traffic.
#![allow(clippy::cast_precision_loss)] // Presentation of bounded fixture counters.

use std::collections::HashMap;

use engine_kv::pool::{
    Admit, AdmitCtx, Engine, EngineConfig, Release, ReqId, check_invariants, plan,
    recurrent::{Phase, Stamp},
    spec::{CoupleId, InForwardCheckpoint, KvSpec, LeafClass, LeafKind},
    testing::TestSpec,
};
use serde_json::Value;

pub const GIB: u64 = 1 << 30;
/// Gemma-4-31B's TP1 plan as the registry derives it: a 1024-token sliding
/// window beside full attention, on 128-token pages.
const GEMMA_4_31B_PLAN: &str = r#"{
    "page_size": 128,
    "huge_bytes": 104857600,
    "leaves": [
        {"kind": "Window { tokens: 1024 }", "bytes": 104857600, "replicated": false, "couple": null, "ratio": 1},
        {"kind": "Full", "bytes": 10485760, "replicated": false, "couple": null, "ratio": 10}
    ]
}"#;
/// MiniMax-M3 NVFP4's TP1 plan as the registry derives it: three
/// full-attention leaves on 128-token pages.
const MINIMAX_M3_PLAN: &str = r#"{
    "page_size": 128,
    "huge_bytes": 14942208,
    "leaves": [
        {"kind": "Full", "bytes": 786432, "replicated": false, "couple": null, "ratio": 19},
        {"kind": "Full", "bytes": 14942208, "replicated": false, "couple": null, "ratio": 1},
        {"kind": "Full", "bytes": 1867776, "replicated": false, "couple": null, "ratio": 8}
    ]
}"#;
/// Qwen3.8-27B NVFP4's TP1 plan, pinned here: full attention beside a coupled
/// gated-DeltaNet conv and recurrent state pool, on 256-token pages.
const QWEN3_8_PLAN: &str = r#"{
    "page_size": 256,
    "huge_bytes": 754974720,
    "leaves": [
        {"kind": "Full", "bytes": 16777216, "replicated": false, "couple": null, "ratio": 45},
        {"kind": "Recurrent", "bytes": 2949120, "replicated": false, "couple": 0, "ratio": 256},
        {"kind": "Recurrent", "bytes": 75497472, "replicated": false, "couple": 0, "ratio": 10}
    ]
}"#;
/// Llama-3.1-8B's TP1 plan, pinned here: one full-attention leaf on 128-token
/// pages.
const LLAMA_3_1_PLAN: &str = r#"{
    "page_size": 128,
    "huge_bytes": 16777216,
    "leaves": [
        {"kind": "Full", "bytes": 16777216, "replicated": false, "couple": null, "ratio": 1}
    ]
}"#;
/// MiMo-V2.6-Flash's TP4 plan, pinned here: a 128-token sliding window beside
/// full attention, on 128-token pages.
const MIMO_TP4_PLAN: &str = r#"{
    "page_size": 128,
    "huge_bytes": 30670848,
    "leaves": [
        {"kind": "Window { tokens: 128 }", "bytes": 10223616, "replicated": false, "couple": null, "ratio": 3},
        {"kind": "Full", "bytes": 1179648, "replicated": false, "couple": null, "ratio": 26}
    ]
}"#;
/// Beam-1.0-501B-A23B with the `DFlash2` drafter at TP4 and FP8 target KV
/// (the registry's `plan+dflash2@4` derives BF16 target KV): the
/// target's 512-token window and full attention beside the drafter's
/// 4096-token window, on 128-token pages. A window snapshot (4 target plus 32
/// draft pages) costs about 32 MB, against about 9 MB of full-attention KV
/// for a typical `AgentX` turn.
const BEAM_DFLASH2_FP8_TP4_PLAN: &str = r#"{
    "page_size": 128,
    "huge_bytes": 253624320,
    "leaves": [
        {"kind": "Window { tokens: 512 }", "bytes": 2818048, "replicated": false, "couple": null, "ratio": 90},
        {"kind": "Full", "bytes": 589824, "replicated": false, "couple": null, "ratio": 430},
        {"kind": "Window { tokens: 4096 }", "bytes": 655360, "replicated": false, "couple": null, "ratio": 387, "draft": true}
    ]
}"#;
/// [`BEAM_DFLASH2_FP8_TP4_PLAN`]'s full-attention leaf alone: the control
/// that shows how much of a hit-rate loss the window leaves cost.
const BEAM_FULL_ONLY_PLAN: &str = r#"{
    "page_size": 128,
    "huge_bytes": 253624320,
    "leaves": [
        {"kind": "Full", "bytes": 589824, "replicated": false, "couple": null, "ratio": 430}
    ]
}"#;
/// GLM-5.3-Flash's TP8 plan per device, copied from the `kv_cache` record of
/// its MTP (K = 5), FP8-KV export: 12 sparse-MLA layers (the MTP layer's
/// included) of a 576-wide FP8 latent, and the FP8 indexer with its f32 scales
/// (two leaves in the export, folded into one here since they always move
/// together; its page is 27 rows of 2 KiB), as full
/// leaves, then the coupled recurrent leaves: 34 KDA layers' f32 conv
/// window and state, and the indexer's bf16 tail ring. The MTP verify ring is
/// scratch and never cached, so it is left out. The huge page is the leaves'
/// LCM, 0.45 GiB, as the export's; a rung (19.1 MB) costs about 22 pages of
/// latent KV. As the export declares, the KDA conv and state are written at
/// in-forward checkpoints (two a row) and the tail ring is empty at a page
/// boundary, so a prompt is not cut at its last page boundary.
const GLM_5_3_FLASH_TP8_PLAN: &str = r#"{
    "page_size": 128,
    "huge_bytes": 481296384,
    "leaves": [
        {"kind": "Full", "bytes": 884736, "replicated": true, "couple": null, "ratio": 544},
        {"kind": "Full", "bytes": 55296, "replicated": true, "couple": null, "ratio": 8704, "row_bytes": 2048},
        {"kind": "Recurrent", "bytes": 1253376, "replicated": false, "couple": 0, "ratio": 384, "checkpoint": "written", "granularity": 1},
        {"kind": "Recurrent", "bytes": 17825792, "replicated": false, "couple": 0, "ratio": 27, "checkpoint": "written", "granularity": 32},
        {"kind": "Recurrent", "bytes": 24576, "replicated": false, "couple": 0, "ratio": 19584, "checkpoint": "empty_at_page_boundary"}
    ]
}"#;
const LEAF_NAMES: [&str; 8] = [
    "leaf0", "leaf1", "leaf2", "leaf3", "leaf4", "leaf5", "leaf6", "leaf7",
];

#[derive(Clone, Copy, Debug)]
pub enum Model {
    Llama,
    Gemma,
    Qwen,
    MiniMax,
    Mimo,
    #[allow(dead_code)] // Used by the session simulator only.
    Glm53Flash,
    #[allow(dead_code)] // Used by the session simulator only.
    BeamDflash2,
    #[allow(dead_code)] // Used by the session simulator only.
    BeamFullOnly,
}
impl Model {
    pub fn name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Gemma => "gemma4",
            Self::Qwen => "qwen3_8",
            Self::MiniMax => "minimax",
            Self::Mimo => "mimo_tp4",
            Self::Glm53Flash => "glm53_flash",
            Self::BeamDflash2 => "beam_dflash2",
            Self::BeamFullOnly => "beam_full_only",
        }
    }
    /// The plan this model replays, pinned here.
    fn plan(self) -> &'static str {
        match self {
            Self::Llama => LLAMA_3_1_PLAN,
            Self::Qwen => QWEN3_8_PLAN,
            Self::Gemma => GEMMA_4_31B_PLAN,
            Self::MiniMax => MINIMAX_M3_PLAN,
            Self::Mimo => MIMO_TP4_PLAN,
            Self::Glm53Flash => GLM_5_3_FLASH_TP8_PLAN,
            Self::BeamDflash2 => BEAM_DFLASH2_FP8_TP4_PLAN,
            Self::BeamFullOnly => BEAM_FULL_ONLY_PLAN,
        }
    }
    pub fn geometry(self) -> Geometry {
        let record: Value = serde_json::from_str(self.plan()).expect("pinned plan JSON");
        let record = &record;
        let page =
            u32::try_from(record["page_size"].as_u64().expect("page size")).expect("page fits");
        let mut builder = TestSpec::new()
            .page_size(page)
            .max_seq_len(1_048_576)
            .max_batch(4);
        let leaves = record["leaves"].as_array().expect("leaves");
        for (index, leaf) in leaves.iter().enumerate() {
            let name = LEAF_NAMES[index];
            let kind = leaf["kind"].as_str().expect("kind");
            builder = if kind == "Full" {
                builder.full(name, 1)
            } else if kind == "Recurrent" {
                builder.recurrent(name, 1)
            } else {
                let tokens: u32 = kind
                    .strip_prefix("Window { tokens: ")
                    .and_then(|s| s.strip_suffix(" }"))
                    .expect("window kind")
                    .parse()
                    .expect("window tokens");
                builder.window(name, tokens, 1)
            };
            if leaf["draft"].as_bool() == Some(true) {
                builder = builder.draft();
            }
        }
        let mut spec = builder.spec();
        for (leaf, source) in spec.leaves.iter_mut().zip(leaves) {
            leaf.data_bytes = source["bytes"].as_u64().expect("leaf bytes");
            if let Some(row) = source["row_bytes"].as_u64() {
                leaf.row_bytes = row;
            }
            leaf.replicated_across_tp = source["replicated"].as_bool().expect("replication");
            if let LeafClass::Recurrent {
                couple, checkpoint, ..
            } = &mut leaf.class
            {
                *couple = source["couple"]
                    .as_u64()
                    .map(|id| CoupleId(u16::try_from(id).expect("couple fits")));
                *checkpoint = match source["checkpoint"].as_str() {
                    None | Some("none") => InForwardCheckpoint::None,
                    Some("empty_at_page_boundary") => InForwardCheckpoint::EmptyAtPageBoundary,
                    Some("written") => InForwardCheckpoint::Written {
                        granularity: u32::try_from(
                            source["granularity"].as_u64().expect("written granularity"),
                        )
                        .expect("granularity fits"),
                        slots: 2,
                    },
                    Some(other) => panic!("unknown checkpoint mode {other}"),
                };
            }
        }
        let huge_bytes = record["huge_bytes"].as_u64().expect("huge bytes");
        let ratios: Vec<u32> = leaves
            .iter()
            .map(|leaf| u32::try_from(leaf["ratio"].as_u64().expect("ratio")).expect("ratio fits"))
            .collect();
        Geometry {
            spec,
            page,
            huge_bytes,
            ratios,
        }
    }
}

pub struct Geometry {
    spec: KvSpec,
    pub page: u32,
    pub huge_bytes: u64,
    ratios: Vec<u32>,
}
impl Geometry {
    #[allow(dead_code)] // Used by the session simulator only.
    pub fn spec(&self) -> &KvSpec {
        &self.spec
    }
    pub fn capacity(&self, arena_bytes: u64) -> u64 {
        (arena_bytes / self.huge_bytes).saturating_sub(1)
    }
    pub fn scaled_capacity(&self, full_pages: u64) -> u64 {
        let full_bytes: u64 = self
            .spec
            .leaves
            .iter()
            .filter(|l| l.class.kind() == LeafKind::Full)
            .map(|l| l.data_bytes)
            .sum();
        // CI shrinks capacity, not the registered page bytes or ratios.
        let desired = (full_pages * full_bytes).div_ceil(self.huge_bytes);
        let minimum = 2 * self
            .spec
            .leaves
            .iter()
            .map(|leaf| match leaf.class.kind() {
                LeafKind::Full => (256 * leaf.data_bytes).div_ceil(self.huge_bytes),
                LeafKind::Window { tokens } => (u64::from(tokens.div_ceil(self.page))
                    * leaf.data_bytes)
                    .div_ceil(self.huge_bytes),
                _ => 2,
            })
            .sum::<u64>()
            + 8;
        desired.max(minimum)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Workload {
    AgentBranches,
    LongChat,
    RootChurn,
    AnchorBoundary,
    SharedSystem,
    DelayedReturn,
}
impl Workload {
    pub fn name(self) -> &'static str {
        match self {
            Self::AgentBranches => "agent_branches",
            Self::LongChat => "long_chat",
            Self::RootChurn => "root_churn",
            Self::AnchorBoundary => "anchor_boundary",
            Self::SharedSystem => "shared_system",
            Self::DelayedReturn => "delayed_return",
        }
    }
}

#[derive(Clone, Copy)]
pub struct Shape {
    pub sessions: usize,
    pub turns: u32,
    pub initial_pages: u32,
    pub growth_pages: u32,
    pub cold_pages: u32,
    pub cold_requests: u32,
    pub workload: Workload,
}
impl Shape {
    pub const TEST: Self = Self {
        sessions: 3,
        turns: 3,
        initial_pages: 80,
        growth_pages: 16,
        cold_pages: 48,
        cold_requests: 1,
        workload: Workload::AgentBranches,
    };
    pub fn for_workload(workload: Workload) -> Self {
        match workload {
            Workload::AgentBranches => Self::TEST,
            Workload::LongChat => Self {
                sessions: 4,
                turns: 6,
                initial_pages: 120,
                growth_pages: 56,
                cold_pages: 16,
                cold_requests: 1,
                workload,
            },
            Workload::RootChurn => Self {
                sessions: 4,
                turns: 4,
                initial_pages: 64,
                growth_pages: 8,
                cold_pages: 96,
                cold_requests: 2,
                workload,
            },
            Workload::AnchorBoundary => Self {
                sessions: 3,
                turns: 3,
                initial_pages: 160,
                growth_pages: 8,
                cold_pages: 64,
                workload,
                ..Self::TEST
            },
            Workload::SharedSystem => Self {
                sessions: 6,
                turns: 3,
                initial_pages: 80,
                growth_pages: 8,
                cold_pages: 48,
                workload,
                ..Self::TEST
            },
            Workload::DelayedReturn => Self {
                sessions: 3,
                turns: 2,
                initial_pages: 64,
                growth_pages: 4,
                cold_pages: 32,
                cold_requests: 4,
                workload,
            },
        }
    }
    fn growth(self, turn: u32) -> u32 {
        if self.workload == Workload::LongChat {
            // Scaled proportions from the multi-turn-log-normal workload:
            // initial ~15k, increments ~7k, output ~460, system ratio .5.
            (self.growth_pages * [1, 4, 2, 1, 3, 1][turn as usize % 6]).div_ceil(2)
        } else {
            self.growth_pages
        }
    }
    fn max_pages(self) -> u32 {
        (self.initial_pages
            + (1..self.turns)
                .map(|turn| self.growth(turn) + 4)
                .sum::<u32>()
            + 12)
            .max(self.cold_pages + 4)
    }
    fn cohort_requests(self) -> usize {
        (if self.workload == Workload::LongChat {
            1
        } else {
            3
        }) + self.cold_requests as usize
    }
}

pub struct Request {
    pages: Vec<u32>,
    prompt_pages: u32,
    oracle_pages: u32,
    release_after: usize,
    class: usize,
}
struct Trace {
    requests: Vec<Request>,
}
struct Builder {
    requests: Vec<Request>,
    trie: HashMap<(usize, u32), usize>,
    next: u32,
    nodes: usize,
}
impl Builder {
    fn append(&mut self, pages: &mut Vec<u32>, count: u32) {
        for _ in 0..count {
            self.next += 1;
            pages.push(self.next);
        }
    }
    fn push(&mut self, mut pages: Vec<u32>, hold: usize, class: usize) -> Vec<u32> {
        let prompt_pages = u32::try_from(pages.len()).expect("prompt pages");
        let mut parent = 0;
        let mut oracle_pages = 0;
        for page in &pages {
            if let Some(node) = self.trie.get(&(parent, *page)) {
                parent = *node;
                oracle_pages += 1;
            } else {
                break;
            }
        }
        oracle_pages = oracle_pages.min(prompt_pages - 1);
        self.append(&mut pages, 4);
        let mut parent = 0;
        for page in &pages {
            parent = *self.trie.entry((parent, *page)).or_insert_with(|| {
                self.nodes += 1;
                self.nodes
            });
        }
        self.requests.push(Request {
            pages: pages.clone(),
            prompt_pages,
            oracle_pages,
            release_after: self.requests.len() + hold,
            class,
        });
        pages
    }
}

// Prefix oracle is a separate page-ID trie, independent of engine hashes,
// residency and anchor policy. Materializing one request bounds token RAM.
fn trace(shape: Shape) -> Trace {
    let mut builder = Builder {
        requests: Vec::new(),
        trie: HashMap::new(),
        next: 0,
        nodes: 0,
    };
    let mut parents = vec![Vec::new(); shape.sessions];
    let mut system = Vec::new();
    if matches!(shape.workload, Workload::LongChat | Workload::SharedSystem) {
        builder.append(&mut system, shape.initial_pages / 2);
    }
    for parent in &mut parents {
        parent.extend_from_slice(&system);
        builder.append(
            parent,
            shape.initial_pages - u32::try_from(system.len()).expect("system pages"),
        );
    }
    for turn in 0..shape.turns {
        for position in 0..shape.sessions {
            let session = if shape.workload == Workload::LongChat && turn % 2 == 1 {
                shape.sessions - 1 - position
            } else {
                position
            };
            let parent = &mut parents[session];
            if turn > 0 {
                builder.append(parent, shape.growth(turn));
            }
            let branches = shape.workload != Workload::LongChat;
            *parent = builder.push(parent.clone(), if branches { 2 } else { 0 }, 0);
            let pages = u32::try_from(parent.len()).expect("pages");
            if branches {
                for (branch, hold) in [(0, 1), (1, 0)] {
                    let class =
                        1 + (usize::try_from(turn).expect("small turn") + session + branch) % 3;
                    let depth = if shape.workload == Workload::AnchorBoundary {
                        let depths = [
                            7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 69, 70, 71, 127, 128, 129,
                        ];
                        depths[(turn as usize * shape.sessions * 2 + session * 2 + branch)
                            % depths.len()]
                        .min(pages - 1)
                    } else {
                        match class {
                            1 => pages / 4,
                            2 => pages / 2,
                            _ => pages - 1,
                        }
                    };
                    let mut child = parent[..depth as usize].to_vec();
                    builder.append(&mut child, 4);
                    builder.push(child, hold, class);
                }
            }
            for _ in 0..shape.cold_requests {
                let mut cold = Vec::new();
                builder.append(&mut cold, shape.cold_pages);
                builder.push(cold, 0, 4);
            }
        }
    }
    Trace {
        requests: builder.requests,
    }
}

#[derive(Default)]
pub struct Report {
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub oracle_tokens: u64,
    pub by_class: [(u64, u64); 5],
    pub evictions: u64,
}
impl Report {
    pub fn hit_rate(&self) -> f64 {
        self.cached_tokens as f64 / self.prompt_tokens as f64
    }
}

/// Uses only APIs shared by the base, byte-priced anchors, and intrusive LRU.
pub fn replay(model: Model, capacity: u64, shape: Shape, validate: bool) -> Report {
    replay_with_validation_stride(model, capacity, shape, usize::from(validate))
}

/// Keep lifecycle checks at each idle boundary. Larger tests sample the full
/// structural scan every N complete cohorts and at completion. Zero skips
/// validation; one preserves the smaller tests' full checks at every boundary.
#[allow(clippy::too_many_lines)] // Keep the cache lifecycle visible together.
pub fn replay_with_validation_stride(
    model: Model,
    capacity: u64,
    shape: Shape,
    validation_stride: usize,
) -> Report {
    let geometry = model.geometry();
    let page = geometry.page;
    let mut spec = geometry.spec.clone();
    spec.max_seq_len = shape.max_pages() * page;
    // `capacity` usable huge pages beside each leaf's pinned one.
    let pinned = spec.leaves.len() as u64;
    let physical =
        plan(&spec, (capacity + pinned) * geometry.huge_bytes).expect("registry geometry plans");
    assert_eq!(
        physical.leaves.iter().map(|l| l.ratio).collect::<Vec<_>>(),
        geometry.ratios
    );
    let mut engine = Engine::new(physical, EngineConfig::default());
    let trace = trace(shape);
    let requests = trace.requests;
    let mut report = Report::default();
    let mut pending = Vec::new();
    let mut forward = 0;
    for (index, request) in requests.iter().enumerate() {
        let cohort = index / shape.cohort_requests() + 1;
        let validate = validation_stride > 0
            && (validation_stride == 1
                || cohort.is_multiple_of(validation_stride)
                || index + 1 == requests.len());
        let tokens: Vec<u32> = request
            .pages
            .iter()
            .flat_map(|id| {
                let start = id.checked_mul(page).expect("fixture tokens fit u32");
                (0..page).map(move |offset| start + offset)
            })
            .collect();
        let prompt_len = request.prompt_pages * page;
        let id = ReqId(u64::try_from(index + 1).expect("small fixture"));
        let adm = Admit {
            id,
            tokens: &tokens[..prompt_len as usize],
            media: &[],
            through: 8 * page,
            presence: None,
            peer: None,
        };
        let admitted = engine
            .try_admit(&adm, AdmitCtx::default())
            .unwrap_or_else(|error| {
                panic!(
                    "{} capacity {capacity} request {index}: {error}",
                    model.name()
                )
            });
        assert_eq!(engine.seated(), pending.len() + 1);
        if validate {
            check_invariants(&engine)
                .unwrap_or_else(|error| panic!("request {index} admission: {error}"));
        }
        assert!(
            admitted.cached_tokens <= request.oracle_pages * page,
            "false hit at {index}"
        );
        let total = u32::try_from(tokens.len()).expect("fixture fits u32");
        let mut computed = admitted.cached_tokens;
        while computed < total {
            let prefill = computed < prompt_len;
            let end = if prefill {
                engine.chunk_hint(id, (computed + 8 * page).min(prompt_len))
            } else {
                (computed + page).min(total)
            };
            engine.grow(id, end, computed).unwrap_or_else(|error| {
                panic!(
                    "{} capacity {capacity} request {index} grow {computed}..{end}: {error}",
                    model.name()
                )
            });
            forward += 1;
            engine.stamp(&Stamp {
                id,
                forward,
                start_tokens: computed,
                end_tokens: end,
                phase: if prefill {
                    Phase::Prefill
                } else {
                    Phase::Decode
                },
                speculative: false,
            });
            engine.retire(id, forward, &tokens, end);
            computed = end;
        }
        pending.push((id, request.release_after));
        pending.retain(|(finished, after)| {
            if *after > index {
                return true;
            }
            if let Some(lease) = engine.release(*finished, Release::Finish) {
                engine.drop_lease(lease);
            }
            false
        });
        engine.take_ops();
        engine.take_events();
        report.prompt_tokens += u64::from(prompt_len);
        report.cached_tokens += u64::from(admitted.cached_tokens);
        report.oracle_tokens += u64::from(request.oracle_pages * page);
        let class = &mut report.by_class[request.class];
        class.0 += u64::from(prompt_len);
        class.1 += u64::from(admitted.cached_tokens);
        assert_eq!(engine.seated(), pending.len());
        if pending.is_empty() {
            assert_eq!(engine.seated(), 0);
            assert_eq!(engine.outstanding_leases(), 0);
            assert!(engine.usage().leaves.iter().all(|leaf| leaf.active == 0));
        }
    }
    assert!(pending.is_empty());
    if validation_stride > 0 {
        check_invariants(&engine).unwrap_or_else(|error| panic!("final pool: {error}"));
    }
    report.evictions = engine.stats().evictions.values().sum::<u64>();
    report
}
