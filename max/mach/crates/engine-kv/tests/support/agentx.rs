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
//! Deterministic, scaled `AgentX`-like cache traffic, not the published `AgentX` trace.

// Ratios are presentation-only; fixture token counts fit exactly in f64.
#![allow(clippy::cast_precision_loss)]

use engine_kv::pool::{
    Admit, AdmitCtx, EngineConfig, Release, ReqId, check_invariants,
    recurrent::{Phase, Stamp},
    testing::TestSpec,
};

pub const PAGE: u32 = 16;
pub const BASE_CAPACITY: u64 = 96;

#[derive(Clone, Copy, Debug)]
pub enum Geometry {
    Full,
    Window,
    Recurrent,
}

impl Geometry {
    pub const ALL: [Self; 3] = [Self::Full, Self::Window, Self::Recurrent];

    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Window => "full_swa",
            Self::Recurrent => "full_swa_recurrent",
        }
    }

    fn spec(self) -> TestSpec {
        let spec = TestSpec::new().full("full", 2).max_seq_len(512);
        match self {
            Self::Full => spec,
            Self::Window => spec.window("swa", 32, 1),
            Self::Recurrent => spec
                .window("swa", 32, 1)
                .recurrent_pair("conv", 1, "state", 2),
        }
    }
}

pub struct Request {
    pub tokens: Vec<u32>,
    pub prompt_len: u32,
    pub oracle_tokens: u32,
    pub release_after: usize,
}

fn append(tokens: &mut Vec<u32>, count: u32, sequence: &mut u32) {
    for _ in 0..count {
        *sequence = sequence.wrapping_add(1);
        tokens.push(*sequence);
    }
}

/// Fixed request order models tool waits by running other sessions and cold
/// traffic before returning to a parent. Unique tokens prevent accidental hits.
pub fn trace() -> Vec<Request> {
    let mut sequence = 42;
    let mut parents = vec![Vec::new(); 4];
    for parent in &mut parents {
        append(parent, 6 * PAGE, &mut sequence);
    }
    let mut requests = Vec::new();
    let mut history: Vec<Vec<u32>> = Vec::new();
    let mut push = |mut tokens: Vec<u32>, sequence: &mut u32, hold_for: usize| {
        let prompt_len = u32::try_from(tokens.len()).expect("small fixture");
        let oracle_tokens = history
            .iter()
            .map(|previous| {
                let common = previous
                    .iter()
                    .zip(&tokens)
                    .take_while(|(a, b)| a == b)
                    .count();
                // Not floored to a page: exact-end tails resume mid-page.
                u32::try_from(common)
                    .expect("small fixture")
                    .min(prompt_len - 1)
            })
            .max()
            .unwrap_or(0);
        append(&mut tokens, PAGE, sequence);
        history.push(tokens.clone());
        let release_after = requests.len() + hold_for;
        requests.push(Request {
            tokens: tokens.clone(),
            prompt_len,
            oracle_tokens,
            release_after,
        });
        tokens
    };
    for turn in 0..8 {
        for parent in &mut parents {
            if turn > 0 {
                append(parent, PAGE + (turn % 2), &mut sequence);
            }
            *parent = push(parent.clone(), &mut sequence, 2);
            // Two children share the parent's computed prefix but diverge at the
            // tool response. Their outputs never contaminate the parent history.
            for hold_for in [1, 0] {
                let mut child = parent.clone();
                append(&mut child, 2 * PAGE + 1, &mut sequence);
                push(child, &mut sequence, hold_for);
            }
            let mut cold = Vec::new();
            append(&mut cold, 8 * PAGE + 3, &mut sequence);
            push(cold, &mut sequence, 0);
        }
    }
    requests
}

pub struct Report {
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub evictions: u64,
}

impl Report {
    pub fn hit_rate(&self) -> f64 {
        self.cached_tokens as f64 / self.prompt_tokens as f64
    }
}

/// Replay deterministic cache traffic through the GPU-free pool engine.
#[allow(clippy::too_many_lines)] // Keep the cache lifecycle visible in one place.
pub fn replay(geometry: Geometry, capacity: u64, validate: bool) -> Report {
    let spec = geometry.spec();
    let mut engine = spec.engine_with(capacity, EngineConfig::default());
    let requests = trace();
    let mut pending_releases = Vec::new();
    let mut report = Report {
        prompt_tokens: 0,
        cached_tokens: 0,
        evictions: 0,
    };
    let mut forward = 0;
    for (index, request) in requests.iter().enumerate() {
        let id = ReqId(u64::try_from(index + 1).expect("small fixture"));
        let adm = Admit {
            id,
            tokens: &request.tokens[..request.prompt_len as usize],
            media: &[],
            through: PAGE,
            presence: None,
            peer: None,
        };
        let admitted = engine
            .try_admit(&adm, AdmitCtx::default())
            .unwrap_or_else(|error| {
                panic!(
                    "{} capacity {capacity} request {index}: {error}",
                    geometry.name()
                )
            });
        report.prompt_tokens += u64::from(request.prompt_len);
        report.cached_tokens += u64::from(admitted.cached_tokens);
        assert!(
            admitted.cached_tokens <= request.oracle_tokens,
            "false cache hit at {index}"
        );
        let total = u32::try_from(request.tokens.len()).expect("small fixture");
        let mut computed = admitted.cached_tokens;
        while computed < total {
            let prefill = computed < request.prompt_len;
            let end = if prefill {
                engine.chunk_hint(id, (computed + PAGE).min(request.prompt_len))
            } else {
                computed + 1
            };
            engine.grow(id, end, computed).unwrap_or_else(|error| {
                panic!(
                    "{} capacity {capacity} request {index} grow {computed}..{end}: {error}",
                    geometry.name()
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
            engine.retire(id, forward, &request.tokens, end);
            computed = end;
        }
        pending_releases.push((id, request.release_after));
        pending_releases.retain(|(finished, after)| {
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
        if validate {
            check_invariants(&engine).unwrap_or_else(|error| panic!("request {index}: {error}"));
            assert_eq!(engine.seated(), pending_releases.len());
            assert_eq!(engine.outstanding_leases(), 0);
            if pending_releases.is_empty() {
                assert_eq!(
                    engine
                        .usage()
                        .leaves
                        .iter()
                        .map(|leaf| leaf.active)
                        .sum::<u64>(),
                    0
                );
            }
        }
    }
    assert!(pending_releases.is_empty());
    report.evictions = engine.stats().evictions.values().sum::<u64>();
    report
}
