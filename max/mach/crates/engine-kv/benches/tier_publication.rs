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
//! Host cost of publishing completed tier loads, excluding admission and I/O.
//!
//! ```text
//! cargo bench -p engine-kv --bench tier_publication -- [--json PATH] [filter]
//! ```
//!
//! About 5 s. The plans cover Full leaves (M3.1 with `DSpark`), windows (a
//! windowed hybrid), and recurrent rungs (Qwen3.8). Each restores 16K, 64K and 128K
//! tokens, either successfully or after cancellation with only the first
//! quarter of each Full leaf's run landed. Window/rung items all land in the
//! latter case, but must stay private when the Full prefix is incomplete.
//!
//! Reports mean and p99 of four-operation batch averages, with setup and
//! invariant checks outside the timer. No timing gate: `tests_scaling.rs`
//! bounds prefix-index work deterministically. Without `--bench`, runs a
//! small invariant-checking smoke test instead of measuring.
#![allow(clippy::cast_possible_truncation)]

use std::time::Instant;

use engine_kv::pool::{
    Admit, AdmitCtx, Engine, EngineConfig, LeafKind, LoadId, LoadOutcome, Release, ReqId,
    RungSaves, TierPresence, check_invariants, geometry::Plan, testing::gen_tokens,
};

mod common;
use common::{Model, Records, models, probe_plan, qwen38, stat};

const BATCH: usize = 4;
const ROUNDS: usize = 16;
const LENGTHS: [u32; 3] = [16_384, 65_536, 131_072];

struct Pending {
    eng: Engine,
    load: LoadId,
    outcome: LoadOutcome,
    items: usize,
}

fn prepare(plan: &Plan, tokens: &[u32], short: bool) -> Pending {
    let mut eng = Engine::new(plan.clone(), EngineConfig::default());
    eng.set_tier(true, true);
    eng.set_tier_rung_saves(RungSaves::Every);
    let mut presence = TierPresence::default();
    for ask in eng.tier_query(&eng.keys_of(tokens, &[]), tokens.len()).asks {
        for page in ask.pages {
            presence.set(ask.leaf, page);
        }
    }
    let adm = Admit {
        id: ReqId(1),
        tokens,
        media: &[],
        through: plan.page_size,
        presence: Some(&presence),
        peer: None,
    };
    let admitted = eng
        .try_admit(&adm, AdmitCtx::default())
        .expect("tier hit fits");
    assert!(admitted.cached_tokens > 0, "must restore a prefix");
    let load = admitted.load.expect("must load from the tier");
    let landed = plan
        .leaves
        .iter()
        .map(|leaf| {
            let count = load.items.iter().filter(|it| it.leaf == leaf.id).count() as u32;
            (
                leaf.id,
                if leaf.class.kind() == LeafKind::Full {
                    count / 4
                } else {
                    count
                },
            )
        })
        .collect();
    if short {
        let lease = eng.release(ReqId(1), Release::Cancel).expect("release");
        eng.drop_lease(lease);
    }
    Pending {
        eng,
        load: load.id,
        outcome: LoadOutcome {
            ok: !short,
            landed,
            ..LoadOutcome::default()
        },
        items: load.items.len(),
    }
}

fn measure(plan: &Plan, tokens: &[u32], short: bool, smoke: bool) -> Vec<u64> {
    let mut samples = Vec::new();
    for round in 0..if smoke { 1 } else { ROUNDS + 2 } {
        let mut pending: Vec<_> = (0..if smoke { 1 } else { BATCH })
            .map(|_| prepare(plan, tokens, short))
            .collect();
        let start = Instant::now();
        for p in &mut pending {
            p.eng.load_finished(p.load, std::mem::take(&mut p.outcome));
        }
        let ns = start.elapsed().as_nanos() as u64 / pending.len() as u64;
        for p in &pending {
            check_invariants(&p.eng).expect("publication preserves invariants");
            assert_eq!(p.eng.tier_in_flight().0, 0, "all load pins drain");
            assert_eq!(p.eng.request(ReqId(1)).is_none(), short);
        }
        if round == 0 {
            print!(" items={}", pending[0].items);
        }
        if round >= 2 {
            samples.push(ns);
        }
    }
    samples
}

fn main() {
    let mut smoke = true;
    let mut json = None;
    let mut filter = String::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => smoke = false,
            "--json" => json = Some(args.next().expect("--json PATH")),
            _ => {
                assert!(!arg.starts_with('-'), "unknown argument {arg}");
                assert!(filter.is_empty(), "only one filter is supported");
                filter = arg;
            }
        }
    }
    let mut plans: Vec<Model> = models()
        .into_iter()
        .filter(|m| m.name == "windowed-hybrid")
        .collect();
    plans.push(qwen38());
    let mut records = Records::default();
    let mut rows = 0;
    for mut model in plans {
        model.spec.max_seq_len = LENGTHS[2] + 1;
        let plan = probe_plan(&model.spec);
        for &len in if smoke { &[1024][..] } else { &LENGTHS[..] } {
            let tokens = gen_tokens(7, len as usize + 1);
            for short in [false, true] {
                let case = if short { "orphan_short" } else { "success" };
                let config = format!("{case} {} tokens={len}", model.name);
                if !config.contains(&filter) {
                    continue;
                }
                rows += 1;
                print!("{config}");
                let samples = measure(&plan, &tokens, short, smoke);
                if smoke {
                    println!(" smoke ok");
                } else {
                    let s = stat(&samples);
                    println!(
                        " mean={:.1} us p99={:.1} us",
                        s.mean / 1000.0,
                        s.p99 / 1000.0
                    );
                    records.samples(&config, "load_finished", &samples);
                }
            }
        }
    }
    assert!(rows > 0, "filter matched no configurations");
    if let Some(path) = json {
        records.write(&path, "tier_publication");
    }
}
