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
//! Exact-end tails (`tail.rs`): a finished turn that stopped inside a page
//! leaves its partial page and exact-depth state cached, and the next turn of
//! the conversation resumes there, over full, sliding-window and recurrent
//! pools.
#![allow(clippy::cast_possible_truncation)]

use super::{
    EngineConfig,
    request::Release,
    spec::LeafId,
    testing::{Sim, Tag, TestSpec},
    tests_engine::{PAGE, prompt, r},
};

const P: u32 = PAGE as u32;

fn specs() -> Vec<(&'static str, TestSpec)> {
    vec![
        ("full", TestSpec::new().full("kv", 1)),
        ("swa", TestSpec::new().full("kv", 1).window("swa", 2 * P, 1)),
        (
            "hybrid",
            TestSpec::new()
                .full("kv", 1)
                .recurrent_pair("conv", 1, "state", 2),
        ),
        (
            "replayed",
            TestSpec::new()
                .full("kv", 1)
                .window("draft", 2 * P, 1)
                .replayed_window(),
        ),
        (
            "hybrid-replayed",
            TestSpec::new()
                .full("kv", 1)
                .recurrent_pair("conv", 1, "state", 2)
                .window("draft", 2 * P, 1)
                .replayed_window(),
        ),
    ]
}

fn sim(ts: &TestSpec, tails: bool) -> Sim {
    Sim::with_engine(ts.engine_with(
        96,
        EngineConfig {
            exact_end_tails: Some(tails),
            record_events: true,
            ..EngineConfig::default()
        },
    ))
}

/// Turn 1: a 3-page + 5-token prompt, 7 decoded tokens, finished. Returns the
/// conversation so far (prompt and reply).
fn first_turn(s: &mut Sim) -> Vec<u32> {
    let t1 = prompt(1, 3, 5);
    s.admit(r(1), &t1, &[], 4 * P).unwrap();
    s.prefill(r(1), 4 * P).unwrap();
    for _ in 0..7 {
        s.decode(r(1), 1).unwrap();
    }
    let seen = s.reqs[&r(1)].tokens.clone();
    s.release(r(1), Release::Finish);
    s.check().unwrap();
    seen
}

#[test]
fn the_next_turn_resumes_at_the_previous_turns_exact_end() {
    for (name, ts) in specs() {
        let mut s = sim(&ts, true);
        let seen = first_turn(&mut s);
        let depth = 3 * P + 12;
        assert_eq!(seen.len() as u32, depth, "{name}");
        assert_eq!(s.eng.stats().tails_published, 1, "{name}");

        let mut t2 = seen.clone();
        t2.extend(prompt(2, 1, 3));
        let a = s.admit(r(2), &t2, &[], t2.len() as u32).unwrap();
        assert_eq!(a.cached_tokens, depth, "{name}: resumes at the exact end");
        assert_eq!(s.eng.stats().tail_hits, 1, "{name}");
        s.sync();
        // The partial page was copied into the request's own page 3, and the
        // recurrent state restored at the exact depth.
        let req = s.eng.request(r(2)).unwrap();
        for l in &s.eng.plan().leaves {
            let id = match l.class.kind() {
                super::spec::LeafKind::Full | super::spec::LeafKind::Window { .. } => {
                    req.slots[l.id.index()].pages[3]
                }
                super::spec::LeafKind::Recurrent => {
                    let (g, pos) = s.eng.rec_slot(l.id);
                    req.rec[g].live[pos]
                }
                super::spec::LeafKind::Scratch | super::spec::LeafKind::Embedding => continue,
            };
            let tag = s.mem.tag(l.id, id);
            match l.class.kind() {
                super::spec::LeafKind::Recurrent => assert!(
                    matches!(tag, Tag::State { tokens, .. } if tokens == depth),
                    "{name}: {:?} restored {tag:?}",
                    l.name
                ),
                _ => assert_eq!(tag, Tag::Partial, "{name}: {:?} page 3", l.name),
            }
        }
        // A tail's recurrent state restores under its own kind, and the
        // per-kind counts add up to the total.
        let stats = s.eng.stats();
        let tail = super::recurrent::RungKind::Tail.index();
        let recurrent = s
            .eng
            .plan()
            .leaves
            .iter()
            .any(|l| l.class.kind() == super::spec::LeafKind::Recurrent);
        if recurrent {
            assert!(stats.rungs_restored_by_kind[tail] > 0, "{name}");
        }
        assert_eq!(
            stats.rungs_restored_by_kind.iter().sum::<u64>(),
            stats.rungs_restored,
            "{name}"
        );
        s.prefill(r(2), 4 * P).unwrap();
        s.decode(r(2), 3).unwrap();
        s.release(r(2), Release::Finish);
        s.check().unwrap();
    }
}

#[test]
fn without_tails_the_next_turn_resumes_at_the_page_boundary() {
    for (name, ts) in specs() {
        let mut s = sim(&ts, false);
        let seen = first_turn(&mut s);
        let mut t2 = seen.clone();
        t2.extend(prompt(2, 1, 3));
        let a = s.admit(r(2), &t2, &[], t2.len() as u32).unwrap();
        assert_eq!(a.cached_tokens, 3 * P, "{name}");
        assert_eq!(s.eng.stats().tails_published, 0, "{name}");
    }
}

#[test]
fn a_diverging_prompt_does_not_use_the_tail() {
    for (name, ts) in specs() {
        let mut s = sim(&ts, true);
        let seen = first_turn(&mut s);
        let mut t2 = seen[..3 * PAGE + 10].to_vec();
        t2.push(999_999); // differs at the 11th tail token
        t2.extend(prompt(3, 1, 0));
        let a = s.admit(r(2), &t2, &[], t2.len() as u32).unwrap();
        assert_eq!(a.cached_tokens, 3 * P, "{name}: no partial match");
        s.release(r(2), Release::Cancel);
        s.check().unwrap();
    }
}

#[test]
fn losing_one_tail_page_kills_the_tail() {
    for (name, ts) in specs() {
        let mut s = sim(&ts, true);
        let seen = first_turn(&mut s);
        s.drop_all_leases();
        // Evict the tail's KV page directly; the rest must go Dead and the
        // next turn must not hit it.
        let kv = LeafId(0);
        let keys = s.eng.chain_keys(&seen, &[], 3);
        let parent = s.eng.chain().lookup(keys[2]).unwrap();
        let tail = s
            .eng
            .chain()
            .children(parent)
            .find(|c| s.eng.chain().node(*c).tail > 0)
            .unwrap();
        let id = s.eng.chain().node(tail).local_page(kv).unwrap();
        s.eng.drop_published_for_test(kv, id);
        s.check().unwrap();
        let mut t2 = seen.clone();
        t2.extend(prompt(2, 1, 3));
        let a = s.admit(r(2), &t2, &[], t2.len() as u32).unwrap();
        assert_eq!(a.cached_tokens, 3 * P, "{name}");
    }
}

#[test]
fn tails_default_on_only_with_recurrent_state() {
    for (name, ts) in specs() {
        let e = ts.engine(96);
        assert_eq!(e.tails_enabled(), name.starts_with("hybrid"), "{name}");
        for force in [false, true] {
            let e = ts.engine_with(
                96,
                EngineConfig {
                    exact_end_tails: Some(force),
                    ..EngineConfig::default()
                },
            );
            assert_eq!(e.tails_enabled(), force, "{name} forced {force}");
        }
    }
}

fn hybrid_sim() -> Sim {
    let (_, ts) = specs()
        .into_iter()
        .find(|(n, _)| *n == "hybrid")
        .expect("hybrid spec");
    sim(&ts, true)
}

/// Turn 1 of [`first_turn`] decoded by speculative rows (every draft
/// accepted, so the stamp's end is the committed depth).
fn first_turn_spec(s: &mut Sim) -> Vec<u32> {
    let t1 = prompt(1, 3, 5);
    s.admit(r(1), &t1, &[], 4 * P).unwrap();
    s.prefill(r(1), 4 * P).unwrap();
    s.reqs.get_mut(&r(1)).unwrap().spec = true;
    for _ in 0..7 {
        s.decode(r(1), 1).unwrap();
    }
    s.reqs[&r(1)].tokens.clone()
}

/// A request whose last forwards were speculative still leaves its exact
/// end: the depth the caller committed at the last retire is what the
/// recurrent state consumed.
#[test]
fn a_speculative_turn_leaves_a_tail_at_its_committed_depth() {
    let mut s = hybrid_sim();
    let seen = first_turn_spec(&mut s);
    s.release(r(1), Release::Finish);
    s.check().unwrap();
    assert_eq!(s.eng.stats().tails_published, 1);
    let mut t2 = seen.clone();
    t2.extend(prompt(2, 1, 3));
    let a = s.admit(r(2), &t2, &[], t2.len() as u32).unwrap();
    assert_eq!(a.cached_tokens, 3 * P + 12, "resumes at the exact end");
    s.prefill(r(2), 4 * P).unwrap();
    s.release(r(2), Release::Finish);
    s.check().unwrap();
}

/// A window the caller cut after the device consumed it (a stop token, the
/// output cap) leaves the state past the committed tokens: no tail.
#[test]
fn a_truncated_speculative_finish_leaves_no_tail() {
    let mut s = hybrid_sim();
    first_turn_spec(&mut s);
    s.eng.consumed_past_commit(r(1), &[]);
    s.release(r(1), Release::Finish);
    s.check().unwrap();
    assert_eq!(s.eng.stats().tails_published, 0);
    assert_eq!(s.eng.stats().tail_outcomes.skip_truncated, 1);
}

/// A verify row stamped for its whole query width but committing fewer
/// tokens checkpoints the committed depth, not the stamp's end.
#[test]
fn a_verify_retire_short_of_its_stamp_publishes_the_committed_depth() {
    let mut s = hybrid_sim();
    let t1 = prompt(1, 3, 5);
    s.admit(r(1), &t1, &[], 4 * P).unwrap();
    s.prefill(r(1), 4 * P).unwrap();
    let d0 = 3 * P + 5;
    let toks = s.reqs[&r(1)].tokens.clone();
    // The engine-level calls a verify step makes: grow and stamp the query
    // width (d0 + 4), retire committing two accepted tokens.
    s.eng.grow(r(1), d0 + 4, d0).unwrap();
    s.eng.stamp(&super::recurrent::Stamp {
        id: r(1),
        forward: 1_000,
        start_tokens: d0,
        end_tokens: d0 + 4,
        phase: super::recurrent::Phase::Decode,
        speculative: true,
    });
    let mut toks = toks;
    toks.extend([7, 8]);
    s.eng.retire(r(1), 1_000, &toks, d0 + 2);
    let lease = s.eng.release(r(1), Release::Finish);
    assert!(lease.is_some());
    let st = s.eng.stats();
    assert_eq!(st.tails_published, 1, "{:?}", st.tail_outcomes);
    assert_eq!(st.tail_outcomes.skip_rec_depth, 0);
}

/// The scheduler reports a cut window's extra tokens before its final commit
/// of that step: the tail still lands at the deeper end, with those tokens,
/// so a next prompt carrying them resumes there and one that differs does
/// not.
#[test]
fn a_stop_token_reported_before_the_final_retire_extends_the_tail() {
    for (next, want) in [(9, true), (5, false)] {
        let mut s = hybrid_sim();
        let t1 = prompt(1, 3, 5);
        s.admit(r(1), &t1, &[], 4 * P).unwrap();
        s.prefill(r(1), 4 * P).unwrap();
        let d0 = 3 * P + 5;
        let mut toks = s.reqs[&r(1)].tokens.clone();
        s.eng.grow(r(1), d0 + 4, d0).unwrap();
        s.eng.stamp(&super::recurrent::Stamp {
            id: r(1),
            forward: 1_000,
            start_tokens: d0,
            end_tokens: d0 + 4,
            phase: super::recurrent::Phase::Decode,
            speculative: true,
        });
        // Accepted 7, 8 and the stop token 9 as drafts; the caller keeps
        // through 9, so the state consumed 9 past the committed d0 + 2.
        s.eng.consumed_past_commit(r(1), &[9]);
        toks.extend([7, 8]);
        s.eng.retire(r(1), 1_000, &toks, d0 + 2);
        s.eng.release(r(1), Release::Finish).expect("lease");
        let st = s.eng.stats();
        assert_eq!(st.tails_published, 1, "{:?}", st.tail_outcomes);
        assert_eq!(st.tail_outcomes.skip_truncated, 0);
        let mut t2 = toks.clone();
        t2.push(next);
        t2.extend(prompt(2, 1, 3));
        let len = u32::try_from(t2.len()).unwrap();
        let adm = super::Admit {
            id: r(2),
            tokens: &t2,
            media: &[],
            through: len,
            presence: None,
            peer: None,
        };
        let a = s.eng.try_admit(&adm, super::AdmitCtx::default()).unwrap();
        assert_eq!(
            a.cached_tokens == d0 + 3,
            want,
            "next token {next}: {}",
            a.cached_tokens
        );
    }
}
