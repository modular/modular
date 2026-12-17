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
//! Scaling guards: the work of one operation (intrusive-list operations plus
//! prefix-index accesses) stays flat as the pool, the fanout or the decode
//! depth grows. Leaf counts, ratios and budgets are constants.
#![allow(clippy::cast_possible_truncation)]

use super::{
    Admit, AdmitCtx, Engine, EngineConfig, LoadOutcome, TierPresence,
    prefix_index::NodeIdx,
    request::Release,
    slab::Pool,
    spec::{LeafId, ReqId},
    testing::{Sim, TestSpec, family_prompt, plan_with_huge},
    tier::TierBits,
};

const PAGE: usize = 16;
const SIZES: [u64; 3] = [64, 256, 1024];

fn work(e: &Engine) -> usize {
    e.pool().list_ops() + e.chain().ops()
}

fn run(s: &mut Sim, id: u64, tokens: &[u32]) {
    s.admit(ReqId(id), tokens, &[], 64).expect("admit");
    s.prefill(ReqId(id), 64).expect("prefill");
    s.release(ReqId(id), Release::Finish).expect("release");
    s.drop_all_leases();
}

/// Each of `samples` is at most 1.2 times the smallest one.
fn assert_flat(what: &str, samples: &[usize]) {
    let lo = *samples.iter().min().expect("samples");
    let hi = *samples.iter().max().expect("samples");
    eprintln!("SCALING {what}: {samples:?}");
    assert!(5 * hi <= 6 * lo, "{what} grows: {samples:?}");
}

/// A fresh request's admit to release, on a full pool of cached prefixes.
#[test]
fn request_churn_on_a_full_pool_is_flat_in_pool_size() {
    let mut per_request = Vec::new();
    for m in SIZES {
        let ts = TestSpec::new().full("a", 1).full("b", 2).max_seq_len(256);
        let mut s = Sim::new(&ts, m);
        let prompt = |i: u64| family_prompt(i, 0, i, 4 * PAGE + 3);
        // Each request caches six huge pages' worth: this fills the pool.
        let mut id = 1;
        while id < m / 2 + 64 {
            run(&mut s, id, &prompt(id));
            id += 1;
        }
        assert!(s.eng.pool().pristine_count() < 4, "the pool is full");
        let before = work(&s.eng);
        for i in id..id + 20 {
            run(&mut s, i, &prompt(i));
        }
        per_request.push((work(&s.eng) - before) / 20);
    }
    assert_flat("request churn", &per_request);
}

/// A landed save whose page has a claimed predecessor leaves the page where
/// it is: no walk past older pages.
#[test]
fn a_landed_save_is_flat_in_cached_pages() {
    let mut ops = Vec::new();
    for m in SIZES {
        let mut p = Pool::unpinned(&plan_with_huge(&[1], m as u32));
        let l = LeafId(0);
        let n = m as usize - 1;
        let ids: Vec<_> = (0..n).map(|_| p.alloc_cheap(l).unwrap()).collect();
        for (i, id) in ids.iter().enumerate() {
            let meta = p.meta_mut(l, *id);
            meta.node = Some(NodeIdx(0));
            if i + 1 < n {
                meta.tier = TierBits::SAVED;
            }
            p.decref(l, *id, i as u64 + 1);
        }
        let (target, pred) = (ids[n - 1], ids[n - 2]);
        p.add_pin(l, target, TierBits::SAVING);
        p.incref(l, pred);
        let before = p.list_ops();
        p.remove_pin(l, target, TierBits::SAVING, 10 * m);
        ops.push(p.list_ops() - before);
    }
    assert_flat("landed save", &ops);
}

/// Losing the `Full` page of an entry with `m / 4` children, and one
/// allocation's demotion budget after it.
#[test]
fn losing_a_wide_prefix_is_flat_in_fanout() {
    let mut evict = Vec::new();
    let mut drain = Vec::new();
    for m in SIZES {
        let ts = TestSpec::new().full("a", 1).full("b", 1).max_seq_len(256);
        let mut s = Sim::new(&ts, m);
        let branch = |k| family_prompt(0, PAGE, k, 2 * PAGE + 1);
        for k in 0..m / 4 {
            run(&mut s, k + 1, &branch(k));
        }
        let root = s
            .eng
            .chain()
            .lookup(s.eng.chain_keys(&branch(0), &[], 1)[0])
            .unwrap();
        let page = s.eng.chain().node(root).local_page(LeafId(0)).unwrap();
        let before = work(&s.eng);
        s.eng.evict_cached(LeafId(0), page);
        evict.push(work(&s.eng) - before);
        let before = work(&s.eng);
        s.eng.demote_lost(8);
        drain.push(work(&s.eng) - before);
    }
    assert_flat("wide prefix loss", &evict);
    assert_flat("demotion budget", &drain);
}

/// One page of decode on a hybrid model, which publishes a rung, at growing
/// decode depths.
#[test]
fn a_decode_rung_is_flat_in_decode_depth() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2)
        .max_seq_len(16 * 300);
    let mut s = Sim::new(&ts, 1200);
    let id = ReqId(1);
    s.admit(id, &family_prompt(5, 0, 5, 8 * PAGE + 5), &[], 64)
        .unwrap();
    s.prefill(id, 64).unwrap();
    s.decode(id, 11).unwrap();
    let mut ops = Vec::new();
    let mut pages = 9;
    for depth in [16, 64, 256] {
        while pages + 1 < depth {
            s.decode(id, PAGE as u32).unwrap();
            pages += 1;
        }
        let before = work(&s.eng);
        s.decode(id, PAGE as u32).unwrap();
        pages += 1;
        ops.push(work(&s.eng) - before);
    }
    assert_flat("decode rung", &ops);
}

#[test]
fn landed_load_publication_is_linear_in_prefix_length() {
    for short in [false, true] {
        let mut per_page = Vec::new();
        for pages in [64, 256, 1024] {
            let ts = TestSpec::new()
                .full("kv", 1)
                .window("window", pages * PAGE as u32 / 2, 1)
                .max_seq_len((pages + 1) * PAGE as u32);
            let mut eng = ts.engine_with(u64::from(4 * pages + 128), EngineConfig::default());
            eng.set_tier(true, true);
            let tokens = family_prompt(1, 0, 1, pages as usize * PAGE + 1);
            let query = eng.tier_query(&tokens, &[]);
            let mut presence = TierPresence::default();
            for ask in &query.asks {
                for &page in &ask.pages {
                    presence.set(ask.leaf, page);
                }
            }
            let adm = Admit {
                id: ReqId(1),
                tokens: &tokens,
                media: &[],
                through: PAGE as u32,
                presence: Some(&presence),
                peer: None,
            };
            let admitted = eng.try_admit(&adm, AdmitCtx::default()).unwrap();
            assert_eq!(admitted.cached_tokens, pages * PAGE as u32);
            let load = admitted.load.unwrap();
            if short {
                let lease = eng.release(ReqId(1), Release::Cancel).unwrap();
                eng.drop_lease(lease);
            }
            let before = work(&eng);
            eng.load_finished(
                load.id,
                LoadOutcome {
                    ok: !short,
                    landed: vec![(LeafId(0), pages / 4), (LeafId(1), pages)],
                    ..LoadOutcome::default()
                },
            );
            per_page.push((work(&eng) - before) / pages as usize);
            let keys = eng.chain_keys(&tokens, &[], pages);
            let published = |leaf, page: usize| {
                eng.chain()
                    .lookup(keys[page])
                    .and_then(|n| eng.chain().node(n).local_page(leaf))
                    .is_some()
            };
            assert!(published(
                LeafId(0),
                if short {
                    pages as usize / 4 - 1
                } else {
                    pages as usize - 1
                }
            ));
            assert_eq!(published(LeafId(1), pages as usize - 1), !short);
            super::check_invariants(&eng).unwrap();
        }
        assert_flat(
            if short {
                "orphaned short load per page"
            } else {
                "successful load per page"
            },
            &per_page,
        );
    }
}

/// A turn resuming on an exact-end tail whose parent page is shared by
/// `fanout` conversations, each leaving a full-page child and a tail that
/// took the parent's tail slot in turn: the resume's work is flat in the
/// fanout (one slot probe, no child walk).
#[test]
fn a_tail_resume_is_flat_in_parent_fanout() {
    let mut per_resume = Vec::new();
    for fanout in [16_u64, 64, 256] {
        let ts = TestSpec::new()
            .full("kv", 1)
            .recurrent_pair("conv", 1, "state", 2)
            .max_seq_len(256);
        let mut s = Sim::new(&ts, 8 * fanout + 256);
        for i in 0..fanout {
            run(
                &mut s,
                10 + 2 * i,
                &family_prompt(7, 2 * PAGE, i, 3 * PAGE + 3),
            );
            run(
                &mut s,
                11 + 2 * i,
                &family_prompt(7, 2 * PAGE, i, 2 * PAGE + 5),
            );
        }
        let t1 = family_prompt(7, 2 * PAGE, 9_999, 2 * PAGE + 5);
        run(&mut s, 1_000_000, &t1);
        let mut t2 = t1.clone();
        t2.extend(family_prompt(8, 0, 9_999, PAGE + 3));
        let hits = s.eng.stats().tail_hits;
        let before = work(&s.eng);
        run(&mut s, 1_000_001, &t2);
        assert_eq!(
            s.eng.stats().tail_hits,
            hits + 1,
            "fanout {fanout}: resumed on the tail"
        );
        assert!(s.eng.stats().tails_replaced >= fanout, "fanout {fanout}");
        per_resume.push(work(&s.eng) - before);
    }
    assert_flat("tail resume", &per_resume);
}

/// A queued prompt priced from its page keys, as the scheduler prices every
/// queued prompt every tick, at growing prompt lengths over the same
/// two-page hit: the local and the union hit read keys only to the hit.
#[test]
fn a_keyed_hit_is_flat_in_prompt_length() {
    let mut local = Vec::new();
    let mut union = Vec::new();
    for pages in [16, 64, 256] {
        let ts = TestSpec::new()
            .full("a", 1)
            .full("b", 1)
            .max_seq_len(16 * 300);
        let mut s = Sim::new(&ts, 1024);
        run(&mut s, 1, &family_prompt(7, 2 * PAGE, 1, 2 * PAGE + 1));
        let prompt = family_prompt(7, 2 * PAGE, 2, pages * PAGE + 1);
        let keys = s.eng.chain_keys(&prompt, &[], pages as u32);
        let before = work(&s.eng);
        assert_eq!(
            s.eng.resident_prefix_pages_keyed(&keys, prompt.len()),
            Some(2)
        );
        local.push(work(&s.eng) - before);
        let before = work(&s.eng);
        assert_eq!(
            super::peer::union_hit_pages(&[&s.eng], &keys, prompt.len()),
            Some(2)
        );
        union.push(work(&s.eng) - before);
    }
    assert_flat("keyed local hit", &local);
    assert_flat("keyed union hit", &union);
}
