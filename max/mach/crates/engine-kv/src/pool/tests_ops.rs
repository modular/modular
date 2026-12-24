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
//! Queued device ops of a request that frees its pages before a step drains
//! them must not reach the next owner of those pages.
#![allow(clippy::cast_possible_truncation)]

use super::{
    Admit, AdmitCtx,
    ops::{CopyDir, Op},
    request::{Admitted, Release},
    spec::LeafId,
    testing::{Sim, TestSpec},
    tests_engine::{PAGE, prompt, r},
    tests_tier::{saved_then_wiped, tiered},
};

fn admit(s: &mut Sim, id: u64, t: &[u32], through: u32) -> Admitted {
    let a = Admit {
        id: r(id),
        tokens: t,
        media: &[],
        through,
        presence: None,
        peer: None,
    };
    s.eng.try_admit(&a, AdmitCtx::default()).unwrap()
}

/// Cancel a request that no step has seen and drop its lease at once, as the
/// scheduler does.
fn cancel(s: &mut Sim, id: u64) {
    let lease = s.eng.release(r(id), Release::Cancel).unwrap();
    s.eng.drop_lease(lease);
}

fn drafter() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .full("draft", 1)
        .draft()
        .zero_fresh()
        .max_seq_len(64)
        .max_batch(8)
}

/// A cancelled request's restore copy, still queued, would land on the live
/// pages a fresh request is handed, after their zero (copies into live run
/// last).
#[test]
fn a_cancelled_restore_copy_never_lands_on_a_fresh_requests_live_pages() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .recurrent_pair("conv", 1, "state", 2);
    let mut s = Sim::new(&ts, 40);
    let t = prompt(3, 8, 5);
    s.admit(r(1), &t, &[], 32).unwrap();
    s.prefill(r(1), 32).unwrap();
    s.release(r(1), Release::Finish);
    s.drop_all_leases();
    assert_eq!(admit(&mut s, 2, &t, 133).cached_tokens, 8 * PAGE as u32);
    cancel(&mut s, 2);
    admit(&mut s, 3, &prompt(4, 1, 3), 20);
    let ops = s.eng.take_ops();
    assert!(
        !ops.iter().any(|o| matches!(
            o,
            Op::Copy {
                dir: CopyDir::IntoLive,
                ..
            }
        )),
        "a restore of the cancelled request is still queued: {ops:?}"
    );
}

/// A cancelled request's queued zero must not wipe the pages of an import
/// (an import's `try_admit` skips the zero because the transfer overwrites the page).
#[test]
fn a_cancelled_zero_never_wipes_an_imported_page() {
    let mut s = Sim::new(&drafter(), 12);
    admit(&mut s, 1, &prompt(7, 1, 4), 20);
    cancel(&mut s, 1);
    let t = prompt(8, 1, 4);
    let a = Admit {
        id: r(2),
        tokens: &t,
        media: &[],
        through: 20,
        presence: None,
        peer: None,
    };
    s.eng.try_admit(&a, AdmitCtx::import(false)).unwrap();
    let ops = s.eng.take_ops();
    assert!(
        !ops.iter().any(|o| matches!(o, Op::Zero { .. })),
        "a stale zero targets an imported page: {ops:?}"
    );
}

/// A pending zero of a cancelled request must not target a page that a tier
/// load lands into.
#[test]
fn a_cancelled_zero_never_wipes_a_tier_landing_page() {
    let ts = TestSpec::new()
        .full("kv", 1)
        .full("draft", 2)
        .zero_fresh()
        .max_seq_len(128);
    let mut s = tiered(&ts, 30);
    let t = prompt(7, 3, 3);
    saved_then_wiped(&mut s, &t);
    admit(&mut s, 10, &prompt(99, 3, 3), 32);
    cancel(&mut s, 10);
    let q = s.eng.tier_query(&s.eng.keys_of(&t, &[]), t.len());
    let pres = s.tier.lookup(&q);
    let a = Admit {
        id: r(11),
        tokens: &t,
        media: &[],
        through: 64,
        presence: Some(&pres),
        peer: None,
    };
    let admitted = s.eng.try_admit(&a, AdmitCtx::default()).unwrap();
    let plan = admitted.load.expect("tier hit");
    for op in s.eng.take_ops() {
        if let Op::Zero { leaf, id } = op {
            assert!(
                !plan.items.iter().any(|i| i.leaf == leaf && i.dst == id),
                "pending Zero({leaf:?},{id:?}) targets a landing page"
            );
        }
    }
}

/// A purged zero leaves its page stale, so the next owner zeroes it even where
/// the leaf does not zero fresh pages (a retyped page holds foreign bytes).
#[test]
fn a_purged_zero_leaves_the_page_stale_for_its_next_owner() {
    let mut s = Sim::new(&drafter(), 12);
    admit(&mut s, 1, &prompt(7, 1, 4), 20);
    let pages: Vec<_> = s
        .eng
        .request(r(1))
        .unwrap()
        .slots
        .iter()
        .enumerate()
        .flat_map(|(l, sl)| sl.pages.iter().map(move |p| (LeafId(l as u16), *p)))
        .collect();
    cancel(&mut s, 1);
    assert!(s.eng.take_ops().is_empty());
    assert!(pages.iter().any(|(l, p)| s.eng.pool().meta(*l, *p).stale));
}
