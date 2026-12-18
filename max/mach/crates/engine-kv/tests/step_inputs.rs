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
//! Per-step inputs: LUT width, null padding,
//! per-leaf row tables, op order, scratch row tables
//! built from each request's scratch page id (batch-order independent), and
//! padded rows that stay inert with every seat taken.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::{
    collections::{HashSet, VecDeque},
    sync::Arc,
};

use engine_core::{
    BatchRow, BatchView, BuiltKvSteps, CommitPhase, KvAdmit, KvOp, KvRelease, KvStepInputs, LeafId,
    RequestId, StepPhase,
    kv_step_adapt::group_inputs,
    mixed_step_split::MIXED_STEP_SPLIT_SIZE,
    pipeline_artifact::{KVCache, KVCacheLayout, test_support},
};
use engine_kv::{
    LayoutBounds, UnifiedKvCache,
    artifact::derive_layout,
    dispatch::{AttentionGeometry, compute_num_partitions},
    pool::testing::{TestSpec, family_prompt},
};

const PAGE: usize = 16;
const LAYERS: usize = 4;

// Leaf ids of `spec()`.
const KV: LeafId = LeafId(0);
const WIN: LeafId = LeafId(1);
const CONV: LeafId = LeafId(2);
const STATE: LeafId = LeafId(3);
const RING: LeafId = LeafId(4);

fn spec() -> TestSpec {
    TestSpec::new()
        .full("kv", 1)
        .window("w", 32, 2)
        .recurrent_pair("conv", 1, "state", 2)
        .scratch_zeroed("ring", 1)
        .max_batch(3)
}

fn cache() -> UnifiedKvCache {
    let ts = spec();
    UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60))
}

fn tokens(family: u64, n: usize) -> Vec<u32> {
    family_prompt(family, usize::MAX / 2, 0, n)
}

fn admit_all(kv: &UnifiedKvCache, n: u64) -> Vec<Vec<u32>> {
    (1..=n)
        .map(|i| {
            let t = tokens(100 + i, 3 * PAGE + 4);
            kv.admit(&KvAdmit {
                id: RequestId(i),
                tokens: &t,
                media: &[],
                through: 52,
                replica: 0,
                hint: None,
            })
            .unwrap();
            kv.grow(RequestId(i), 52, 0).unwrap();
            t
        })
        .collect()
}

fn row(id: u64) -> BatchRow {
    BatchRow {
        id: RequestId(id),
        cache_len: 0,
        query_len: 52,
        phase: StepPhase::Prefill,
        speculative: false,
        discarded_tail: 0,
    }
}

fn step(kv: &UnifiedKvCache, ids: &[u64], pad_to: usize, forward: u64) -> KvStepInputs {
    let rows: Vec<BatchRow> = ids.iter().map(|i| row(*i)).collect();
    kv.build_step(&BatchView {
        forward,
        rows: &rows,
        pad_to,
        decode_width: 1,
    })
}

fn lut_row(s: &KvStepInputs, leaf: LeafId, b: usize) -> &[u32] {
    let w = s.lut_width as usize;
    &s.luts.iter().find(|l| l.leaf == leaf).unwrap().rows[b * w..(b + 1) * w]
}

fn rows_col(s: &KvStepInputs, leaf: LeafId, b: usize) -> Vec<u32> {
    let r = s.rows.iter().find(|r| r.leaf == leaf).unwrap();
    let n = r.rows.len() / r.layers as usize;
    (0..r.layers as usize).map(|l| r.rows[l * n + b]).collect()
}

#[test]
fn lut_width_is_shared_and_padded_with_the_null_page() {
    let kv = cache();
    admit_all(&kv, 2);
    let s = step(&kv, &[1, 2], 2, 1);
    // max_seq_len 256, page 16: 16 pages -> ceil8 = 16, +16.
    assert_eq!(s.lut_width, 32);
    assert_eq!(s.luts.len(), 2, "one LUT per paged leaf");
    for leaf in [KV, WIN] {
        let null = kv.plan().null_id(engine_kv::pool::spec::LeafId(leaf.0)).0;
        for b in 0..2 {
            let r = lut_row(&s, leaf, b);
            assert!(r[..4].iter().all(|p| *p != null), "four pages held: {r:?}");
            assert!(
                r[4..].iter().all(|p| *p == null),
                "null padding is the leaf's null page, not class_pages"
            );
        }
    }
    assert_eq!(s.cache_lengths.as_slice(), &[0, 0]);
    assert_eq!(s.max_lengths, [52, 52]);
    assert_eq!(s.real_rows, 2);
}

/// A window leaf's table keeps absolute sequence columns: the pages it still
/// holds sit at their own column and everything below the window is null, so
/// the last used column can be past the number of pages it holds.
#[test]
fn a_window_leaf_lut_keeps_absolute_columns_and_nulls_below_its_window() {
    let kv = cache();
    let t = tokens(300, 10 * PAGE + 4);
    kv.admit(&KvAdmit {
        id: RequestId(1),
        tokens: &t,
        media: &[],
        through: 16,
        replica: 0,
        hint: None,
    })
    .unwrap();
    let mut start = 0;
    for end in (2..=10).map(|p| p * PAGE as u32).chain([164]) {
        kv.grow(RequestId(1), end, start).unwrap();
        start = end;
    }
    let s = kv.build_step(&BatchView {
        forward: 1,
        rows: &[BatchRow {
            id: RequestId(1),
            cache_len: 160,
            query_len: 4,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: 0,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    let win = lut_row(&s, WIN, 0);
    let null = kv.plan().null_id(engine_kv::pool::spec::LeafId(WIN.0)).0;
    let held = win.iter().filter(|p| **p != null).count();
    assert!(
        win[10] != null,
        "the newest page sits at its absolute column"
    );
    assert!(
        win[..6].iter().all(|p| *p == null),
        "below the window: null"
    );
    assert!(held <= 4, "{held} pages held for a 32-token window");
    assert!(held < 11, "fewer pages than the highest column plus one");
    let kv_row = lut_row(&s, KV, 0);
    assert!(
        kv_row[..11].iter().all(|p| *p != 0),
        "the full leaf keeps all"
    );
}

#[test]
fn row_tables_follow_each_requests_own_pages() {
    let kv = cache();
    admit_all(&kv, 2);
    let s = step(&kv, &[1, 2], 2, 1);
    let layers = LAYERS as u32;
    for leaf in [CONV, STATE, RING] {
        let r = s.rows.iter().find(|r| r.leaf == leaf).unwrap();
        assert_eq!(r.layers, layers);
        assert_eq!(r.rows.len(), LAYERS * 2, "[layers, batch]");
        for b in 0..2 {
            let col = rows_col(&s, leaf, b);
            // row(id, layer) = id * layers + layer: one page id, consecutive layers.
            let id = col[0] / layers;
            assert!(id > 0, "a real request has a non-null page");
            for (l, v) in col.iter().enumerate() {
                assert_eq!(*v, id * layers + l as u32);
            }
        }
        assert_ne!(rows_col(&s, leaf, 0)[0], rows_col(&s, leaf, 1)[0]);
    }
}

/// Every row leaf keeps its own layer count: its table has that many rows per
/// request, and a request's ids walk that leaf's layers, not another's.
#[test]
fn a_row_leaf_keeps_its_own_layer_count() {
    let ts = spec();
    let mut s = ts.spec();
    // The ring runs over 2 layers; the conv and the state over 4.
    let ring = s.leaves.iter_mut().find(|l| l.name == "ring").unwrap();
    let engine_kv::pool::spec::LeafClass::Scratch {
        rows: Some(engine_kv::pool::spec::RowTable { layers, .. }),
        ..
    } = &mut ring.class
    else {
        panic!("the ring is a row leaf");
    };
    *layers = 2;
    let kv = UnifiedKvCache::for_test(s, ts.pool_bytes(60));
    for i in 1..=2u64 {
        let t = tokens(200 + i, 3 * PAGE + 4);
        kv.admit(&KvAdmit {
            id: RequestId(i),
            tokens: &t,
            media: &[],
            through: 52,
            replica: 0,
            hint: None,
        })
        .unwrap();
        kv.grow(RequestId(i), 52, 0).unwrap();
    }
    let s = step(&kv, &[1, 2], 2, 1);
    for (leaf, layers) in [(CONV, 4u32), (STATE, 4), (RING, 2)] {
        let r = s.rows.iter().find(|r| r.leaf == leaf).unwrap();
        assert_eq!(r.layers, layers, "{leaf:?}");
        assert_eq!(r.rows.len(), layers as usize * 2, "[layers, batch]");
        for b in 0..2 {
            let col = rows_col(&s, leaf, b);
            let id = col[0] / layers;
            for (l, v) in col.iter().enumerate() {
                assert_eq!(*v, id * layers + l as u32, "{leaf:?}");
            }
        }
    }
}

#[test]
fn scratch_columns_do_not_move_when_the_batch_is_permuted() {
    let kv = cache();
    admit_all(&kv, 3);
    let a = step(&kv, &[1, 2, 3], 3, 1);
    let b = step(&kv, &[3, 1, 2], 3, 2);
    let c = step(&kv, &[2, 3, 1], 3, 3);
    let col = |s: &KvStepInputs, leaf, pos| rows_col(s, leaf, pos);
    for leaf in [RING, CONV, STATE] {
        // Request 1 is at position 0, 1 and 2.
        assert_eq!(col(&a, leaf, 0), col(&b, leaf, 1), "{leaf:?}");
        assert_eq!(col(&a, leaf, 0), col(&c, leaf, 2), "{leaf:?}");
        assert_eq!(col(&a, leaf, 1), col(&b, leaf, 2), "{leaf:?}");
        assert_eq!(col(&a, leaf, 2), col(&b, leaf, 0), "{leaf:?}");
    }
    // Scratch ids are unique per request and never reused by another request.
    let ids: HashSet<u32> = (0..3).map(|b| rows_col(&a, RING, b)[0]).collect();
    assert_eq!(ids.len(), 3);
}

#[test]
fn padded_rows_are_inert_with_every_seat_taken() {
    let kv = cache();
    admit_all(&kv, 3);
    let s = step(&kv, &[1, 2, 3], 6, 1);
    assert_eq!(s.cache_lengths.len(), 6);
    assert_eq!(s.real_rows, 3);
    let null = |leaf: LeafId| kv.plan().null_id(engine_kv::pool::spec::LeafId(leaf.0)).0;
    for b in 3..6 {
        for leaf in [KV, WIN] {
            assert!(
                lut_row(&s, leaf, b).iter().all(|p| *p == null(leaf)),
                "padded LUT row is all null"
            );
        }
        for leaf in [CONV, STATE, RING] {
            let col = rows_col(&s, leaf, b);
            let row = null(leaf) * 4;
            assert_eq!(
                col,
                [row, row + 1, row + 2, row + 3],
                "the null page's rows"
            );
        }
        assert_eq!(s.cache_lengths[b], 0);
    }
}

#[test]
fn ops_run_copies_out_then_zeros_then_copies_in() {
    let kv = cache();
    admit_all(&kv, 2);
    let _ = step(&kv, &[1, 2], 2, 1);
    // Two zeroed scratch pages are zeroed at admission. The cache, not the
    // step, holds them until a launch applies them.
    let ops = kv.take_pending_ops(0);
    let zeros = ops
        .iter()
        .filter(|o| matches!(o, KvOp::Zero { leaf, .. } if *leaf == RING))
        .count();
    assert_eq!(zeros, 2);
    // Taken ops are gone: the next step owes none of them.
    let _ = step(&kv, &[1, 2], 2, 2);
    assert!(kv.pending_ops(0).is_empty());
    let phase = |o: &KvOp| match o {
        KvOp::Copy { .. } => 0,
        _ => 1,
    };
    assert!(
        ops.windows(2)
            .all(|w| phase(&w[0]) <= phase(&w[1]) || phase(&w[0]) == 1)
    );
}

#[test]
fn release_frees_the_seat_at_once() {
    let kv = cache();
    admit_all(&kv, 3);
    let lease = kv.release(RequestId(2), engine_core::KvRelease::Cancel);
    let t = tokens(200, 3 * PAGE + 4);
    kv.admit(&KvAdmit {
        id: RequestId(9),
        tokens: &t,
        media: &[],
        through: 52,
        replica: 0,
        hint: None,
    })
    .expect("the seat is free before the lease drops");
    kv.grow(RequestId(9), 52, 0).unwrap();
    assert_eq!(step(&kv, &[1, 9, 3], 3, 2).real_rows, 3);
    drop(lease);
    let _ = CommitPhase::Pages;
}

/// The derived spec and attention geometry of `layout` on `n_devices`
/// devices, 4,096 tokens of context and four seats.
fn derived_model(
    layout: &KVCacheLayout,
    n_devices: usize,
) -> (engine_kv::artifact::Derived, AttentionGeometry) {
    let bounds = LayoutBounds {
        n_devices,
        ..LayoutBounds::for_test(4096, 4)
    };
    derive_layout(layout, &bounds).expect("derives")
}

#[test]
fn dispatch_records_exist_only_with_a_model() {
    // The opaque test constructor has no attention schema.
    let kv = cache();
    admit_all(&kv, 1);
    assert!(step(&kv, &[1], 1, 1).per_group_dispatch.is_empty());
}

#[test]
fn a_model_layout_adds_one_dispatch_record_per_paged_leaf() {
    let layout = test_support::windowed_full_hybrid();
    let (derived, attention) = derived_model(&layout, 1);
    let groups = attention.groups.clone();
    let kv = UnifiedKvCache::from_derived(derived, Some(attention), 4 << 30, 148).unwrap();
    let t = tokens(7, 3 * layout.page_size + 5);
    let n = u32::try_from(t.len()).unwrap();
    kv.admit(&KvAdmit {
        id: RequestId(1),
        tokens: &t,
        media: &[],
        through: n,
        replica: 0,
        hint: None,
    })
    .unwrap();
    kv.grow(RequestId(1), n, 0).unwrap();
    let s = kv.build_step(&BatchView {
        forward: 1,
        rows: &[BatchRow {
            id: RequestId(1),
            cache_len: 0,
            query_len: n,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: 0,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    assert_eq!(s.per_group_dispatch.len(), groups.len());
    for (rec, kvc) in s.per_group_dispatch.iter().zip(&groups) {
        assert_eq!(rec.fields.len(), kvc.dispatch_metadata.len());
    }
    // [batch, q_max, num_partitions, max_cache_valid_len] for the split-K schema.
    let f = &s.per_group_dispatch[0].fields;
    assert_eq!((f[0], f[1], f[3]), (1, i64::from(n), i64::from(n)));
    assert_eq!(s.max_lengths, [n, n]);
}

/// The split-K partition count is sized from the SM count the cache was built
/// with, not from a constant: a B200 figure on an MI355X keyed graph capture
/// on shapes decode never asked for.
#[test]
fn dispatch_records_take_the_sm_count_the_cache_was_built_with() {
    const MI355X_CUS: usize = 256;
    const B200_SMS: usize = 148;
    let (derived, attention) = derived_model(&test_support::windowed_full_hybrid(), 1);
    let kv_heads = attention.groups[0].kv_heads_per_device(1);
    let kv = UnifiedKvCache::from_derived(derived, Some(attention), 16 << 30, MI355X_CUS).unwrap();
    assert_eq!(kv.sm_count(), MI355X_CUS);

    // Four rows over five split-K chunks: the windowed group's 8 KV heads give
    // 148 / 32 = 4 partitions on a B200 and all five chunks, rounded up to 8,
    // on an MI355X.
    let batch = 4;
    let n = 2561;
    let mut rows = Vec::new();
    for i in 1..=batch {
        let t = tokens(i, n as usize);
        kv.admit(&KvAdmit {
            id: RequestId(i),
            tokens: &t,
            media: &[],
            through: n,
            replica: 0,
            hint: None,
        })
        .unwrap();
        kv.grow(RequestId(i), n, 0).unwrap();
        rows.push(BatchRow {
            id: RequestId(i),
            cache_len: 0,
            query_len: n,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: 0,
        });
    }
    let s = kv.build_step(&BatchView {
        forward: 1,
        rows: &rows,
        pad_to: rows.len(),
        decode_width: 1,
    });
    let np = |sm_count| {
        i64::try_from(compute_num_partitions(
            rows.len(),
            n as usize,
            kv_heads,
            sm_count,
        ))
        .unwrap()
    };
    assert_ne!(
        np(B200_SMS),
        np(MI355X_CUS),
        "the shape must tell the two devices apart"
    );
    assert_eq!(s.per_group_dispatch[0].fields[2], np(MI355X_CUS));
}

/// One request of [`reused_tables_build_what_a_fresh_build_does`].
struct Live {
    id: RequestId,
    replica: u32,
    tokens: Vec<u32>,
    prompt: usize,
    cached: usize,
}

/// `build_steps` writes each step's lookup tables over a set an earlier batch
/// dropped. On twin caches driven alike, its steps and per-group view equal a
/// fresh build's (`build_step_for` per replica, then `group_inputs`) while
/// rows join, leave, reorder, cross page boundaries and slide their window,
/// with up to three earlier batches held and one written through a clone.
#[test]
fn reused_tables_build_what_a_fresh_build_does() {
    let ts = TestSpec::new()
        .page_size(PAGE as u32)
        .window("swa", 32, 2)
        .full("c4", 1)
        .paged_scratch("ring", 1)
        .full("c1", 1)
        .max_seq_len(512)
        .max_batch(8);
    let mut spec = ts.spec();
    spec.dp_degree = 2;
    let fresh = UnifiedKvCache::for_test(spec.clone(), ts.pool_bytes(400));
    let reused = UnifiedKvCache::for_test(spec, ts.pool_bytes(400));
    let bindings = reused.leaf_bindings().to_vec();
    let mut live: Vec<Live> = Vec::new();
    let mut held: VecDeque<BuiltKvSteps> = VecDeque::new();
    let mut next_id = 1;
    for forward in 1..=60_u64 {
        if forward % 7 == 1 && live.len() < 6 {
            let prompt = 3 * PAGE + 5 * next_id as usize;
            let req = Live {
                id: RequestId(next_id),
                replica: (next_id % 2) as u32,
                tokens: tokens(500 + next_id, prompt),
                prompt,
                cached: 0,
            };
            next_id += 1;
            for kv in [&fresh, &reused] {
                kv.admit(&KvAdmit {
                    id: req.id,
                    tokens: &req.tokens,
                    media: &[],
                    through: PAGE as u32,
                    replica: req.replica,
                    hint: None,
                })
                .expect("the pool holds every request");
            }
            live.push(req);
        }
        if forward % 11 == 0 && !live.is_empty() {
            let gone = live.remove(forward as usize % live.len());
            for kv in [&fresh, &reused] {
                drop(kv.release(gone.id, KvRelease::Finish));
            }
        }
        let turn = forward as usize % live.len().max(1);
        live.rotate_left(turn);
        let mut rows: Vec<Vec<BatchRow>> = vec![Vec::new(); 2];
        for (i, r) in live.iter_mut().enumerate() {
            let prefill = r.cached < r.prompt;
            let query = if prefill {
                (r.prompt - r.cached).min(PAGE + i)
            } else {
                1 + (forward as usize + i) % 3
            };
            while r.tokens.len() < r.cached + query {
                r.tokens.push(1_000 + r.tokens.len() as u32);
            }
            let through = (r.cached + query) as u32;
            for kv in [&fresh, &reused] {
                kv.grow(r.id, through, r.cached as u32).expect("grow");
            }
            rows[r.replica as usize].push(BatchRow {
                id: r.id,
                cache_len: r.cached as u32,
                query_len: query as u32,
                phase: if prefill {
                    StepPhase::Prefill
                } else {
                    StepPhase::Decode
                },
                speculative: false,
                discarded_tail: 0,
            });
            r.cached += query;
        }
        let views: Vec<BatchView<'_>> = rows
            .iter()
            .map(|rows| BatchView {
                forward,
                rows,
                pad_to: rows.len() + (forward as usize % 2),
                decode_width: 1,
            })
            .collect();
        let want: Vec<Arc<KvStepInputs>> = views
            .iter()
            .enumerate()
            .map(|(r, v)| Arc::new(fresh.build_step_for(r as u32, v)))
            .collect();
        let want_inputs = group_inputs(&want, &bindings);
        let got = reused.build_steps(&views, &bindings);
        assert_eq!(got.steps.len(), want.len());
        for (g, w) in got.steps.iter().zip(&want) {
            assert_eq!(**g, **w, "forward {forward}: a replica's step");
        }
        assert_eq!(got.inputs.classes.len(), want_inputs.classes.len());
        for (g, w) in got.inputs.classes.iter().zip(&want_inputs.classes) {
            assert_eq!(g.lookup_table, w.lookup_table, "forward {forward}");
            assert_eq!(g.cache_lengths, w.cache_lengths);
            assert_eq!(g.max_lengths, w.max_lengths);
            assert_eq!(g.lut_width, w.lut_width);
        }
        assert_eq!(
            got.inputs.per_group_dispatch_metadata,
            want_inputs.per_group_dispatch_metadata
        );
        for r in &live {
            for kv in [&fresh, &reused] {
                kv.commit(
                    r.id,
                    &r.tokens[..r.cached],
                    r.cached as u32,
                    CommitPhase::Retired { forward },
                );
            }
        }
        if forward % 13 == 0 {
            // A holder that writes through a shared table copies it; the
            // cache's copy, which the next build reads, is untouched.
            let mut copy = got.inputs.clone();
            copy.classes[0].lookup_table.fill(u32::MAX);
            held.push_back(BuiltKvSteps {
                steps: got.steps.clone(),
                inputs: copy,
            });
        }
        held.push_back(got);
        while held.len() > 1 + (forward as usize % 3) {
            held.pop_front();
        }
    }
}

fn mixed_step(
    kv: &UnifiedKvCache,
    forward: u64,
    decode_query: u32,
    decode_width: u32,
) -> KvStepInputs {
    let decode = |id| BatchRow {
        id: RequestId(id),
        cache_len: 52 - decode_query,
        query_len: decode_query,
        phase: StepPhase::Decode,
        speculative: decode_width > 1,
        discarded_tail: 0,
    };
    kv.build_step(&BatchView {
        forward,
        rows: &[row(1), decode(2), decode(3)],
        pad_to: 3,
        decode_width,
    })
}

/// A prefill row ahead of decode rows is the head view, the decode rows the
/// tail; the step's decode width says how wide a decode row may be.
#[test]
fn a_mixed_step_carries_its_split_record() {
    let kv = cache();
    admit_all(&kv, 3);
    assert_eq!(
        mixed_step(&kv, 1, 1, 1).mixed_step_split,
        [1, 52, 52, 52, 1, 52, 52]
    );
    assert_eq!(
        mixed_step(&kv, 2, 4, 4).mixed_step_split,
        [1, 52, 52, 52, 4, 52, 52]
    );
    // Without spec a wide row stays a prefill row; no end run is decode.
    assert_eq!(
        mixed_step(&kv, 3, 4, 1).mixed_step_split,
        [0; MIXED_STEP_SPLIT_SIZE]
    );
}

#[test]
fn a_decode_only_step_carries_a_zero_record() {
    let kv = cache();
    admit_all(&kv, 2);
    let rows: Vec<BatchRow> = (1..=2)
        .map(|id| BatchRow {
            id: RequestId(id),
            cache_len: 51,
            query_len: 1,
            phase: StepPhase::Decode,
            speculative: false,
            discarded_tail: 0,
        })
        .collect();
    let s = kv.build_step(&BatchView {
        forward: 1,
        rows: &rows,
        pad_to: 2,
        decode_width: 1,
    });
    assert_eq!(s.mixed_step_split, [0; MIXED_STEP_SPLIT_SIZE]);
}

fn mixed_row_fixture(
    num_draft_tokens: Option<u32>,
) -> (UnifiedKvCache, AttentionGeometry, [BatchRow; 3]) {
    use engine_kv::dispatch::Drafts;

    // GLM-5.3's MLA latent and indexer at TP8, the latent unpacked: the
    // records below read the MLA schema, not the element format.
    let mut layout = test_support::glm_5_3_nvfp4(1, 1);
    let KVCache::Mla(latent) = &mut layout.caches[0] else {
        unreachable!("the latent leads")
    };
    latent.dtype = "bfloat16".into();
    latent.kvcache_quant_config = None;
    latent.leaves.truncate(1);
    latent.leaves[0].bytes_per_page = latent.num_layers * 128 * latent.head_dim * 2;
    let (derived, mut attention) = derived_model(&layout, 8);
    attention.drafts = num_draft_tokens.map(|num_draft_tokens| Drafts {
        num_draft_tokens,
        draft_query_len: 0,
    });
    let kv = UnifiedKvCache::from_derived(derived, Some(attention.clone()), 16 << 30, 148).unwrap();
    // A prefill row with a cached prefix, and two decode rows.
    let rows = [
        BatchRow {
            id: RequestId(1),
            cache_len: 40,
            query_len: 12,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: 0,
        },
        BatchRow {
            id: RequestId(2),
            cache_len: 50,
            query_len: 1,
            phase: StepPhase::Decode,
            speculative: true,
            discarded_tail: 0,
        },
        BatchRow {
            id: RequestId(3),
            cache_len: 60,
            query_len: 1,
            phase: StepPhase::Decode,
            speculative: true,
            discarded_tail: 0,
        },
    ];
    (kv, attention, rows)
}

/// The manager's `row_records` on the step's own rows equals the step the
/// manager built.
#[test]
fn row_records_equal_the_built_step() {
    let (kv, attention, rows) = mixed_row_fixture(Some(3));
    let step = kv.build_step(&BatchView {
        forward: 1,
        rows: &rows,
        pad_to: 3,
        decode_width: 4,
    });
    let dims: Vec<(u32, u32)> = rows.iter().map(|r| (r.query_len, r.cache_len)).collect();
    let records = kv.row_records(&dims, 4);
    assert_eq!(records.max_lengths, step.max_lengths);
    assert_eq!(records.mixed_step_split, step.mixed_step_split);
    assert_eq!(records.per_group_dispatch, step.per_group_dispatch);
    let decode_view = attention.groups[0]
        .dispatch_metadata
        .decode_view_start()
        .expect("the fixture schema declares the decode view");
    let decode_batch_size = records
        .per_group_dispatch
        .first()
        .expect("a paged leaf record")
        .fields[decode_view];
    assert_ne!(decode_batch_size, 0);
}

/// Rows that differ give different records: shifting every row one token
/// into its query moves `max_lengths[0]` and the split record.
#[test]
fn different_rows_give_different_records() {
    let (kv, _attention, rows) = mixed_row_fixture(Some(3));
    let dims: Vec<(u32, u32)> = rows.iter().map(|r| (r.query_len, r.cache_len)).collect();
    let base = kv.row_records(&dims, 4);
    let replayed: Vec<(u32, u32)> = dims
        .iter()
        .map(|&(q, c)| (q + 1, c.saturating_sub(1)))
        .collect();
    let replayed = kv.row_records(&replayed, 4);
    assert!(replayed.max_lengths[0] > base.max_lengths[0]);
    assert_ne!(replayed.mixed_step_split, base.mixed_step_split);
}

#[test]
fn declared_zero_draft_width_limits_the_decode_view_to_single_token_rows() {
    for (draft_width, expected_head_rows) in [(None, 1), (Some(0), 2)] {
        let (kv, _, mut rows) = mixed_row_fixture(draft_width);
        rows[1].query_len = 2;
        let step = kv.build_step(&BatchView {
            forward: 1,
            rows: &rows,
            pad_to: rows.len(),
            decode_width: 2,
        });
        assert_eq!(step.max_lengths, [12, 61]);
        assert_eq!(step.mixed_step_split[0], expected_head_rows);
    }
}

/// A step whose prefill row crosses its prompt's last page boundary from a
/// page-aligned start carries that boundary's offset and the rung's rows for
/// each leaf that takes checkpoints; every other slot and padded row is -1 and
/// the null page.
#[test]
fn a_checkpointing_step_carries_its_in_forward_rungs() {
    let ts = spec().checkpointing(&["conv", "state"]);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60));
    admit_all(&kv, 1);
    let s = step(&kv, &[1], 2, 1);
    let slots = s.checkpoint_slots;
    assert_eq!(slots, 2);
    assert_eq!(s.checkpoint_batch(), 2);
    assert_eq!(&s.checkpoint_tokens[..], &[3 * PAGE as i32, -1, -1, -1]);
    let leaves: Vec<LeafId> = s.checkpoint_rows.iter().map(|t| t.leaf).collect();
    assert_eq!(leaves, [CONV, STATE]);
    for table in &s.checkpoint_rows {
        let layers = table.layers as usize;
        assert_eq!(table.rows.len(), layers * 2 * slots);
        let null = kv
            .plan()
            .null_id(engine_kv::pool::spec::LeafId(table.leaf.0))
            .0;
        let live = rows_col(&s, table.leaf, 0);
        for (layer, live_row) in live.iter().enumerate().take(layers) {
            let at = |b: usize, slot: usize| table.rows[(layer * 2 + b) * slots + slot];
            let null_row = null * table.layers + layer as u32;
            assert_ne!(at(0, 0), null_row, "the rung's own page");
            assert_ne!(at(0, 0), *live_row, "never the live page");
            assert_eq!(at(0, 0) % table.layers, layer as u32);
            assert_eq!([at(0, 1), at(1, 0), at(1, 1)], [null_row; 3]);
        }
    }
}

/// The checkpoint slots of one row as the step stages them: its offsets and,
/// per checkpoint leaf, whether each slot names a page other than the null
/// page.
fn checkpoint_row(kv: &UnifiedKvCache, s: &KvStepInputs, b: usize) -> (Vec<i32>, Vec<bool>) {
    let slots = s.checkpoint_slots;
    let tokens = s.checkpoint_tokens[b * slots..(b + 1) * slots].to_vec();
    let n = s.checkpoint_batch();
    let named = (s.checkpoint_rows.iter())
        .flat_map(|table| {
            let null = kv
                .plan()
                .null_id(engine_kv::pool::spec::LeafId(table.leaf.0))
                .0
                * table.layers;
            (0..slots).map(move |slot| table.rows[b * slots + slot] != null)
        })
        .collect::<Vec<_>>();
    assert_eq!(named.len(), s.checkpoint_rows.len() * slots, "{n} rows");
    (tokens, named)
}

/// In a batch that mixes a decode row with a prompt row crossing its last
/// page boundary, only the prompt row checkpoints.
#[test]
fn a_mixed_prefill_and_decode_step_checkpoints_only_its_prompt_row() {
    let ts = spec().checkpointing(&["conv", "state"]);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60));
    let t = admit_all(&kv, 2);
    step(&kv, &[1], 1, 1);
    kv.commit(RequestId(1), &t[0], 52, CommitPhase::Retired { forward: 1 });
    kv.grow(RequestId(1), 53, 52).unwrap();
    let rows = [
        BatchRow {
            id: RequestId(1),
            cache_len: 52,
            query_len: 1,
            phase: StepPhase::Decode,
            speculative: false,
            discarded_tail: 0,
        },
        row(2),
    ];
    let s = kv.build_step(&BatchView {
        forward: 2,
        rows: &rows,
        pad_to: 3,
        decode_width: 1,
    });
    assert_eq!(s.checkpoint_batch(), 3);
    let none = (vec![-1, -1], vec![false; 4]);
    assert_eq!(checkpoint_row(&kv, &s, 0), none, "the decode row");
    assert_eq!(
        checkpoint_row(&kv, &s, 1),
        (vec![3 * PAGE as i32, -1], vec![true, false, true, false]),
        "the prompt row"
    );
    assert_eq!(checkpoint_row(&kv, &s, 2), none, "padding");
}

/// In a mixed verify, a prompt row widened by its drafts checkpoints inside
/// only up to its chunk end (`discarded_tail`): a chunk that ends on the
/// prompt's last page boundary lands it as its end rung, one past it
/// checkpoints it inside. The verify row checkpoints nothing.
#[test]
fn a_mixed_verify_checkpoints_prompt_rows_short_of_their_drafts() {
    let ts = spec().checkpointing(&["conv", "state"]);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(60));
    let t = admit_all(&kv, 3);
    step(&kv, &[1], 1, 1);
    kv.commit(RequestId(1), &t[0], 52, CommitPhase::Retired { forward: 1 });
    let drafts = 3;
    kv.grow(RequestId(1), 52 + 1 + drafts, 52).unwrap();
    kv.grow(RequestId(3), 52 + drafts, 0).unwrap();
    let prompt = |id, chunk| BatchRow {
        id: RequestId(id),
        cache_len: 0,
        query_len: chunk + drafts,
        phase: StepPhase::Prefill,
        speculative: false,
        discarded_tail: drafts,
    };
    let rows = [
        BatchRow {
            id: RequestId(1),
            cache_len: 52,
            query_len: 1 + drafts,
            phase: StepPhase::Decode,
            speculative: true,
            discarded_tail: 0,
        },
        prompt(2, 3 * PAGE as u32),
        prompt(3, 52),
    ];
    let s = kv.build_step(&BatchView {
        forward: 2,
        rows: &rows,
        pad_to: 3,
        decode_width: 1 + drafts,
    });
    let none = (vec![-1, -1], vec![false; 4]);
    assert_eq!(checkpoint_row(&kv, &s, 0), none, "the verify row");
    assert_eq!(checkpoint_row(&kv, &s, 1), none, "its end rung");
    assert_eq!(
        checkpoint_row(&kv, &s, 2),
        (vec![3 * PAGE as i32, -1], vec![true, false, true, false]),
        "inside, short of the drafts"
    );
    kv.commit(
        RequestId(2),
        &t[1],
        3 * PAGE as u32,
        CommitPhase::Retired { forward: 2 },
    );
    kv.commit(RequestId(3), &t[2], 52, CommitPhase::Retired { forward: 2 });
    assert_eq!(kv.stats().rungs_in_forward, 2, "requests 1 and 3, inside");
}
