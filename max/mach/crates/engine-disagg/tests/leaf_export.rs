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
//! Disaggregation export from the unified cache's leaf views (design 3.14,
//! 4.3, 8.3): the transfer groups are leaf units in the arena, the handle names
//! the request's pages leaf by leaf, and the export lease stays pinned,
//! charged to the exporting request and not to a separate cap, until the reader
//! releases it or it expires. The forward and the wire are not run: the
//! connector mints handles over a loopback transport on a host-memory arena.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]

use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use engine_core::{
    BatchRow, BatchView, CommitPhase, KvAdmit, KvRelease, RequestId, StepPhase,
    disagg::{DisaggConfig, DisaggRole, KvTransferError},
};
use engine_disagg::{
    Clock, ConnectorSetup, DisaggConnector, KvHandle, LeafExports, LeafLayout, LoopbackFabric,
    LoopbackTransport,
};
use engine_kv::{
    KvTransferConnector, UnifiedKvCache,
    pool::testing::{TestSpec, family_prompt},
};

const PAGE: usize = 16;

struct TestClock {
    start: Instant,
    offset: Mutex<Duration>,
}

impl Clock for TestClock {
    fn now(&self) -> Instant {
        self.start + *self.offset.lock().unwrap()
    }

    fn unix_ms(&self) -> u64 {
        1_000_000 + u64::try_from(self.offset.lock().unwrap().as_millis()).unwrap()
    }
}

struct Rig {
    kv: UnifiedKvCache,
    layout: LeafLayout,
    connector: Arc<DisaggConnector>,
    exports: LeafExports,
    clock: Arc<TestClock>,
    /// The host-memory arena the layout points at; kept alive.
    arena: Vec<u8>,
}

fn rig() -> Rig {
    export_rig(|connector| connector)
}

fn export_rig(configure: impl FnOnce(DisaggConnector) -> DisaggConnector) -> Rig {
    let ts = TestSpec::new()
        .window("win", 32, 1)
        .full("kv", 2)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(3);
    let kv = UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(40));
    let fl = kv.fabric_layout();
    let arena = vec![0u8; fl.arena_len as usize];
    let layout = LeafLayout::from_fabric(&fl, &[arena.as_ptr() as usize], 1, true);
    let fabric = LoopbackFabric::new();
    // SAFETY: the arena outlives the transport (both live in the rig) and
    // nothing reads through it here.
    let transport = Arc::new(unsafe { LoopbackTransport::new(fabric, 1) });
    let clock = Arc::new(TestClock {
        start: Instant::now(),
        offset: Mutex::new(Duration::ZERO),
    });
    let connector = DisaggConnector::with_clock(
        ConnectorSetup {
            role: DisaggRole::Export,
            config: DisaggConfig {
                role: Some(DisaggRole::Export),
                ..DisaggConfig::default()
            },
            model_id: "test/leaf-export".to_owned(),
            windows: layout.windows.clone(),
            kv_layout: layout.kv_layout.clone(),
            transfer: layout.transfer.clone(),
        },
        transport,
        clock.clone(),
    );
    let connector = Arc::new(configure(connector));
    let exports = LeafExports::new(
        layout.leaves.clone(),
        layout.rows.clone(),
        layout.windows.clone(),
        PAGE,
    );
    Rig {
        kv,
        layout,
        connector,
        exports,
        clock,
        arena,
    }
}

fn held(kv: &UnifiedKvCache) -> u64 {
    kv.stats().leaves.iter().map(|l| l.active).sum()
}

/// Prefill `n` tokens of a fresh prompt for request `id`.
fn prefill(kv: &UnifiedKvCache, id: u64, family: u64, n: usize) -> Vec<u32> {
    let t = family_prompt(family, usize::MAX / 2, 0, n);
    kv.admit(&KvAdmit {
        id: RequestId(id),
        tokens: &t,
        media: &[],
        through: n as u32,
        replica: 0,
        tier: None,
        hint: None,
    })
    .expect("admit");
    kv.grow(RequestId(id), n as u32, 0).expect("grow");
    kv.build_step(&BatchView {
        forward: id,
        rows: &[BatchRow {
            id: RequestId(id),
            cache_len: 0,
            query_len: n as u32,
            phase: StepPhase::Prefill,
            speculative: false,
            discarded_tail: 0,
        }],
        pad_to: 1,
        decode_width: 1,
    });
    kv.commit(
        RequestId(id),
        &t,
        n as u32,
        CommitPhase::Retired { forward: id },
    );
    t
}

fn as_i64(t: &[u32]) -> Vec<i64> {
    t.iter().map(|&x| i64::from(x)).collect()
}

#[test]
fn transfer_groups_are_the_paged_leaf_units_of_the_arena() {
    let r = rig();
    let fl = r.kv.fabric_layout();
    let base = r.arena.as_ptr() as usize;
    assert_eq!(r.layout.transfer.groups.len(), 4);
    assert_eq!(r.layout.windows, vec![Some(32), None, None, None]);
    assert_eq!(r.layout.rows, vec![false, false, true, true]);
    r.layout
        .transfer
        .validate_arenas()
        .expect("inside the arena");
    assert_eq!(r.layout.transfer.arenas[0].ptr, base);
    assert_eq!(r.layout.transfer.arenas[0].len as u64, fl.arena_len);
    for (g, leaf) in r.layout.leaves.iter().enumerate() {
        let l = fl.leaves.iter().find(|l| l.leaf == *leaf).unwrap();
        let group = &r.layout.transfer.groups[g];
        assert_eq!(
            group.bases[0],
            base + l.offset as usize,
            "arena base + offset"
        );
        assert_eq!(group.page_bytes as u64, l.page_bytes);
        assert_eq!(group.tensor_bytes as u64, l.len);
        // A little page id is a row of the unit: `base + id * d_l`.
        assert_eq!(
            r.layout.transfer.page_addr(g, 0, 3),
            base + l.offset as usize + 3 * l.page_bytes as usize
        );
        assert_eq!(r.layout.kv_layout.groups[g].pages as u64, l.blocks - 1);
    }
}

#[test]
fn an_export_names_the_requests_pages_leaf_by_leaf_and_holds_them_pinned() {
    let r = rig();
    let n = 3 * PAGE + 2;
    let t = prefill(&r.kv, 1, 7, n);
    let export =
        r.kv.export(RequestId(1), &[])
            .expect("a running request exports");
    let pages = export.leaves.clone();
    let handle = r
        .exports
        .mint(&*r.connector, RequestId(1), export, &as_i64(&t), None, &[])
        .expect("minted");
    let decoded = KvHandle::decode_checked(&handle).expect("a valid handle");
    assert_eq!(decoded.groups.len(), 4);
    for (g, leaf) in r.layout.leaves.iter().enumerate() {
        let want = &pages.iter().find(|p| p.leaf == *leaf).unwrap().pages;
        let end = n.div_ceil(PAGE);
        let first = decoded.groups[g].first_slot as usize;
        let got: Vec<u32> = decoded.groups[g].page_ids.clone();
        if r.layout.rows[g] {
            assert_eq!(&got[..], &want[..1], "leaf {leaf:?}");
        } else {
            assert_eq!(&got[..], &want[first..end], "leaf {leaf:?}");
        }
        assert_eq!(
            decoded.groups[g].page_bytes as usize,
            r.layout.transfer.groups[g].page_bytes
        );
        assert_eq!(
            decoded.groups[g].base_addrs,
            vec![r.layout.transfer.groups[g].bases[0] as u64]
        );
    }
    // The request finishes: its pages stay pinned by the export lease, which
    // holds them until the reader releases (no separate page cap involved).
    assert!(r.exports.on_release(&*r.connector, RequestId(1)));
    drop(r.kv.release(RequestId(1), KvRelease::Finish));
    assert!(held(&r.kv) > 0, "pinned for the reader");
    assert_eq!(r.exports.held(), 1);
    // The reader releases; the next poll frees the lease and the pages return.
    assert!(r.connector.release_export(&handle));
    let poll = r.connector.poll();
    assert_eq!(poll.released, vec![RequestId(1)]);
    assert_eq!(r.exports.settle(&poll), 1);
    assert_eq!(held(&r.kv), 0, "pages returned when the lease dropped");
    assert_eq!(r.exports.held(), 0);
}

#[test]
fn a_sink_releases_pinned_pages_on_poll_while_an_ordinary_export_waits() {
    for sink in [false, true] {
        let r = export_rig(|connector| {
            let connector = connector.hold_exports_past_lease(Duration::from_mins(1));
            if sink {
                connector.settle_exports_on_mint()
            } else {
                connector
            }
        });
        let tokens = prefill(&r.kv, 1, 7, 2 * PAGE + 1);
        let snapshot = r.kv.export(RequestId(1), &[]).unwrap();
        let handle = r
            .exports
            .mint(
                &*r.connector,
                RequestId(1),
                snapshot,
                &as_i64(&tokens),
                None,
                &[],
            )
            .unwrap();
        KvHandle::decode_checked(&handle).expect("the sink still mints a real handle");
        assert!(r.exports.on_release(&*r.connector, RequestId(1)));
        drop(r.kv.release(RequestId(1), KvRelease::Finish));
        assert!(held(&r.kv) > 0);
        let poll = r.connector.poll();
        if sink {
            assert_eq!(poll.released, vec![RequestId(1)]);
            assert_eq!(r.exports.settle(&poll), 1);
            assert_eq!(held(&r.kv), 0);
            assert_eq!(r.exports.held(), 0);
            assert!(!r.connector.pending());
            assert!(r.connector.poll().released.is_empty());
        } else {
            assert!(poll.released.is_empty());
            assert_eq!(r.exports.settle(&poll), 0);
            assert!(held(&r.kv) > 0);
            assert!(r.connector.pending());
            assert!(r.connector.release_unpublished_export(&handle));
            assert_eq!(r.exports.settle(&r.connector.poll()), 1);
            assert_eq!(held(&r.kv), 0);
        }
    }
}

#[test]
fn a_request_without_an_export_frees_its_pages_at_release() {
    let r = rig();
    prefill(&r.kv, 1, 8, 3 * PAGE + 2);
    drop(r.kv.release(RequestId(1), KvRelease::Finish));
    assert_eq!(held(&r.kv), 0);
}

#[test]
fn an_expired_lease_returns_its_pages_without_a_reader_release() {
    let r = rig();
    let t = prefill(&r.kv, 1, 9, 2 * PAGE + 1);
    let export = r.kv.export(RequestId(1), &[]).unwrap();
    r.exports
        .mint(&*r.connector, RequestId(1), export, &as_i64(&t), None, &[])
        .unwrap();
    assert!(r.exports.on_release(&*r.connector, RequestId(1)));
    drop(r.kv.release(RequestId(1), KvRelease::Finish));
    assert!(held(&r.kv) > 0);
    // Not yet expired: nothing to settle.
    assert_eq!(r.exports.settle(&r.connector.poll()), 0);
    r.clock
        .offset
        .lock()
        .unwrap()
        .clone_from(&Duration::from_secs(31));
    let poll = r.connector.poll();
    assert_eq!(poll.released, vec![RequestId(1)]);
    assert_eq!(r.exports.settle(&poll), 1);
    assert_eq!(held(&r.kv), 0);
}

/// Rows a forward skipped (decoder-side replay) leave window pages nobody
/// wrote. A reader never reads the ones below its window start, so an export
/// still mints; one the reader would read fails the mint, and the router
/// serves the request locally instead of handing out unwritten bytes.
#[test]
fn a_skipped_window_page_fails_the_mint_only_where_a_reader_reads_it() {
    let n = 3 * PAGE + 2;
    // The reader's window (32 tokens) starts in page 1 of pages 0..4.
    for (skipped, mints) in [(0..PAGE, true), (0..PAGE + 1, false), (0..3 * PAGE, false)] {
        let r = rig();
        let t = prefill(&r.kv, 1, 12, n);
        r.kv.skip_window_writes(RequestId(1), skipped.start as u32..skipped.end as u32);
        let export = r.kv.export(RequestId(1), &[]).unwrap();
        let minted = r
            .exports
            .mint(&*r.connector, RequestId(1), export, &as_i64(&t), None, &[]);
        assert_eq!(minted.is_ok(), mints, "{skipped:?}");
        if !mints {
            assert!(matches!(minted, Err(KvTransferError::NotResident)));
            assert_eq!(r.exports.held(), 0);
        }
    }
}

#[test]
fn an_export_that_cannot_mint_pins_nothing() {
    let r = rig();
    let t = prefill(&r.kv, 1, 10, 2 * PAGE + 1);
    let export = r.kv.export(RequestId(1), &[]).unwrap();
    // More tokens than the request holds pages for: the snapshot is refused
    // and the lease drops with the failed mint.
    let mut longer = as_i64(&t);
    longer.extend(0..(4 * PAGE) as i64);
    let err = r
        .exports
        .mint(&*r.connector, RequestId(1), export, &longer, None, &[])
        .unwrap_err();
    assert!(matches!(err, KvTransferError::NotResident));
    assert_eq!(r.exports.held(), 0);
    drop(r.kv.release(RequestId(1), KvRelease::Finish));
    assert_eq!(held(&r.kv), 0, "no lease was left pinning pages");
}

#[test]
fn a_settled_export_before_the_request_releases_leaves_no_lease_behind() {
    let r = rig();
    let t = prefill(&r.kv, 1, 11, 2 * PAGE + 1);
    let export = r.kv.export(RequestId(1), &[]).unwrap();
    r.exports
        .mint(&*r.connector, RequestId(1), export, &as_i64(&t), None, &[])
        .unwrap();
    // The lease expires while the request still runs.
    r.clock
        .offset
        .lock()
        .unwrap()
        .clone_from(&Duration::from_secs(31));
    let _ = r.connector.poll();
    // The release finds no export to hold: the lease must not stay pinned.
    assert!(!r.exports.on_release(&*r.connector, RequestId(1)));
    assert_eq!(r.exports.held(), 0);
    drop(r.kv.release(RequestId(1), KvRelease::Finish));
    assert_eq!(held(&r.kv), 0);
}
