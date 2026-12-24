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
//! The invariant checker: [`check_invariants`] is called after
//! every operation in the property tests.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use thiserror::Error;

use super::{
    Engine,
    compact::{Carrier, MoveState},
    images::ImageIdx,
    request::ReqState,
    slab::PageState,
    spec::{LeafId, LeafKind, LittleId},
    tier::TierBits,
};

/// A broken invariant, with enough context to find it.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("invariant violated: {0}")]
pub struct Violation(pub String);

macro_rules! ensure {
    ($cond:expr, $($arg:tt)*) => {
        if !$cond {
            return Err(Violation(format!($($arg)*)));
        }
    };
}

/// Check every structural invariant of `e`.
#[allow(clippy::too_many_lines)]
pub fn check_invariants(e: &Engine) -> Result<(), Violation> {
    let plan = &e.plan;
    let pool = &e.pool;

    // Expected references per page: request slots, lease entries, pins.
    let mut expected: HashMap<(LeafId, LittleId), u32> = HashMap::new();
    for r in e.reqs.values() {
        r.for_each_ref(|l, id| *expected.entry((l, id)).or_default() += 1);
        e.rec_refs(r, |l, id| *expected.entry((l, id)).or_default() += 1);
    }
    for pages in e.leases.values() {
        for (l, id) in pages {
            *expected.entry((*l, *id)).or_default() += 1;
        }
    }
    e.held_refs(|_, l, id| *expected.entry((l, id)).or_default() += 1);
    for l in &plan.leaves {
        // The pool itself holds each leaf's null page.
        *expected.entry((l.id, plan.null_id(l.id))).or_default() += 1;
        for id in 0..pool.littles[l.id.index()].len() {
            let id = LittleId(u32::try_from(id).expect("id"));
            let m = pool.meta(l.id, id);
            *expected.entry((l.id, id)).or_default() += m.pins;
        }
    }

    // Pages: state, refcount, node and image linkage, queues.
    let mut cached_per_leaf = vec![0usize; plan.leaves.len()];
    let live_images: HashSet<ImageIdx> = e.images.iter().map(|(idx, _)| idx).collect();
    for l in &plan.leaves {
        // The null page stays held, unpublished, on the leaf's pinned page.
        let null = plan.null_id(l.id);
        let (m0, h0) = (pool.meta(l.id, null), pool.locate(l.id, null).0);
        ensure!(
            m0.state == PageState::Active
                && m0.pins == 0
                && m0.node.is_none()
                && m0.image.is_none()
                && pool.huge[h0 as usize].leaf == Some(l.id)
                && pool.is_pinned(h0),
            "the null page of {:?} was released, published or retyped",
            l.name
        );
        for raw in 0..pool.littles[l.id.index()].len() {
            let id = LittleId(u32::try_from(raw).expect("id"));
            let m = pool.meta(l.id, id);
            let want = expected.get(&(l.id, id)).copied().unwrap_or(0);
            ensure!(
                m.refcnt == want,
                "{:?} page {raw}: refcnt {} but {} request, lease and pin references",
                l.name,
                m.refcnt,
                want
            );
            match m.state {
                PageState::Pristine => ensure!(
                    m.refcnt == 0 && m.node.is_none() && m.image.is_none() && m.pins == 0,
                    "{:?} page {raw}: free page with refs or an owner link",
                    l.name
                ),
                PageState::Active => {
                    ensure!(m.refcnt > 0, "{:?} page {raw}: held with no refs", l.name);
                }
                PageState::Evictable => {
                    cached_per_leaf[l.id.index()] += 1;
                    ensure!(m.refcnt == 0, "{:?} page {raw}: cached with refs", l.name);
                    ensure!(
                        m.node.is_some() || m.image.is_some(),
                        "{:?} page {raw}: cached but unpublished",
                        l.name
                    );
                    ensure!(
                        l.class.kind() != LeafKind::Scratch,
                        "scratch page {raw} cached"
                    );
                }
            }
            ensure!(
                !m.dead_pending || m.state == PageState::Active,
                "{:?} page {raw}: dead_pending on a {:?} page",
                l.name,
                m.state
            );
            ensure!(
                m.pins <= m.refcnt,
                "{:?} page {raw}: more pins than refs",
                l.name
            );
            if let Some(n) = m.node {
                ensure!(
                    l.class.kind() != LeafKind::Scratch,
                    "scratch page {raw} published"
                );
                ensure!(
                    e.chain.node(n).local_page(l.id) == Some(id),
                    "{:?} page {raw}: node does not point back at it",
                    l.name
                );
            }
            if let Some(img) = m.image {
                ensure!(
                    l.class.kind() == LeafKind::Embedding,
                    "{:?} page {raw}: image link off the Embedding leaf",
                    l.name
                );
                ensure!(
                    m.node.is_none(),
                    "{:?} page {raw}: image link and chain node both set",
                    l.name
                );
                ensure!(
                    live_images.contains(&img),
                    "{:?} page {raw}: image link {img:?} with no entry",
                    l.name
                );
                let entry = e.images.entry(img);
                ensure!(
                    entry.ready,
                    "{:?} page {raw}: image link before its rows were written",
                    l.name
                );
                ensure!(
                    entry.leaf == l.id && entry.pages.contains(&id),
                    "{:?} page {raw}: image entry does not list it",
                    l.name
                );
            }
        }
        // Every unreferenced page of a typed huge page is on its leaf's list,
        // ordinary unsaved cached pages also on the save list.
        let mut listed = BTreeSet::new();
        let mut saveable = BTreeSet::new();
        for raw in 0..pool.littles[l.id.index()].len() {
            let id = LittleId(u32::try_from(raw).expect("id"));
            let m = pool.meta(l.id, id);
            let typed = pool.huge[pool.locate(l.id, id).0 as usize].leaf == Some(l.id);
            if typed && m.state != PageState::Active {
                listed.insert(id);
            }
            if m.state == PageState::Evictable && pool.saveable_key(l.id, id) {
                saveable.insert(id);
            }
        }
        let list: Vec<LittleId> = pool.unreferenced(l.id).collect();
        ensure!(
            list.len() == listed.len() && list.iter().all(|id| listed.contains(id)),
            "{:?}: free list holds {} pages but {} are unreferenced",
            l.name,
            list.len(),
            listed.len()
        );
        ensure!(
            pool.saveable(l.id).collect::<BTreeSet<_>>() == saveable,
            "{:?}: save list out of sync",
            l.name
        );
        // Cached pages of active huge pages are also on the active lists, and
        // each list holds only its bucket.
        let active: BTreeSet<LittleId> = pool
            .evictable_pages(l.id)
            .filter(|k| pool.huge[pool.locate(l.id, k.id).0 as usize].active > 0)
            .map(|k| k.id)
            .collect();
        ensure!(
            pool.active_evictable(l.id).collect::<BTreeSet<_>>() == active,
            "{:?}: active list out of sync",
            l.name
        );
        ensure!(
            pool.buckets_consistent(l.id),
            "{:?}: a cached page sits on another bucket's list",
            l.name
        );
        let cached = pool.evictable_pages(l.id).count();
        ensure!(
            cached == cached_per_leaf[l.id.index()],
            "{:?}: list holds {cached} cached pages but {} are cached",
            l.name,
            cached_per_leaf[l.id.index()]
        );
    }

    // Huge pages: counters, partition into free / held / cached, sets.
    let mut pristine = BTreeSet::new();
    let mut evictable = 0;
    let mut open: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); plan.leaves.len()];
    for (h, info) in pool.huge.iter().enumerate() {
        let h = u32::try_from(h).expect("huge index");
        let Some(leaf) = info.leaf else {
            ensure!(
                info.active == 0 && info.evictable == 0 && info.pristine == 0,
                "pristine huge page {h} has counters"
            );
            ensure!(
                pool.bucket_counts(h) == [0; 3],
                "pristine huge page {h} has bucket counts"
            );
            pristine.insert(h);
            continue;
        };
        let ratio = pool.ratio(leaf);
        let (mut free, mut held, mut cached) = (0, 0, 0);
        for j in 0..ratio {
            match pool.meta(leaf, pool.id_at(leaf, h, j)).state {
                PageState::Pristine => free += 1,
                PageState::Active => held += 1,
                PageState::Evictable => cached += 1,
            }
        }
        ensure!(
            (info.pristine, info.active, info.evictable) == (free, held, cached),
            "huge page {h}: counters {:?} but pages {:?}",
            (info.pristine, info.active, info.evictable),
            (free, held, cached)
        );
        ensure!(
            held + cached + free == ratio,
            "huge page {h}: held + cached + free != ratio"
        );
        ensure!(
            held + cached > 0,
            "typed huge page {h} is entirely free but not pristine"
        );
        if held > 0 && free > 0 {
            open[leaf.index()].insert(h);
        }
        let mut counts = [0u32; 3];
        for k in pool.evictable_keys(h) {
            counts[k.bucket as usize] += 1;
        }
        ensure!(
            pool.bucket_counts(h) == counts,
            "huge page {h}: bucket counts {:?}, scan says {counts:?}",
            pool.bucket_counts(h)
        );
        if held == 0 {
            evictable += 1;
            let class = 1 + pool.max_evictable(h).bucket as usize;
            ensure!(
                pool.idle_class(h) == Some(class),
                "evictable huge page {h} filed under {:?}, not class {class}",
                pool.idle_class(h)
            );
        } else {
            ensure!(
                pool.idle_class(h).is_none(),
                "huge page {h} active but idle"
            );
        }
    }
    let mut idle = 0;
    for class in 0..4 {
        for &h in pool.idle_list(class) {
            ensure!(
                pool.idle_class(h) == Some(class),
                "idle list {class} holds {h}"
            );
            idle += 1;
        }
    }
    ensure!(
        idle == pristine.len() + evictable && evictable == pool.evictable_count(),
        "idle lists hold {idle} huge pages, {} pristine and {evictable} evictable",
        pristine.len()
    );
    ensure!(
        pristine.iter().all(|h| pool.idle_class(*h) == Some(0)),
        "pristine list out of sync"
    );
    for l in &plan.leaves {
        ensure!(
            open[l.id.index()]
                == pool
                    .open_list(l.id)
                    .iter()
                    .copied()
                    .collect::<BTreeSet<_>>(),
            "open list of {:?} out of sync",
            l.name
        );
    }
    ensure!(
        pool.usage() == pool.usage_scan(),
        "usage sums drifted from the huge pages' counters"
    );
    ensure!(
        pool.evictable_sums() == pool.evictable_sums_scan().as_slice(),
        "evictable usage sums drifted from the evictable huge pages' counters"
    );

    // Chain index: links, depths, published pages, anchor runs, coupling.
    for (idx, node) in e.chain.iter() {
        ensure!(
            e.chain.lookup(node.key) == Some(idx),
            "node {idx:?} not reachable by its key"
        );
        ensure!(!node.local().is_empty(), "empty prefix entry {idx:?}");
        for (l, id) in node.local() {
            let m = pool.meta(*l, *id);
            ensure!(
                m.node == Some(idx),
                "node {idx:?}: page {l:?}/{id:?} points elsewhere"
            );
            ensure!(
                m.state != PageState::Pristine,
                "node {idx:?}: free page {l:?}/{id:?}"
            );
        }
        // Coupled recurrent pages are all present or all absent.
        for (l, _) in node.local() {
            if plan.leaf(*l).class.kind() == LeafKind::Recurrent {
                for s in e.couple_of(*l) {
                    ensure!(
                        node.local_page(*s).is_some(),
                        "rung at {idx:?}: coupled leaf {s:?} missing"
                    );
                }
            }
        }
        // Cached descendants may survive a missing full-leaf anchor. Hit
        // resolution checks the complete joint prefix before claiming pages.
    }
    // Image index: holders match the requests holding each entry, and a
    // pending entry's pages are still unlinked.
    let mut image_holders: HashMap<ImageIdx, u32> = HashMap::new();
    for r in e.reqs.values() {
        for &(idx, _, _) in &r.images {
            *image_holders.entry(idx).or_default() += 1;
        }
    }
    for (idx, entry) in e.images.iter() {
        let want = image_holders.get(&idx).copied().unwrap_or(0);
        ensure!(
            entry.holders == want,
            "image {idx:?}: {want} requests hold it but it counts {} holders",
            entry.holders
        );
        if !entry.ready {
            ensure!(entry.holders > 0, "image {idx:?}: pending with no holders");
            for id in &entry.pages {
                ensure!(
                    pool.meta(entry.leaf, *id).image.is_none(),
                    "image {idx:?}: pending page {id:?} still linked"
                );
            }
        }
    }
    // No page is referenced twice by one request (a slot aliasing another is
    // silent wrong KV) or twice by one lease.
    for r in e.reqs.values() {
        let mut seen: BTreeSet<(LeafId, LittleId)> = BTreeSet::new();
        let mut dup: Option<(LeafId, LittleId)> = None;
        let mut visit = |l: LeafId, id: LittleId| {
            if !seen.insert((l, id)) {
                dup = Some((l, id));
            }
        };
        r.for_each_ref(&mut visit);
        e.rec_refs(r, &mut visit);
        e.held_refs(|id, l, p| {
            if id == r.id {
                visit(l, p);
            }
        });
        ensure!(
            dup.is_none(),
            "request {:?} references page {:?} twice",
            r.id,
            dup
        );
    }
    for (lease, pages) in &e.leases {
        let mut seen = BTreeSet::new();
        for p in pages {
            ensure!(
                seen.insert(*p),
                "lease {lease:?} references page {p:?} twice"
            );
        }
    }
    // A slot handled by `commit` that is published sits under the node of its
    // own key; a window slot below `reclaimed` is null.
    for r in e.reqs.values() {
        for l in &plan.leaves {
            let slots = &r.slots[l.id.index()];
            for (p, id) in slots.held() {
                if !slots.published[p as usize] || l.class.kind() == LeafKind::Scratch {
                    continue;
                }
                let Some(n) = pool.meta(l.id, id).node else {
                    continue;
                };
                if let Some(key) = r.keys.get(p as usize) {
                    ensure!(
                        e.chain.node(n).key == *key,
                        "request {:?}: {:?} slot {p} is published under another page's node",
                        r.id,
                        l.name
                    );
                }
            }
            if matches!(l.class.kind(), LeafKind::Window { .. }) {
                for p in 0..slots
                    .reclaimed
                    .min(u32::try_from(slots.pages.len()).expect("len"))
                {
                    ensure!(
                        slots.pages[p as usize].is_null(),
                        "request {:?}: window slot {p} below reclaimed {} is held",
                        r.id,
                        slots.reclaimed
                    );
                }
            }
        }
        for (g, rec) in r.rec.iter().enumerate() {
            let unredirected = rec.pending.iter().filter(|p| !p.redirected).count();
            ensure!(
                unredirected <= 1,
                "request {:?}: group {g} has {unredirected} unredirected pending rungs",
                r.id
            );
            ensure!(
                unredirected == 0 || rec.successor.is_some(),
                "request {:?}: group {g} has a pending rung but no successor",
                r.id
            );
        }
    }

    // Requests: seats, scratch, slots, loading.
    ensure!(
        e.reqs.len() <= plan.max_batch_size as usize,
        "seated requests exceed max_batch_size"
    );
    for r in e.reqs.values() {
        for l in plan
            .leaves
            .iter()
            .filter(|l| l.class.kind() == LeafKind::Scratch)
        {
            let held = r.slots[l.id.index()].held().count();
            ensure!(
                held == 1,
                "request {:?} holds {held} pages in scratch leaf {:?}",
                r.id,
                l.name
            );
        }
        for (g, rec) in r.rec.iter().enumerate() {
            ensure!(
                rec.live.len() == e.rec_groups[g].len(),
                "request {:?}: group {g} has {} live pages",
                r.id,
                rec.live.len()
            );
        }
        for l in plan
            .leaves
            .iter()
            .filter(|l| matches!(l.class.kind(), LeafKind::Full | LeafKind::Window { .. }))
        {
            for (p, id) in r.slots[l.id.index()].held() {
                let m = pool.meta(l.id, id);
                if r.state == ReqState::Loading && m.tier.contains(TierBits::LOADING) {
                    ensure!(
                        m.node.is_none(),
                        "loading request {:?}: page {p} published",
                        r.id
                    );
                }
            }
        }
        if let Some(pid) = r.peer_load {
            ensure!(
                r.state == ReqState::Loading,
                "request {:?} waits for peer load {pid:?} but is not loading",
                r.id
            );
            let Some(pl) = e.peer_loads.get(&pid) else {
                return Err(Violation(format!(
                    "request {:?}: peer load {pid:?} untracked",
                    r.id
                )));
            };
            ensure!(
                pl.req == r.id && !pl.orphaned,
                "request {:?}: peer load {pid:?} belongs to {:?} (orphaned {})",
                r.id,
                pl.req,
                pl.orphaned
            );
        }
        if r.state == ReqState::Loading && r.load.is_none() {
            ensure!(
                r.peer_load.is_some(),
                "loading request {:?} has no load",
                r.id
            );
        }
        if r.state == ReqState::Loading && r.load.is_some() {
            let Some(lid) = r.load else {
                return Err(Violation(format!("loading request {:?} has no load", r.id)));
            };
            let Some(ls) = e.tier.loads.get(&lid) else {
                return Err(Violation(format!(
                    "loading request {:?}: load {lid:?} untracked",
                    r.id
                )));
            };
            for it in &ls.items {
                let m = pool.meta(it.leaf, it.dst);
                ensure!(
                    m.tier.contains(TierBits::LOADING),
                    "load item {it:?} not pinned"
                );
                ensure!(
                    m.node.is_none(),
                    "load item {it:?} published before landing"
                );
            }
        }
    }
    // A page awaiting its peer copy is held, flagged, never saved and never
    // offered to another replica; a read pin carries its flag.
    for p in &e.peer_pending {
        let m = pool.meta(p.leaf, p.dst);
        ensure!(
            m.state == PageState::Active
                && m.tier.contains(TierBits::PEER_PENDING)
                && m.tier.contains(TierBits::FROM_PEER),
            "peer copy into {:?}/{:?} pending but the page is {:?} {:?}",
            p.leaf,
            p.dst,
            m.state,
            m.tier
        );
        ensure!(
            !e.tier
                .saves
                .values()
                .any(|s| s.leaf == p.leaf && s.src == p.dst),
            "pending peer page {:?}/{:?} is being saved",
            p.leaf,
            p.dst
        );
    }
    // A side-stream peer load's pages stay private and pinned until it lands;
    // its outstanding count is its pending copies.
    for (pid, pl) in &e.peer_loads {
        let pending = e
            .peer_pending
            .iter()
            .filter(|p| p.load == Some(*pid))
            .count();
        ensure!(
            pending == pl.outstanding && pending > 0,
            "peer load {pid:?}: {pending} pending copies, {} outstanding",
            pl.outstanding
        );
        for (leaf, p, dst) in &pl.pages {
            let m = pool.meta(*leaf, *dst);
            ensure!(
                m.node.is_none() && m.tier.contains(TierBits::PEER_PENDING),
                "peer load {pid:?}: page {p} of {leaf:?} published or unpinned before landing"
            );
        }
    }
    for p in &e.peer_pending {
        ensure!(
            p.side == p.load.is_some(),
            "peer copy into {:?}/{:?}: side {} but load {:?}",
            p.leaf,
            p.dst,
            p.side,
            p.load
        );
    }
    for (leaf, id) in e.peer_reads.keys() {
        ensure!(
            pool.meta(*leaf, *id).tier.contains(TierBits::PEER_READ),
            "page {leaf:?}/{id:?} is read by a peer copy but not flagged"
        );
    }
    for l in &plan.leaves {
        for raw in 1..pool.littles[l.id.index()].len() {
            let id = LittleId(u32::try_from(raw).expect("id"));
            if pool.meta(l.id, id).tier.contains(TierBits::PEER_PENDING) {
                ensure!(
                    e.peer_pending.iter().any(|p| p.leaf == l.id && p.dst == id),
                    "{:?} page {raw} is flagged PEER_PENDING but untracked",
                    l.name
                );
            }
        }
    }

    // The sparse host mirror: a host page is named by the requests' tables
    // that read it, the copy filling it, and the device page whose content it
    // holds — and by nothing else. The free list and the live host pages
    // partition the mirror's ids, and a mirrored page names its host page.
    if let Some(mirror) = &e.mirror {
        let sparse_leaf = e
            .sparse_leaf()
            .expect("a mirror needs the plan's sparse leaf");
        let live = |host: u32| -> Option<&super::sparse::HostPage> {
            mirror
                .slot(host)
                .and_then(|slot| mirror.pages[slot].as_ref())
        };
        let mut named: BTreeMap<u32, u32> = BTreeMap::new();
        let mut hot_owner: BTreeMap<LittleId, super::spec::ReqId> = BTreeMap::new();
        for r in e.reqs.values() {
            let Some(state) = &r.sparse else {
                continue;
            };
            ensure!(
                state.host.len() == state.mirrored.len(),
                "request {:?}: {} host entries but {} mirrored flags",
                r.id,
                state.host.len(),
                state.mirrored.len()
            );
            for (p, &host) in state.host.iter().enumerate() {
                ensure!(
                    host == -1 || host >= 0,
                    "request {:?}: slot {p} names host page {host}, neither -1 nor a page id",
                    r.id
                );
                if host >= 0 {
                    let host = u32::try_from(host).expect("a non-negative host id");
                    ensure!(
                        mirror.ids().contains(&host),
                        "request {:?}: slot {p} names host page {host} outside {:?}",
                        r.id,
                        mirror.ids()
                    );
                    let page = live(host);
                    ensure!(
                        page.is_some(),
                        "request {:?}: slot {p} names host page {host}, which is free",
                        r.id
                    );
                    *named.entry(host).or_default() += 1;
                    ensure!(
                        !state.mirrored[p] || page.is_some_and(|h| h.landed),
                        "request {:?}: slot {p} is mirrored before its copy landed",
                        r.id
                    );
                }
                ensure!(
                    !state.mirrored[p] || host >= 0,
                    "request {:?}: slot {p} is mirrored with no host page",
                    r.id
                );
            }
            let slots = &r.slots[state.leaf.index()];
            let hot_width = usize::try_from(e.hot_pages).unwrap_or(usize::MAX) + 1;
            if !state.hot.is_empty() {
                ensure!(
                    state.hot.len() == hot_width,
                    "request {:?}: hot region has {} pages, expected {hot_width}",
                    r.id,
                    state.hot.len()
                );
            }
            for &id in &state.hot {
                ensure!(
                    !id.is_null(),
                    "request {:?}: null page in its hot region",
                    r.id
                );
                ensure!(
                    hot_owner.insert(id, r.id).is_none(),
                    "hot page {id:?} is held by two requests"
                );
                ensure!(
                    !slots.held().any(|(_, slot)| slot == id),
                    "request {:?}: hot page {id:?} is also one of its slots",
                    r.id
                );
            }
            let top = u32::try_from(slots.pages.len()).expect("page count");
            ensure!(
                state.released_through <= top,
                "request {:?}: released through {} of {top} slots",
                r.id,
                state.released_through
            );
            for p in 0..state.released_through as usize {
                if slots.pages.get(p).is_none_or(|id| id.is_null()) {
                    ensure!(
                        !state.hot.is_empty(),
                        "request {:?}: slot {p} released with no hot region",
                        r.id
                    );
                    let host = state.host.get(p).copied().unwrap_or(-1);
                    ensure!(
                        host >= 0 && state.mirrored.get(p).copied().unwrap_or(false),
                        "request {:?}: released slot {p} has no landed host copy",
                        r.id
                    );
                }
            }
            if r.state == ReqState::Active && r.computed >= r.prompt_len {
                for (p, id) in slots
                    .pages
                    .iter()
                    .enumerate()
                    .skip(state.released_through as usize)
                {
                    ensure!(
                        !id.is_null(),
                        "request {:?}: decoding slot {p} is null at or above released_through {}",
                        r.id,
                        state.released_through
                    );
                }
            }
        }
        let mut held: BTreeSet<u32> = named.keys().copied().collect();
        // A copy in flight holds its host page, and names the device page it
        // reads.
        let copying: BTreeMap<u32, u32> = e
            .sparse_outbox
            .iter()
            .chain(e.sparse_running.iter())
            .fold(BTreeMap::new(), |mut acc, job| {
                *acc.entry(job.host_page).or_default() += 1;
                acc
            });
        for job in e.sparse_outbox.iter().chain(e.sparse_running.iter()) {
            ensure!(
                mirror.ids().contains(&job.host_page),
                "mirror copy of {:?} page {} uses host page {} outside {:?}",
                job.req,
                job.page,
                job.host_page,
                mirror.ids()
            );
            held.insert(job.host_page);
            ensure!(
                live(job.host_page).is_some_and(|p| p.copying),
                "the copy of {:?} page {} does not hold host page {}",
                job.req,
                job.page,
                job.host_page
            );
            ensure!(
                live(job.host_page).is_some_and(|p| p.device == Some((sparse_leaf, job.src))),
                "the copy of {:?} page {} names host page {} of another device page",
                job.req,
                job.page,
                job.host_page
            );
        }
        // A device page has at most one mirror, of a page that still holds
        // its bytes: held by a request, or cached as a published prefix page.
        for (&(leaf, id), &host) in &mirror.by_device {
            ensure!(
                leaf == sparse_leaf,
                "a host mirror names {leaf:?} page {id:?}, not the sparse leaf {sparse_leaf:?}"
            );
            ensure!(
                live(host).is_some_and(|p| p.device == Some((leaf, id))),
                "device page {leaf:?}/{id:?} names host page {host}, which does not name it"
            );
            ensure!(
                pool.meta(leaf, id).state != PageState::Pristine,
                "the mirror of {leaf:?} page {id:?} outlives its bytes"
            );
            held.insert(host);
        }
        ensure!(
            mirror
                .pages
                .iter()
                .flatten()
                .filter(|p| p.device.is_some())
                .count()
                == mirror.by_device.len(),
            "the host pages' device pages and the by-device map disagree"
        );
        // A live host page holds exactly the tables that name it, and either
        // bytes that landed or a copy in flight.
        for (host, page) in mirror.ids().zip(&mirror.pages) {
            let Some(page) = page else {
                continue;
            };
            let count = named.get(&host).copied().unwrap_or(0);
            ensure!(
                page.holders.len() == count as usize,
                "host page {host}: {} holders but {count} tables name it",
                page.holders.len()
            );
            for (r, slot) in &page.holders {
                ensure!(
                    e.reqs
                        .get(r)
                        .and_then(|q| q.sparse.as_ref())
                        .and_then(|s| s.host.get(*slot as usize))
                        .copied()
                        == Some(i32::try_from(host).expect("a host page id fits i32")),
                    "host page {host}: its holder ({r:?}, {slot}) does not name it"
                );
            }
            ensure!(
                page.landed || page.copying,
                "host page {host} is live with neither bytes nor a copy in flight"
            );
            ensure!(
                !page.copying || copying.get(&host) == Some(&1),
                "host page {host} says a copy is in flight and none is"
            );
        }
        ensure!(
            mirror.free.iter().all(|h| live(*h).is_none()),
            "a host page is on the free list and in use"
        );
        let mut all: BTreeSet<u32> = mirror.free.iter().copied().collect();
        ensure!(
            all.len() == mirror.free.len(),
            "the host free list holds a page twice"
        );
        all.extend(held);
        ensure!(
            all.len() == mirror.capacity as usize && mirror.ids().all(|h| all.contains(&h)),
            "the host free list and the live host pages do not partition {:?}",
            mirror.ids()
        );
    } else {
        for r in e.reqs.values() {
            ensure!(
                r.sparse
                    .as_ref()
                    .is_none_or(|s| s.host.iter().all(|h| *h == -1)),
                "request {:?} holds host pages with no mirror installed",
                r.id
            );
        }
    }

    // Pins match the tier state machine.
    let mut pinned: BTreeMap<(LeafId, LittleId), u32> = BTreeMap::new();
    for ls in e.tier.loads.values() {
        for it in &ls.items {
            *pinned.entry((it.leaf, it.dst)).or_default() += 1;
        }
    }
    for s in e.tier.saves.values() {
        *pinned.entry((s.leaf, s.src)).or_default() += 1;
    }
    for p in &e.peer_pending {
        *pinned.entry((p.leaf, p.dst)).or_default() += 1;
    }
    for ((leaf, id), n) in &e.peer_reads {
        *pinned.entry((*leaf, *id)).or_default() += n;
    }
    for job in e.sparse_outbox.iter().chain(e.sparse_running.iter()) {
        let leaf = e
            .sparse_leaf()
            .expect("a mirror copy needs the plan's sparse leaf");
        *pinned.entry((leaf, job.src)).or_default() += 1;
    }
    for d in &e.compactor.drains {
        for mv in &d.moves {
            match mv.state {
                MoveState::Copying => {
                    *pinned.entry((d.leaf, mv.src)).or_default() += 1;
                    *pinned.entry((d.leaf, mv.dst)).or_default() += 1;
                }
                MoveState::Switched { .. } => {
                    *pinned.entry((d.leaf, mv.src)).or_default() += 1;
                }
                MoveState::Done => {}
            }
        }
    }
    for l in &plan.leaves {
        for raw in 1..pool.littles[l.id.index()].len() {
            let id = LittleId(u32::try_from(raw).expect("id"));
            let want = pinned.get(&(l.id, id)).copied().unwrap_or(0);
            ensure!(
                pool.meta(l.id, id).pins == want,
                "{:?} page {raw}: {} pins but {want} in-flight transfers",
                l.name,
                pool.meta(l.id, id).pins
            );
        }
    }
    check_compaction(e)?;
    check_holds(e)
}

/// Prompt checkpoint holds (see `hold.rs`): each belongs to a seated request,
/// and holds only active pages of its prompt checkpoint
/// ([`Engine::is_checkpoint_page`]); a page's `holds` counts the holds on it
/// (the reference counts above include them), and the pool's per huge page
/// count of hold-only pages agrees with the pages.
fn check_holds(e: &Engine) -> Result<(), Violation> {
    let mut bad: Option<String> = None;
    let mut counts: HashMap<(LeafId, LittleId), u32> = HashMap::new();
    e.held_refs(|id, l, p| {
        *counts.entry((l, p)).or_default() += 1;
        if bad.is_some() {
            return;
        }
        let Some(r) = e.reqs.get(&id) else {
            bad = Some(format!(
                "request {id:?} holds {l:?}/{p:?} but is not seated"
            ));
            return;
        };
        let m = e.pool.meta(l, p);
        if m.state != PageState::Active || !e.is_checkpoint_page(r, l, p) {
            bad = Some(format!(
                "request {id:?} holds {l:?}/{p:?} ({:?}), not a page of its prompt \
                 checkpoint at {} pages",
                m.state,
                e.prompt_checkpoint_pages(r.prompt_len)
            ));
        }
    });
    if let Some(v) = bad {
        return Err(Violation(v));
    }
    let mut hold_only: HashMap<u32, u32> = HashMap::new();
    for l in &e.plan.leaves {
        for i in 0..e.pool.littles[l.id.index()].len() {
            let id = LittleId(u32::try_from(i).expect("page index"));
            let held = counts.get(&(l.id, id)).copied().unwrap_or(0);
            ensure!(
                e.pool.meta(l.id, id).holds == held,
                "{:?}/{id:?} counts {} holds, {held} hold it",
                l.id,
                e.pool.meta(l.id, id).holds
            );
            if e.pool.is_hold_only(l.id, id) {
                *hold_only.entry(e.pool.locate(l.id, id).0).or_default() += 1;
            }
        }
    }
    ensure!(
        &hold_only == e.pool.hold_only(),
        "hold-only pages per huge page {hold_only:?}, the pool counts {:?}",
        e.pool.hold_only()
    );
    Ok(())
}

/// Compaction's drains against the pages they pin (see `compact.rs`), and its
/// indexes against a scan.
fn check_compaction(e: &Engine) -> Result<(), Violation> {
    let pool = &e.pool;
    pool.compaction_indexes_consistent()
        .map_err(|v| Violation(format!("compaction index: {v}")))?;
    let mut tracked: HashSet<(LeafId, LittleId, bool)> = HashSet::new();
    let mut huge: HashSet<u32> = HashSet::new();
    let queued = e
        .compactor
        .drains
        .iter()
        .filter(|d| d.carrier == Carrier::Queued)
        .map(|d| d.moves.len())
        .sum::<usize>();
    ensure!(
        queued == e.compactor.copies.len(),
        "{queued} moves wait to be handed out but {} copies are queued",
        e.compactor.copies.len()
    );
    for d in &e.compactor.drains {
        ensure!(huge.insert(d.h), "huge page {} drains twice", d.h);
        ensure!(
            d.moves.iter().any(|m| m.state != MoveState::Done),
            "drain of huge page {} has nothing left",
            d.h
        );
        for mv in &d.moves {
            let (s, t) = (pool.meta(d.leaf, mv.src), pool.meta(d.leaf, mv.dst));
            ensure!(
                pool.locate(d.leaf, mv.src).0 == d.h,
                "move source {:?} is outside huge page {}",
                mv.src,
                d.h
            );
            match mv.state {
                MoveState::Copying => {
                    ensure!(
                        s.state == PageState::Active && s.tier.contains(TierBits::MOVE_SOURCE),
                        "copying move source {:?}/{:?} is {:?} {:?}",
                        d.leaf,
                        mv.src,
                        s.state,
                        s.tier
                    );
                    ensure!(
                        t.state == PageState::Active
                            && t.tier.contains(TierBits::MOVE_PENDING)
                            && t.node.is_none()
                            && t.refcnt == t.pins,
                        "copying move destination {:?}/{:?} is {:?} {:?}, node {:?}, {} refs {} pins: \
                         visible before its copy executed",
                        d.leaf,
                        mv.dst,
                        t.state,
                        t.tier,
                        t.node,
                        t.refcnt,
                        t.pins
                    );
                    ensure!(
                        !e.compactor
                            .drains
                            .iter()
                            .any(|o| o.h == pool.locate(d.leaf, mv.dst).0),
                        "move destination {:?} lies in a draining huge page",
                        mv.dst
                    );
                    tracked.insert((d.leaf, mv.src, true));
                    tracked.insert((d.leaf, mv.dst, false));
                }
                MoveState::Switched { .. } => {
                    ensure!(
                        s.state == PageState::Active
                            && s.tier.contains(TierBits::MOVE_SOURCE)
                            && s.node.is_none(),
                        "switched move source {:?}/{:?} is {:?} {:?}, node {:?}",
                        d.leaf,
                        mv.src,
                        s.state,
                        s.tier,
                        s.node
                    );
                    ensure!(
                        !t.tier.contains(TierBits::MOVE_PENDING),
                        "switched move destination {:?} still pending",
                        mv.dst
                    );
                    tracked.insert((d.leaf, mv.src, true));
                }
                MoveState::Done => {}
            }
        }
    }
    check_move_flags(e, &tracked)
}

/// Every page flagged as a move's source or destination is one a drain
/// tracks (`tracked`: leaf, page, whether a source).
fn check_move_flags(
    e: &Engine,
    tracked: &HashSet<(LeafId, LittleId, bool)>,
) -> Result<(), Violation> {
    let pool = &e.pool;
    for l in &e.plan.leaves {
        for raw in 1..pool.littles[l.id.index()].len() {
            let id = LittleId(u32::try_from(raw).expect("id"));
            let tier = pool.meta(l.id, id).tier;
            for (bit, src) in [
                (TierBits::MOVE_SOURCE, true),
                (TierBits::MOVE_PENDING, false),
            ] {
                ensure!(
                    !tier.contains(bit) || tracked.contains(&(l.id, id, src)),
                    "{:?} page {raw} is flagged {bit:?} but no move tracks it",
                    l.name
                );
            }
        }
    }
    Ok(())
}
