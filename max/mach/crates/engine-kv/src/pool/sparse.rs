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
//! Host mirror bookkeeping for sparse-offload (Hybrid `HiSparse`) requests: a
//! free list over the pinned host region's pages, per request the host table
//! naming each logical page's copy, and the queue of device-to-host copies the
//! adapter runs (see "Sparse offload" in `max/mach/docs/kv-cache.md`).
//!
//! A host page mirrors one *device* page's content, not one request's logical
//! page: a page a prefix-cache hit attaches is already mirrored, so the new
//! request shares the host page its writer queued instead of copying the same
//! bytes again. A host page lives while any of these names it: a request's
//! host table, a copy still queued or running, and the device page itself
//! while that page holds the content (held by a request or cached as a
//! published prefix page).
//!
//! Bookkeeping only: no copy reaches a device, and the hot region holds the
//! pages a decoding request leases when it gives up its cold latent pages.
//! Everything here is inert until [`Engine::configure_sparse`] installs a
//! mirror, and a plan with no `sparse_offload` leaf never uses it at all.

use std::{collections::HashMap, ops::Range};

use smallvec::SmallVec;

use super::{
    Demand, Engine, accounting,
    evict::Bucket,
    request::{ReqState, RequestKv},
    slab::Decref,
    spec::{LeafId, LittleId, ReqId},
    tier::TierBits,
};

/// A request's sparse-offload bookkeeping: the host table of its sparse
/// leaf's logical pages, and the hot region it leases.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseState {
    /// The leaf these tables belong to.
    pub(super) leaf: LeafId,
    /// Per logical page: the host page holding its copy, or -1. Shorter than
    /// the sequence's page count until a page gets a copy. Two requests whose
    /// pages are the same device page name the same host page.
    pub(super) host: Vec<i32>,
    /// Per logical page: whether its host copy has landed.
    pub(super) mirrored: Vec<bool>,
    /// The next logical page [`Engine::stage_mirrors`] walks.
    pub(super) mirror_lo: u32,
    /// Logical pages below this hold no device copy any more.
    pub(super) released_through: u32,
    /// The hot region's little pages, in slot order with the state page last;
    /// empty until a request leases one.
    pub(super) hot: Vec<LittleId>,
}

impl SparseState {
    fn new(leaf: LeafId) -> SparseState {
        SparseState {
            leaf,
            host: Vec::new(),
            mirrored: Vec::new(),
            mirror_lo: 0,
            released_through: 0,
            hot: Vec::new(),
        }
    }
}

/// The pinned host region cut into pages, as a free list of the ids
/// `base..base + capacity`. A pool that is one of several data-parallel
/// replicas owns its own range of the one region, so the ids it hands out
/// name host pages no other replica writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostMirror {
    pub(super) base: u32,
    pub(super) capacity: u32,
    pub(super) free: Vec<u32>,
    /// Per host page id: who reads it, `None` while the page is free.
    pub(super) pages: Vec<Option<HostPage>>,
    /// The host page mirroring each mirrored device page's content, for as
    /// long as that page holds it.
    pub(super) by_device: HashMap<(LeafId, LittleId), u32>,
}

/// One host page of the mirror and what names it: the requests reading it,
/// the copy filling it, and the device page whose content it holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostPage {
    /// Every (request, logical page) naming this page, in the order they
    /// named it. A copy landing marks each of them mirrored.
    pub(super) holders: SmallVec<[(ReqId, u32); 2]>,
    /// A copy is queued or running: it holds the page until it reports.
    pub(super) copying: bool,
    /// The copy landed: the page holds the device page's bytes.
    pub(super) landed: bool,
    /// The device page whose content the page mirrors, while that page holds
    /// it: held by a request or cached as a published prefix page.
    pub(super) device: Option<(LeafId, LittleId)>,
}

impl HostMirror {
    /// Every page of `ids` free, handed out lowest id first.
    fn with_ids(ids: Range<u32>) -> HostMirror {
        let capacity = ids.end - ids.start;
        HostMirror {
            base: ids.start,
            capacity,
            pages: (0..capacity).map(|_| None).collect(),
            free: ids.rev().collect(),
            by_device: HashMap::new(),
        }
    }

    /// The host page ids this mirror hands out.
    #[must_use]
    pub fn ids(&self) -> Range<u32> {
        self.base..self.base + self.capacity
    }

    /// `host`'s index into `pages`, if it is one of this mirror's ids.
    pub(super) fn slot(&self, host: u32) -> Option<usize> {
        self.ids()
            .contains(&host)
            .then(|| (host - self.base) as usize)
    }

    fn take(&mut self) -> Option<u32> {
        let page = self.free.pop()?;
        let slot = (page - self.base) as usize;
        self.pages[slot] = Some(HostPage {
            holders: SmallVec::new(),
            copying: false,
            landed: false,
            device: None,
        });
        Some(page)
    }

    fn put(&mut self, page: u32) {
        let slot = self.slot(page).expect("a host page of this mirror");
        debug_assert!(!self.free.contains(&page), "host page {page} freed twice");
        debug_assert!(
            self.pages[slot].is_some(),
            "host page {page} freed while it was free"
        );
        self.pages[slot] = None;
        self.free.push(page);
    }

    /// A live host page's record.
    fn page(&self, host: u32) -> &HostPage {
        let slot = self.slot(host).expect("a host page of this mirror");
        self.pages[slot].as_ref().expect("a live host page")
    }

    fn page_mut(&mut self, host: u32) -> &mut HostPage {
        let slot = self.slot(host).expect("a host page of this mirror");
        self.pages[slot].as_mut().expect("a live host page")
    }

    /// The host page mirroring the content of device page `(leaf, id)`.
    fn host_for(&self, leaf: LeafId, id: LittleId) -> Option<u32> {
        self.by_device.get(&(leaf, id)).copied()
    }

    /// Whether nothing names `host` any more: no request's table, no copy in
    /// flight, and no device page holding its content. A page that is free
    /// already is not unclaimed: it is gone.
    fn unclaimed(&self, host: u32) -> bool {
        self.slot(host)
            .and_then(|slot| self.pages[slot].as_ref())
            .is_some_and(|p| p.holders.is_empty() && !p.copying && p.device.is_none())
    }

    /// Give up the mirror of `(leaf, id)`: its content is gone, so the copy
    /// would be stale. The host page itself outlives it while a request's
    /// table still names it.
    fn release_device(&mut self, leaf: LeafId, id: LittleId) -> Option<u32> {
        let host = self.by_device.remove(&(leaf, id))?;
        let page = self.page_mut(host);
        debug_assert_eq!(page.device, Some((leaf, id)), "a host page's device page");
        page.device = None;
        Some(host)
    }

    /// Host pages the mirror holds.
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Host pages handed out.
    #[must_use]
    pub fn in_use(&self) -> u64 {
        u64::from(self.capacity) - u64::try_from(self.free.len()).expect("page count fits u64")
    }
}

/// One complete sparse page's device-to-host copy, from `src` of the sparse
/// leaf into `host_page` of the mirror.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirrorJob {
    pub req: ReqId,
    /// The logical page the copy mirrors: its index in the host table.
    pub page: u32,
    pub src: LittleId,
    pub host_page: u32,
}

/// Sparse-offload usage: host pages handed out, copies that landed, copies
/// queued or running, and hot regions held.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparseStats {
    pub host_pages_in_use: u64,
    pub mirrored_pages: u64,
    pub jobs_in_flight: u64,
    /// Requests holding a hot region.
    pub hot_regions: u64,
}

/// What one [`Engine::reclaim_sparse`] call freed: pages the pool has now,
/// and pages a live forward still reads that free when it retires. A page
/// another request still holds is in neither count: the pool has it only
/// once its last holder lets go.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparseReclaim {
    pub freed_now: u32,
    pub freed_at_retire: u32,
}

impl Engine {
    /// Install the host mirror: the host page ids in `host` to hand out (one
    /// replica's share of the region), a hot region of `hot_pages` for the
    /// step tables to size, and `lease_min_pages` the sparse-leaf pages a
    /// request must hold before it may lease one. Boot sets
    /// `lease_min_pages` to twice `hot_pages + 1`; tests use smaller values.
    /// Boot-time: a request admitted before it carries no host table.
    #[allow(clippy::similar_names)] // The mirror and the hot region are named so.
    pub fn configure_sparse(&mut self, host: Range<u32>, hot_pages: u32, lease_min_pages: u32) {
        debug_assert!(
            self.reqs.is_empty() && self.sparse_running.is_empty(),
            "configure_sparse runs before the first admission"
        );
        self.hot_pages = hot_pages;
        self.lease_min_pages = lease_min_pages;
        self.mirror = (!host.is_empty()).then(|| HostMirror::with_ids(host));
        self.sparse_outbox.clear();
    }

    /// Take the host mirror back without touching the hot region or the
    /// lease minimum: a boot with no side copy engine keeps completed pages
    /// on the device, so no host page is staged and nothing is pinned or
    /// queued for a copy. Like [`Self::configure_sparse`], a boot-time call
    /// before the first admission.
    pub fn clear_host_mirror(&mut self) {
        self.mirror = None;
    }

    /// The plan's sparse leaf, if it declares one.
    #[must_use]
    pub fn sparse_leaf(&self) -> Option<LeafId> {
        self.plan
            .leaves
            .iter()
            .find(|l| l.class.sparse_offload())
            .map(|l| l.id)
    }

    /// Pages of the hot region a sparse request leases (`hot_width - 1`), 0
    /// while no mirror is configured.
    #[must_use]
    pub fn hot_pages(&self) -> u32 {
        self.hot_pages
    }

    /// Copies queued since the last call, in queue order. The page each reads
    /// stays pinned (`MIRRORING`) until [`Self::mirror_done`] reports it.
    pub fn take_mirror_jobs(&mut self) -> Vec<MirrorJob> {
        let jobs = std::mem::take(&mut self.sparse_outbox);
        self.sparse_running.extend(jobs.iter().copied());
        jobs
    }

    /// A queued copy reached a terminal state: on success every table naming
    /// the host page records its copy, on failure they all stop naming it and
    /// the host page returns to the free list. A copy whose request is gone
    /// keeps nothing, and one another request still names is that request's.
    pub fn mirror_done(&mut self, req: ReqId, page: u32, ok: bool) {
        let Some(job) = self.take_job(req, page) else {
            return;
        };
        if let Some(leaf) = self.sparse_leaf() {
            self.unpin(leaf, job.src, TierBits::MIRRORING);
        }
        let host = job.host_page;
        let id = i32::try_from(host).expect("a host page id fits i32");
        let Some(mirror) = self.mirror.as_mut() else {
            return;
        };
        let page = mirror.page_mut(host);
        page.copying = false;
        page.landed = ok;
        let holders: SmallVec<[(ReqId, u32); 2]> = page.holders.clone();
        for (r, slot) in holders {
            let Some(state) = self.reqs.get_mut(&r).and_then(|q| q.sparse.as_mut()) else {
                continue;
            };
            if state.host.get(slot as usize).copied() != Some(id) {
                continue;
            }
            if ok {
                state.mirrored[slot as usize] = true;
            } else {
                state.host[slot as usize] = -1;
                state.mirrored[slot as usize] = false;
            }
        }
        if !ok {
            // No copy landed, so the device page has none: a later request
            // stages its own rather than sharing a page of stale bytes.
            mirror.page_mut(host).holders.clear();
            if let Some(leaf) = self.sparse_leaf() {
                self.release_device_page(leaf, job.src, host);
            }
        }
        self.free_host_if_unclaimed(host);
    }

    /// Mirror copies queued or running, without walking any request. The
    /// scheduler's fence check runs this every step; [`Self::sparse_stats`]
    /// keeps the full scan for the sampled gauges.
    #[must_use]
    pub fn sparse_jobs_in_flight(&self) -> u64 {
        u64::try_from(self.sparse_outbox.len() + self.sparse_running.len())
            .expect("a copy count fits u64")
    }

    /// Usage of the mirror and the copies moving through it.
    #[must_use]
    pub fn sparse_stats(&self) -> SparseStats {
        let count = |n: usize| u64::try_from(n).expect("a count fits u64");
        SparseStats {
            host_pages_in_use: self.mirror.as_ref().map_or(0, HostMirror::in_use),
            mirrored_pages: count(
                self.reqs
                    .values()
                    .filter_map(|r| r.sparse.as_ref())
                    .map(|s| s.mirrored.iter().filter(|m| **m).count())
                    .sum(),
            ),
            jobs_in_flight: self.sparse_jobs_in_flight(),
            hot_regions: count(
                self.reqs
                    .values()
                    .filter(|r| r.sparse.as_ref().is_some_and(|s| !s.hot.is_empty()))
                    .count(),
            ),
        }
    }

    /// Whether request `id`'s page `page` of the sparse leaf is pinned for a
    /// mirror copy ([`TierBits::MIRRORING`]): staged or queued, until the
    /// copy's fence reports.
    #[must_use]
    pub fn page_mirroring(&self, id: ReqId, page: u32) -> bool {
        let Some(leaf) = self.sparse_leaf() else {
            return false;
        };
        self.reqs
            .get(&id)
            .and_then(|r| r.slots.get(leaf.index()))
            .and_then(|s| s.pages.get(page as usize))
            .is_some_and(|p| {
                !p.is_null() && self.pool.meta(leaf, *p).tier.contains(TierBits::MIRRORING)
            })
    }

    /// The bookkeeping a request admitted to this plan starts with: a host
    /// table per logical page, none of them allocated yet.
    pub(super) fn new_sparse_state(&self) -> Option<SparseState> {
        self.sparse_leaf().map(SparseState::new)
    }

    /// Mirror every complete sparse page from the request's cursor up to
    /// `computed`, skipping slots that hold no page and stopping at the first
    /// page the mirror cannot give a host page. Independent of publication:
    /// a prefix-hit page is complete at admission, before `commit_req` starts.
    pub(super) fn stage_mirrors(&mut self, req: &mut RequestKv, computed: u32) {
        let Some(leaf) = self.sparse_leaf() else {
            return;
        };
        if req.sparse.is_none() {
            return;
        }
        if self.mirror.is_none() {
            return;
        }
        let page = self.plan.page_size.max(1);
        let full = computed / page;
        let mut p = req.sparse.as_ref().expect("checked").mirror_lo;
        while p < full {
            let id = req.slots[leaf.index()]
                .pages
                .get(p as usize)
                .copied()
                .unwrap_or(LittleId::NULL);
            if id.is_null() {
                p += 1;
                continue;
            }
            if !self.stage_mirror(req, p) {
                break;
            }
            p += 1;
        }
        if let Some(state) = req.sparse.as_mut() {
            state.mirror_lo = state.mirror_lo.max(p);
        }
    }

    /// Give the sparse leaf's page at slot `p` a host page and queue its copy,
    /// or name the host page its device page already has. Returns whether the
    /// page has a host page afterwards; `false` when the mirror is out of
    /// pages or the slot holds no page.
    pub(super) fn stage_mirror(&mut self, req: &mut RequestKv, p: u32) -> bool {
        let Some(leaf) = self.sparse_leaf() else {
            return false;
        };
        let Some(state) = req.sparse.as_mut() else {
            return false;
        };
        let slot = p as usize;
        if state.host.len() <= slot {
            state.host.resize(slot + 1, -1);
            state.mirrored.resize(slot + 1, false);
        }
        // A page with a host page is mirrored or being copied already.
        if state.host[slot] >= 0 {
            return true;
        }
        let Some(src) = req.slots[leaf.index()]
            .pages
            .get(slot)
            .copied()
            .filter(|id| !id.is_null())
        else {
            return false;
        };
        // The bytes belong to the device page, so a page another request
        // already mirrored (a prefix-cache hit, or a copy still in flight)
        // needs no second copy: share its host page.
        let mirror = self.mirror.as_mut().expect("stage_mirror needs a mirror");
        let host_page = if let Some(host) = mirror.host_for(leaf, src) {
            host
        } else {
            let Some(host) = mirror.take() else {
                return false;
            };
            let page = mirror.page_mut(host);
            page.device = Some((leaf, src));
            page.copying = true;
            mirror.by_device.insert((leaf, src), host);
            self.pool.add_pin(leaf, src, TierBits::MIRRORING);
            self.sparse_outbox.push(MirrorJob {
                req: req.id,
                page: p,
                src,
                host_page: host,
            });
            host
        };
        let page = mirror.page_mut(host_page);
        page.holders.push((req.id, p));
        let landed = page.landed;
        state.host[slot] = i32::try_from(host_page).expect("a host page id fits i32");
        state.mirrored[slot] = landed;
        true
    }

    /// Give the host pages of a dropped request back: the ones nothing else
    /// names at once, and the rest when the last of their readers or their
    /// copy lets go. The request's hot region is not released here: a
    /// forward still writing its rows and its state page reads them, so the
    /// caller takes their references and lets them go when it releases the
    /// request's lease.
    pub(super) fn drop_sparse_state(&mut self, req: &mut RequestKv) -> Vec<(LeafId, LittleId)> {
        let Some(state) = req.sparse.take() else {
            return Vec::new();
        };
        let hot_region = state
            .hot
            .iter()
            .filter(|id| !id.is_null())
            .map(|&id| (state.leaf, id))
            .collect();
        // The request stops naming every host page in its table. A page the
        // device still holds, or another request still reads, keeps its copy.
        for host in state.host {
            let Ok(host) = u32::try_from(host) else {
                continue;
            };
            if let Some(mirror) = self.mirror.as_mut() {
                mirror.page_mut(host).holders.retain(|(r, _)| *r != req.id);
            }
            self.free_host_if_unclaimed(host);
        }
        // A copy the adapter has not taken yet outlives the request only for
        // the requests that still name its page; one nobody names goes away
        // with the request, releasing its host page and its pin.
        let (dropped, kept): (Vec<MirrorJob>, Vec<MirrorJob>) =
            std::mem::take(&mut self.sparse_outbox)
                .into_iter()
                .partition(|j| {
                    j.req == req.id
                        && self
                            .mirror
                            .as_ref()
                            .is_none_or(|m| m.page(j.host_page).holders.is_empty())
                });
        self.sparse_outbox = kept;
        for job in dropped {
            if let Some(leaf) = self.sparse_leaf() {
                self.unpin(leaf, job.src, TierBits::MIRRORING);
                self.release_device_page(leaf, job.src, job.host_page);
            }
            if let Some(mirror) = self.mirror.as_mut() {
                mirror.page_mut(job.host_page).copying = false;
            }
            self.free_host_if_unclaimed(job.host_page);
        }
        // A copy already handed out keeps its host page and pin until it
        // reports, as the orphan `mirror_done` finds it.
        hot_region
    }

    /// Drop the mirror of a device page whose content just died: the page
    /// went back to the free list, or its cached copy was evicted. The host
    /// page itself outlives it while a request's table still names it.
    pub(super) fn release_device_mirror(&mut self, leaf: LeafId, id: LittleId) {
        let Some(mirror) = self.mirror.as_mut() else {
            return;
        };
        if let Some(host) = mirror.release_device(leaf, id) {
            self.free_host_if_unclaimed(host);
        }
    }

    /// Forget the mirror of `(leaf, id)` when it is `host`, for a copy that
    /// never landed.
    fn release_device_page(&mut self, leaf: LeafId, id: LittleId, host: u32) {
        let Some(mirror) = self.mirror.as_mut() else {
            return;
        };
        if mirror.host_for(leaf, id) != Some(host) {
            return;
        }
        mirror.by_device.remove(&(leaf, id));
        mirror.page_mut(host).device = None;
    }

    /// Return `host` to the free list once nothing names it any more.
    fn free_host_if_unclaimed(&mut self, host: u32) {
        let Some(mirror) = self.mirror.as_mut() else {
            return;
        };
        if mirror.unclaimed(host) {
            mirror.put(host);
        }
    }

    /// Lease a hot region to every decoding request that can hold one, longest
    /// first, without asking the caller for a deficit. Returns how many
    /// regions were leased. A lease may evict cached prefix pages, so this
    /// runs before pressure drives `reclaim_sparse`; once the pool is out of
    /// pages a region cannot be added, and the request keeps its full
    /// residency. Stops at the first request whose lease fails.
    pub fn lease_sparse_hot_regions(&mut self) -> u32 {
        let Some(leaf) = self.sparse_leaf() else {
            return 0;
        };
        if self.mirror.is_none() {
            return 0;
        }
        let lease = self.hot_pages + 1;
        let min = self.lease_min_pages.max(lease);
        let mut candidates: Vec<(ReqId, u32)> = self
            .reqs
            .iter()
            .filter_map(|(&id, req)| {
                if req.state != ReqState::Active || req.computed < req.prompt_len {
                    return None;
                }
                let state = req.sparse.as_ref()?;
                if !state.hot.is_empty() {
                    return None;
                }
                let held = u32::try_from(req.slots[leaf.index()].held().count()).expect("pages");
                (held >= min).then_some((id, held))
            })
            .collect();
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut leased = 0;
        for (id, _) in candidates {
            let Some(mut req) = self.reqs.remove(&id) else {
                continue;
            };
            let Some(hot) = self.lease_sparse_hot(leaf, lease) else {
                self.reqs.insert(id, req);
                break;
            };
            req.sparse.as_mut().expect("a sparse request").hot = hot;
            self.reqs.insert(id, req);
            leased += 1;
        }
        leased
    }

    /// Give up cold sparse pages from requests that already hold a hot
    /// region until `deficit_pages` are covered: requests with the most
    /// releasable pages first, each releasing every mirrored page it can from
    /// the oldest. The last two pages never leave. Pages a live forward still
    /// reads are deferred to retirement and reported separately.
    pub fn reclaim_sparse(&mut self, deficit_pages: u32) -> SparseReclaim {
        let Some(leaf) = self.sparse_leaf() else {
            return SparseReclaim::default();
        };
        if self.mirror.is_none() {
            return SparseReclaim::default();
        }
        let mut candidates: Vec<(ReqId, u32)> = self
            .reqs
            .iter()
            .filter_map(|(&id, req)| {
                if req.state != ReqState::Active || req.computed < req.prompt_len {
                    return None;
                }
                let hot = req.sparse.as_ref().is_some_and(|s| !s.hot.is_empty());
                if !hot {
                    return None;
                }
                let n = Self::sparse_releasable(req, leaf);
                (n > 0).then_some((id, n))
            })
            .collect();
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut total = SparseReclaim::default();
        for (id, _) in candidates {
            if total.freed_now + total.freed_at_retire >= deficit_pages {
                break;
            }
            let Some(mut req) = self.reqs.remove(&id) else {
                continue;
            };
            let got = self.release_sparse_prefix(&mut req, leaf);
            self.reqs.insert(id, req);
            total.freed_now += got.freed_now;
            total.freed_at_retire += got.freed_at_retire;
        }
        total
    }

    /// Releasable pages from `released_through`: the contiguous mirrored
    /// prefix that leaves the last two resident pages, stopping at the first
    /// page with no landed host copy.
    fn sparse_releasable(req: &RequestKv, leaf: LeafId) -> u32 {
        let Some(state) = req.sparse.as_ref() else {
            return 0;
        };
        let slots = &req.slots[leaf.index()];
        let held = u32::try_from(slots.held().count()).expect("page count");
        let end = state
            .released_through
            .saturating_add(held.saturating_sub(2));
        let mut k = state.released_through;
        while k < end {
            let Some(&id) = slots.pages.get(k as usize) else {
                break;
            };
            if id.is_null() || !state.mirrored.get(k as usize).copied().unwrap_or(false) {
                break;
            }
            k += 1;
        }
        k - state.released_through
    }

    /// Release one request's whole releasable prefix. The request must already
    /// hold its hot region; this never leases one.
    fn release_sparse_prefix(&mut self, req: &mut RequestKv, leaf: LeafId) -> SparseReclaim {
        let releasable = Self::sparse_releasable(req, leaf);
        if releasable == 0 {
            return SparseReclaim::default();
        }
        let Some(state) = req.sparse.as_ref() else {
            return SparseReclaim::default();
        };
        if state.hot.is_empty() {
            return SparseReclaim::default();
        }
        let old = state.released_through;
        let k = old + releasable;
        let mut freed = 0;
        let deferred = req
            .last_stamped_forward
            .filter(|f| req.retired_through.is_none_or(|retired| *f > retired));
        for p in old..k {
            let id = req.slots[leaf.index()].pages[p as usize];
            if id.is_null() {
                break;
            }
            let m = self.pool.meta(leaf, id);
            if m.node.is_some()
                && m.bucket != Bucket::Dead
                && !m.window_checkpoint
                && !self.window_anchor(leaf, p, req.prompt_len, req.branch_pages)
            {
                self.pool.meta_mut(leaf, id).bucket = Bucket::Demoted;
            }
            req.slots[leaf.index()].pages[p as usize] = LittleId::NULL;
            if let Some(reader) = deferred {
                req.deferred_pages.push((reader, leaf, id));
            } else if self.release_page(leaf, id) != Decref::StillActive {
                // A page another request still holds gave the pool nothing.
                freed += 1;
            }
        }
        let state = req.sparse.as_mut().expect("a sparse request");
        state.released_through = k;
        let slots = &mut req.slots[leaf.index()];
        slots.lo = slots.lo.max(k);
        let released = k - old;
        if deferred.is_some() {
            SparseReclaim {
                freed_now: 0,
                freed_at_retire: released,
            }
        } else {
            SparseReclaim {
                freed_now: freed,
                freed_at_retire: 0,
            }
        }
    }

    /// Lease `n` pages of the sparse leaf through the same exact plan `grow`
    /// uses, with the state page last and zeroed for its first forward.
    fn lease_sparse_hot(&mut self, leaf: LeafId, n: u32) -> Option<Vec<LittleId>> {
        let hot = n as usize;
        let mut demand = Demand::zeros(self.plan.leaves.len());
        demand.add(leaf, n);
        let mut grant = accounting::plan(&self.pool, &demand, &[]).ok()?;
        let mut pages = Vec::with_capacity(hot);
        for _ in 0..hot {
            if let Ok(page) = self.alloc_granted(leaf, &mut grant) {
                pages.push(page);
            } else {
                for page in pages {
                    self.release_page(leaf, page);
                }
                return None;
            }
        }
        // Only the state page must start at zero: its epoch, slot keys and
        // miss list all read zero as empty. A hot data page needs no zero:
        // `hisparse_resolve` points a selection at one only after
        // `hisparse_gather_group` has queued the copy that fills it, and runs
        // before the attention that reads it, so stale bytes are never read.
        if let Some(&state_page) = pages.last() {
            self.zero_leaf_page(leaf, state_page);
        }
        Some(pages)
    }

    /// The oldest queued copy of `(req, page)`: completions arrive in the
    /// order they were handed out, and a re-admitted request can share its
    /// dropped predecessor's id.
    fn take_job(&mut self, req: ReqId, page: u32) -> Option<MirrorJob> {
        let at = self
            .sparse_running
            .iter()
            .position(|j| j.req == req && j.page == page)?;
        Some(self.sparse_running.remove(at))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::{
        Op,
        request::Release,
        spec::LeafClass,
        testing::{Sim, TestSpec},
        tests_engine::{prompt, r},
    };

    /// Makes `eng`'s leaf 0, a full leaf, its sparse-offload leaf.
    fn offload_leaf_zero(eng: &mut Engine) {
        let LeafClass::Full { sparse_offload, .. } = &mut eng.plan.leaves[0].class else {
            panic!("leaf 0 is not a full leaf");
        };
        *sparse_offload = true;
    }

    /// One 1 MiB full leaf, 16-token pages, long enough for a few pages.
    fn sparse_spec() -> TestSpec {
        TestSpec::new().full("kv", 1).page_size(16).max_seq_len(256)
    }

    /// A sim whose one full leaf is the sparse leaf, with a `host_pages` host
    /// mirror, `hot_pages` hot pages and a lease minimum of `hot_pages + 2`
    /// unless a test overrides it with [`sparse_sim_lease`].
    #[allow(clippy::similar_names)] // The mirror and the hot region are named so.
    fn sparse_sim(host_pages: u32, hot_pages: u32) -> Sim {
        sparse_sim_lease(host_pages, hot_pages, hot_pages + 2)
    }

    #[allow(clippy::similar_names)] // The mirror and the hot region are named so.
    fn sparse_sim_lease(host_pages: u32, hot_pages: u32, lease_min_pages: u32) -> Sim {
        sparse_sim_pool(24, host_pages, hot_pages, lease_min_pages)
    }

    /// [`sparse_sim_lease`] over a pool of exactly `pool_pages` pages, with
    /// `max_seq_len` shrunk to what that pool can hold.
    #[allow(clippy::similar_names)] // The mirror and the hot region are named so.
    fn sparse_sim_pool(
        pool_pages: u64,
        host_pages: u32,
        hot_pages: u32,
        lease_min_pages: u32,
    ) -> Sim {
        let len = u32::try_from(pool_pages).expect("a page count") * 16;
        let ts = sparse_spec().max_seq_len(len);
        let mut eng = ts.engine(pool_pages);
        offload_leaf_zero(&mut eng);
        eng.configure_sparse(0..host_pages, hot_pages, lease_min_pages);
        Sim::with_engine(eng)
    }

    /// Admit `pages` pages of prompt and commit every one of them.
    fn fill(sim: &mut Sim, pages: usize) {
        let tokens = prompt(1, pages, 0);
        sim.admit(r(1), &tokens, &[], 16).expect("admit");
        sim.prefill(r(1), 16).expect("prefill");
    }

    /// Admit and commit `pages` pages of a fresh prompt for `id`.
    fn fill_id(sim: &mut Sim, id: ReqId, pages: usize) {
        let tokens = prompt(id.0, pages, 0);
        sim.admit(id, &tokens, &[], 16).expect("admit");
        sim.prefill(id, 16).expect("prefill");
    }

    fn mirror_all(sim: &mut Sim) {
        for job in sim.eng.take_mirror_jobs() {
            sim.eng.mirror_done(job.req, job.page, true);
        }
    }

    fn host(sim: &Sim) -> &[i32] {
        &sim.eng
            .request(r(1))
            .expect("seated")
            .sparse
            .as_ref()
            .expect("a sparse table")
            .host
    }

    /// The host table of request `id`.
    fn host_of(sim: &Sim, id: ReqId) -> Vec<i32> {
        sim.eng
            .request(id)
            .expect("seated")
            .sparse
            .as_ref()
            .expect("a sparse table")
            .host
            .clone()
    }

    /// The sparse leaf's device pages of request `id`, slot order.
    fn pages_of(sim: &Sim, id: ReqId) -> Vec<LittleId> {
        sim.eng.request(id).expect("seated").slots[0].pages.clone()
    }

    #[test]
    fn every_complete_page_gets_its_own_host_page() {
        let mut sim = sparse_sim(8, 4);
        fill(&mut sim, 3);
        let jobs = sim.eng.take_mirror_jobs();
        assert_eq!(jobs.len(), 3, "one copy per complete page");
        let pages: Vec<u32> = jobs.iter().map(|j| j.page).collect();
        assert_eq!(pages, vec![0, 1, 2]);
        let hosts: Vec<u32> = jobs.iter().map(|j| j.host_page).collect();
        let mut distinct = hosts.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct, hosts, "host pages are distinct");
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 3);
        assert_eq!(sim.eng.sparse_stats().mirrored_pages, 0);
        // The host table names each copy; none has landed yet.
        assert_eq!(
            host(&sim),
            hosts
                .iter()
                .map(|h| i32::try_from(*h).expect("id"))
                .collect::<Vec<_>>()
        );
        let mirrored = &sim
            .eng
            .request(r(1))
            .expect("seated")
            .sparse
            .as_ref()
            .expect("table")
            .mirrored;
        assert!(mirrored.iter().all(|m| !m));
    }

    /// A data-parallel replica owns one range of the shared mirror: its
    /// copies and host table name only ids in that range, and a cancel gives
    /// them back to it.
    #[test]
    fn a_replica_hands_out_only_its_own_host_ids() {
        let mut eng = sparse_spec().max_seq_len(24 * 16).engine(24);
        offload_leaf_zero(&mut eng);
        eng.configure_sparse(8..16, 4, 6);
        let mut sim = Sim::with_engine(eng);
        fill(&mut sim, 3);
        let jobs = sim.eng.take_mirror_jobs();
        assert_eq!(jobs.len(), 3);
        assert!(
            jobs.iter().all(|j| (8..16).contains(&j.host_page)),
            "{jobs:?}"
        );
        assert!(
            host(&sim).iter().all(|h| (8..16).contains(h)),
            "{:?}",
            host(&sim)
        );
        sim.check().expect("invariants");
        // A failed copy frees its page back into the replica's range.
        for job in &jobs {
            sim.eng.mirror_done(job.req, job.page, false);
        }
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 0);
        sim.release(r(1), Release::Cancel).expect("release");
        sim.check().expect("invariants");
    }

    #[test]
    fn a_landed_copy_marks_its_page_and_a_failed_one_frees_it() {
        let mut sim = sparse_sim(8, 4);
        fill(&mut sim, 3);
        let jobs = sim.eng.take_mirror_jobs();
        for job in &jobs[..2] {
            sim.eng.mirror_done(job.req, job.page, true);
        }
        sim.eng.mirror_done(jobs[2].req, jobs[2].page, false);
        let state = sim
            .eng
            .request(r(1))
            .expect("seated")
            .sparse
            .as_ref()
            .expect("table");
        assert_eq!(state.mirrored, vec![true, true, false]);
        assert_eq!(state.host[2], -1, "a failed copy gives its page back");
        assert_eq!(sim.eng.sparse_stats().mirrored_pages, 2);
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 2);
        assert_eq!(sim.eng.sparse_stats().jobs_in_flight, 0);
        // The returned page is handed out again.
        sim.decode(r(1), 1).expect("grow a fourth page");
        sim.decode(r(1), 15).expect("fill the fourth page");
        sim.retire_all(r(1));
        let next = sim.eng.take_mirror_jobs();
        assert_eq!(next.len(), 1);
        assert_eq!(
            i32::try_from(next[0].host_page).expect("id"),
            i32::try_from(jobs[2].host_page).expect("id")
        );
        sim.check().expect("invariants");
    }

    #[test]
    fn finish_and_preemption_keep_the_mirror_while_the_page_does() {
        for preempt in [false, true] {
            let mut sim = sparse_sim_pool(6, 8, 1, 3);
            fill(&mut sim, 3);
            for job in sim.eng.take_mirror_jobs() {
                sim.eng.mirror_done(job.req, job.page, true);
            }
            assert_eq!(sim.eng.sparse_stats().mirrored_pages, 3);
            if preempt {
                sim.preempt(r(1)).expect("preempt");
            } else {
                sim.release(r(1), Release::Finish).expect("release");
            }
            assert!(sim.eng.request(r(1)).is_none(), "the request is gone");
            assert_eq!(sim.eng.sparse_stats().mirrored_pages, 0);
            assert_eq!(
                sim.eng.sparse_stats().host_pages_in_use,
                3,
                "the lease still holds the pages, so their copies stay"
            );
            sim.drop_all_leases();
            assert_eq!(
                sim.eng.sparse_stats().host_pages_in_use,
                3,
                "a published page stays cached, so its copy stays hit-able"
            );
            sim.check().expect("invariants");
            // Evicting the cached pages, for want of room, drops the copies.
            fill_id(&mut sim, r(2), 6);
            assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 6);
            sim.check().expect("invariants");
        }
    }

    #[test]
    fn a_copy_in_flight_outlives_its_request() {
        let mut sim = sparse_sim(8, 4);
        fill(&mut sim, 2);
        let jobs = sim.eng.take_mirror_jobs();
        sim.eng.mirror_done(jobs[0].req, jobs[0].page, true);
        // Page 1's copy is still running when the request is preempted: its
        // host page stays out until the copy reports.
        sim.preempt(r(1)).expect("preempt");
        assert_eq!(
            sim.eng.sparse_stats().host_pages_in_use,
            2,
            "page 0's bytes are the lease's now, and page 1's copy still runs"
        );
        sim.check().expect("invariants while a copy runs");
        sim.eng.mirror_done(jobs[1].req, jobs[1].page, true);
        // The request it was staged for is gone, but the page it mirrors is
        // the lease's now: the bytes and the copy both stay.
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 2);
        assert_eq!(sim.eng.sparse_stats().jobs_in_flight, 0);
        sim.check().expect("invariants");
    }

    #[test]
    fn the_in_flight_count_covers_queued_and_running_copies() {
        let mut sim = sparse_sim(8, 4);
        fill(&mut sim, 3);
        assert_eq!(sim.eng.sparse_jobs_in_flight(), 3);
        let jobs = sim.eng.take_mirror_jobs();
        assert_eq!(
            sim.eng.sparse_jobs_in_flight(),
            3,
            "taken jobs stay in flight while they run"
        );
        assert_eq!(
            sim.eng.sparse_jobs_in_flight(),
            sim.eng.sparse_stats().jobs_in_flight
        );
        for job in jobs {
            sim.eng.mirror_done(job.req, job.page, true);
        }
        assert_eq!(sim.eng.sparse_jobs_in_flight(), 0);
        assert_eq!(sim.eng.sparse_stats().jobs_in_flight, 0);
    }

    #[test]
    fn a_queued_copy_dies_with_its_request() {
        let mut sim = sparse_sim(8, 4);
        fill(&mut sim, 2);
        // A copy the adapter has not taken yet frees its page at release.
        assert_eq!(sim.eng.sparse_stats().jobs_in_flight, 2);
        sim.release(r(1), Release::Cancel).expect("release");
        assert_eq!(sim.eng.sparse_stats().jobs_in_flight, 0);
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 0);
        assert!(sim.eng.take_mirror_jobs().is_empty());
        sim.check().expect("invariants");
    }

    #[test]
    fn running_out_of_host_pages_stops_mirroring_without_an_error() {
        let mut sim = sparse_sim(2, 4);
        fill(&mut sim, 4);
        let jobs = sim.eng.take_mirror_jobs();
        assert_eq!(jobs.len(), 2, "only the host pages there were");
        assert_eq!(
            host(&sim),
            vec![0, 1, -1],
            "the scan stops at the first page the mirror cannot take"
        );
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 2);
        for job in jobs {
            sim.eng.mirror_done(job.req, job.page, true);
        }
        sim.check().expect("invariants");
    }

    #[test]
    fn the_step_tables_carry_the_host_table_in_row_order() {
        let mut sim = sparse_sim(8, 4);
        fill(&mut sim, 2);
        for job in sim.eng.take_mirror_jobs() {
            sim.eng.mirror_done(job.req, job.page, true);
        }
        let tokens = prompt(2, 1, 0);
        sim.admit(r(2), &tokens, &[], 16).expect("admit");
        let meta = sim.eng.step_metadata(&[(r(1), 32), (r(2), 16)], 4);
        let sparse = meta
            .sparse
            .as_ref()
            .expect("a sparse leaf fills the tables");
        let width = meta.lut_width as usize;
        assert_eq!(sparse.host_width, width);
        assert_eq!(sparse.hot_width, 5, "hot_pages + 1");
        assert_eq!(sparse.host.len(), 4 * width);
        assert_eq!(sparse.hot.len(), 4 * sparse.hot_width);
        // Row 0 holds the first request's two copies, the second request and
        // the padding rows carry -1.
        assert_eq!(&sparse.host[..2], &[0, 1]);
        assert!(sparse.host[2..width].iter().all(|h| *h == -1));
        assert!(sparse.host[width..].iter().all(|h| *h == -1));
        assert!(sparse.hot.iter().all(|h| *h == 0));
        sim.check().expect("invariants");
    }

    #[test]
    fn a_plan_without_a_sparse_leaf_has_no_sparse_tables() {
        let ts = sparse_spec();
        let mut sim = Sim::new(&ts, 24);
        let tokens = prompt(3, 2, 0);
        sim.admit(r(1), &tokens, &[], 16).expect("admit");
        sim.prefill(r(1), 16).expect("prefill");
        let meta = sim.eng.step_metadata(&[(r(1), 32)], 2);
        assert_eq!(meta.sparse, None);
        assert_eq!(sim.eng.null_metadata(&[32], 2).sparse, None);
        assert!(sim.eng.take_mirror_jobs().is_empty());
        assert_eq!(sim.eng.sparse_stats(), SparseStats::default());
        sim.check().expect("invariants");
    }

    /// A stand-in cache's warmup runs on null steps, and a `HiSparse` model's
    /// forward reads the sparse tables of every step, so a null step carries
    /// them too: no row names a host page or leases a hot one.
    #[test]
    fn a_null_step_carries_the_sparse_tables_of_a_sparse_plan() {
        let mut sim = sparse_sim(8, 4);
        fill(&mut sim, 2);
        mirror_all(&mut sim);
        let meta = sim.eng.null_metadata(&[32, 16], 4);
        let sparse = meta
            .sparse
            .as_ref()
            .expect("a sparse leaf fills the tables");
        let width = meta.lut_width as usize;
        assert_eq!(sparse.host_width, width);
        assert_eq!(sparse.hot_width, 5, "hot_pages + 1");
        assert_eq!(sparse.host, vec![-1i32; 4 * width]);
        assert_eq!(sparse.hot, vec![0u32; 4 * sparse.hot_width]);
        sim.check().expect("invariants");
    }

    #[test]
    fn a_prefix_hit_shares_the_host_pages_of_its_pages() {
        let mut sim = sparse_sim(16, 1);
        let tokens = prompt(1, 3, 0);
        sim.admit(r(1), &tokens, &[], 16).expect("admit");
        sim.prefill(r(1), 16).expect("prefill");
        mirror_all(&mut sim);
        let writer = host_of(&sim, r(1));
        let device = pages_of(&sim, r(1));
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 3);
        sim.admit(r(2), &tokens, &[], 16).expect("hit");
        // The hit covers the prompt but its last page, which the second
        // request computes itself.
        let second = pages_of(&sim, r(2));
        assert_eq!(second[..2], device[..2], "the hit pages are the same");
        assert_ne!(second[2], device[2], "the last page is the hit's own");
        // The hit pages live below `commit_lo`; only the computation gate
        // decides whether they mirror.
        sim.eng.commit(r(2), &tokens, 48);
        let jobs: Vec<MirrorJob> = sim
            .eng
            .take_mirror_jobs()
            .into_iter()
            .filter(|j| j.req == r(2))
            .collect();
        assert_eq!(
            jobs.iter().map(|j| j.page).collect::<Vec<_>>(),
            vec![2],
            "the shared prefix needs no second copy"
        );
        let shared = host_of(&sim, r(2));
        assert_eq!(
            shared[..2],
            writer[..2],
            "the second request names the same host pages"
        );
        assert_eq!(
            sim.eng.sparse_stats().host_pages_in_use,
            4,
            "only the page it computes itself takes a new host page"
        );
        assert_eq!(
            sim.eng.sparse_stats().mirrored_pages,
            5,
            "both tables read the shared copies, and one waits for its own"
        );
        sim.check().expect("invariants");
    }

    #[test]
    fn a_conversation_pays_for_its_prefix_once() {
        // 5 full pages and a partial tail: every later turn hits all five.
        let tokens = prompt(1, 5, 8);
        let mut sim = sparse_sim(32, 1);
        sim.admit(r(1), &tokens, &[], 16).expect("admit");
        sim.prefill(r(1), 16).expect("prefill");
        mirror_all(&mut sim);
        let writer = host_of(&sim, r(1));
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 5);
        assert_eq!(sim.eng.take_mirror_jobs().len(), 0, "all five landed");

        // The second turn names the same pages and copies none of them.
        sim.admit(r(2), &tokens, &[], 16).expect("hit");
        assert_eq!(pages_of(&sim, r(2))[..5], pages_of(&sim, r(1))[..5]);
        sim.eng.commit(r(2), &tokens, 80);
        assert!(
            sim.eng.take_mirror_jobs().is_empty(),
            "the prefix is copied"
        );
        assert_eq!(host_of(&sim, r(2))[..5], writer[..5]);

        // So does the third, after the first has gone and its pages are only
        // cached: they keep the copies the next turn reads.
        sim.release(r(1), Release::Finish).expect("release");
        sim.drop_all_leases();
        sim.admit(r(3), &tokens, &[], 16).expect("hit");
        sim.eng.commit(r(3), &tokens, 80);
        assert!(
            sim.eng.take_mirror_jobs().is_empty(),
            "a cached page's copy outlives its request"
        );
        assert_eq!(host_of(&sim, r(3))[..5], writer[..5]);
        assert_eq!(
            sim.eng.sparse_stats().host_pages_in_use,
            5,
            "a whole conversation of turns costs one prefix"
        );
        sim.check().expect("invariants");
    }

    #[test]
    fn a_page_two_requests_hit_before_its_copy_lands_is_copied_once() {
        let mut sim = sparse_sim(16, 1);
        let tokens = prompt(1, 3, 0);
        // Neither copy is taken from the queue, so both requests name pages
        // whose copies are still in flight.
        sim.admit(r(1), &tokens, &[], 16).expect("admit");
        sim.prefill(r(1), 16).expect("prefill");
        sim.admit(r(2), &tokens, &[], 16).expect("hit");
        sim.eng.commit(r(2), &tokens, 48);
        let jobs = sim.eng.take_mirror_jobs();
        assert_eq!(jobs.len(), 4, "three pages, not six: 3 + the hit's own");
        assert_eq!(host_of(&sim, r(2))[..2], host_of(&sim, r(1))[..2]);
        for job in jobs {
            sim.eng.mirror_done(job.req, job.page, true);
        }
        for id in [r(1), r(2)] {
            let state = sim
                .eng
                .request(id)
                .expect("seated")
                .sparse
                .as_ref()
                .expect("table");
            assert!(state.mirrored[..2].iter().all(|m| *m), "{id:?} is told");
        }
        assert_eq!(sim.eng.sparse_stats().mirrored_pages, 6);
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 4);
        sim.check().expect("invariants");
    }

    #[test]
    fn a_shared_host_page_is_freed_only_after_its_last_reader() {
        // Six pages is the whole pool: a later request for them must evict the
        // first one's published pages, and their copies go with them.
        let mut sim = sparse_sim_pool(6, 8, 0, 2);
        fill(&mut sim, 3);
        mirror_all(&mut sim);
        let tokens = prompt(1, 3, 0);
        sim.admit(r(2), &tokens, &[], 16).expect("hit");
        sim.eng.commit(r(2), &tokens, 48);
        mirror_all(&mut sim);
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 4);
        // The first request goes; every page of it is published, so the
        // second request's two shared copies and its own stay.
        sim.release(r(1), Release::Finish).expect("release");
        sim.drop_all_leases();
        assert_eq!(
            sim.eng.sparse_stats().host_pages_in_use,
            4,
            "the second request still reads the shared copies"
        );
        sim.check().expect("invariants");
        // So does the second. The two pages both requests held are published,
        // so their copies stay hit-able until the pool needs the room.
        let shared = host_of(&sim, r(2));
        sim.release(r(2), Release::Finish).expect("release");
        sim.drop_all_leases();
        let mirror = sim.eng.mirror.as_ref().expect("a mirror");
        for host in &shared[..2] {
            let host = u32::try_from(*host).expect("a host page id");
            assert!(
                mirror
                    .slot(host)
                    .is_some_and(|slot| mirror.pages[slot].is_some()),
                "host page {host} outlives the requests that read it"
            );
        }
        sim.check().expect("invariants");
        fill_id(&mut sim, r(3), 6);
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 6);
        sim.check().expect("invariants");
    }

    #[test]
    fn releasing_a_shared_page_keeps_every_holder_correct() {
        let mut sim = sparse_sim(32, 1);
        let tokens = prompt(1, 6, 0);
        sim.admit(r(1), &tokens, &[], 16).expect("admit");
        sim.prefill(r(1), 16).expect("prefill");
        mirror_all(&mut sim);
        sim.admit(r(2), &tokens, &[], 16).expect("hit");
        sim.eng.commit(r(2), &tokens, 96);
        mirror_all(&mut sim);
        // The hit covers five of the six pages; the last is the hit's own.
        assert_eq!(sim.eng.sparse_stats().host_pages_in_use, 7);
        let first = pages_of(&sim, r(1));
        let second = pages_of(&sim, r(2));
        assert_eq!(second[..5], first[..5]);
        // Both requests hold a hot region, so reclaim has somewhere to put
        // the shared prefix.
        assert_eq!(sim.eng.lease_sparse_hot_regions(), 2);
        let before = host_of(&sim, r(2));
        let freed = sim.eng.reclaim_sparse(1);
        // The first request's release freed nothing: the second request
        // still held every page it gave up, so reclaim kept going and the
        // shared prefix came back when the second request let go too.
        assert_eq!(
            freed.freed_now, 4,
            "the shared prefix leaves once both requests do"
        );
        // The four pages both requests held are the pool's now; the second
        // request keeps its last two pages, and its table still names the
        // copies it reads from the mirror.
        for (p, id) in second.iter().enumerate() {
            if id.is_null() {
                continue;
            }
            let meta = sim.eng.pool.meta(LeafId(0), *id);
            if p < 4 {
                assert_eq!(meta.refcnt, 0, "the shared prefix is released");
                assert_eq!(
                    meta.state,
                    crate::pool::slab::PageState::Evictable,
                    "the pool has the pages both requests gave up"
                );
            } else {
                assert!(meta.refcnt > 0, "slot {p} of the second request is held");
                assert_eq!(
                    meta.state,
                    crate::pool::slab::PageState::Active,
                    "the second request still holds slot {p}"
                );
            }
        }
        assert_eq!(
            host_of(&sim, r(2)),
            before,
            "the second request's table did not change"
        );
        assert_eq!(
            sim.eng.sparse_stats().host_pages_in_use,
            7,
            "the released pages keep the copy the second request reads"
        );
        for id in [r(1), r(2)] {
            let state = sim
                .eng
                .request(id)
                .expect("seated")
                .sparse
                .as_ref()
                .expect("table");
            assert_eq!(state.released_through, 4);
            assert!(
                state.mirrored[..4].iter().all(|m| *m),
                "the request reads its released pages from the mirror"
            );
        }
        sim.check().expect("invariants");
    }

    #[test]
    fn reclaim_counts_only_the_pages_no_other_request_holds() {
        // The second request shares the first three pages and sits below the
        // lease minimum, so reclaim releases the first request alone: the
        // pages it holds alone come back to the pool, the shared ones the
        // second request still reads do not.
        let mut sim = sparse_sim_lease(32, 1, 5);
        let tokens = prompt(1, 8, 0);
        sim.admit(r(1), &tokens, &[], 16).expect("admit");
        sim.prefill(r(1), 16).expect("prefill");
        mirror_all(&mut sim);
        let shared = prompt(1, 4, 0);
        sim.admit(r(2), &shared, &[], 16).expect("hit");
        sim.eng.commit(r(2), &shared, 64);
        mirror_all(&mut sim);
        assert_eq!(sim.eng.lease_sparse_hot_regions(), 1);
        let first = pages_of(&sim, r(1));
        let second = pages_of(&sim, r(2));
        assert_eq!(second[..3], first[..3], "the hit pages are the same");
        assert_eq!(
            second.iter().filter(|id| !id.is_null()).count(),
            4,
            "three hit pages and one of the second request's own"
        );
        let freed = sim.eng.reclaim_sparse(1);
        assert_eq!(
            freed,
            SparseReclaim {
                freed_now: 3,
                freed_at_retire: 0
            },
            "only the pages no other request holds come back"
        );
        // The shared pages are still the second request's, held as before.
        assert_eq!(
            pages_of(&sim, r(2)),
            second,
            "the second request is untouched"
        );
        for id in &second[..3] {
            let meta = sim.eng.pool.meta(LeafId(0), *id);
            assert!(meta.refcnt > 0, "the second request still holds {id:?}");
            assert_eq!(
                meta.state,
                crate::pool::slab::PageState::Active,
                "a page a request still reads never leaves"
            );
        }
        // The first request gave up six pages; the three it held alone are
        // the pool's now, cached for eviction.
        let req = sim.eng.request(r(1)).expect("seated");
        assert_eq!(req.sparse.as_ref().expect("table").released_through, 6);
        assert!(req.slots[0].pages[..6].iter().all(|id| id.is_null()));
        for id in &first[3..6] {
            assert_eq!(
                sim.eng.pool.meta(LeafId(0), *id).state,
                crate::pool::slab::PageState::Evictable,
                "a page no other request holds is the pool's now"
            );
        }
        sim.check().expect("invariants");
    }

    #[test]
    fn mirroring_does_not_need_prefix_caching() {
        let ts = sparse_spec().prefix_caching(false);
        let mut eng = ts.engine(24);
        offload_leaf_zero(&mut eng);
        eng.configure_sparse(0..8, 1, 3);
        let mut sim = Sim::with_engine(eng);
        let tokens = prompt(1, 3, 0);
        sim.admit(r(1), &tokens, &[], 16).expect("admit");
        sim.prefill(r(1), 16).expect("prefill");
        assert_eq!(sim.eng.take_mirror_jobs().len(), 3);
        sim.check().expect("invariants");
    }

    #[test]
    fn reclaim_picks_the_longest_request_and_leases_its_hot_region() {
        // Only the six-page request clears a five-page lease minimum, so the
        // shorter one has no hot region and reclaim skips it.
        let mut sim = sparse_sim_lease(32, 1, 5);
        fill_id(&mut sim, r(1), 6);
        fill_id(&mut sim, r(2), 4);
        mirror_all(&mut sim);
        assert_eq!(sim.eng.sparse_stats().hot_regions, 0);
        assert_eq!(sim.eng.lease_sparse_hot_regions(), 1);
        assert_eq!(sim.eng.sparse_stats().hot_regions, 1);
        let freed = sim.eng.reclaim_sparse(1);
        assert_eq!(
            freed,
            SparseReclaim {
                freed_now: 4,
                freed_at_retire: 0
            }
        );
        let (hot, state_page) = {
            let first = sim.eng.request(r(1)).expect("seated");
            let state = first.sparse.as_ref().expect("table");
            assert_eq!(state.released_through, 4);
            assert_eq!(state.hot.len(), 2, "hot_pages + the state page");
            assert!(first.slots[0].pages[..4].iter().all(|id| id.is_null()));
            assert!(first.slots[0].pages[4..6].iter().all(|id| !id.is_null()));
            let second = sim.eng.request(r(2)).expect("seated");
            assert_eq!(second.sparse.as_ref().expect("table").released_through, 0);
            assert!(second.sparse.as_ref().expect("table").hot.is_empty());
            (state.hot.clone(), *state.hot.last().expect("state page"))
        };
        let ops = sim.eng.take_ops();
        assert!(
            ops.iter().any(
                |op| matches!(op, Op::Zero { leaf, id } if *leaf == LeafId(0) && *id == state_page)
            ),
            "the state page is zeroed"
        );
        assert_eq!(
            ops.iter()
                .filter(|op| matches!(op, Op::Zero { .. }))
                .count(),
            1,
            "the hot data pages keep their bytes until gather writes them"
        );
        let meta = sim.eng.step_metadata(&[(r(1), 96)], 1);
        let sparse = meta.sparse.expect("sparse tables");
        assert_eq!(&sparse.hot[..2], &[hot[0].0, hot[1].0]);
        sim.check().expect("invariants");
    }

    #[test]
    fn reclaim_leaves_the_tail_and_unmirrored_pages_resident() {
        // Four host pages cover the first four logical pages only.
        let mut sim = sparse_sim(4, 1);
        fill_id(&mut sim, r(1), 6);
        mirror_all(&mut sim);
        assert_eq!(sim.eng.lease_sparse_hot_regions(), 1);
        let freed = sim.eng.reclaim_sparse(8);
        assert_eq!(freed.freed_now, 4);
        assert_eq!(freed.freed_at_retire, 0);
        let req = sim.eng.request(r(1)).expect("seated");
        let state = req.sparse.as_ref().expect("table");
        assert_eq!(state.released_through, 4);
        assert!(req.slots[0].pages[..4].iter().all(|id| id.is_null()));
        assert!(
            req.slots[0].pages[4..6].iter().all(|id| !id.is_null()),
            "the last two pages never leave"
        );
        assert!(
            state.host.iter().skip(4).all(|h| *h == -1),
            "unmirrored pages stay resident"
        );
        sim.check().expect("invariants");
    }

    #[test]
    fn reclaim_skips_a_request_without_a_hot_region() {
        // Seven pages is below the lease minimum, so no region is leased and
        // reclaim has nothing to release from.
        let mut sim = sparse_sim_lease(32, 1, 7);
        fill_id(&mut sim, r(1), 6);
        mirror_all(&mut sim);
        assert_eq!(sim.eng.lease_sparse_hot_regions(), 0);
        assert_eq!(sim.eng.reclaim_sparse(8), SparseReclaim::default());
        let req = sim.eng.request(r(1)).expect("seated");
        let state = req.sparse.as_ref().expect("table");
        assert_eq!(state.released_through, 0);
        assert!(state.hot.is_empty());
        assert!(req.slots[0].pages.iter().all(|id| !id.is_null()));
        sim.check().expect("invariants");
    }

    #[test]
    fn a_hot_lease_fails_cleanly_when_the_pool_has_no_room() {
        // Three leaf pages for the whole pool: the request fills all three,
        // so it cannot also get the two-page hot region.
        let ts = sparse_spec().max_seq_len(48);
        let mut eng = ts.engine(3);
        offload_leaf_zero(&mut eng);
        eng.configure_sparse(0..32, 1, 3);
        let mut sim = Sim::with_engine(eng);
        fill_id(&mut sim, r(1), 3);
        mirror_all(&mut sim);
        assert_eq!(sim.eng.lease_sparse_hot_regions(), 0);
        assert!(
            sim.eng
                .request(r(1))
                .expect("seated")
                .sparse
                .as_ref()
                .expect("table")
                .hot
                .is_empty()
        );
        sim.check().expect("invariants");
    }

    #[test]
    fn a_stamped_forward_defers_the_release_until_it_retires() {
        let mut sim = sparse_sim(32, 1);
        fill_id(&mut sim, r(1), 6);
        mirror_all(&mut sim);
        assert_eq!(sim.eng.lease_sparse_hot_regions(), 1);
        sim.forward_to(r(1), 6 * 16 + 4).expect("stamp a decode");
        let freed = sim.eng.reclaim_sparse(1);
        assert_eq!(
            freed,
            SparseReclaim {
                freed_now: 0,
                freed_at_retire: 5
            }
        );
        let req = sim.eng.request(r(1)).expect("seated");
        assert_eq!(req.sparse.as_ref().expect("table").released_through, 5);
        assert_eq!(req.deferred_pages.len(), 5, "every released page waits");
        sim.retire(r(1));
        assert!(
            sim.eng
                .request(r(1))
                .expect("seated")
                .deferred_pages
                .is_empty(),
            "the retired reader lets them go"
        );
        sim.check().expect("invariants");
    }

    #[test]
    fn later_reclaims_release_pages_that_became_eligible() {
        let mut sim = sparse_sim(32, 1);
        fill_id(&mut sim, r(1), 6);
        mirror_all(&mut sim);
        assert_eq!(sim.eng.lease_sparse_hot_regions(), 1);
        assert_eq!(sim.eng.reclaim_sparse(1).freed_now, 4);
        sim.decode(r(1), 32).expect("grow two pages");
        mirror_all(&mut sim);
        assert_eq!(sim.eng.lease_sparse_hot_regions(), 0, "the region is kept");
        let freed = sim.eng.reclaim_sparse(1);
        assert_eq!(freed.freed_now, 2, "two pages newly released");
        assert_eq!(freed.freed_at_retire, 0);
        assert_eq!(
            sim.eng
                .request(r(1))
                .expect("seated")
                .sparse
                .as_ref()
                .expect("table")
                .released_through,
            6
        );
        sim.check().expect("invariants");
    }

    #[test]
    fn finish_and_preemption_free_the_hot_region_too() {
        for preempt in [false, true] {
            let mut sim = sparse_sim(32, 1);
            fill_id(&mut sim, r(1), 6);
            mirror_all(&mut sim);
            assert_eq!(sim.eng.lease_sparse_hot_regions(), 1);
            assert!(sim.eng.reclaim_sparse(1).freed_now > 0);
            if preempt {
                sim.preempt(r(1)).expect("preempt");
            } else {
                sim.release(r(1), Release::Finish).expect("release");
            }
            assert_eq!(sim.eng.sparse_stats().hot_regions, 0);
            assert_eq!(
                sim.eng.sparse_stats().host_pages_in_use,
                6,
                "the pages live on in the lease with their copies"
            );
            sim.drop_all_leases();
            sim.check().expect("invariants");
        }
    }

    #[test]
    fn a_detached_request_keeps_its_hot_pages_until_its_forward_retires() {
        for preempt in [false, true] {
            // Twelve pages: five of prompt, one the stamped decode grows
            // into and the two-page hot region for the first request, two
            // for a second request seated before the release, and two spare
            // for it to grow into.
            let mut sim = sparse_sim_pool(12, 32, 1, 3);
            fill_id(&mut sim, r(1), 5);
            mirror_all(&mut sim);
            assert_eq!(sim.eng.lease_sparse_hot_regions(), 1);
            let hot = sim
                .eng
                .request(r(1))
                .expect("seated")
                .sparse
                .as_ref()
                .expect("table")
                .hot
                .clone();
            // The forward is stamped but not retired: it still writes the
            // request's hot rows and its state page.
            sim.forward_to(r(1), 5 * 16 + 4).expect("stamp a decode");
            assert_eq!(sim.in_flight(r(1)), 1);
            fill_id(&mut sim, r(2), 2);
            if preempt {
                sim.preempt(r(1)).expect("preempt");
            } else {
                sim.release(r(1), Release::Finish).expect("release");
            }
            for id in &hot {
                let meta = sim.eng.pool.meta(LeafId(0), *id);
                assert_eq!(
                    meta.state,
                    crate::pool::slab::PageState::Active,
                    "hot page {id:?} stays with the lease while the forward runs"
                );
            }
            // The pool cannot hand them to a new owner either: the second
            // request grows into the pages the pool still has, never into
            // the hot region the first request's forward is still writing.
            sim.decode(r(2), 32).expect("grow two pages");
            let second = pages_of(&sim, r(2));
            assert!(
                second.iter().all(|id| !hot.contains(id)),
                "the second request holds {second:?} of the hot region {hot:?}"
            );
            sim.drop_all_leases();
            for id in &hot {
                assert_eq!(
                    sim.eng.pool.meta(LeafId(0), *id).state,
                    crate::pool::slab::PageState::Pristine,
                    "hot page {id:?} returns to the pool with the lease"
                );
            }
            sim.check().expect("invariants");
        }
    }

    #[test]
    fn a_mirror_is_never_installed_without_host_pages() {
        let ts = sparse_spec();
        let mut eng = ts.engine(24);
        offload_leaf_zero(&mut eng);
        eng.configure_sparse(0..0, 8, 18);
        assert!(eng.mirror.is_none());
        assert_eq!(eng.hot_pages(), 8);
    }

    #[test]
    fn a_leased_hot_region_stays_out_of_the_step_table_before_a_release() {
        let mut sim = sparse_sim(16, 4);
        fill_id(&mut sim, r(1), 6);
        mirror_all(&mut sim);
        assert_eq!(sim.eng.lease_sparse_hot_regions(), 1);
        let state = sim
            .eng
            .request(r(1))
            .expect("seated")
            .sparse
            .as_ref()
            .expect("table");
        assert_eq!(state.released_through, 0);
        assert!(!state.hot.is_empty(), "the region is leased");
        let meta = sim.eng.step_metadata(&[(r(1), 96)], 1);
        let sparse = meta.sparse.expect("sparse tables");
        assert!(
            sparse.hot.iter().all(|h| *h == 0),
            "before the first release the row is zero and the kernel skips the request",
        );
        sim.check().expect("invariants");
    }
}
