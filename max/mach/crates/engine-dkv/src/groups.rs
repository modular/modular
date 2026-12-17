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
//! Group-aware orchestration over the per-KV-cache-group dKV connectors. Owns
//! the `Vec<Connector>` (one per group, each addressing its own device tensor)
//! plus the wire `GroupId` per group, and exposes the group-agnostic async
//! primitives the [`manager`](crate::manager) drives: bring-up fan-out,
//! joint-prefix load planning + posting, offload posting, and the per-connector
//! barrier pumps. The manager owns the Tokio runtime and the sync↔async bridge;
//! this module holds only the multi-group mechanics. Gated behind the `dkv`
//! feature.

use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    future::Future,
    sync::{
        Arc, PoisonError,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use dkv_connector::{
    Connector, ConnectorError, KvTransferHandle, LoadPlan, OffloadStart, OwnedLoadRequest, RealRpc,
    Result, finish_offload_unlocked, prepare_load_unlocked_uncounted, run_attach_pump,
    run_heartbeat_poller,
};
use dkv_device::Backend;
use dkv_proto::{GroupId, GroupRecency};
use engine_core::probe::{self, Probe};
use tokio::{
    sync::Mutex,
    task::{AbortHandle, JoinHandle},
};
use tokio_util::sync::CancellationToken;

use crate::{
    Admission, BreakerCounters, DkvAgent, DkvBlockOp, DkvControlPlane, DkvDeviceBuffers,
    DkvGroupBlockOps, LoadBreaker, LoadOutcome,
    bridge::{Handshake, connect_with},
};

/// How often each group's peer-attach pump retries what a tick that could not
/// dial left in its pending-attach queue. Queuing a peer wakes the pump, which
/// dials it at once unless its cap of dials is in flight, so this is not the
/// delay before a newly named peer is dialed.
///
/// The cost of a slow pump is hit rate, not correctness: a hint naming a peer
/// this connector has not attached yet is served from the co-located dKV until
/// the pump catches up. A second is cheap when idle, since a tick with an
/// empty queue is one `pending_attach_count` read under the connector lock.
const PEER_ATTACH_INTERVAL: Duration = Duration::from_secs(1);

/// How often a step queued on a group's connector lock rechecks health.
const STEP_HEALTH_POLL: Duration = Duration::from_millis(5);

/// How many health polls a peer-served step waits for the lock while the
/// connector reads degraded. A reconnect after a real restart holds the lock
/// for about a millisecond, well under this.
const PEER_SERVED_DEGRADED_POLLS: u32 = 4;

/// The connector guard, waited for while the connector is healthy or while
/// `peers_serve` says a hinted peer can serve the step without the co-located
/// dKV. A reconnect degrades the connector before tearing down under the
/// lock; `None` then serves the caller's cache-miss or unposted-save path
/// instead of stalling decode.
///
/// A peer-served step waits only [`PEER_SERVED_DEGRADED_POLLS`] polls while
/// degraded, so a teardown stalled on a dKV that answers probes but not block
/// operations costs it a miss rather than decode time.
async fn lock_for_step<'a>(
    conn: &'a Mutex<Connector<RealRpc, DkvAgent>>,
    health: &AtomicBool,
    peers_serve: bool,
) -> Option<tokio::sync::MutexGuard<'a, Connector<RealRpc, DkvAgent>>> {
    let lock = conn.lock();
    tokio::pin!(lock);
    let mut degraded_polls = 0;
    loop {
        if !health.load(Ordering::Acquire)
            && (!peers_serve || degraded_polls >= PEER_SERVED_DEGRADED_POLLS)
        {
            return None;
        }
        tokio::select! {
            guard = &mut lock => return (peers_serve || guard.is_healthy()).then_some(guard),
            () = tokio::time::sleep(STEP_HEALTH_POLL) => {
                if !health.load(Ordering::Acquire) {
                    degraded_polls += 1;
                }
            }
        }
    }
}

/// Whether a degraded connector can still serve a lookup over `entries`: one
/// of them carries a hint and the connector has a peer attached that the hint
/// could name.
fn peers_serve_lookup(entries: &[LookupEntry], attached_peers: &AtomicUsize) -> bool {
    entries
        .iter()
        .any(|entry| entry.hint.as_ref().is_some_and(|hint| !hint.is_empty()))
        && attached_peers.load(Ordering::Acquire) > 0
}

/// One group's connector handle paired with its KV class label. Named only
/// because `clippy::type_complexity` rejects the tuple inline.
pub(crate) type LabelledConnector = (&'static str, Arc<Mutex<Connector<RealRpc, DkvAgent>>>);

/// The instance that granted a load's blocks, in this engine's own namespace
/// (the one its keys were formed in), when it advertised a routable endpoint.
fn load_source(
    group: &dkv_connector::GroupLoadPlan,
    conn: &Connector<RealRpc, DkvAgent>,
    group_id: i32,
) -> Option<Arc<engine_kv::DkvSource>> {
    let source = group.source()?;
    let (kv_config_hash, shards) = conn.touch_namespace();
    Some(Arc::new(engine_kv::DkvSource {
        instance_name: source.instance_name.clone(),
        ip: source.ip.clone(),
        control_port: source.control_port,
        epoch: source.epoch.clone(),
        kv_config_hash,
        group_id,
        participating_shards: u32::try_from(shards).expect("KV shards fit protocol field"),
        owner_gpu_uids: group.source_gpu_uids().to_vec(),
        owner_known: group.source_owner_known(),
        tenant_id: conn.touch_tenant_id().to_owned(),
    }))
}

/// `hashes`, the request's whole sequence, touched at `source`.
fn touch_source(source: &engine_kv::DkvSource, hashes: &[u64]) -> dkv_connector::TouchSource {
    dkv_connector::TouchSource {
        source: dkv_connector::PeerDescriptor {
            instance_name: source.instance_name.clone(),
            ip: source.ip.clone(),
            control_port: source.control_port,
            epoch: source.epoch.clone(),
        },
        hashes: hashes.to_vec(),
        kv_config_hash: source.kv_config_hash,
        tenant_id: source.tenant_id.clone(),
        group_id: source.group_id,
        participating_shards: source.participating_shards,
        owner_known: source.owner_known,
        owner_gpu_uids: source.owner_gpu_uids.clone(),
    }
}

/// Lifetime-cumulative counts the connectors' own metrics cannot report, which
/// the exporter samples per export interval: two count touch calls dropped, two
/// count the keys and blocks the engine submitted. Both paths fail open, so
/// without these a drop or a degraded connector reads as no traffic.
#[derive(Debug, Default)]
pub(crate) struct RoundCounters {
    /// Touches skipped because the group's connector mutex was contended.
    pub(crate) skipped_contended: AtomicU64,
    /// Touches dropped because the connector was degraded.
    pub(crate) degraded: AtomicU64,
    /// Step lookups declined because the connector was degraded and no hinted
    /// peer could serve them; the connector's own degraded counters never see
    /// them.
    pub(crate) step_lookup_degraded: AtomicU64,
    /// Step load posts declined because the connector was degraded and no
    /// peer had leased the plan.
    pub(crate) step_load_degraded: AtomicU64,
    /// Step save posts declined because the connector was degraded.
    pub(crate) step_save_degraded: AtomicU64,
    /// Step save posts that found their connector busy and so began on the
    /// store's runtime, gating their copy later than the engine's enqueue
    /// point.
    pub(crate) step_save_queued: AtomicU64,
    /// Step load posts that posted only a leading run of their pages, as when
    /// dKV cannot stage a block the presence lookup reported.
    pub(crate) step_load_short: AtomicU64,
    /// Tier lookups whose presence query the co-located dKV shed, as it does
    /// behind a build or whenever its light lane is full, and shed again when
    /// lookups retry. Each is a miss that leaves the breaker alone, since a
    /// shed is dKV under load, not down.
    pub(crate) presence_shed: AtomicU64,
    /// Tier lookups asked again after a shed presence query
    /// ([`DkvLoadGuard::retry_shed_presence`](crate::DkvLoadGuard::retry_shed_presence)).
    /// Those not shed again are this less `presence_shed`.
    pub(crate) presence_shed_retried: AtomicU64,
    /// Tier lookups that missed because the co-located dKV predates presence,
    /// as one rolled back past it does. The round reads healthy, so without
    /// this every lookup misses with nothing but a once-only warning to say so.
    pub(crate) presence_unsupported: AtomicU64,
    /// Keys submitted for touch, per group index. A group flat at zero here
    /// while it reads and writes is touching nothing, which no drop counter
    /// reports.
    pub(crate) touch_keys: Vec<AtomicU64>,
    /// Blocks submitted for offload, per group index.
    pub(crate) offload_blocks: Vec<AtomicU64>,
}

impl RoundCounters {
    /// Vectors fixed at bring-up so both are indexable by group index.
    pub(crate) fn new(num_groups: usize) -> Self {
        let per_group = || (0..num_groups).map(|_| AtomicU64::new(0)).collect();
        Self {
            touch_keys: per_group(),
            offload_blocks: per_group(),
            ..Self::default()
        }
    }
}

/// One group's lookup, as the round sees it.
enum Lookup<P> {
    /// The group answered inside the budget.
    Answered(P),
    /// Mach stopped waiting; the lookup itself is still running.
    Overdue,
    /// dKV answered without looking, as a co-located dKV that timed out a
    /// presence query does. It degrades the round as an overdue lookup does,
    /// as a lease waiting on that dKV would have, but is counted apart.
    Unanswered,
    /// The lookup task died without producing a plan (a panic, or runtime
    /// teardown). A mach bug rather than a dKV stall, so it is counted apart.
    Lost,
}

/// What a round is allowed to do with dKV, and what its lookups returned.
enum RoundProbe<P> {
    /// The breaker is open: the round skipped dKV entirely.
    Skipped,
    /// Every probed group answered, in lookup order. The only variant with a
    /// complete matched-count set, hence the only one a joint `min` can use; a
    /// plan per lookup rather than an option, so no group can drop out of that
    /// `min` unnoticed.
    Answered(Vec<P>),
    /// A group stayed silent, so the round has no knowable joint. One slot per
    /// lookup, in order, so the plans that did answer can release their leases.
    #[allow(dead_code)] // held, not read: dropping the plans releases their leases
    Silent(Vec<Option<P>>),
}

/// Where a round reaches its [`LoadBreaker`]: borrowed outright, or behind
/// the shared lock a round running on its own task takes. Either way the
/// breaker is held only to admit the round and to record it, never across the
/// round's lookups.
trait BreakerAccess: Send {
    fn with<T>(&mut self, f: impl FnOnce(&mut LoadBreaker) -> T) -> T;
}

impl BreakerAccess for &mut LoadBreaker {
    fn with<T>(&mut self, f: impl FnOnce(&mut LoadBreaker) -> T) -> T {
        f(self)
    }
}

impl BreakerAccess for &std::sync::Mutex<LoadBreaker> {
    fn with<T>(&mut self, f: impl FnOnce(&mut LoadBreaker) -> T) -> T {
        f(&mut self.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// The load path's clock. Tokio's, so a paused-time test advances the breaker's
/// cooldown along with the round.
fn now() -> Instant {
    tokio::time::Instant::now().into_std()
}

/// Runs a round's per-group dKV lookups under the per-engine [`LoadBreaker`],
/// consulted before anything is polled so a skip touches no connector.
///
/// `probes` is the lookup count `build` will produce, known before it runs so a
/// round that never reaches the wire pays none of the per-request hash copying
/// that assembling the lookups costs. Under [`Teardown::Release`] each lookup
/// task goes into `tasks`, so teardown can abort one the round stopped waiting
/// for.
async fn admit_and_probe<P, R, F, B>(
    breaker: B,
    tasks: &TrackedTasks,
    requests: usize,
    probes: usize,
    build: F,
) -> RoundProbe<P>
where
    P: Send + 'static,
    R: Future<Output = P> + Send + 'static,
    F: FnOnce() -> Vec<R>,
    B: BreakerAccess,
{
    admit_and_probe_answering(breaker, tasks, requests, probes, build, |_| false).await
}

/// [`admit_and_probe`] for lookups whose answer can say dKV never looked:
/// `never_looked` picks those out, and each degrades the round as an overdue
/// lookup does while counting in `presence_unanswered`.
async fn admit_and_probe_answering<P, R, F, B>(
    breaker: B,
    tasks: &TrackedTasks,
    requests: usize,
    probes: usize,
    build: F,
    never_looked: fn(&P) -> bool,
) -> RoundProbe<P>
where
    P: Send + 'static,
    R: Future<Output = P> + Send + 'static,
    F: FnOnce() -> Vec<R>,
    B: BreakerAccess,
{
    admit_and_probe_inner(breaker, tasks, requests, probes, build, true, never_looked).await
}

async fn admit_and_probe_inner<P, R, F, B>(
    mut breaker: B,
    tasks: &TrackedTasks,
    requests: usize,
    probes: usize,
    build: F,
    feeds_production_signals: bool,
    never_looked: fn(&P) -> bool,
) -> RoundProbe<P>
where
    P: Send + 'static,
    R: Future<Output = P> + Send + 'static,
    F: FnOnce() -> Vec<R>,
    B: BreakerAccess,
{
    // Ahead of the breaker: a round with nothing to look up has no evidence to
    // give, so it must not spend the one probe a cooldown window grants.
    if probes == 0 {
        return RoundProbe::Answered(Vec::new());
    }
    // Observe-only never touches breaker state, so it must not take the one
    // recovery round the cooldown grants either -- that round can only close
    // the breaker via `record`, which observe-only never calls, so taking it
    // would just re-arm the cooldown and starve real rounds of ever probing.
    let admitted = breaker.with(|breaker| {
        let admission = if feeds_production_signals {
            breaker.admit(now(), requests)
        } else {
            match breaker.peek_admission(now()) {
                admission @ Admission::Allow(_) => admission,
                Admission::Probe(_) | Admission::Skip => Admission::Skip,
            }
        };
        (admission != Admission::Skip).then(|| (breaker.timeout(), breaker.counters(), admission))
    });
    let Some((budget, counters, admission)) = admitted else {
        return RoundProbe::Skipped;
    };
    let lookups = build();
    debug_assert_eq!(probes, lookups.len(), "`probes` misdescribed `build`");
    let started = now();
    let lookups: Vec<Lookup<P>> = futures::future::join_all(
        lookups
            .into_iter()
            .map(|run| probe_within(budget, tasks, run)),
    )
    .await
    .into_iter()
    .map(|lookup| match lookup {
        Lookup::Answered(answer) if never_looked(&answer) => Lookup::Unanswered,
        lookup => lookup,
    })
    .collect();

    let overdue = lookups
        .iter()
        .filter(|l| matches!(l, Lookup::Overdue))
        .count();
    let unlooked = lookups
        .iter()
        .filter(|l| matches!(l, Lookup::Unanswered))
        .count();
    let lost = lookups.iter().filter(|l| matches!(l, Lookup::Lost)).count();
    let unanswered = overdue + unlooked + lost;
    if feeds_production_signals {
        counters
            .load_timed_out
            .fetch_add(overdue as u64, Ordering::Relaxed);
        counters
            .presence_unanswered
            .fetch_add(unlooked as u64, Ordering::Relaxed);
        counters
            .lookups_lost
            .fetch_add(lost as u64, Ordering::Relaxed);
        let (was_open, is_open) = breaker.with(|breaker| {
            let was_open = breaker.is_open();
            breaker.record(
                now(),
                admission,
                if unanswered > 0 {
                    LoadOutcome::Degraded
                } else {
                    LoadOutcome::Healthy
                },
            );
            (was_open, breaker.is_open())
        });
        if is_open != was_open {
            if is_open {
                tracing::warn!(
                    "dKV load breaker opened; loads are served as misses until it closes"
                );
            } else {
                tracing::info!("dKV load breaker closed; dKV loads resumed");
            }
        }
    }
    let joined = lookups.len();
    let answers = lookups.into_iter().map(|lookup| match lookup {
        Lookup::Answered(plan) => Some(plan),
        Lookup::Overdue | Lookup::Unanswered | Lookup::Lost => None,
    });
    if unanswered > 0 {
        return RoundProbe::Silent(answers.collect());
    }
    // Only a round every group answered times what a round really costs; a
    // degraded one waited the budget out by construction. A probe round
    // (`!feeds_production_signals`) is excluded too -- this gauge feeds
    // production latency dashboards/alerts, and a slow probe must not read
    // as a slow real load.
    if feeds_production_signals {
        let elapsed = u64::try_from(now().duration_since(started).as_millis()).unwrap_or(u64::MAX);
        counters
            .load_round_max_ms
            .fetch_max(elapsed, Ordering::Relaxed);
    }
    // Collected through `Option` rather than flattened: a slot that stopped
    // being `Some` would shorten the vec, and a short vec drops a group out of
    // the joint `min` unnoticed. `unanswered == 0` makes `None` unreachable;
    // it degrades to the no-knowable-joint arm rather than to an over-commit.
    // The fallback is sized from the joined vec, the only self-derived length.
    match answers.collect::<Option<Vec<P>>>() {
        Some(plans) => RoundProbe::Answered(plans),
        None => RoundProbe::Silent((0..joined).map(|_| None).collect()),
    }
}

/// Runs one group's dKV lookup on its own task and waits at most `budget`.
///
/// SPAWNED, not raced under `timeout`: dropping `prepare_load` mid-`read_blocks`
/// abandons the reply, so the pins dKV took for it would sit until its
/// reader-lease sweep reclaims them minutes later. A task left to finish hands
/// the late plan to `Drop`, which releases them promptly.
///
/// Giving up on the WAIT detaches the task rather than cancelling it; the late
/// plan's `Drop` queues its lease release (see [`pump_detached`]). Under
/// [`Teardown::Release`] the task goes into `tasks`, so teardown can abort it
/// rather than wait out its RPC.
async fn probe_within<P, R>(budget: Duration, tasks: &TrackedTasks, run: R) -> Lookup<P>
where
    P: Send + 'static,
    R: Future<Output = P> + Send + 'static,
{
    let lookup = tokio::spawn(run);
    tasks.track_detached(&lookup);

    match tokio::time::timeout(budget, lookup).await {
        Ok(Ok(plan)) => Lookup::Answered(plan),
        Ok(Err(err)) => {
            tracing::error!(%err, "dKV lookup task died without a plan");
            Lookup::Lost
        }
        Err(_) => Lookup::Overdue,
    }
}

/// Dense unique store ids `1..num_groups` in group order. Kind is carried
/// separately as [`DkvControlPlane::group_kinds`][crate::DkvControlPlane::group_kinds],
/// so two sliding groups do not share id 2.
#[must_use]
pub fn dense_group_ids(num_groups: usize) -> Vec<i32> {
    (1..=i32::try_from(num_groups).unwrap_or(i32::MAX)).collect()
}

/// Always declare `FullSequence` recency: Mach's windowed KV is a fixed
/// head band, so the root slot must be protected like a full-attention KV.
#[must_use]
pub fn group_recency() -> i32 {
    GroupRecency::FullSequence as i32
}

/// Metric-tag name for one KV group.
///
/// Windowed/not-windowed is carried independently of recency because recency
/// is now always `FullSequence` for the touch-policy fix; dashboards still need
/// to distinguish sliding-window traffic. Ids are dense leaf namespaces, so
/// reading the label off the id would tag a sliding leaf `mla` and quietly
/// attribute its write volume to another class.
///
/// A client that sends no `group_kinds` is, by the back-compat contract, one
/// that still sends enum discriminants as ids, so that case alone reads the id.
/// A rung group is labelled `recurrent`, so its large saves and its mostly
/// missing per-depth probes stay out of the attention groups' numbers.
fn group_label(id: i32, windowed: Option<bool>, recurrent: bool) -> &'static str {
    if recurrent {
        return "recurrent";
    }
    match windowed {
        Some(true) => "sliding_window",
        Some(false) => "full_attention",
        None => legacy_id_label(id),
    }
}

/// The pre-per-leaf-id labelling, valid only when a client sent no `group_kinds`
/// and its ids are therefore still [`GroupId`] discriminants.
fn legacy_id_label(id: i32) -> &'static str {
    match GroupId::try_from(id) {
        Ok(GroupId::Unspecified) => "unspecified",
        Ok(GroupId::FullAttention) => "full_attention",
        Ok(GroupId::SlidingWindow) => "sliding_window",
        Ok(GroupId::Mla) => "mla",
        Ok(GroupId::Mha) => "mha",
        Ok(GroupId::Global) => "global",
        Err(_) => "extra",
    }
}

/// Resolve `control_plane_ids` into one unique store id per group.
/// A bad id fails bring-up here rather than aliasing or panicking mid-round.
fn resolve_group_ids(control_plane_ids: &[i32], num_groups: usize) -> Result<Vec<i32>> {
    // A zero-group bring-up would connect nothing, so `DkvDeviceBuffers::validate`
    // never runs and the engine reports dKV up while exporting no transfer series.
    if num_groups == 0 {
        return Err(ConnectorError::Config(
            "dKV bring-up with no KV cache groups".to_string(),
        ));
    }
    let group_ids: Vec<i32> = if control_plane_ids.is_empty() {
        // Defaulting several groups to FullAttention would alias their classes
        // into one keyspace.
        if num_groups > 1 {
            return Err(ConnectorError::Config(format!(
                "no group_ids for a {num_groups}-group model: a multi-group \
                 model must supply an explicit GroupId per group so its \
                 classes do not alias into one keyspace"
            )));
        }
        vec![GroupId::FullAttention as i32; num_groups]
    } else {
        if control_plane_ids.len() != num_groups {
            return Err(ConnectorError::Config(format!(
                "group_ids has {} entries for {num_groups} groups",
                control_plane_ids.len()
            )));
        }
        for &gid in control_plane_ids {
            if !(1..=i32::from(u16::MAX)).contains(&gid) {
                return Err(ConnectorError::Config(format!(
                    "dKV group id {gid} is not a valid store namespace"
                )));
            }
        }
        control_plane_ids.to_vec()
    };
    // No separate Unspecified check: the `1..=u16::MAX` range check above
    // already excludes 0, and the empty-`control_plane_ids` branch mints
    // `FullAttention`. It was a leftover from the pre-retype code, where ids
    // were not range-checked.
    //
    // The store keys blocks by group id, not by group index, so two groups on
    // one id would dedup against each other. Duplicate *kinds* (two sliding
    // windows on distinct ids) are allowed.
    let mut seen = BTreeSet::new();
    for &id in &group_ids {
        if !seen.insert(id) {
            return Err(ConnectorError::Config(format!(
                "group_ids repeats {id}: each group needs its own id so \
                 its blocks do not alias into another class's keyspace"
            )));
        }
    }
    Ok(group_ids)
}

/// A posted tier load: the transfers in flight and whether every page of it
/// was posted.
pub struct PostedLoad {
    pub handles: Vec<KvTransferHandle<RealRpc, DkvAgent>>,
    pub complete: bool,
    /// Pages posted, always a leading run of the load's.
    pub posted: usize,
    /// The instance that granted the blocks, for the request's release touch.
    pub source: Option<Arc<engine_kv::DkvSource>>,
    /// The posted pages a hinted peer filled rather than the co-located dKV,
    /// which the engine writes back to its own dKV once they land.
    pub remote: Vec<u32>,
}

impl PostedLoad {
    /// Nothing posted.
    fn none() -> Self {
        Self {
            handles: Vec::new(),
            complete: false,
            posted: 0,
            source: None,
            remote: Vec::new(),
        }
    }
}

/// One group's share of a request's tier lookup, for
/// [`GroupConnectors::lookup_resident_groups`].
pub struct ResidentAsk {
    pub group: usize,
    pub hashes: Vec<u64>,
    /// Each hash's page index in the request's chain.
    pub positions: Vec<usize>,
}

/// One group's share of a request's tier load, for
/// [`GroupConnectors::post_resident_loads`].
pub struct ResidentLoad {
    pub group: usize,
    pub hashes: Vec<u64>,
    /// Each hash's page index in the request's chain.
    pub positions: Vec<usize>,
    /// The little pages the blocks land in, one per hash.
    pub dst: Vec<u32>,
}

/// One group's part of a load round, owned so the round can outlive the set's
/// lock.
struct LeafRound {
    /// The load's index in the round's request.
    slot: usize,
    gid: i32,
    conn: Arc<Mutex<Connector<RealRpc, DkvAgent>>>,
    health: Arc<AtomicBool>,
    attached_peers: Arc<AtomicUsize>,
    entries: Vec<LookupEntry>,
    /// Ends the lease's wait for a peer attach when the set is torn down.
    cancel: CancellationToken,
    dst: Vec<u32>,
}

impl LeafRound {
    /// Posts the H2D that the leased `plan` covers.
    async fn post(self, plan: LoadPlan, counters: &RoundCounters) -> PostedLoad {
        let n = self.dst.len();
        let peers_serve = plan.leases_from_peer();
        let locking = probe::time(Probe::DkvLoadLock);
        let Some(mut conn) = lock_for_step(&self.conn, &self.health, peers_serve).await else {
            counters.step_load_degraded.fetch_add(1, Ordering::Relaxed);
            return PostedLoad::none();
        };
        drop(locking);
        let source = plan
            .groups()
            .first()
            .and_then(|g| load_source(g, &conn, self.gid));
        let post = probe::time(Probe::DkvLoadPost);
        let posting = conn.load_with_plan(plan, &[(self.gid, self.dst)]).await;
        drop(post);
        // A leaf that asked for `n` pages and got fewer was dropped (a lapsed
        // lease, a block that left the store): it will never be filled.
        let posted = posting.posted(0);
        let complete = posted == n;
        if !complete {
            counters.step_load_short.fetch_add(1, Ordering::Relaxed);
        }
        let remote = posting.peer_blocks(0).to_vec();
        PostedLoad {
            handles: posting.into_handles(),
            complete,
            posted,
            source,
            remote,
        }
    }
}

/// How long the co-located run a presence answer found serves the load that
/// follows its tier lookup: as long as engine-kv plans a load from a
/// prefetched answer.
const PROBED_RUN_FRESH: Duration = Duration::from_secs(5);

/// How many co-located runs a set keeps for loads still to come.
const PROBED_RUNS_KEPT: usize = 4096;

/// An ask's group, first hash and first page, which a load matches to reuse
/// the run its tier lookup found.
type RunKey = (usize, u64, usize);

/// The co-located runs recent presence answers found, for the loads that
/// follow their tier lookups. engine-kv hands a load only its pages, so a run
/// is matched by where the load starts, and a load starting elsewhere gets
/// none and starts its overlapped peer read where the hint does. A run belongs
/// to the chain rather than the request, so two requests on one chain share
/// it.
#[derive(Default)]
struct ProbedRuns {
    inner: std::sync::Mutex<ProbedRunsInner>,
}

#[derive(Default)]
struct ProbedRunsInner {
    runs: HashMap<RunKey, (usize, Instant)>,
    /// Keys in the order recorded, oldest first, which bounds `runs`.
    order: VecDeque<(RunKey, Instant)>,
}

impl ProbedRuns {
    fn record(&self, key: RunKey, run: usize, now: Instant) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.runs.insert(key, (run, now));
        inner.order.push_back((key, now));
        while inner.order.len() > PROBED_RUNS_KEPT {
            let Some((old, at)) = inner.order.pop_front() else {
                break;
            };
            // a key recorded again since keeps its later run
            if inner.runs.get(&old).is_some_and(|&(_, stamp)| stamp == at) {
                inner.runs.remove(&old);
            }
        }
    }

    /// The run recorded for `key` within [`PROBED_RUN_FRESH`], at most `len`.
    fn run(&self, key: RunKey, len: usize, now: Instant) -> Option<usize> {
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let &(run, at) = inner.runs.get(&key)?;
        (now.saturating_duration_since(at) < PROBED_RUN_FRESH).then_some(run.min(len))
    }
}

/// The per-group dKV connectors of one mach engine plus their wire `GroupId`s.
///
/// One [`Connector`] per KV cache group, indexed by `group_index` (parallel to
/// `group_ids` and to [`DkvDeviceBuffers::groups`]). Each connector registers
/// its own group's device tensor, so a hybrid model's classes address distinct
/// VRAM; `GroupId` additionally namespaces the store keyspace. All methods are
/// async and assume they run inside the manager's Tokio runtime.
pub struct GroupConnectors {
    // One connector per KV cache group, each behind its own `tokio::sync::Mutex`
    // so a background heartbeat poller can briefly lock it (to probe dKV's epoch
    // and drive reconnect/invalidate) between the engine's own uses. Distinct
    // groups have distinct mutexes, so per-group lookups/transfers still run
    // concurrently; a guard is held only across the brief post RPC, never a DMA.
    connectors: Vec<Arc<Mutex<Connector<RealRpc, DkvAgent>>>>,
    // Each connector's lock-free health flag, read before waiting on its lock.
    healths: Vec<Arc<AtomicBool>>,
    // Each connector's lock-free attached-peer count, read with its health to
    // tell whether a degraded connector can still serve a hinted lookup.
    attached_peers: Vec<Arc<AtomicUsize>>,
    // Store namespace per group, indexed by `group_index`; every id is
    // validated in `bring_up`, so the load path never re-parses or aliases.
    group_ids: Vec<i32>,
    // Metric tag per group, resolved once in `bring_up` from the group's
    // kind signal (see `group_label`), because the id alone cannot name the class.
    group_labels: Vec<&'static str>,
    // Cancels every heartbeat poller and attach pump at teardown; cancelled by
    // `Drop`. Mirrors the pyo3 shim's poller lifecycle.
    poller_cancel: CancellationToken,
    // The runtime tasks that hold a connector clone with no owner joining
    // them, aborted at `Drop` so teardown never waits out one of their RPCs.
    // Every backend tracks each connector's heartbeat poller and peer-attach
    // pump, and only `Teardown::Release` tracks the rest (see `TrackedTasks`).
    tasks: Arc<TrackedTasks>,
    // Shared with every detached touch task and the metrics exporter.
    round_counters: Arc<RoundCounters>,
    // Per connector: set while a detached drainer is outstanding, so a group
    // never queues a second one.
    draining: Vec<Arc<AtomicBool>>,
    // Mach's own bound on the load path: a per-round lookup deadline plus the
    // breaker that stops calling a dKV that is not answering. Shared with the
    // load posts that run on their own tasks.
    breaker: Arc<std::sync::Mutex<LoadBreaker>>,
    // Per connector: whether a lookup has reported an instance that predates
    // presence, which is warned once, as the connector warns of rollout skew.
    // Shared with the presence rounds, which run without the set.
    reported_no_presence: Vec<Arc<AtomicBool>>,
    // Written by the presence rounds and read by the loads that follow them.
    probed_runs: Arc<ProbedRuns>,
    // Whether a shed presence query is asked once more before it misses.
    retry_shed_presence: bool,
}

/// How the next group of a set meets dKV's admission.
#[derive(Clone)]
struct Admitting {
    handshake: Handshake,
    /// The health flag of the set's connector that drives its deferred
    /// admission, once one came up deferred.
    leader: Option<Arc<AtomicBool>>,
}

impl Admitting {
    /// What the group after `connector` meets. The set's first connector to
    /// come up deferred leads its admission: the one dKV refused, or the
    /// first of a set deferred without a handshake. The connectors after it
    /// leave admission to it, since dKV admits none of a share's connectors
    /// before one.
    fn after(self, connector: &Connector<RealRpc, DkvAgent>) -> Self {
        let deferred = match self.handshake {
            Handshake::Wait => false,
            Handshake::Defer => !connector.is_healthy(),
            Handshake::AlreadyDeferred => true,
        };
        if deferred && self.leader.is_none() {
            Self {
                handshake: Handshake::AlreadyDeferred,
                leader: Some(connector.health_handle()),
            }
        } else {
            self
        }
    }
}

/// Connects the groups in order and starts each group's background work as
/// soon as it connects, so a dKV restart between two admissions is released by
/// the earlier group's poller rather than held until every group is in. A
/// group that fails to connect stops the work of every group before it, so no
/// task holds their connectors for an engine serving without dKV.
///
/// `admitting` is handed to each group's connect and replaced by what that
/// connect returns, so it says how the next group meets dKV's admission. On
/// either return it holds what the last connected group left.
async fn connect_starting_each<C, S, A, Fut>(
    num_groups: usize,
    admitting: &mut A,
    mut connect: impl FnMut(usize, A) -> Fut,
    mut start: impl FnMut(&C) -> S,
    mut stop: impl FnMut(S),
) -> Result<Vec<(C, S)>>
where
    A: Clone,
    Fut: Future<Output = Result<(C, A)>>,
{
    let mut started: Vec<(C, S)> = Vec::with_capacity(num_groups);
    for group_index in 0..num_groups {
        match connect(group_index, admitting.clone()).await {
            Ok((connector, next)) => {
                *admitting = next;
                let work = start(&connector);
                started.push((connector, work));
            }
            Err(err) => {
                for (_, work) in started.into_iter().rev() {
                    stop(work);
                }
                return Err(err);
            }
        }
    }
    Ok(started)
}

impl GroupConnectors {
    /// Build and handshake one connector per KV cache group described by
    /// `buffers`, in group order. `teardown` decides which of the set's tasks
    /// its drop aborts (see [`TrackedTasks`]). Under [`Handshake::Defer`],
    /// `handshake` turns to [`Handshake::AlreadyDeferred`] once a group comes
    /// up deferred, so the groups after it, and the caller's next sets, come
    /// up deferred without a handshake of their own.
    ///
    /// # Errors
    ///
    /// Returns a [`ConnectorError`](dkv_connector::ConnectorError) if any
    /// group's connector fails to construct or handshake (see
    /// [`connect`](crate::connect)).
    pub async fn bring_up(
        buffers: &DkvDeviceBuffers,
        control_plane: &DkvControlPlane,
        fabric: Option<&Arc<dkv_fabric::Fabric>>,
        teardown: Teardown,
        handshake: &mut Handshake,
    ) -> Result<Self> {
        // An arena layout needs the shared fabric; refuse before any
        // registration or handshake.
        crate::bridge::check_arena_bring_up(buffers, fabric.is_some())?;
        let num_groups = buffers.groups.len();
        let group_ids = resolve_group_ids(&control_plane.group_ids, num_groups)?;
        let group_labels: Vec<&'static str> = group_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                group_label(
                    id,
                    control_plane.group_kinds.get(i).copied(),
                    control_plane.group_is_recurrent(i),
                )
            })
            .collect();
        if let Some(fabric) = fabric {
            crate::bridge::register_on_fabric(fabric, buffers)?;
        }
        let poller_cancel = CancellationToken::new();
        let tasks = Arc::new(TrackedTasks::new(teardown));
        let mut admitting = Admitting {
            handshake: *handshake,
            leader: None,
        };
        let started = connect_starting_each(
            num_groups,
            &mut admitting,
            |group_index, admitting: Admitting| async move {
                let connector = connect_with(
                    buffers,
                    control_plane,
                    group_index,
                    fabric,
                    admitting.handshake,
                    admitting.leader.clone(),
                )
                .await?;
                let next = admitting.after(&connector);
                Ok((Arc::new(Mutex::new(connector)), next))
            },
            |connector| {
                // Background liveness poller: probes dKV's incarnation epoch
                // and drives `reconnect()` on a restart or `invalidate()` on
                // loss of contact, so a transport failure recovers instead of
                // degrading to cache-miss forever. Spawned on the manager's
                // retained runtime (this `bring_up` runs inside its
                // `block_on`); cancelled at `Drop`.
                let poller = tokio::spawn(run_heartbeat_poller(
                    Arc::clone(connector),
                    control_plane.block_store_endpoint.clone(),
                    poller_cancel.clone(),
                ));
                // Background peer-attach pump: a lookup that meets a hint
                // naming an unattached peer queues it rather than dialing,
                // because a dial costs up to `PEER_ATTACH_TIMEOUT` under the
                // connector's lock and the round's whole budget is
                // `DEFAULT_LOAD_TIMEOUT`. This drains that queue with the lock
                // released. Queuing wakes the pump, which dials at once unless
                // its cap of dials is in flight, and the hint routes once the
                // dial, probe and handshake finish, so the cost of a newly
                // named peer is the rounds that run during its attach, not one
                // round. Without the pump the queue only ever grows and no
                // hint can ever route.
                //
                // one per connector rather than per engine, because each group
                // owns its own peer table and pending-attach queue
                let pump = tokio::spawn(run_attach_pump(
                    Arc::clone(connector),
                    PEER_ATTACH_INTERVAL,
                    poller_cancel.clone(),
                ));

                tasks.track(poller.abort_handle());
                tasks.track(pump.abort_handle());
            },
            |()| tasks.abort_all(),
        )
        .await;
        *handshake = admitting.handshake;
        let started = started?;
        let connectors: Vec<_> = started
            .into_iter()
            .map(|(connector, ())| connector)
            .collect();
        let mut healths = Vec::with_capacity(connectors.len());
        let mut attached_peers = Vec::with_capacity(connectors.len());
        for connector in &connectors {
            let connector = connector.lock().await;
            healths.push(connector.health_handle());
            attached_peers.push(connector.attached_peers_handle());
        }
        Ok(Self {
            connectors,
            healths,
            attached_peers,
            group_ids,
            group_labels,
            poller_cancel,
            tasks,
            round_counters: Arc::new(RoundCounters::new(num_groups)),
            draining: (0..num_groups)
                .map(|_| Arc::new(AtomicBool::new(false)))
                .collect(),
            breaker: Arc::new(std::sync::Mutex::new(LoadBreaker::new(
                control_plane.load_guard,
            ))),
            reported_no_presence: (0..num_groups)
                .map(|_| Arc::new(AtomicBool::new(false)))
                .collect(),
            probed_runs: Arc::default(),
            retry_shed_presence: control_plane.load_guard.retry_shed_presence,
        })
    }

    /// A connectorless set, so a test can exercise
    /// [`DkvConnectors`](crate::DkvConnectors) bookkeeping without a network
    /// handshake or a runtime.
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        Self {
            connectors: Vec::new(),
            healths: Vec::new(),
            attached_peers: Vec::new(),
            group_labels: Vec::new(),
            group_ids: Vec::new(),
            poller_cancel: CancellationToken::new(),
            tasks: Arc::default(),
            round_counters: Arc::new(RoundCounters::new(0)),
            draining: Vec::new(),
            breaker: Arc::new(std::sync::Mutex::new(LoadBreaker::new(
                crate::DkvLoadGuard::default(),
            ))),
            reported_no_presence: Vec::new(),
            probed_runs: Arc::default(),
            retry_shed_presence: false,
        }
    }

    /// Each group's lock-free health flag, for a watch that must not hold a
    /// connector.
    pub(crate) fn health_handles(&self) -> Vec<Arc<AtomicBool>> {
        self.healths.clone()
    }

    /// The shared per-round counters, for the metrics exporter.
    pub(crate) fn round_counters(&self) -> Arc<RoundCounters> {
        Arc::clone(&self.round_counters)
    }

    /// The runtime tasks teardown aborts, for a task that holds connector
    /// clones and that nothing joins.
    pub(crate) fn tasks(&self) -> Arc<TrackedTasks> {
        Arc::clone(&self.tasks)
    }

    /// The shared load-breaker counters, for the metrics exporter.
    pub(crate) fn breaker_counters(&self) -> Arc<BreakerCounters> {
        self.breaker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .counters()
    }

    /// Hands the connectors to the caller, which then chooses the thread each
    /// one drops on. Dropping the rest of the set on return cancels or aborts
    /// every task that holds a clone of them.
    pub(crate) fn into_connectors(mut self) -> Vec<Arc<Mutex<Connector<RealRpc, DkvAgent>>>> {
        std::mem::take(&mut self.connectors)
    }

    /// Hands a task that holds connector clones to this set, which aborts it
    /// at `Drop` under [`Teardown::Release`] only.
    pub(crate) fn track_detached<T>(&self, task: &JoinHandle<T>) {
        self.tasks.track_detached(task);
    }

    /// Aborts every tracked task and leaves the pollers' token uncancelled, as
    /// a bring-up that fails partway does to the groups it already started.
    #[cfg(test)]
    pub(crate) fn abort_tracked_tasks(&self) {
        self.tasks.abort_all();
    }

    /// Cloned handles to every group's connector paired with its KV-class
    /// metric label, so a connector cannot be attributed to another class.
    #[must_use]
    pub(crate) fn labelled_connectors(&self) -> Vec<LabelledConnector> {
        self.group_labels
            .iter()
            .zip(&self.connectors)
            .map(|(&label, connector)| (label, Arc::clone(connector)))
            .collect()
    }

    /// Which of `hashes` group `group` holds, positionally and past any gap
    /// (a leaf asks for specific pages, not a run from the root), for the
    /// unified cache's tier lookup. Asks dKV's presence query, which pins and
    /// stages nothing, so the later load takes the only lease.
    /// `None` when the answer is unknown (the breaker is open, the lookup timed
    /// out or died, the co-located dKV never looked at the presence query or
    /// shed it, or the co-located dKV predates presence): a miss, never a
    /// partial answer.
    ///
    /// `positions` are the hashes' page indices in the request's chain, which
    /// the connector checks the hint against.
    pub async fn lookup_resident(
        &mut self,
        group: usize,
        hashes: Vec<u64>,
        positions: Vec<usize>,
        hint: Option<Arc<[u8]>>,
    ) -> Option<Vec<bool>> {
        self.lookup_resident_groups(
            vec![ResidentAsk {
                group,
                hashes,
                positions,
            }],
            hint,
        )
        .await
        .pop()
        .flatten()
    }

    /// [`lookup_resident`](Self::lookup_resident) for several groups of one
    /// request, one answer per ask in ask order. The groups' presence queries
    /// run concurrently as one round, so the breaker scores the request once,
    /// as it scores a load round.
    pub async fn lookup_resident_groups(
        &mut self,
        asks: Vec<ResidentAsk>,
        hint: Option<Arc<[u8]>>,
    ) -> Vec<Option<Vec<bool>>> {
        self.lookup_round(asks, hint.as_ref()).await
    }

    /// [`lookup_resident_groups`](Self::lookup_resident_groups) as a future
    /// that owns what the round needs rather than borrowing the set, as
    /// [`load_round`](Self::load_round) is: the caller holds the set's lock
    /// only to build it, so load and save posts are not held up behind the
    /// presence RPCs, and the round can run on a task of its own.
    pub fn lookup_round(
        &self,
        asks: Vec<ResidentAsk>,
        hint: Option<&Arc<[u8]>>,
    ) -> impl Future<Output = Vec<Option<Vec<bool>>>> + Send + use<> {
        let slots = asks.len();
        let hint = hint.cloned();
        let work: Vec<GroupAsk> = asks
            .into_iter()
            .enumerate()
            .filter(|(_, ask)| !ask.hashes.is_empty() && ask.group < self.connectors.len())
            .map(|(slot, ask)| GroupAsk {
                slot,
                group: ask.group,
                n: ask.hashes.len(),
                conn: Arc::clone(&self.connectors[ask.group]),
                health: Arc::clone(&self.healths[ask.group]),
                attached_peers: Arc::clone(&self.attached_peers[ask.group]),
                entries: probe_entries(
                    self.group_ids[ask.group],
                    &[ask.hashes],
                    &[ask.positions],
                    std::slice::from_ref(&hint),
                ),
            })
            .collect();
        let breaker = Arc::clone(&self.breaker);
        let tasks = Arc::clone(&self.tasks);
        let counters = Arc::clone(&self.round_counters);
        let reported = self.reported_no_presence.clone();
        let labels = self.group_labels.clone();
        let probed_runs = Arc::clone(&self.probed_runs);
        let retry_shed = self.retry_shed_presence;
        async move {
            let mut out: Vec<Option<Vec<bool>>> = vec![None; slots];
            if work.is_empty() {
                return out;
            }
            let probes = work.len();
            let build = || {
                work.iter()
                    .map(|ask| {
                        resident_group(
                            Arc::clone(&ask.conn),
                            Arc::clone(&ask.health),
                            Arc::clone(&ask.attached_peers),
                            ask.entries.clone(),
                            Arc::clone(&counters),
                            retry_shed,
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let never_looked =
                |answer: &Option<Residency>| matches!(answer, Some(Residency::Unanswered));
            let answers: Vec<Option<Option<Residency>>> =
                match admit_and_probe_answering(&*breaker, &tasks, 1, probes, build, never_looked)
                    .await
                {
                    RoundProbe::Skipped => return out,
                    // each group's presence answer stands on its own, so a group that
                    // answered keeps its mask when a sibling stayed silent
                    RoundProbe::Silent(answers) => answers,
                    RoundProbe::Answered(answers) => answers.into_iter().map(Some).collect(),
                };
            for (ask, answer) in work.iter().zip(answers) {
                let Some(residency) = answer.flatten() else {
                    continue;
                };
                out[ask.slot] = match residency {
                    Residency::Present {
                        mut mask,
                        colocated_run,
                    } => {
                        if let Some(run) = colocated_run
                            && let Some(key) = ask.run_key()
                        {
                            probed_runs.record(key, run, Instant::now());
                        }
                        mask.resize(ask.n, false);
                        Some(mask)
                    }
                    Residency::Unsupported => {
                        counters
                            .presence_unsupported
                            .fetch_add(1, Ordering::Relaxed);
                        report_no_presence(&reported, &labels, ask.group);
                        None
                    }
                    Residency::Shed => {
                        counters.presence_shed.fetch_add(1, Ordering::Relaxed);
                        None
                    }
                    Residency::Unanswered => None,
                };
            }
            out
        }
    }

    /// Post the H2D that fills little pages `dst` of group `group` with the
    /// blocks `hashes` (one hash per page, the same order), as one
    /// `load_with_plan`. The returned [`PostedLoad`] always carries every
    /// handle that was posted, even when it is incomplete, because a posted
    /// handle may still be writing `dst` and must be drained before those
    /// pages are reused. `positions` are as in
    /// [`lookup_resident`](Self::lookup_resident).
    pub async fn post_resident_load(
        &mut self,
        group: usize,
        hashes: Vec<u64>,
        positions: Vec<usize>,
        dst: Vec<u32>,
        hint: Option<Arc<[u8]>>,
    ) -> PostedLoad {
        self.post_resident_loads(
            vec![ResidentLoad {
                group,
                hashes,
                positions,
                dst,
            }],
            hint,
        )
        .await
        .pop()
        .unwrap_or_else(PostedLoad::none)
    }

    /// [`post_resident_load`](Self::post_resident_load) for several groups of
    /// one request, one [`PostedLoad`] per load in load order. Every group's
    /// lease is taken in one round, as the groups of a load round are, and the
    /// leased groups then post concurrently over their own connectors. A group
    /// whose lease did not answer posts nothing, and the others still post, as
    /// they did when each group was its own round.
    pub async fn post_resident_loads(
        &mut self,
        loads: Vec<ResidentLoad>,
        hint: Option<Arc<[u8]>>,
    ) -> Vec<PostedLoad> {
        self.load_round(loads, hint.as_ref()).await
    }

    /// [`post_resident_loads`](Self::post_resident_loads) as a future that
    /// owns what the round needs rather than borrowing the set, so the round
    /// can run on a task of its own. It takes the breaker's lock only to admit
    /// and to record the round, so lookups and saves on the set are not held
    /// up while its leases and posts are in flight.
    pub fn load_round(
        &self,
        loads: Vec<ResidentLoad>,
        hint: Option<&Arc<[u8]>>,
    ) -> impl Future<Output = Vec<PostedLoad>> + Send + use<> {
        let hint = hint.cloned();
        let n = loads.len();
        let now = Instant::now();
        let work: Vec<LeafRound> = loads
            .into_iter()
            .enumerate()
            .filter(|(_, load)| {
                !load.dst.is_empty()
                    && load.hashes.len() == load.dst.len()
                    && load.group < self.connectors.len()
            })
            .map(|(slot, load)| LeafRound {
                slot,
                gid: self.group_ids[load.group],
                conn: Arc::clone(&self.connectors[load.group]),
                health: Arc::clone(&self.healths[load.group]),
                attached_peers: Arc::clone(&self.attached_peers[load.group]),
                entries: self.load_entries(&load, hint.as_ref(), now),
                cancel: self.poller_cancel.clone(),
                dst: load.dst,
            })
            .collect();
        let breaker = Arc::clone(&self.breaker);
        let tasks = Arc::clone(&self.tasks);
        let counters = Arc::clone(&self.round_counters);
        async move {
            let mut out: Vec<PostedLoad> = (0..n).map(|_| PostedLoad::none()).collect();
            if work.is_empty() {
                return out;
            }
            let build = || {
                work.iter()
                    .map(|leaf| {
                        lookup_group(
                            Arc::clone(&leaf.conn),
                            Arc::clone(&leaf.health),
                            Arc::clone(&leaf.attached_peers),
                            leaf.entries.clone(),
                            leaf.cancel.clone(),
                            Arc::clone(&counters),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let plans: Vec<Option<LoadPlan>> =
                match admit_and_probe(&*breaker, &tasks, 1, work.len(), build).await {
                    RoundProbe::Answered(plans) => plans,
                    RoundProbe::Silent(plans) => plans.into_iter().map(Option::flatten).collect(),
                    RoundProbe::Skipped => return out,
                };
            let posts = work
                .into_iter()
                .zip(plans)
                .filter_map(|(leaf, plan)| Some((leaf, plan?)))
                .map(|(leaf, plan)| {
                    let counters = Arc::clone(&counters);
                    async move { (leaf.slot, leaf.post(plan, &counters).await) }
                });
            for (slot, posted) in futures::future::join_all(posts).await {
                out[slot] = posted;
            }
            out
        }
    }

    /// `load`'s lookup entry, carrying the co-located run its tier lookup
    /// found when the load starts where that lookup did.
    fn load_entries(
        &self,
        load: &ResidentLoad,
        hint: Option<&Arc<[u8]>>,
        now: Instant,
    ) -> Vec<LookupEntry> {
        let mut entries = probe_entries(
            self.group_ids[load.group],
            std::slice::from_ref(&load.hashes),
            std::slice::from_ref(&load.positions),
            &[hint.cloned()],
        );
        if let (Some(entry), Some(&hash), Some(&page)) = (
            entries.first_mut(),
            load.hashes.first(),
            load.positions.first(),
        ) {
            entry.colocated_run =
                self.probed_runs
                    .run((load.group, hash, page), load.hashes.len(), now);
        }
        entries
    }

    /// Post a D2H offload for each group's own `ops` on that group's connector,
    /// as a future that owns clones of what it needs, so it can run on its own
    /// task after the set's lock is released. It resolves to the in-flight
    /// handles; the caller drives them to completion, whereupon each block is
    /// registered. Each group addresses its own page space (its `group_id` keys
    /// the store). A degraded group posts nothing, so there can be fewer
    /// handles than groups: never pair them by index. `None` when no group has
    /// work on a healthy connector: a degraded connector declines the save
    /// here, without waiting, as its post would.
    ///
    /// The acquire RPC runs without the connector lock, as in MAX's binding,
    /// so a lookup never queues behind it. A free connector begins the offload
    /// here, so the D2H's compute-stream gate marks the caller's enqueue point,
    /// as `Connector::begin_offload` asks. A busy one begins on the task,
    /// counted in `step_save_queued`; its later gate only orders the copy after
    /// more work, which is safe because the source pages stay pinned until the
    /// save ends. `rt` is the store's runtime, whose context a refused
    /// offload's handle needs.
    pub fn offload_round(
        &self,
        groups: &[DkvGroupBlockOps],
        rt: &tokio::runtime::Handle,
    ) -> Option<impl Future<Output = Vec<KvTransferHandle<RealRpc, DkvAgent>>> + Send + use<>> {
        // Begin each group's offload, then post them all CONCURRENTLY over
        // disjoint connectors so the per-group writes overlap on the wire.
        // Offloads are independent per group (distinct `group_id` keyspaces),
        // so there is no joint prefix to reconcile.
        let mut offloads = Vec::with_capacity(groups.len());
        for group in groups {
            let gi = group.group_index;
            if gi >= self.group_ids.len() || gi >= self.connectors.len() || group.ops.is_empty() {
                continue;
            }
            self.round_counters.offload_blocks[gi]
                .fetch_add(group.ops.len() as u64, Ordering::Relaxed);
            if !self.healths[gi].load(Ordering::Acquire) {
                self.round_counters
                    .step_save_degraded
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let ops = split_ops(&group.ops);
            let gid_wire = self.group_ids[gi];
            let conn = Arc::clone(&self.connectors[gi]);
            let begun_on_caller = match conn.try_lock() {
                // Degraded since the check above: declined as `lock_for_step`
                // declines it.
                Ok(idle) if !idle.is_healthy() => {
                    self.round_counters
                        .step_save_degraded
                        .fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                Ok(mut idle) => {
                    let _runtime = rt.enter();
                    Some(idle.begin_offload(
                        gid_wire,
                        &ops.block_ids,
                        &ops.hashes,
                        &ops.placement_keys,
                    ))
                }
                Err(_) => {
                    self.round_counters
                        .step_save_queued
                        .fetch_add(1, Ordering::Relaxed);
                    None
                }
            };
            let health = Arc::clone(&self.healths[gi]);
            let counters = Arc::clone(&self.round_counters);
            offloads.push(async move {
                let begun = if let Some(begun) = begun_on_caller {
                    begun
                } else {
                    // An unposted save owns no DMA, so declining it is safe,
                    // and a save only ever goes to the co-located dKV.
                    let Some(mut busy) = lock_for_step(&conn, &health, false).await else {
                        counters.step_save_degraded.fetch_add(1, Ordering::Relaxed);
                        return None;
                    };
                    busy.begin_offload(gid_wire, &ops.block_ids, &ops.hashes, &ops.placement_keys)
                };
                // split_ops yields one placement key per block, so a refusal
                // here is a bug; it skips the save like a degraded connector
                // rather than taking the engine down.
                let begun = match begun {
                    Ok(begun) => begun,
                    Err(error) => {
                        debug_assert!(false, "split_ops yields one placement key per block: {error}");
                        tracing::warn!(%error, group = gi, "dKV refused an offload's arguments; skipping the save");
                        counters.step_save_degraded.fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                };
                Some(match begun {
                    OffloadStart::Begun(begun) => finish_offload_unlocked(&conn, begun).await,
                    OffloadStart::Refused(refused) => refused,
                })
            });
        }
        if offloads.is_empty() {
            return None;
        }
        Some(async move {
            futures::future::join_all(offloads)
                .await
                .into_iter()
                .flatten()
                .collect()
        })
    }

    #[cfg(test)]
    pub(crate) fn with_connector(conn: Arc<Mutex<Connector<RealRpc, DkvAgent>>>) -> Self {
        Self::with_connectors(vec![conn])
    }

    /// One group per connector, with wire ids `1..`, in order.
    #[cfg(test)]
    pub(crate) fn with_connectors(conns: Vec<Arc<Mutex<Connector<RealRpc, DkvAgent>>>>) -> Self {
        let mut groups = Self::empty();
        let n = conns.len();
        for (gi, conn) in conns.into_iter().enumerate() {
            {
                let idle = conn.try_lock().expect("an idle connector");
                groups.healths.push(idle.health_handle());
                groups.attached_peers.push(idle.attached_peers_handle());
            }
            groups.connectors.push(conn);
            groups
                .group_ids
                .push(i32::try_from(gi + 1).expect("a small test group count"));
            groups.group_labels.push("test");
            groups.draining.push(Arc::new(AtomicBool::new(false)));
            groups
                .reported_no_presence
                .push(Arc::new(AtomicBool::new(false)));
        }
        groups.round_counters = Arc::new(RoundCounters::new(n));
        groups
    }

    /// This set reading `health` as its first connector's health flag, as a
    /// set does that read the flag just before the connector degraded.
    #[cfg(test)]
    pub(crate) fn with_stale_health(mut self, health: Arc<AtomicBool>) -> Self {
        self.healths[0] = health;
        self
    }

    /// This set with the tracking `teardown` gives it, before any task is
    /// tracked.
    #[cfg(test)]
    pub(crate) fn with_teardown(mut self, teardown: Teardown) -> Self {
        self.tasks = Arc::new(TrackedTasks::new(teardown));
        self
    }

    /// This set with each round's lookups bounded by `timeout`.
    #[cfg(test)]
    pub(crate) fn with_load_timeout(mut self, timeout: Duration) -> Self {
        self.breaker = Arc::new(std::sync::Mutex::new(LoadBreaker::new(
            crate::DkvLoadGuard {
                timeout,
                ..crate::DkvLoadGuard::default()
            },
        )));
        self
    }

    /// This set asking a shed presence query once more before it misses.
    #[cfg(test)]
    pub(crate) fn retrying_shed_presence(mut self) -> Self {
        self.retry_shed_presence = true;
        self
    }

    /// Refresh dKV recency for group `group`'s `hashes`, root first, here and
    /// at `sources` (the instances that supplied some of them). The returned
    /// RPC holds no connector lock. A busy connector is skipped rather than
    /// waited on, and a degraded one sends nothing: a lost touch only lets the
    /// blocks age out sooner.
    pub fn touch(
        &self,
        group: usize,
        hashes: &[u64],
        sources: &[Arc<engine_kv::DkvSource>],
    ) -> Option<impl Future<Output = ()> + Send + 'static + use<>> {
        let conn = self.connectors.get(group)?;
        let Ok(conn) = conn.try_lock() else {
            self.round_counters
                .skipped_contended
                .fetch_add(1, Ordering::Relaxed);
            return None;
        };
        self.round_counters.touch_keys[group].fetch_add(hashes.len() as u64, Ordering::Relaxed);
        let sources = sources.iter().map(|s| touch_source(s, hashes)).collect();
        let rpc = conn.touch_detached_with_sources(self.group_ids[group], hashes, sources);
        if rpc.is_none() || !conn.is_healthy() {
            self.round_counters.degraded.fetch_add(1, Ordering::Relaxed);
        }
        rpc
    }

    /// The same pump targets, detached from this borrow so a task can drive
    /// them (see [`BarrierPumps`]).
    pub(crate) fn load_barrier_pumps(&self) -> BarrierPumps {
        BarrierPumps::new(
            &self.connectors,
            &self.draining,
            &self.tasks,
            load_barrier_pump,
        )
    }
}

/// One connector's load-side drain, shared by the scheduler step and the orphan
/// drainer's tick.
///
/// INVARIANT: mach posts every load via `load_with_plan`, so this legacy queue is
/// empty and a real error would be garbage KV that MUST propagate. The detached
/// shape leaves nowhere here to fold one into, so a future legacy-path post has to
/// route it back to the manager's `failed_loads` rather than discard it.
fn load_barrier_pump(
    conn: &mut Connector<RealRpc, DkvAgent>,
) -> futures::future::BoxFuture<'_, ()> {
    Box::pin(async move {
        conn.poll_transfers().await;
        let _ = conn.wait_for_loads().await;
    })
}

/// The pump targets as an owned value, so a caller holding no borrow of the
/// connectors — the orphan drainer's periodic tick — can drive them too.
///
/// The engine loops park while idle, so a lookup that lands after mach gave up
/// waiting would hold its dKV pins until traffic resumes; the tick drains it
/// instead. Safe alongside the step's own pump: both go through
/// [`pump_detached`], whose per-connector flag admits one drainer at a time.
pub(crate) struct BarrierPumps<C = Connector<RealRpc, DkvAgent>> {
    targets: Vec<(Arc<Mutex<C>>, Arc<AtomicBool>)>,
    tasks: Arc<TrackedTasks>,
    pump: for<'a> fn(&'a mut C) -> futures::future::BoxFuture<'a, ()>,
}

impl<C: Send + 'static> BarrierPumps<C> {
    /// Pair each connector with the drainer slot the step already pumps it
    /// through. The one construction site: a per-caller slot would bound nothing.
    pub(crate) fn new(
        connectors: &[Arc<Mutex<C>>],
        draining: &[Arc<AtomicBool>],
        tasks: &Arc<TrackedTasks>,
        pump: for<'a> fn(&'a mut C) -> futures::future::BoxFuture<'a, ()>,
    ) -> Self {
        debug_assert_eq!(
            connectors.len(),
            draining.len(),
            "a short `draining` would drop the tail connectors from `targets`"
        );
        Self {
            targets: connectors
                .iter()
                .cloned()
                .zip(draining.iter().cloned())
                .collect(),
            tasks: Arc::clone(tasks),
            pump,
        }
    }

    /// Queue each connector's barrier drain, without waiting.
    pub(crate) fn drive(&self) {
        for (connector, draining) in &self.targets {
            pump_detached(connector, draining, &self.tasks, self.pump);
        }
    }
}

/// Hand one connector's barrier pump to a detached task, whether or not the
/// mutex is free.
///
/// Neither half may run on the engine step: waiting the mutex out hands the step
/// the wait the load path just bounded, and winning it queues pin releases.
///
/// Skipping is not an option either — `poll_transfers` is the only drain mach can
/// schedule of the orphan queue a dropped `LoadPlan` pushes its pin release onto.
///
/// `draining` keeps at most one outstanding drainer per connector. Under
/// [`Teardown::Release`] the drainer goes into `tasks`, so teardown can abort
/// it.
fn pump_detached<C: Send + 'static>(
    connector: &Arc<Mutex<C>>,
    draining: &Arc<AtomicBool>,
    tasks: &TrackedTasks,
    pump: for<'a> fn(&'a mut C) -> futures::future::BoxFuture<'a, ()>,
) {
    if draining.swap(true, Ordering::AcqRel) {
        return;
    }

    let connector = Arc::clone(connector);
    let slot = DrainSlot(Arc::clone(draining));

    let drainer = tokio::spawn(async move {
        let _slot = slot;
        pump(&mut *connector.lock().await).await;
    });

    tasks.track_detached(&drainer);
}

/// Frees a connector's drainer slot on drop, so a panicking pump cannot latch the
/// flag and disable every later drain of that connector's orphan queue.
struct DrainSlot(Arc<AtomicBool>);

impl Drop for DrainSlot {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Drop for GroupConnectors {
    /// Stops every tracked task, the heartbeat pollers and peer-attach pumps
    /// included. It cancels the shared token, which a poller or pump checks
    /// only between ticks, and aborts every task, which stops each one at its
    /// next await point. This mirrors the pyo3 shim's teardown. Under
    /// [`Teardown::Detach`] the set holds only the pollers and pumps, so this
    /// is the cancel and abort of those two that Mach ran before the driver
    /// backend.
    fn drop(&mut self) {
        self.poller_cancel.cancel();
        self.tasks.abort_all();
    }
}

/// How a store's teardown lets go of its connectors, fixed at bring-up from the
/// device backend the process selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Teardown {
    /// Teardown aborts every task that holds a connector clone, and the
    /// store's drop drops each connector before it returns. A connector holds
    /// the engine's arenas as driver buffers, and releasing one after the
    /// engine shuts down frees an arena and its device context on a runtime
    /// worker; on the driver backend, destroying a copy stream then aborts
    /// the process.
    Release,
    /// The teardown Mach had before connectors held driver buffers, which only
    /// tests still use. The store's drop cancels its token, teardown aborts
    /// only the heartbeat pollers and attach pumps, and each connector drops
    /// wherever its last task ends.
    Detach,
}

impl Teardown {
    /// The teardown for `selected`, which releases on every backend, a
    /// backend variable that names no backend included, because the engine
    /// hands every connector its arenas as driver buffers whatever copies
    /// them. The match names every backend so a new one has to choose its
    /// teardown.
    pub(crate) fn for_backend(selected: &dkv_device::Result<Backend>) -> Self {
        match selected {
            Ok(Backend::Driver | Backend::Cuda | Backend::Stub) | Err(_) => Self::Release,
        }
    }
}

/// Abort handles of the runtime tasks that hold connector clones with no owner
/// that joins them. Those are each connector's heartbeat poller and peer-attach
/// pump and, under [`Teardown::Release`] only, the lookups a round stopped
/// waiting for, the detached barrier drains, the metrics exporter and the
/// orphan drainer.
///
/// Under [`Teardown::Release`] every lookup and every detached drain takes this
/// set's lock on the step path, and only [`abort_all`](Self::abort_all) at
/// teardown contends for it. Under [`Teardown::Detach`] only bring-up and
/// teardown take it, to track and abort the pollers and pumps, so the CUDA
/// backend's lookup path takes no lock it did not take before the driver
/// backend.
///
/// Finished entries are pruned only when the set fills its allocation, so most
/// inserts scan nothing and a long-lived engine keeps at most about twice the
/// handles of the most tasks it ever ran at once.
#[derive(Debug)]
pub(crate) struct TrackedTasks {
    tasks: std::sync::Mutex<Option<Vec<AbortHandle>>>,
    teardown: Teardown,
}

impl Default for TrackedTasks {
    /// The set [`Teardown::Detach`] keeps.
    fn default() -> Self {
        Self::new(Teardown::Detach)
    }
}

impl TrackedTasks {
    /// An empty set that tracks what `teardown` aborts.
    pub(crate) fn new(teardown: Teardown) -> Self {
        Self {
            tasks: std::sync::Mutex::new(Some(Vec::new())),
            teardown,
        }
    }

    /// Keeps `task` for [`abort_all`](Self::abort_all), or aborts it at once
    /// when that already ran, so a task spawned during teardown cannot escape it.
    pub(crate) fn track(&self, task: AbortHandle) {
        let mut tasks = self.tasks.lock().unwrap_or_else(PoisonError::into_inner);

        match tasks.as_mut() {
            Some(running) => {
                // a full set prunes before it grows, so the scan runs once per
                // doubling and the set stays within twice its live tasks
                if running.len() == running.capacity() {
                    running.retain(|tracked| !tracked.is_finished());
                }

                running.push(task);
            }
            None => task.abort(),
        }
    }

    /// Tracks a task that holds connector clones and that nothing joins, under
    /// [`Teardown::Release`] only. Under [`Teardown::Detach`] it keeps nothing
    /// and takes no lock, so the task runs on past teardown as it did before
    /// the driver backend.
    pub(crate) fn track_detached<T>(&self, task: &JoinHandle<T>) {
        if self.teardown == Teardown::Release {
            self.track(task.abort_handle());
        }
    }

    /// Aborts every tracked task and every task tracked from now on.
    pub(crate) fn abort_all(&self) {
        let tasks = self
            .tasks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();

        for task in tasks.into_iter().flatten() {
            task.abort();
        }
    }
}

/// One entry of a group's batched lookup. Owned, because [`LoadRequest`]
/// borrows it and the lookup future has to outlive the round that built it.
#[derive(Debug, Clone)]
struct LookupEntry {
    /// The group's wire id.
    group: i32,
    /// The chain the entry asks for.
    hashes: Vec<u64>,
    /// Each hash's page index in the request's chain.
    positions: Option<Vec<usize>>,
    /// The hint of the request the entry belongs to.
    hint: Option<Arc<[u8]>>,
    /// The co-located run the request's tier lookup found from the entry's
    /// first hash, which its load's overlapped peer read starts past.
    colocated_run: Option<usize>,
}

/// One group's entries as the [`OwnedLoadRequest`]s the connector's unlocked
/// lease takes, carrying each entry's hint through to the lookup.
///
/// Split out from [`lookup_group`] so this is reachable without a live
/// connector: it is the only place in the tree that puts a hint on a load
/// request, so a test of the pairing alone would leave the delivery itself
/// unexercised.
fn load_requests(entries: &[LookupEntry]) -> Vec<OwnedLoadRequest> {
    entries
        .iter()
        .map(|entry| OwnedLoadRequest {
            group: entry.group,
            hashes: entry.hashes.clone(),
            positions: entry.positions.clone(),
            hint: entry.hint.as_deref().map(<[u8]>::to_vec),
            colocated_run: entry.colocated_run,
        })
        .collect()
}

/// Run one group's batched hinted lookup for a load. The connector lock is
/// held only to route the lookup and record its plan, never across the read,
/// so a tier lookup or a save on the same leaf does not wait behind the lease.
/// It counts none of the hints it cannot use: the tier lookup before the load
/// already counted the request's, and the load asks only the plan's pages, a
/// subset of those.
async fn lookup_group(
    conn: Arc<Mutex<Connector<RealRpc, DkvAgent>>>,
    health: Arc<AtomicBool>,
    attached_peers: Arc<AtomicUsize>,
    entries: Vec<LookupEntry>,
    cancel: CancellationToken,
    counters: Arc<RoundCounters>,
) -> Option<LoadPlan> {
    let _lease = probe::time(Probe::DkvLoadLease);
    // a degraded connector serves only a hint a peer can answer, as the locked
    // lookup's `lock_for_step` decides
    if !health.load(Ordering::Acquire) && !peers_serve_lookup(&entries, &attached_peers) {
        counters
            .step_lookup_degraded
            .fetch_add(1, Ordering::Relaxed);
        return None;
    }
    Some(prepare_load_unlocked_uncounted(&conn, &load_requests(&entries), &cancel).await)
}

/// Warns, once per connector, that group `group`'s lookups miss because the
/// co-located dKV predates presence. Every dKV Mach talks to answers presence,
/// so one that does not was rolled back or misdeployed.
fn report_no_presence(reported: &[Arc<AtomicBool>], labels: &[&'static str], group: usize) {
    let Some(reported) = reported.get(group) else {
        return;
    };
    if reported.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::warn!(
        group = labels.get(group).copied().unwrap_or("unknown"),
        "dKV tier lookups answered as misses: the co-located dKV predates presence, so every lookup misses until it is upgraded, counted in presence_unsupported. Logged once per connector."
    );
}

/// One group's ask in a presence round, with clones of what it runs on.
struct GroupAsk {
    slot: usize,
    group: usize,
    n: usize,
    conn: Arc<Mutex<Connector<RealRpc, DkvAgent>>>,
    health: Arc<AtomicBool>,
    attached_peers: Arc<AtomicUsize>,
    entries: Vec<LookupEntry>,
}

impl GroupAsk {
    /// The ask's group, first hash and first page, as [`ProbedRuns`] keys it.
    fn run_key(&self) -> Option<RunKey> {
        let entry = self.entries.first()?;
        Some((
            self.group,
            *entry.hashes.first()?,
            *entry.positions.as_ref()?.first()?,
        ))
    }
}

/// What one group's tier lookup found.
enum Residency {
    /// dKV's presence mask, and the co-located run apart from any peer tail.
    Present {
        mask: Vec<bool>,
        colocated_run: Option<usize>,
    },
    /// The co-located dKV predates presence.
    Unsupported,
    /// The co-located dKV never looked at the presence query.
    Unanswered,
    /// The co-located dKV shed the presence query, as it does under load.
    Shed,
}

/// How long a lookup pauses before asking again a presence query the
/// co-located dKV shed, to give the light lane's backlog time to move: a
/// hundredth of the default round budget.
const SHED_PRESENCE_RETRY_DELAY: Duration = Duration::from_millis(5);

/// Ask one group's presence query for its single entry: prepared under the
/// connector lock, taken as [`lookup_group`] takes it, and run without it.
/// The query counts the entry's hint, since no lease may follow it. With
/// `retry_shed`, a query the co-located dKV shed is asked once more, routed the
/// same way but uncounted, so its hint is counted once.
async fn resident_group(
    conn: Arc<Mutex<Connector<RealRpc, DkvAgent>>>,
    health: Arc<AtomicBool>,
    attached_peers: Arc<AtomicUsize>,
    entries: Vec<LookupEntry>,
    counters: Arc<RoundCounters>,
    retry_shed: bool,
) -> Option<Residency> {
    let entry = entries.first()?;
    let peers_serve = peers_serve_lookup(&entries, &attached_peers);
    let locking = probe::time(Probe::DkvLookupLock);
    let Some(mut guard) = lock_for_step(&conn, &health, peers_serve).await else {
        counters
            .step_lookup_degraded
            .fetch_add(1, Ordering::Relaxed);
        return None;
    };
    drop(locking);
    let _presence = probe::time(Probe::DkvLookupPresence);
    let mut probe = guard.prepare_presence_counted(
        &[entry.group],
        &entry.hashes,
        entry.positions.as_deref(),
        entry.hint.as_deref(),
    );
    drop(guard);
    let mut may_retry = retry_shed;
    loop {
        let outcome = probe.run().await;
        // skipped while the connector reads degraded: an owner failure would
        // only degrade it again, and the lease that follows memos a failed peer
        if outcome.needs_finish()
            && let Some(mut guard) = lock_for_step(&conn, &health, peers_serve).await
        {
            guard.finish_presence(&outcome);
        }
        // the co-located dKV not looking is dKV not answering, as a stalled
        // lease would be, while a peer that did not look leaves its entries to
        // the owner's answer, as the lease falls through to it
        if outcome.owner_unanswered() {
            return Some(Residency::Unanswered);
        }
        // a shed is dKV under load, so it misses without degrading the round
        if outcome.owner_shed() {
            if !may_retry {
                return Some(Residency::Shed);
            }
            may_retry = false;
            counters
                .presence_shed_retried
                .fetch_add(1, Ordering::Relaxed);
            tokio::time::sleep(SHED_PRESENCE_RETRY_DELAY).await;
            let Some(mut guard) = lock_for_step(&conn, &health, peers_serve).await else {
                return Some(Residency::Shed);
            };
            probe = guard.prepare_presence_retry(
                &[entry.group],
                &entry.hashes,
                entry.positions.as_deref(),
                entry.hint.as_deref(),
            );
            continue;
        }
        let colocated_run = outcome
            .colocated_runs()
            .and_then(|runs| runs.first().copied());
        return match outcome.into_lower_bound_masks() {
            Some(masks) => masks.into_iter().next().map(|mask| Residency::Present {
                mask,
                colocated_run,
            }),
            None => Some(Residency::Unsupported),
        };
    }
}

/// Pair a probe's per-request hash chains with those requests' page indices
/// and hints, in round order, as the [`LookupEntry`]s [`load_requests`]
/// borrows from.
///
/// The probe's entries ARE the round: entry `i` is request `i`'s chain, so the
/// hint is indexed positionally rather than through a `GroupEntry::request`
/// indirection the probe has no need for. A hint or position slice shorter
/// than the round leaves the tail without one rather than panicking.
fn probe_entries(
    gid: i32,
    hashes: &[Vec<u64>],
    positions: &[Vec<usize>],
    hints: &[Option<Arc<[u8]>>],
) -> Vec<LookupEntry> {
    hashes
        .iter()
        .enumerate()
        .map(|(i, h)| LookupEntry {
            group: gid,
            hashes: h.clone(),
            positions: positions.get(i).cloned(),
            hint: hints.get(i).cloned().flatten(),
            colocated_run: None,
        })
        .collect()
}

/// A block-op batch as the parallel arrays the connector's `offload` takes.
#[derive(Debug, Default, PartialEq, Eq)]
struct SplitOps {
    block_ids: Vec<u32>,
    hashes: Vec<u64>,
    placement_keys: Vec<u64>,
}

/// Split a block-op batch into the connector's parallel arrays.
fn split_ops(ops: &[DkvBlockOp]) -> SplitOps {
    let mut split = SplitOps {
        block_ids: Vec::with_capacity(ops.len()),
        hashes: Vec::with_capacity(ops.len()),
        placement_keys: Vec::with_capacity(ops.len()),
    };
    for op in ops {
        // dKV block ids are u32. A page_id that overflows can't be
        // transferred, and loads/offloads are best effort, so truncate the
        // batch here rather than panic. Truncating (not skipping) keeps the
        // emitted prefix contiguous with `ops`, so the caller commits only
        // the pages actually transferred and recomputes the rest.
        let Ok(block_id) = u32::try_from(op.page_id) else {
            tracing::warn!(
                page_id = op.page_id,
                "dKV block-op page_id exceeds u32; truncating batch"
            );
            break;
        };
        split.block_ids.push(block_id);
        split.hashes.push(op.block_key);
        split.placement_keys.push(op.placement_key);
    }
    split
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        },
        time::{Duration, Instant},
    };

    use dkv_device::Backend;
    use dkv_proto::{GroupId, GroupRecency};
    use tokio::sync::Mutex;

    use super::{
        BarrierPumps, ConnectorError, GroupConnectors, Handshake, LoadBreaker, Lookup, LookupEntry,
        PROBED_RUN_FRESH, PROBED_RUNS_KEPT, ProbedRuns, RoundProbe, SplitOps, Teardown,
        TrackedTasks, admit_and_probe, admit_and_probe_answering, connect_starting_each,
        group_label, group_recency, legacy_id_label, load_requests, peers_serve_lookup,
        probe_entries, probe_within, pump_detached, resolve_group_ids, split_ops,
    };
    use crate::DkvBlockOp;

    /// Names the lookup type for a round with nothing to look up.
    type NoLookups = Vec<std::future::Ready<u32>>;

    /// A round's hints as the manager resolves them, in round order.
    fn round_hints(hints: &[Option<&[u8]>]) -> Vec<Option<Arc<[u8]>>> {
        hints.iter().map(|h| h.map(Arc::from)).collect()
    }

    /// An unpositioned full-attention entry for `hashes`.
    fn entry(hashes: &[u64], hint: Option<&[u8]>) -> LookupEntry {
        LookupEntry {
            group: GroupId::FullAttention as i32,
            hashes: hashes.to_vec(),
            positions: None,
            hint: hint.map(Arc::from),
            colocated_run: None,
        }
    }

    /// A group that fails to connect must leave no poller or pump running for
    /// the groups before it: each would hold its connector, and that
    /// connector's dKV share, alive for an engine serving without dKV.
    /// An arena layout without the shared fabric is refused at boot, before
    /// any connector is built (`DkvAgent::Own` would register overlapping leaf
    /// units in agents of its own).
    #[tokio::test]
    async fn an_arena_layout_without_a_fabric_is_refused_before_any_connect() {
        use crate::{
            DkvArena, DkvBufferUnit, DkvControlPlane, DkvDeviceBuffers, DkvGroupBuffers,
            DkvShardBuffers,
        };

        let buffers = DkvDeviceBuffers {
            page_size: 16,
            groups: vec![DkvGroupBuffers {
                total_num_pages: 4,
                shards: vec![DkvShardBuffers {
                    device_id: 0,
                    units: vec![DkvBufferUnit {
                        ptr: 0x1000,
                        len: 4096,
                    }],
                }],
            }],
            arenas: vec![DkvArena {
                device_id: 0,
                ptr: 0x1000,
                len: 8192,
                single_allocation: true,
                memory: None,
            }],
        };
        let cp = DkvControlPlane::default();
        let Err(err) =
            GroupConnectors::bring_up(&buffers, &cp, None, Teardown::Detach, &mut Handshake::Wait)
                .await
        else {
            panic!("an arena layout must not bring up without a fabric");
        };
        assert!(err.to_string().contains("shared NIXL fabric"), "{err}");
    }

    /// A bring-up is `Send`, so a caller may run it on a spawned task.
    #[test]
    fn a_group_bring_up_can_be_spawned() {
        fn send<T: Send>(_: &T) {}
        let buffers = crate::DkvDeviceBuffers::default();
        let cp = crate::DkvControlPlane::default();
        let mut handshake = Handshake::Defer;

        let bring_up =
            GroupConnectors::bring_up(&buffers, &cp, None, Teardown::Detach, &mut handshake);

        send(&bring_up);
    }

    /// A group that fails to connect stops the work of every group started
    /// before it, newest first, and starts nothing after it.
    #[tokio::test]
    async fn a_group_that_fails_to_connect_stops_every_group_before_it() {
        let started = std::cell::RefCell::new(Vec::new());
        let mut stopped = Vec::new();
        let mut connected = Vec::new();
        let result = connect_starting_each(
            4,
            &mut connected,
            |group_index, mut connected: Vec<usize>| async move {
                if group_index == 2 {
                    Err(ConnectorError::Config("group 2 refused".to_owned()))
                } else {
                    connected.push(group_index);
                    Ok((group_index, connected))
                }
            },
            |&group_index: &usize| {
                started.borrow_mut().push(group_index);
                group_index
            },
            |group_index| stopped.push(group_index),
        )
        .await;

        assert!(result.is_err());
        assert_eq!(*started.borrow(), [0, 1]);
        assert_eq!(stopped, [1, 0]);
        assert_eq!(connected, [0, 1], "what the connected groups left stands");
    }

    /// Each group starts as soon as it connects, before the next group
    /// connects, so its poller can release a dead slab a later group's
    /// admission waits on.
    #[tokio::test]
    async fn each_group_starts_before_the_next_connects() {
        let started = std::cell::RefCell::new(Vec::new());
        let connected = connect_starting_each(
            3,
            &mut (),
            |group_index, ()| {
                let started_before = started.borrow().clone();
                async move {
                    assert_eq!(
                        started_before,
                        (0..group_index).collect::<Vec<_>>(),
                        "group {group_index} connected before the groups ahead of it started"
                    );
                    Ok((group_index, ()))
                }
            },
            |&group_index: &usize| started.borrow_mut().push(group_index),
            |()| {},
        )
        .await
        .expect("every group connects");

        let connectors: Vec<usize> = connected.iter().map(|&(group, ())| group).collect();
        assert_eq!(connectors, [0, 1, 2]);
        assert_eq!(*started.borrow(), [0, 1, 2]);
    }

    /// Teardown aborts a lookup the round stopped waiting for instead of
    /// waiting out its RPC, and the abort gives back the clone it holds.
    #[tokio::test]
    async fn aborting_the_tracked_tasks_drops_a_late_lookup_and_its_clone() {
        let tasks = TrackedTasks::new(Teardown::Release);
        let held = Arc::new(());
        let held_by_lookup = Arc::clone(&held);
        let plan = probe_within(Duration::from_millis(10), &tasks, async move {
            std::future::pending::<()>().await;
            drop(held_by_lookup);
            7_u32
        })
        .await;
        assert!(matches!(plan, Lookup::Overdue));

        tasks.abort_all();

        let given_back = tokio::time::timeout(Duration::from_secs(5), async {
            while Arc::strong_count(&held) > 1 {
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert!(
            given_back.is_ok(),
            "the aborted lookup must give its clone back"
        );
    }

    /// Teardown must stop the peer-attach pumps as well as the heartbeat
    /// pollers on every backend. Each pump holds an `Arc` of its connector and
    /// takes that connector's lock every tick, so one left running after the
    /// engine drops its connectors keeps them alive and keeps locking them. The
    /// set here is the detached one CUDA gets, and the tasks never check the
    /// pollers' token, so only the drop's abort can stop them.
    #[tokio::test]
    async fn dropping_a_detached_set_stops_every_poller_and_pump() {
        let groups = GroupConnectors::empty();
        let poller = tokio::spawn(std::future::pending::<()>());
        let pump = tokio::spawn(std::future::pending::<()>());
        let poller_watch = poller.abort_handle();
        let pump_watch = pump.abort_handle();
        groups.tasks.track(poller.abort_handle());
        groups.tasks.track(pump.abort_handle());

        drop(groups);

        let stopped = tokio::time::timeout(Duration::from_secs(5), async {
            while !(poller_watch.is_finished() && pump_watch.is_finished()) {
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert!(
            stopped.is_ok(),
            "poller stopped: {}, pump stopped: {}",
            poller_watch.is_finished(),
            pump_watch.is_finished()
        );
    }

    /// A task tracked after teardown aborted the rest is aborted at once, so a
    /// drain queued while teardown runs cannot outlive it.
    #[tokio::test]
    async fn a_task_tracked_after_the_abort_is_aborted_at_once() {
        let tasks = TrackedTasks::default();
        tasks.abort_all();

        let late = tokio::spawn(std::future::pending::<()>());
        tasks.track(late.abort_handle());

        let ended = tokio::time::timeout(Duration::from_secs(5), late)
            .await
            .expect("the late task must not keep running");
        assert!(ended.unwrap_err().is_cancelled());
    }

    /// Tracking prunes the tasks that finished once the set fills, so a
    /// long-lived engine that runs one task at a time holds a handful of
    /// handles however many it has tracked, and never drops a running one.
    #[tokio::test]
    async fn tracking_prunes_the_tasks_that_finished() {
        let tasks = TrackedTasks::default();
        let running = tokio::spawn(std::future::pending::<()>());
        tasks.track(running.abort_handle());

        for _ in 0..1000 {
            let done = tokio::spawn(async {});
            tasks.track(done.abort_handle());
            done.await.unwrap();
        }

        let held = tasks.tasks.lock().unwrap().as_ref().unwrap().clone();
        assert!(held.len() <= 8, "the set kept {} handles", held.len());
        assert!(held.iter().any(|tracked| !tracked.is_finished()));
        running.abort();
    }

    /// Every backend releases its connectors at teardown, CUDA, the stub and
    /// a misnamed backend included, because each connector holds the engine's
    /// arenas as driver buffers whatever backend copies through them.
    #[test]
    fn every_backend_releases_at_teardown() {
        for selected in [
            Ok(Backend::Driver),
            Ok(Backend::Cuda),
            Ok(Backend::Stub),
            Err(dkv_device::DeviceError::Setup(
                "names no device backend".to_owned(),
            )),
        ] {
            assert_eq!(
                Teardown::for_backend(&selected),
                Teardown::Release,
                "{selected:?}"
            );
        }
    }

    /// A detached set tracks only what it is handed directly, the pollers and
    /// pumps, so aborting it leaves a late lookup running with its clone, as
    /// teardown did before the driver backend.
    #[tokio::test]
    async fn a_detached_set_leaves_a_late_lookup_running() {
        let tasks = TrackedTasks::new(Teardown::Detach);
        let held = Arc::new(());
        let held_by_lookup = Arc::clone(&held);
        let plan = probe_within(Duration::from_millis(10), &tasks, async move {
            std::future::pending::<()>().await;
            drop(held_by_lookup);
            7_u32
        })
        .await;
        assert!(matches!(plan, Lookup::Overdue));

        tasks.abort_all();
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(
            Arc::strong_count(&held),
            2,
            "a detached teardown must not abort the late lookup"
        );
    }

    /// The hint reaches the `LoadRequest` the connector is handed. This is the
    /// only place in the tree that attaches a hint to one, and it is one step
    /// past the pairing that `a_lookup_entry_carries_the_hint_of_the_request_it_came_from`
    /// covers, so without this a lookup could be built with every hint dropped
    /// and the pairing tests would still pass.
    #[test]
    fn a_lookup_request_reaches_the_connector_carrying_its_hint() {
        let full = GroupId::FullAttention as i32;
        let entries = vec![entry(&[100, 101], Some(b"hint-a")), entry(&[200], None)];

        let reqs = load_requests(&entries);

        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].group, full);
        assert_eq!(reqs[0].hashes, [100, 101]);
        assert_eq!(
            reqs[0].hint.as_deref(),
            Some(b"hint-a".as_slice()),
            "a hinted entry must reach the connector hinted"
        );
        assert_eq!(reqs[1].hashes, [200]);
        assert!(
            reqs[1].hint.is_none(),
            "an unhinted entry must not borrow a neighbour's hint"
        );
    }

    /// A recorded run serves a load that starts where its lookup did, cut to
    /// the load's length, and nothing else: not another page or group, and
    /// not once it is older than a prefetched answer engine-kv plans from.
    #[test]
    fn a_probed_run_serves_only_a_load_starting_where_its_lookup_did() {
        let runs = ProbedRuns::default();
        let at = Instant::now();
        runs.record((0, 2, 0), 3, at);

        assert_eq!(runs.run((0, 2, 0), 4, at), Some(3));
        assert_eq!(runs.run((0, 2, 0), 2, at), Some(2), "cut to the load");
        assert_eq!(runs.run((0, 2, 1), 4, at), None, "another page");
        assert_eq!(runs.run((1, 2, 0), 4, at), None, "another group");
        assert_eq!(
            runs.run((0, 2, 0), 4, at + PROBED_RUN_FRESH),
            None,
            "too old"
        );
    }

    /// The record keeps the latest runs, and a key recorded again keeps its
    /// later run when its first record ages out of the bound.
    #[test]
    fn the_probed_runs_keep_only_the_latest() {
        let runs = ProbedRuns::default();
        let at = Instant::now();
        runs.record((0, 0, 0), 1, at);
        runs.record((0, 1, 0), 1, at);
        runs.record((0, 1, 0), 2, at + Duration::from_millis(1));
        for page in 1..PROBED_RUNS_KEPT {
            runs.record((0, 9, page), 1, at);
        }

        assert_eq!(runs.run((0, 0, 0), 4, at), None, "the oldest is gone");
        assert_eq!(runs.run((0, 1, 0), 4, at), Some(2));
        assert_eq!(runs.run((0, 9, PROBED_RUNS_KEPT - 1), 4, at), Some(1));
    }

    /// Each entry's co-located run reaches its `LoadRequest`, so the lease
    /// starts its overlapped peer read past it.
    #[test]
    fn a_load_request_carries_its_entries_co_located_run() {
        let mut probed = entry(&[100, 101], Some(b"hint"));
        probed.colocated_run = Some(2);
        let entries = vec![probed, entry(&[200], Some(b"hint"))];

        let reqs = load_requests(&entries);

        assert_eq!(reqs[0].colocated_run, Some(2));
        assert_eq!(reqs[1].colocated_run, None);
    }

    /// A degraded lookup takes the lock only when a hint could route it to an
    /// attached peer. Without a hint, or with no peer attached, it declines as
    /// it always did.
    #[test]
    fn only_a_hinted_lookup_with_a_peer_attached_is_peer_served() {
        let hinted = vec![entry(&[100], Some(b"hint"))];
        let empty_hint = vec![entry(&[100], Some(b""))];
        let unhinted = vec![entry(&[100], None)];
        let attached = AtomicUsize::new(1);
        let none_attached = AtomicUsize::new(0);

        assert!(peers_serve_lookup(&hinted, &attached));
        assert!(!peers_serve_lookup(&hinted, &none_attached));
        assert!(!peers_serve_lookup(&empty_hint, &attached));
        assert!(!peers_serve_lookup(&unhinted, &attached));
    }

    /// Each entry's page indices reach the `LoadRequest` beside its hashes, so
    /// the connector can tell a hint that cannot serve a gapped or trimmed
    /// chain from one describing another chain.
    #[test]
    fn a_lookup_request_reaches_the_connector_carrying_its_positions() {
        let full = GroupId::FullAttention as i32;
        let hashes = vec![vec![100_u64, 101], vec![200_u64]];
        let hints = round_hints(&[Some(b"hint-0"), Some(b"hint-1")]);

        let entries = probe_entries(full, &hashes, &[vec![3, 5]], &hints);
        let reqs = load_requests(&entries);

        assert_eq!(reqs[0].positions.as_deref(), Some([3, 5].as_slice()));
        assert!(
            reqs[1].positions.is_none(),
            "an entry past the position slice has none rather than a neighbour's"
        );
    }

    /// The read-only probe must ask the store the same question an admitted
    /// round would, hint included. It is a lookup against the SAME keyspace,
    /// so on a node that holds none of the prefix locally an unhinted probe
    /// can only ever answer short -- and a short answer is what makes the
    /// engine decline the deepened restore the hint exists to enable
    /// (`engine-kv`'s `try_prepare_deepen`). Dropping the hint here is
    /// therefore not a lost optimisation but a self-fulfilling miss.
    #[test]
    fn a_probe_entry_carries_the_hint_of_the_request_it_came_from() {
        let full = GroupId::FullAttention as i32;
        let hashes = vec![vec![100_u64, 101], vec![200_u64]];
        let hints = round_hints(&[Some(b"hint-0"), Some(b"hint-1")]);

        let out = probe_entries(full, &hashes, &[], &hints);

        assert_eq!(out.len(), 2);
        assert_eq!(out[0].group, full);
        assert_eq!(out[0].hashes, vec![100, 101]);
        assert_eq!(
            out[0].hint.as_deref(),
            Some(b"hint-0".as_slice()),
            "an unhinted probe sees only the local store, so it answers short \
             on the very node the hint exists to route away from"
        );
        assert_eq!(out[1].hashes, vec![200]);
        assert_eq!(
            out[1].hint.as_deref(),
            Some(b"hint-1".as_slice()),
            "a probe entry's hint follows its own round position"
        );
    }

    /// A probe round mixes hinted and unhinted requests just as a real one
    /// does, and an unhinted one must arrive as no hint rather than shifting
    /// its neighbours' along.
    #[test]
    fn an_unhinted_request_leaves_its_probe_entry_unhinted() {
        let hashes = vec![vec![100_u64], vec![200_u64], vec![300_u64]];
        let hints = round_hints(&[None, Some(b"hint-1"), None]);

        let out = probe_entries(GroupId::SlidingWindow as i32, &hashes, &[], &hints);

        assert!(out[0].hint.is_none());
        assert_eq!(out[1].hint.as_deref(), Some(b"hint-1".as_slice()));
        assert!(
            out[2].hint.is_none(),
            "an unhinted tail must not inherit the hint before it"
        );
    }

    /// One step past the pairing: the hint has to survive onto the
    /// `LoadRequest` the connector is actually handed. The probe shares
    /// `load_requests` with the real round, so this pins the whole delivery
    /// rather than just the pairing -- the same reason
    /// `a_lookup_request_reaches_the_connector_carrying_its_hint` exists.
    #[test]
    fn a_probe_reaches_the_connector_carrying_its_hint() {
        let full = GroupId::FullAttention as i32;
        let hashes = vec![vec![100_u64]];
        let hints = round_hints(&[Some(b"hint-0")]);

        let entries = probe_entries(full, &hashes, &[], &hints);
        let reqs = load_requests(&entries);

        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0].hint.as_deref(),
            Some(b"hint-0".as_slice()),
            "the probe must reach the store hinted, or it is asking a \
             different question than the round it gates"
        );
    }

    /// A shorter hint slice than the round leaves the tail unhinted instead of
    /// panicking, so a release build degrades to today's behaviour rather than
    /// taking the engine down. The `debug_assert` in `probe_group_round` is
    /// what catches the misalignment where it can be fixed.
    #[test]
    fn a_probe_entry_past_the_hint_slice_is_unhinted() {
        let hashes = vec![vec![100_u64], vec![200_u64]];

        let out = probe_entries(
            GroupId::FullAttention as i32,
            &hashes,
            &[],
            &round_hints(&[Some(b"hint-0")]),
        );

        assert_eq!(out[0].hint.as_deref(), Some(b"hint-0".as_slice()));
        assert!(out[1].hint.is_none());
    }

    /// A lookup that answers inside the budget is handed straight back.
    #[tokio::test(start_paused = true)]
    async fn probe_within_returns_a_prompt_answer() {
        let plan = probe_within(
            Duration::from_millis(150),
            &TrackedTasks::default(),
            async { 7_u32 },
        )
        .await;
        assert!(matches!(plan, Lookup::Answered(7)));
    }

    /// The round gives up on the WAIT, not on the lookup (see [`probe_within`]).
    #[tokio::test(start_paused = true)]
    async fn probe_within_detaches_a_late_lookup_instead_of_cancelling_it() {
        let ran = Arc::new(AtomicU64::new(0));
        let finished = Arc::clone(&ran);

        let plan = probe_within(
            Duration::from_millis(150),
            &TrackedTasks::default(),
            async move {
                tokio::time::sleep(Duration::from_secs(1)).await;
                finished.fetch_add(1, Ordering::SeqCst);
                7_u32
            },
        )
        .await;

        assert!(
            matches!(plan, Lookup::Overdue),
            "the round must not wait the full lookup out"
        );
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert_eq!(
            ran.load(Ordering::SeqCst),
            1,
            "the lookup ran to completion"
        );
    }

    /// [`admit_and_probe`] over an already-assembled lookup set; the deferred
    /// assembly has its own test.
    async fn probe_all<P, R>(
        breaker: &mut LoadBreaker,
        requests: usize,
        lookups: Vec<R>,
    ) -> RoundProbe<P>
    where
        P: Send + 'static,
        R: Future<Output = P> + Send + 'static,
    {
        admit_and_probe(
            breaker,
            &TrackedTasks::default(),
            requests,
            lookups.len(),
            || lookups,
        )
        .await
    }

    #[tokio::test(start_paused = true)]
    async fn an_older_round_cannot_close_a_newer_breaker_trip() {
        let breaker = Arc::new(std::sync::Mutex::new(LoadBreaker::new(
            crate::DkvLoadGuard::default(),
        )));
        let started = Arc::new(tokio::sync::Notify::new());
        let finish = Arc::new(tokio::sync::Notify::new());
        let round = {
            let breaker = Arc::clone(&breaker);
            let started = Arc::clone(&started);
            let finish = Arc::clone(&finish);
            tokio::spawn(async move {
                admit_and_probe(&*breaker, &TrackedTasks::default(), 1, 1, || {
                    vec![async move {
                        started.notify_one();
                        finish.notified().await;
                        true
                    }]
                })
                .await
            })
        };
        started.notified().await;
        for _ in 0..3 {
            assert!(matches!(
                admit_and_probe_answering(
                    &*breaker,
                    &TrackedTasks::default(),
                    1,
                    1,
                    || vec![std::future::ready(false)],
                    |answered| !answered,
                )
                .await,
                RoundProbe::Silent(_)
            ));
        }
        assert!(breaker.lock().unwrap().is_open());
        finish.notify_one();
        assert!(matches!(round.await.unwrap(), RoundProbe::Answered(_)));
        assert!(breaker.lock().unwrap().is_open());
        assert!(matches!(
            admit_and_probe(&*breaker, &TrackedTasks::default(), 1, 1, || {
                vec![std::future::ready(true)]
            })
            .await,
            RoundProbe::Skipped
        ));
        assert_eq!(
            breaker
                .lock()
                .unwrap()
                .counters()
                .closes
                .load(Ordering::Relaxed),
            0
        );

        tokio::time::advance(Duration::from_secs(10)).await;
        let recovery = {
            let breaker = Arc::clone(&breaker);
            let started = Arc::clone(&started);
            let finish = Arc::clone(&finish);
            tokio::spawn(async move {
                admit_and_probe(&*breaker, &TrackedTasks::default(), 1, 1, || {
                    vec![async move {
                        started.notify_one();
                        finish.notified().await;
                        true
                    }]
                })
                .await
            })
        };
        started.notified().await;
        assert!(matches!(
            admit_and_probe(&*breaker, &TrackedTasks::default(), 1, 1, || {
                vec![std::future::ready(true)]
            })
            .await,
            RoundProbe::Skipped
        ));
        finish.notify_one();
        assert!(matches!(recovery.await.unwrap(), RoundProbe::Answered(_)));
        let breaker = breaker.lock().unwrap();
        assert!(!breaker.is_open());
        assert_eq!(breaker.counters().probes.load(Ordering::Relaxed), 1);
        assert_eq!(breaker.counters().closes.load(Ordering::Relaxed), 1);
    }

    /// A lookup task that dies without a plan is a mach bug, not a dKV stall, so
    /// a panic loop must not read on the dashboard as an outage.
    #[tokio::test]
    async fn a_panicking_lookup_is_counted_apart_from_a_timeout() {
        let mut breaker = LoadBreaker::new(crate::DkvLoadGuard::default());
        let probe: RoundProbe<u32> =
            probe_all(&mut breaker, 1, vec![async { panic!("lookup blew up") }]).await;
        let RoundProbe::Silent(answers) = probe else {
            panic!("a lost lookup leaves the round with no knowable joint");
        };
        assert_eq!(answers, vec![None], "a lost lookup still zeroes the round");
        let counters = breaker.counters();
        assert_eq!(counters.lookups_lost.load(Ordering::SeqCst), 1);
        assert_eq!(counters.load_timed_out.load(Ordering::SeqCst), 0);
    }

    /// An open breaker must not reach the connector at all, and charges the skip
    /// in REQUESTS -- the round's own size, not its lookup count.
    #[tokio::test(start_paused = true)]
    async fn an_open_breaker_skips_the_round_without_calling_dkv() {
        let mut breaker = LoadBreaker::new(crate::DkvLoadGuard::default());
        let calls = Arc::new(AtomicU64::new(0));

        // Trip it: three rounds whose only lookup never answers in time.
        for _ in 0..3 {
            let called = Arc::clone(&calls);
            let RoundProbe::Silent(answers) =
                probe_all(&mut breaker, 2, vec![hung_lookup(called)]).await
            else {
                panic!("still admitted while closed");
            };
            assert_eq!(answers, vec![None]);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        let called = Arc::clone(&calls);
        assert!(
            matches!(
                probe_all(&mut breaker, 2, vec![hung_lookup(called)]).await,
                RoundProbe::<u32>::Skipped
            ),
            "an open breaker skips the whole round"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "the skipped round's lookup must never be polled"
        );

        let counters = breaker.counters();
        assert_eq!(counters.load_timed_out.load(Ordering::SeqCst), 3);
        assert_eq!(counters.trips.load(Ordering::SeqCst), 1);
        assert_eq!(
            counters.skipped_requests.load(Ordering::SeqCst),
            2,
            "the skip cost this round's two requests, not its one lookup"
        );
        assert_eq!(
            counters.load_round_max_ms.load(Ordering::SeqCst),
            0,
            "a degraded round waited the budget out, so timing it says nothing"
        );
    }

    /// Assembling a round's lookups copies every sequence's block hashes, so a
    /// round that never reaches the wire must not pay for it.
    #[tokio::test(start_paused = true)]
    async fn a_round_that_never_reaches_dkv_never_assembles_its_lookups() {
        let mut breaker = LoadBreaker::new(crate::DkvLoadGuard::default());
        for _ in 0..3 {
            let _ = probe_all(
                &mut breaker,
                1,
                vec![hung_lookup(Arc::new(AtomicU64::new(0)))],
            )
            .await;
        }
        assert!(breaker.is_open());

        let built = Arc::new(AtomicU64::new(0));
        let assemble = || {
            built.fetch_add(1, Ordering::SeqCst);
            vec![std::future::ready(7_u32)]
        };
        assert!(matches!(
            admit_and_probe(&mut breaker, &TrackedTasks::default(), 1, 1, assemble).await,
            RoundProbe::<u32>::Skipped
        ));
        assert_eq!(
            built.load(Ordering::SeqCst),
            0,
            "skipped rounds build nothing"
        );

        let assemble = || {
            built.fetch_add(1, Ordering::SeqCst);
            NoLookups::new()
        };
        assert!(matches!(
            admit_and_probe(&mut breaker, &TrackedTasks::default(), 1, 0, assemble).await,
            RoundProbe::<u32>::Answered(plans) if plans.is_empty()
        ));
        assert_eq!(
            built.load(Ordering::SeqCst),
            0,
            "empty rounds build nothing"
        );
    }

    /// One silent group makes the WHOLE round a miss, and the group that did
    /// answer hands its plan back so the caller can release its lease.
    #[tokio::test(start_paused = true)]
    async fn one_silent_group_zeroes_the_round_and_returns_the_other_plan() {
        let mut breaker = LoadBreaker::new(crate::DkvLoadGuard::default());
        let probe = probe_all(
            &mut breaker,
            2,
            vec![
                Box::pin(async { 5_u32 }) as std::pin::Pin<Box<dyn Future<Output = u32> + Send>>,
                Box::pin(hung_lookup(Arc::new(AtomicU64::new(0)))),
            ],
        )
        .await;
        let RoundProbe::Silent(answers) = probe else {
            panic!("a silent group leaves the round with no knowable joint");
        };
        assert_eq!(
            answers,
            vec![Some(5), None],
            "the answered plan comes back positionally so its lease can be released"
        );
    }

    /// After the cooldown one round probes; a healthy answer closes the breaker
    /// and dKV is used again with no restart.
    #[tokio::test(start_paused = true)]
    async fn a_successful_probe_closes_the_breaker() {
        let mut breaker = LoadBreaker::new(crate::DkvLoadGuard {
            timeout: Duration::from_millis(10),
            cooldown: Duration::from_millis(50),
            ..crate::DkvLoadGuard::default()
        });
        for _ in 0..3 {
            let _ = probe_all(
                &mut breaker,
                1,
                vec![hung_lookup(Arc::new(AtomicU64::new(0)))],
            )
            .await;
        }
        assert!(breaker.is_open());

        tokio::time::sleep(Duration::from_millis(60)).await;
        let calls = Arc::new(AtomicU64::new(0));
        let called = Arc::clone(&calls);
        let RoundProbe::Answered(plans) = probe_all(
            &mut breaker,
            1,
            vec![async move {
                called.fetch_add(1, Ordering::SeqCst);
                // Paused time, so this is the round's whole measured cost.
                tokio::time::sleep(Duration::from_millis(4)).await;
                9_u32
            }],
        )
        .await
        else {
            panic!("the cooldown expired, so this round probes");
        };
        assert_eq!(plans, vec![9]);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(!breaker.is_open(), "a healthy probe closes the breaker");

        let counters = breaker.counters();
        assert_eq!(counters.probes.load(Ordering::SeqCst), 1);
        assert_eq!(counters.closes.load(Ordering::SeqCst), 1);
        assert_eq!(
            counters.load_round_max_ms.load(Ordering::SeqCst),
            4,
            "the answered round is timed; the three 10 ms degraded ones are not"
        );
    }

    /// A round with no lookups is no evidence: it must not close an open breaker,
    /// spend the window's one probe, or charge itself to the blast radius.
    #[tokio::test(start_paused = true)]
    async fn an_empty_round_is_not_evidence() {
        let mut breaker = LoadBreaker::new(crate::DkvLoadGuard {
            timeout: Duration::from_millis(10),
            cooldown: Duration::from_millis(50),
            ..crate::DkvLoadGuard::default()
        });
        for _ in 0..3 {
            let _ = probe_all(
                &mut breaker,
                1,
                vec![hung_lookup(Arc::new(AtomicU64::new(0)))],
            )
            .await;
        }
        tokio::time::sleep(Duration::from_millis(60)).await;

        let empty = probe_all(&mut breaker, 4, NoLookups::new()).await;
        assert!(matches!(&empty, RoundProbe::Answered(plans) if plans.is_empty()));
        assert!(breaker.is_open(), "an empty round cannot close the breaker");

        let calls = Arc::new(AtomicU64::new(0));
        let called = Arc::clone(&calls);
        let _ = probe_all(
            &mut breaker,
            1,
            vec![async move {
                called.fetch_add(1, Ordering::SeqCst);
                9_u32
            }],
        )
        .await;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "the probe the window grants was still unspent"
        );
        let counters = breaker.counters();
        assert_eq!(counters.probes.load(Ordering::SeqCst), 1);
        assert_eq!(
            counters.skipped_requests.load(Ordering::SeqCst),
            0,
            "an empty round is not blast radius"
        );
    }

    /// A barrier pump that just counts, standing in for `poll_transfers` +
    /// `wait_for_*` on a live connector.
    fn counting_pump() -> for<'a> fn(&'a mut u32) -> futures::future::BoxFuture<'a, ()> {
        |pumps| {
            Box::pin(async move {
                *pumps += 1;
            })
        }
    }

    /// A barrier pump that panics, standing in for a data-plane panic inside
    /// `poll_transfers`.
    fn panicking_pump() -> for<'a> fn(&'a mut u32) -> futures::future::BoxFuture<'a, ()> {
        |_| Box::pin(async { panic!("pump blew up") })
    }

    /// Runs the detached drainer to completion, failing rather than hanging if
    /// it never took the slot.
    async fn settle(draining: &Arc<AtomicBool>) {
        for _ in 0..16 {
            if !draining.load(Ordering::SeqCst) {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("the detached drainer never ran");
    }

    /// A contended connector costs the step nothing and leaves exactly ONE
    /// drainer outstanding, however many steps pass.
    #[tokio::test]
    async fn a_contended_connector_is_pumped_off_the_step() {
        let conn = Arc::new(Mutex::new(0u32));
        let draining = Arc::new(AtomicBool::new(false));

        let held = conn.clone().lock_owned().await;
        for _ in 0..3 {
            pump_detached(&conn, &draining, &TrackedTasks::default(), counting_pump());
        }
        assert!(
            draining.load(Ordering::SeqCst),
            "a drainer is waiting the lock out"
        );
        assert_eq!(*held, 0, "nothing was pumped while the mutex was held");

        drop(held);
        settle(&draining).await;
        assert_eq!(
            *conn.lock().await,
            1,
            "the deferred pump ran exactly once, not once per contended step"
        );
    }

    /// Teardown aborts a barrier drain still queued on a busy connector lock,
    /// so the drain gives back its connector clone and its drainer slot while
    /// the lock stays held.
    #[tokio::test]
    async fn aborting_the_tracked_tasks_drops_a_drain_queued_on_the_lock() {
        let conn = Arc::new(Mutex::new(0u32));
        let draining = Arc::new(AtomicBool::new(false));
        let tasks = TrackedTasks::new(Teardown::Release);
        let held = conn.lock().await;

        pump_detached(&conn, &draining, &tasks, counting_pump());
        tokio::task::yield_now().await;
        assert_eq!(Arc::strong_count(&conn), 2, "the drain holds a clone");

        tasks.abort_all();

        let given_back = tokio::time::timeout(Duration::from_secs(5), async {
            while Arc::strong_count(&conn) > 1 {
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert!(
            given_back.is_ok(),
            "the aborted drain must give its clone back while the lock is held"
        );
        assert!(!draining.load(Ordering::SeqCst), "the drainer slot is free");
        assert_eq!(*held, 0, "the aborted drain never pumped");
    }

    /// A FREE connector is pumped off the step too: winning the mutex is no
    /// safer than waiting for it (see [`pump_detached`]).
    #[tokio::test]
    async fn a_free_connector_is_pumped_off_the_step_too() {
        let conn = Arc::new(Mutex::new(0u32));
        let draining = Arc::new(AtomicBool::new(false));

        pump_detached(&conn, &draining, &TrackedTasks::default(), counting_pump());
        assert_eq!(
            *conn.try_lock().expect("the step took no connector lock"),
            0,
            "the step spawned the drain instead of running it"
        );

        settle(&draining).await;
        assert_eq!(*conn.lock().await, 1);
    }

    /// A panicking pump must not latch the connector's drainer slot: the flag is
    /// the only gate on the next drain of its orphan queue.
    #[tokio::test]
    async fn a_panicking_pump_frees_the_drainer_slot() {
        let conn = Arc::new(Mutex::new(0u32));
        let draining = Arc::new(AtomicBool::new(false));

        pump_detached(&conn, &draining, &TrackedTasks::default(), panicking_pump());
        settle(&draining).await;

        pump_detached(&conn, &draining, &TrackedTasks::default(), counting_pump());
        settle(&draining).await;
        assert_eq!(
            *conn.lock().await,
            1,
            "the next step's drain still runs after a pump panics"
        );
    }

    /// The drainer's tick reaches every connector, and shares the step's drainer
    /// slots: a tick that lands while a step's drain is outstanding queues no
    /// second one. Built through `new`, the one place that pairing is made.
    #[tokio::test]
    async fn the_tick_pumps_every_connector_and_shares_the_step_slots() {
        let conns = [Arc::new(Mutex::new(0u32)), Arc::new(Mutex::new(0u32))];
        let slots = [
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        ];
        let pumps = BarrierPumps::new(&conns, &slots, &Arc::default(), counting_pump());
        assert_eq!(
            pumps.targets.len(),
            slots.len(),
            "every connector is a target"
        );
        for ((_, slot), step_slot) in pumps.targets.iter().zip(&slots) {
            assert!(
                Arc::ptr_eq(slot, step_slot),
                "the tick shares the step's slot, so it cannot queue a second drainer"
            );
        }

        let held = conns[0].clone().lock_owned().await;
        pumps.drive();
        pump_detached(
            &conns[0],
            &slots[0],
            &TrackedTasks::default(),
            counting_pump(),
        );
        pumps.drive();
        drop(held);
        for slot in &slots {
            settle(slot).await;
        }

        assert_eq!(*conns[0].lock().await, 1, "one drainer per connector");
        assert_eq!(*conns[1].lock().await, 1, "every connector was pumped");
    }

    /// A lookup that outlives any budget a test sets, counting the round that
    /// polled it. A long sleep, not `pending`, so a broken deadline fails fast.
    async fn hung_lookup(calls: Arc<AtomicU64>) -> u32 {
        calls.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_secs(5)).await;
        0
    }

    #[test]
    fn split_ops_produces_parallel_arrays() {
        let ops = [
            DkvBlockOp {
                page_id: 5,
                block_key: 0xaaaa,
                placement_key: 1,
            },
            DkvBlockOp {
                page_id: 9,
                block_key: 0xbbbb,
                placement_key: 2,
            },
        ];
        assert_eq!(
            split_ops(&ops),
            SplitOps {
                block_ids: vec![5, 9],
                hashes: vec![0xaaaa, 0xbbbb],
                placement_keys: vec![1, 2],
            }
        );
    }

    #[test]
    fn split_ops_empty() {
        assert_eq!(split_ops(&[]), SplitOps::default());
    }

    /// `BlockKey` carries the id, not the group index, so a repeated id would
    /// let two classes dedup against each other.
    #[test]
    fn duplicate_group_ids_are_rejected() {
        let windowed = GroupId::SlidingWindow as i32;

        let err = resolve_group_ids(&[windowed, windowed], 2).unwrap_err();
        assert!(
            matches!(&err, ConnectorError::Config(msg) if msg.contains("repeats")),
            "{err:?}"
        );
        assert_eq!(
            resolve_group_ids(&[GroupId::FullAttention as i32, windowed], 2).unwrap(),
            vec![GroupId::FullAttention as i32, GroupId::SlidingWindow as i32],
        );
        // Duplicate kinds on unique ids (two sliding windows) are allowed.
        assert_eq!(
            resolve_group_ids(&[1, 2, 3, 4], 4).unwrap(),
            vec![1, 2, 3, 4],
        );
        assert!(resolve_group_ids(&[6], 1).is_ok());
    }

    /// Every other way the id set can be wrong also fails here, before any
    /// connector is built: the load path indexes these without re-checking.
    #[test]
    fn group_ids_resolve_only_when_the_set_is_unambiguous() {
        // The full-attention default holds for one group and only one.
        assert_eq!(
            resolve_group_ids(&[], 1).unwrap(),
            vec![GroupId::FullAttention as i32]
        );
        assert!(resolve_group_ids(&[], 2).is_err());
        assert!(resolve_group_ids(&[GroupId::FullAttention as i32], 2).is_err());
        assert!(resolve_group_ids(&[i32::MAX], 1).is_err());
        // No groups: `connect` never runs, so nothing else would reject this.
        assert!(resolve_group_ids(&[], 0).is_err());
        assert!(resolve_group_ids(&[GroupId::FullAttention as i32], 0).is_err());
        // Unspecified (0) is below the valid store-namespace range, so it is
        // refused by the range check whether it appears alone or beside a
        // well-known id.
        assert!(
            resolve_group_ids(
                &[GroupId::Unspecified as i32, GroupId::FullAttention as i32],
                2
            )
            .is_err()
        );
        assert!(resolve_group_ids(&[GroupId::Unspecified as i32], 1).is_err());
    }

    /// `group_recency` must return `FullSequence` so dKV protects the head band.
    #[test]
    fn windowed_group_declares_full_sequence_recency() {
        let full = GroupRecency::FullSequence as i32;
        assert_eq!(group_recency(), full);
    }

    /// A hybrid model's two classes must land on distinct tag values, or the
    /// windowed write volume folds into the full-attention series. Recency now
    /// stays `FullSequence` for every group, so the tag has to come from the
    /// separate windowed/not-windowed kind signal.
    #[test]
    fn kind_signal_not_id_decides_the_metric_label() {
        // Dense ids 1..4, as a four-leaf quantized hybrid sends them. Reading
        // the label off the id would tag leaf 3 "mla" and leaf 4 "mha".
        assert_eq!(group_label(1, Some(false), false), "full_attention");
        assert_eq!(group_label(2, Some(false), false), "full_attention");
        assert_eq!(group_label(3, Some(true), false), "sliding_window");
        assert_eq!(group_label(4, Some(true), false), "sliding_window");

        // No kind signal: a pre-per-leaf-id client, whose ids really are enum
        // discriminants, so the legacy mapping is the correct read.
        assert_eq!(
            group_label(GroupId::SlidingWindow as i32, None, false),
            "sliding_window"
        );
        assert_eq!(
            group_label(GroupId::FullAttention as i32, None, false),
            "full_attention"
        );
        assert_eq!(group_label(6, None, false), "extra");

        // A rung group is its own class, whatever its windowed bit says.
        assert_eq!(group_label(5, Some(false), true), "recurrent");
        assert_eq!(group_label(6, None, true), "recurrent");

        // Every legacy discriminant still gets its own tag.
        let ids = [
            GroupId::Unspecified as i32,
            GroupId::FullAttention as i32,
            GroupId::SlidingWindow as i32,
            GroupId::Mla as i32,
            GroupId::Mha as i32,
            GroupId::Global as i32,
        ];
        let labels: Vec<&str> = ids.iter().copied().map(legacy_id_label).collect();
        let mut unique = labels.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), labels.len(), "{labels:?} has a collision");
    }
}
