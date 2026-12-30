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
//! The PP-only dKV tier, coordinator side.
//!
//! The coordinator's pool plans exactly as a complete engine's does: it asks
//! [`Engine::tier_query`](engine_kv::pool::Engine::tier_query), admits with
//! the presence it gets back, and hands its `LoadPlan`s and `take_saves`
//! items to the tier. Here the "tier" is every stage at once: each stage holds
//! its own layers in its own dKV namespace, so a page counts as present only
//! if every stage holds it (`TierPresence::all_of`), and a load or save is
//! terminal only once every stage reported it ([`StageJoin`]).
//!
//! Faults degrade to a miss and never hang a request: a stage that does not
//! answer a lookup in time answers "absent"; a load that never settles is
//! rolled back by the pool's cordon deadline (`tier_tick`), and the request
//! recomputes. What such a load or save pinned stays pinned (the transfer may
//! still be touching it), so a stage that drops calls leaks pages rather than
//! risk reusing one under a live transfer.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
    time::Duration,
};

use engine_kv::pool::{
    LeafId, LittleId, LoadId, LoadPlan, ReqId, SaveId, SaveItem, Stats, TierPresence, TierQuery,
    TouchItem,
    tier::{LeafAsk, LoadItem},
};
use engine_pp::tier::{
    StageJoin, TierCall, TierClient, TierDone, TierReply, WireAsk, WireHolds, WireLoadItem,
    WireSaveItem, key_from_wire, key_to_wire,
};
use engine_telemetry::metrics::{
    PeerWritebackSample, PipelineTierRound, add_dkv_peer_writeback,
    record_pipeline_tier_load_pages, record_pipeline_tier_load_stage_pages,
    record_pipeline_tier_lookup_pages, record_pipeline_tier_round,
};
use page_hash::PageKey;
use tokio::{sync::mpsc, task::JoinHandle, time::Instant};

/// How long a lookup waits for every stage before the late ones count as a
/// miss. It delays the request's admission, so it is short.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(2);
/// How often in-flight loads are polled: a loading request waits on them.
const POLL_PERIOD: Duration = Duration::from_millis(2);
/// How often in-flight saves alone are polled, and how long saves are
/// coalesced into one call. Each call is served on every stage's execution
/// thread between plans, so per-commit calls polled at the load rate cost
/// the steps measurable time; a save only holds a page pinned meanwhile.
const SAVE_PERIOD: Duration = Duration::from_millis(25);
/// How long saves pause after a tier fault, at least. A stage that times out
/// a call may be slow only for a moment, as when its dKV briefly degrades.
const SAVE_PAUSE_MIN: Duration = Duration::from_secs(30);
/// The longest pause, which a stage that keeps faulting soon after saves
/// resume backs off to. Each fault may leave the transfers it caught pinned,
/// so a stage that never recovers costs at most one fault's worth per pause.
const SAVE_PAUSE_MAX: Duration = Duration::from_secs(600);

pub enum TierEvent {
    /// Every stage answered `request`'s lookup (or timed out, a miss).
    Presence {
        request: u64,
        presence: TierPresence,
    },
    /// A load or save is terminal on every stage.
    Done(TierDone),
    /// A stage did not take or report a transfer; it stays pinned.
    Fault(String),
}

enum Command {
    Lookup {
        request: u64,
        query: TierQuery,
        hint: Option<Arc<[u8]>>,
    },
    Load(LoadPlan, Option<Arc<[u8]>>),
    Save(Vec<SaveItem>, Vec<u64>),
    Touch(TouchItem),
}

/// The coordinator's handle on the stages' tiers; the calls run on a task of
/// their own so the scheduling loop never waits on a stage.
pub struct CoordinatorTier {
    commands: mpsc::UnboundedSender<Command>,
    pub events: mpsc::UnboundedReceiver<TierEvent>,
    /// Whether the pool may stage saves, after the faults the tier reported.
    pub saves: SavePause,
    /// The pool's write-back counts already exported.
    exported: PeerWritebackSample,
    task: JoinHandle<()>,
}

/// Pauses saves after a [`TierEvent::Fault`] and says when they may resume:
/// once a whole pause passes with no fault. A fault soon after saves resumed
/// doubles the pause, up to [`SAVE_PAUSE_MAX`]; one long after starts over.
#[derive(Debug)]
pub struct SavePause {
    /// When paused saves resume; `None` while saves run.
    until: Option<std::time::Instant>,
    pause: Duration,
    resumed: Option<std::time::Instant>,
}

impl Default for SavePause {
    fn default() -> Self {
        Self {
            until: None,
            pause: SAVE_PAUSE_MIN,
            resumed: None,
        }
    }
}

impl SavePause {
    /// Pauses saves for a fault seen at `now` and returns the pause. A fault
    /// while paused restarts the pause without lengthening it.
    pub fn fault(&mut self, now: std::time::Instant) -> Duration {
        if self.until.is_none() {
            let soon = self
                .resumed
                .is_some_and(|at| now.saturating_duration_since(at) < SAVE_PAUSE_MAX);
            self.pause = if soon {
                (self.pause * 2).min(SAVE_PAUSE_MAX)
            } else {
                SAVE_PAUSE_MIN
            };
        }
        self.until = Some(now + self.pause);
        self.pause
    }

    /// Whether paused saves resume at `now`; true once per pause.
    pub fn resume_due(&mut self, now: std::time::Instant) -> bool {
        if self.until.is_some_and(|until| now >= until) {
            self.until = None;
            self.resumed = Some(now);
            return true;
        }
        false
    }
}

impl CoordinatorTier {
    #[must_use]
    /// `call_timeout` bounds each load, save or poll call's wait for a stage's
    /// answer (`--pp-tier-call-timeout-secs`).
    pub fn start(client: TierClient, call_timeout: Duration) -> Self {
        let (commands, receiver) = mpsc::unbounded_channel();
        let (sender, events) = mpsc::unbounded_channel();
        let task = tokio::spawn(run(client, call_timeout, receiver, sender));
        Self {
            commands,
            events,
            saves: SavePause::default(),
            exported: PeerWritebackSample::default(),
            task,
        }
    }

    /// Exports the write-back pages the pool (`stats`) counted since the last
    /// call: staged, evicted and dropped (`max.dkv.peer_writeback_blocks`,
    /// `_evicted`, `_dropped`). The stages' holds export as their polls
    /// report them.
    pub fn record_writebacks(&mut self, stats: &Stats) {
        let now = PeerWritebackSample {
            blocks: stats.peer_writeback_blocks,
            blocks_evicted: stats.peer_writeback_blocks_evicted,
            blocks_dropped: stats.peer_writeback_blocks_dropped,
            ..PeerWritebackSample::default()
        };
        if now != self.exported {
            add_dkv_peer_writeback(&PeerWritebackSample {
                blocks: now.blocks.saturating_sub(self.exported.blocks),
                blocks_evicted: now
                    .blocks_evicted
                    .saturating_sub(self.exported.blocks_evicted),
                blocks_dropped: now
                    .blocks_dropped
                    .saturating_sub(self.exported.blocks_dropped),
                ..PeerWritebackSample::default()
            });
            self.exported = now;
        }
    }

    /// `hint` is the request's dKV cache hint, which every stage's lookup
    /// reads.
    pub fn lookup(&self, request: u64, query: TierQuery, hint: Option<Arc<[u8]>>) {
        let _ = self.commands.send(Command::Lookup {
            request,
            query,
            hint,
        });
    }

    /// `hint` is the hint the request's lookup carried.
    pub fn load(&self, plan: LoadPlan, hint: Option<Arc<[u8]>>) {
        let _ = self.commands.send(Command::Load(plan, hint));
    }

    /// `requests` are the requests whose commits staged `items`.
    pub fn save(&self, items: Vec<SaveItem>, requests: Vec<u64>) {
        if !items.is_empty() {
            let _ = self.commands.send(Command::Save(items, requests));
        }
    }

    pub fn touch(&self, touches: Vec<TouchItem>) {
        for touch in touches {
            let _ = self.commands.send(Command::Touch(touch));
        }
    }
}

impl Drop for CoordinatorTier {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn run(
    client: TierClient,
    call_timeout: Duration,
    mut commands: mpsc::UnboundedReceiver<Command>,
    events: mpsc::UnboundedSender<TierEvent>,
) {
    let mut join = StageJoin::new(client.stages());
    // Each stage's last reported holds, which its next report is counted
    // against.
    let mut holds = vec![WireHolds::default(); client.stages()];
    let mut posted: HashMap<u64, PostedLoad> = HashMap::new();
    let (polled_tx, mut polled) = mpsc::unbounded_channel();
    let mut polling = false;
    let mut last_poll = tokio::time::Instant::now();
    let mut saves: (Vec<SaveItem>, Vec<u64>) = (Vec::new(), Vec::new());
    let mut last_save = tokio::time::Instant::now();
    let mut tick = tokio::time::interval(POLL_PERIOD);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        if !saves.0.is_empty() && last_save.elapsed() >= SAVE_PERIOD {
            let (items, requests) = std::mem::take(&mut saves);
            for item in &items {
                join.expect(false, item.id.0);
            }
            let call = save_call(&items, requests);
            let (client, events) = (client.clone(), events.clone());
            tokio::spawn(async move {
                for (stage, reply) in client
                    .call_all(&call, call_timeout)
                    .await
                    .into_iter()
                    .enumerate()
                {
                    if let Err(error) = reply {
                        let _ = events.send(TierEvent::Fault(format!("stage {stage}: {error}")));
                    }
                }
            });
            last_save = tokio::time::Instant::now();
        }
        let poll_due = join.loads_in_flight() > 0
            || (join.in_flight() > 0 && last_poll.elapsed() >= SAVE_PERIOD);
        tokio::select! {
            command = commands.recv() => {
                let Some(command) = command else { break };
                match command {
                    Command::Lookup { request, query, hint } => {
                        let (client, events) = (client.clone(), events.clone());
                        tokio::spawn(async move {
                            let started = Instant::now();
                            let call = query_call(&query, hint.as_deref());
                            let replies = client.call_all(&call, LOOKUP_TIMEOUT).await;
                            record_pipeline_tier_round(PipelineTierRound::Lookup, started.elapsed());
                            let presence = joint_presence(&replies);
                            let pages = lookup_pages(&query, &replies, &presence);
                            record_pipeline_tier_lookup_pages(
                                pages.asked,
                                pages.joint,
                                pages.best_stage,
                                &pages.stages,
                            );
                            let _ = events.send(TierEvent::Presence { request, presence });
                        });
                    }
                    Command::Load(plan, hint) => {
                        join.expect(true, plan.id.0);
                        let pages = LoadPages::of(&plan);
                        record_pipeline_tier_load_pages(pages.total());
                        posted.insert(
                            plan.id.0,
                            PostedLoad {
                                at: Instant::now(),
                                pages,
                            },
                        );
                        let call = load_call(&plan, hint.as_deref());
                        let (client, events) = (client.clone(), events.clone());
                        tokio::spawn(async move {
                            let started = Instant::now();
                            let replies = client.call_all(&call, call_timeout).await;
                            record_pipeline_tier_round(PipelineTierRound::Load, started.elapsed());
                            for (stage, reply) in replies.into_iter().enumerate() {
                                if let Err(error) = reply {
                                    let _ = events.send(TierEvent::Fault(format!("stage {stage}: {error}")));
                                }
                            }
                        });
                    }
                    Command::Save(items, requests) => {
                        saves.0.extend(items);
                        saves.1.extend(requests);
                    }
                    Command::Touch(touch) => {
                        if !saves.0.is_empty() {
                            let (items, requests) = std::mem::take(&mut saves);
                            for item in &items {
                                join.expect(false, item.id.0);
                            }
                            for (stage, reply) in client
                                .call_all(&save_call(&items, requests), call_timeout)
                                .await
                                .into_iter()
                                .enumerate()
                            {
                                if let Err(error) = reply {
                                    let _ = events.send(TierEvent::Fault(format!(
                                        "stage {stage}: {error}"
                                    )));
                                }
                            }
                            last_save = tokio::time::Instant::now();
                        }
                        // Best effort: a lost touch only lets blocks age out
                        // sooner, so it never faults the tier and stops saves.
                        let (client, call) = (client.clone(), touch_call(&touch));
                        tokio::spawn(async move {
                            for (stage, reply) in client.call_all(&call, call_timeout).await.into_iter().enumerate() {
                                if let Err(error) = reply {
                                    tracing::debug!(stage, %error, "PP dKV touch failed");
                                }
                            }
                        });
                    }
                }
            }
            _ = tick.tick() => {
                if polling || !poll_due {
                    continue;
                }
                polling = true;
                last_poll = tokio::time::Instant::now();
                let (client, polled_tx) = (client.clone(), polled_tx.clone());
                tokio::spawn(async move {
                    let _ = polled_tx.send(client.call_all(&TierCall::Poll, call_timeout).await);
                });
            }
            Some(replies) = polled.recv() => {
                polling = false;
                let mut released = WireHolds::default();
                for (stage, reply) in replies.into_iter().enumerate() {
                    match reply {
                        Ok(TierReply::Completions { done, holds: reported }) => {
                            let added = reported.since(&holds[stage]);
                            holds[stage] = reported;
                            released.held += added.held;
                            released.held_us += added.held_us;
                            released.expired += added.expired;
                            for done in done {
                                // Counted per stage before the join, which keeps
                                // only the shortest run and so hides the stage
                                // that cut it.
                                if done.load
                                    && join.accepts(stage, &done)
                                    && let Some(load) = posted.get(&done.id)
                                {
                                    record_pipeline_tier_load_stage_pages(
                                        stage,
                                        load.pages.total(),
                                        load.pages.landed(&done),
                                    );
                                }
                                if let Some(joint) = join.report(stage, done) {
                                    if joint.load && let Some(load) = posted.remove(&joint.id) {
                                        record_pipeline_tier_round(
                                            PipelineTierRound::LoadSettle,
                                            load.at.elapsed(),
                                        );
                                    }
                                    let _ = events.send(TierEvent::Done(joint));
                                }
                            }
                        }
                        Ok(other) => {
                            let _ = events.send(TierEvent::Fault(format!(
                                "stage {stage} answered a poll with {other:?}"
                            )));
                        }
                        Err(error) => {
                            let _ = events.send(TierEvent::Fault(format!("stage {stage} poll: {error}")));
                        }
                    }
                }
                record_holds(&released);
            }
        }
    }
}

/// Exports the holds the stages released since their last reports, summed
/// over the stages: each stage holds its own saves, so a run held on every
/// stage counts once per stage.
fn record_holds(released: &WireHolds) {
    if *released == WireHolds::default() {
        return;
    }
    #[allow(clippy::cast_precision_loss, reason = "a hold time")]
    let held_ms = released.held_us as f64 / 1000.0;
    add_dkv_peer_writeback(&PeerWritebackSample {
        hold_expired: released.expired,
        held_offloads: released.held,
        held_ms,
        ..PeerWritebackSample::default()
    });
}

/// A load in flight on the stages. It lives until every stage reports, so a
/// stage that stops answering keeps it, as it keeps the join's entry.
struct PostedLoad {
    /// When it was posted, for its settle time.
    at: Instant,
    pages: LoadPages,
}

/// A load's leaf pages per leaf, which each stage's report is counted
/// against.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct LoadPages(BTreeMap<u16, u64>);

impl LoadPages {
    #[must_use]
    pub fn of(plan: &LoadPlan) -> Self {
        let mut pages = BTreeMap::new();
        for item in &plan.items {
            *pages.entry(item.leaf.0).or_default() += 1;
        }
        Self(pages)
    }

    #[must_use]
    pub fn total(&self) -> u64 {
        self.0.values().sum()
    }

    /// How many of these pages one stage's report says it landed: all of them
    /// if its load succeeded, else each listed leaf's leading run. A leaf
    /// listed twice counts its shorter run, as the join does.
    #[must_use]
    pub fn landed(&self, done: &TierDone) -> u64 {
        if done.ok {
            return self.total();
        }
        let mut runs = BTreeMap::<u16, u32>::new();
        for &(leaf, run) in &done.landed {
            runs.entry(leaf)
                .and_modify(|m| *m = (*m).min(run))
                .or_insert(run);
        }
        runs.iter()
            .map(|(leaf, &run)| self.0.get(leaf).map_or(0, |&n| n.min(u64::from(run))))
            .sum()
    }
}

/// The leaf pages one lookup asked about and how many the stages held, which
/// [`joint_presence`] reduces to what every stage holds.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct LookupPages {
    pub asked: u64,
    /// Held by every stage.
    pub joint: u64,
    /// Held by the stage holding the most.
    pub best_stage: u64,
    /// Held by each stage, `None` for one that did not answer.
    pub stages: Vec<Option<u64>>,
}

/// Counts what each stage's reply, and their `joint` presence, hold of
/// `query`'s leaf pages, so the cost of needing every stage (`best_stage` less
/// `joint`) and the stage that imposes it can be measured.
#[must_use]
pub fn lookup_pages(
    query: &TierQuery,
    replies: &[Result<TierReply, String>],
    joint: &TierPresence,
) -> LookupPages {
    let held = |masks: &[u64]| -> u64 {
        query
            .asks
            .iter()
            .map(|ask| {
                ask.pages
                    .iter()
                    .filter(|&&page| {
                        masks
                            .get(page as usize)
                            .is_some_and(|m| m & ask.leaf.bit() != 0)
                    })
                    .count() as u64
            })
            .sum()
    };
    let stages: Vec<Option<u64>> = replies
        .iter()
        .map(|reply| match reply {
            Ok(TierReply::Presence { masks }) => Some(held(masks)),
            _ => None,
        })
        .collect();
    LookupPages {
        asked: query.asks.iter().map(|ask| ask.pages.len() as u64).sum(),
        joint: held(&joint.masks),
        best_stage: stages.iter().flatten().copied().max().unwrap_or(0),
        stages,
    }
}

/// A page is present only where every stage holds it; a stage that failed to
/// answer holds nothing.
#[must_use]
pub fn joint_presence(replies: &[Result<TierReply, String>]) -> TierPresence {
    let stages: Vec<TierPresence> = replies
        .iter()
        .map(|reply| match reply {
            Ok(TierReply::Presence { masks }) => TierPresence {
                masks: masks.clone(),
            },
            _ => TierPresence::default(),
        })
        .collect();
    TierPresence::all_of(&stages)
}

#[must_use]
pub fn query_call(query: &TierQuery, hint: Option<&[u8]>) -> TierCall {
    TierCall::Lookup {
        keys: query.keys.iter().map(|k| key_to_wire(k.0)).collect(),
        asks: query
            .asks
            .iter()
            .map(|a| WireAsk {
                leaf: a.leaf.0,
                pages: a.pages.clone(),
            })
            .collect(),
        hint: hint.map(<[u8]>::to_vec),
    }
}

#[must_use]
pub fn query_from_call(keys: &[[u64; 2]], asks: &[WireAsk]) -> TierQuery {
    TierQuery {
        keys: keys.iter().map(|&k| PageKey(key_from_wire(k))).collect(),
        asks: asks
            .iter()
            .map(|a| LeafAsk {
                leaf: LeafId(a.leaf),
                pages: a.pages.clone(),
            })
            .collect(),
    }
}

#[must_use]
pub fn load_call(plan: &LoadPlan, hint: Option<&[u8]>) -> TierCall {
    TierCall::Load {
        id: plan.id.0,
        request: plan.req.0,
        items: plan
            .items
            .iter()
            .map(|it| WireLoadItem {
                leaf: it.leaf.0,
                key: key_to_wire(it.key.0),
                page_index: it.page_index,
                dst: it.dst.0,
            })
            .collect(),
        hint: hint.map(<[u8]>::to_vec),
    }
}

#[must_use]
pub fn load_from_call(id: u64, request: u64, items: &[WireLoadItem]) -> LoadPlan {
    LoadPlan {
        id: LoadId(id),
        req: ReqId(request),
        items: items
            .iter()
            .map(|it| LoadItem {
                leaf: LeafId(it.leaf),
                key: PageKey(key_from_wire(it.key)),
                page_index: it.page_index,
                dst: LittleId(it.dst),
            })
            .collect(),
    }
}

#[must_use]
pub fn save_call(items: &[SaveItem], requests: Vec<u64>) -> TierCall {
    TierCall::Save {
        items: items
            .iter()
            .map(|it| WireSaveItem {
                id: it.id.0,
                leaf: it.leaf.0,
                key: key_to_wire(it.key.0),
                page_index: it.page_index,
                src: it.src.0,
                placement_key: it.placement_key,
                parent: it.parent.map(|key| key_to_wire(key.0)),
                writeback: it.writeback,
            })
            .collect(),
        requests,
    }
}

#[must_use]
pub fn touch_call(touch: &TouchItem) -> TierCall {
    TierCall::Touch {
        request: touch.req.0,
        leaves: touch
            .leaves
            .iter()
            .map(|(leaf, keys)| (leaf.0, keys.iter().map(|k| key_to_wire(k.0)).collect()))
            .collect(),
    }
}

#[must_use]
pub fn touch_from_call(request: u64, leaves: &[(u16, Vec<[u64; 2]>)]) -> TouchItem {
    TouchItem {
        req: ReqId(request),
        leaves: leaves
            .iter()
            .map(|(leaf, keys)| {
                let keys = keys.iter().map(|k| PageKey(key_from_wire(*k))).collect();
                (LeafId(*leaf), keys)
            })
            .collect(),
    }
}

/// A stage's save from the coordinator's wire item.
#[must_use]
pub fn save_from_wire(item: &WireSaveItem) -> SaveItem {
    SaveItem {
        id: SaveId(item.id),
        leaf: LeafId(item.leaf),
        key: PageKey(key_from_wire(item.key)),
        page_index: item.page_index,
        src: LittleId(item.src),
        parent: item.parent.map(|key| PageKey(key_from_wire(key))),
        writeback: item.writeback,
        placement_key: item.placement_key,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fault pauses saves until a whole pause passes with no fault, and a
    /// fault while paused restarts the pause rather than lengthening it.
    #[test]
    fn saves_resume_once_a_whole_pause_passes_with_no_fault() {
        let t0 = std::time::Instant::now();
        let secs = |s| t0 + Duration::from_secs(s);
        let mut saves = SavePause::default();
        assert!(!saves.resume_due(t0), "saves run until a fault");
        assert_eq!(saves.fault(t0), SAVE_PAUSE_MIN);
        assert_eq!(saves.fault(secs(10)), SAVE_PAUSE_MIN);
        assert!(!saves.resume_due(secs(31)));
        assert!(saves.resume_due(secs(40)));
        assert!(!saves.resume_due(secs(41)), "resumed once");
    }

    /// Faults that follow each resume soon double the pause up to its
    /// ceiling, and one long after a resume starts it over.
    #[test]
    fn faults_soon_after_resuming_back_off_to_the_ceiling() {
        let mut now = std::time::Instant::now();
        let mut saves = SavePause::default();
        let mut pauses = Vec::new();
        for _ in 0..7 {
            let pause = saves.fault(now);
            pauses.push(pause.as_secs());
            now += pause;
            assert!(saves.resume_due(now));
            now += Duration::from_secs(1);
        }
        assert_eq!(pauses, [30, 60, 120, 240, 480, 600, 600]);
        assert_eq!(saves.fault(now + SAVE_PAUSE_MAX), SAVE_PAUSE_MIN);
    }

    #[test]
    fn plans_survive_the_wire() {
        let query = TierQuery {
            keys: [PageKey(u128::MAX - 1), PageKey(7)].into(),
            asks: vec![LeafAsk {
                leaf: LeafId(1),
                pages: vec![0, 1],
            }],
        };
        let TierCall::Lookup { keys, asks, hint } = query_call(&query, Some(b"peers")) else {
            panic!("a lookup");
        };
        assert_eq!(query_from_call(&keys, &asks), query);
        assert_eq!(hint.as_deref(), Some(&b"peers"[..]));
        let plan = LoadPlan {
            id: LoadId(4),
            req: ReqId(9),
            items: vec![LoadItem {
                leaf: LeafId(0),
                key: PageKey(1 << 100),
                page_index: 3,
                dst: LittleId(12),
            }],
        };
        let TierCall::Load {
            id,
            request,
            items,
            hint,
        } = load_call(&plan, None)
        else {
            panic!("a load");
        };
        assert_eq!(load_from_call(id, request, &items), plan);
        assert_eq!(hint, None);
        let root = SaveItem {
            id: SaveId(5),
            leaf: LeafId(1),
            key: PageKey(3),
            page_index: 0,
            src: LittleId(8),
            parent: None,
            writeback: false,
            placement_key: 11,
        };
        let write_back = SaveItem {
            id: SaveId(6),
            key: PageKey(u128::MAX - 4),
            page_index: 1,
            src: LittleId(9),
            parent: Some(root.key),
            writeback: true,
            ..root
        };
        let past = SaveItem {
            id: SaveId(7),
            key: PageKey(1 << 90),
            page_index: 2,
            src: LittleId(10),
            parent: Some(write_back.key),
            writeback: false,
            ..root
        };
        let saves = [root, write_back, past];
        let TierCall::Save { items, .. } = save_call(&saves, vec![1]) else {
            panic!("a save");
        };
        assert_eq!(items.iter().map(save_from_wire).collect::<Vec<_>>(), saves);
    }

    #[test]
    fn a_page_is_present_only_if_every_stage_answered_that_it_holds_it() {
        let both = joint_presence(&[
            Ok(TierReply::Presence {
                masks: vec![0b11, 0b01],
            }),
            Ok(TierReply::Presence {
                masks: vec![0b01, 0b11, 0b11],
            }),
        ]);
        assert_eq!(both.masks, vec![0b01, 0b01, 0]);
        let late = joint_presence(&[
            Ok(TierReply::Presence { masks: vec![0b11] }),
            Err("PP tier call timed out".into()),
        ]);
        assert!(!late.present(LeafId(0), 0));
    }

    /// A stage that succeeded landed every page of its load; a failed one
    /// landed each listed leaf's leading run and none of a leaf it left out.
    #[test]
    fn a_failed_stage_lands_the_leading_run_of_each_leaf() {
        let item = |leaf, page_index| LoadItem {
            leaf: LeafId(leaf),
            key: PageKey(u128::from(page_index)),
            page_index,
            dst: LittleId(page_index),
        };
        let plan = LoadPlan {
            id: LoadId(4),
            req: ReqId(9),
            items: vec![item(0, 0), item(0, 1), item(0, 2), item(1, 0), item(1, 1)],
        };
        let pages = LoadPages::of(&plan);
        assert_eq!(pages.total(), 5);
        let done = |ok, landed| TierDone {
            load: true,
            id: 4,
            ok,
            landed,
            remote: Vec::new(),
        };
        assert_eq!(pages.landed(&done(true, Vec::new())), 5);
        assert_eq!(pages.landed(&done(false, vec![(0, 2), (1, 0)])), 2);
        assert_eq!(pages.landed(&done(false, vec![(0, 3)])), 3);
        assert_eq!(pages.landed(&done(false, Vec::new())), 0);
        assert_eq!(
            pages.landed(&done(false, vec![(0, 9), (7, 4)])),
            3,
            "a run past its leaf's pages, or of a leaf not loaded, adds nothing past them"
        );
        assert_eq!(
            pages.landed(&done(false, vec![(0, 3), (0, 1)])),
            1,
            "a leaf listed twice counts its shorter run"
        );
    }

    /// One stage missing a page the others hold costs the joint that page
    /// alone, and a stage that does not answer holds nothing.
    #[test]
    fn lookup_pages_price_the_best_stage_against_the_joint() {
        let query = TierQuery {
            keys: Vec::new().into(),
            asks: vec![
                LeafAsk {
                    leaf: LeafId(0),
                    pages: vec![0, 1, 2],
                },
                LeafAsk {
                    leaf: LeafId(1),
                    pages: vec![0],
                },
            ],
        };
        let replies = [
            Ok(TierReply::Presence {
                masks: vec![0b11, 0b01, 0b01],
            }),
            Ok(TierReply::Presence {
                masks: vec![0b11, 0b01],
            }),
        ];
        let pages = lookup_pages(&query, &replies, &joint_presence(&replies));
        assert_eq!(
            pages,
            LookupPages {
                asked: 4,
                joint: 3,
                best_stage: 4,
                stages: vec![Some(4), Some(3)],
            }
        );

        let late = [
            Ok(TierReply::Presence {
                masks: vec![0b11, 0b01, 0b01],
            }),
            Err("PP tier call timed out".into()),
        ];
        let pages = lookup_pages(&query, &late, &joint_presence(&late));
        assert_eq!((pages.joint, pages.best_stage), (0, 4));
        assert_eq!(pages.stages, vec![Some(4), None]);
    }
}
