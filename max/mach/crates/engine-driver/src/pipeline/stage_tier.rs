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
//! The PP-only dKV tier, stage side.
//!
//! A stage hosts the same per-leaf dKV tier a complete engine attaches to its
//! cache (`engine_dkv::LeafTier`), built over the stage's own arena and leaf
//! views, but it decides nothing: it answers the coordinator's lookups and
//! moves the bytes of the loads and saves the coordinator's pool planned. The
//! stage-mode cache never sees the tier. Each stage keys its store by its own
//! layer range (`kv_config_hash`'s `pipeline_layers`), so stages never read
//! each other's pages, and by its pipeline artifact's identity, so a restart
//! on a revised export rekeys rather than reattaches stale stage KV.

use std::{
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::Duration,
};

use engine_core::LeafId;
use engine_disagg::{LeafLayout, pipeline::PipelineContract};
use engine_kv::{KVLayout, LayerSlice, LeafTier, UnifiedKvCache};
use engine_pp::{
    tier::{TierCall, TierDone, TierReply, WireHolds, WireSaveItem, decode, encode},
    worker::{StageExecution, TierService},
};
use engine_proto::v1::{PipelinePlan, PipelineSamples};
use engine_telemetry::probe::{self, Probe};
use serde::{Deserialize, Serialize};

use super::tier::{load_from_call, query_from_call, save_from_wire, touch_from_call};

/// Requests whose latest step's fence a stage remembers for an export.
const MAX_TRACKED_FENCES: usize = 4096;

/// How long a drain waits for posted transfers to settle before it tears the
/// tier down anyway.
const DRAIN_DEADLINE: Duration = Duration::from_secs(10);

/// A complete decoder's dKV share that every stage reads its layers of past
/// what its own share holds (`--dkv-decoder-share`), so a later turn reuses
/// the KV the decoder generated. The decoder logs it when its pipeline import
/// comes up. A stage cannot derive it, because the decoder's `kv_config_hash`
/// folds the decoder's own executable and its blocks carry the decoder's
/// padding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecoderShare {
    /// The dKV that holds the share, on the decoder's node.
    // TODO(MXSERV-817): every stage reads the one dKV this names. Read where
    // the request's cache hint points once the router names decoder shares in
    // it.
    pub endpoint: String,
    /// The decoder's dKV tenant, when it is not the stage's own.
    #[serde(default)]
    pub tenant: Option<String>,
    pub kv_config_hash: u64,
    /// Every group the decoder's share advertises, in its order, the
    /// pipeline's leaves first. A reader's attach must present all of them.
    pub groups: Vec<DecoderGroup>,
    /// The decoder's pipeline hand-off digest in hex. It binds the checkpoint
    /// and the KV layout, so the pipeline refuses the share of a decoder it
    /// would not hand KV to.
    pub handoff_digest: String,
}

/// One group of a decoder's dKV share, as its connectors advertise it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecoderGroup {
    pub id: i32,
    /// Bytes of the decoder's block of the group, its padding included.
    pub block_bytes: u64,
    pub recency: i32,
}

/// Lower-case hex of `digest`, the form a decoder share records its
/// hand-off digest in.
#[must_use]
pub fn handoff_hex(digest: &[u8]) -> String {
    use std::fmt::Write as _;
    digest
        .iter()
        .fold(String::with_capacity(2 * digest.len()), |mut hex, byte| {
            write!(hex, "{byte:02x}").expect("writing into a string cannot fail");
            hex
        })
}

/// What a stage's dKV share keys on beside its layout and layer range: the
/// pipeline's identity, which every stage folds, since each stage's KV
/// descends from every earlier stage's weights and the first stage's
/// encoder.
#[derive(Clone, Copy)]
pub struct StageIdentity<'a> {
    /// The model id the pipeline artifact records.
    pub model_id: &'a str,
    /// The digest of its export digest
    /// ([`artifact_digest`](super::startup::artifact_digest)), which covers
    /// every graph it carries, a drafter's and an encoder's among them.
    pub digest: &'a [u8],
    /// Whether the pipeline serves images.
    pub images: bool,
}

impl StageIdentity<'_> {
    #[cfg(feature = "dkv")]
    fn hash_input(&self) -> engine_dkv::IdentityHashInput {
        engine_dkv::fabric_glue::artifact_identity(
            self.model_id,
            &handoff_hex(self.digest),
            self.images,
        )
    }
}

/// A decoder's dKV share that a stage reads its layers of past its own.
pub struct DecoderRead<'a> {
    pub share: &'a DecoderShare,
    /// Each paged leaf's pool leaf and its slice of the decoder's complete
    /// page that the stage's layers hold ([`decoder_slices`]), or why the
    /// stage cannot read the share.
    pub slices: Result<Vec<(LeafId, LayerSlice)>, String>,
}

/// The pool leaf behind each leaf `cache` hands off, in hand-off order: its
/// paged leaves, then its rows ([`LeafLayout::from_fabric`]).
#[must_use]
pub fn handoff_pool_leaves(cache: &UnifiedKvCache) -> Vec<LeafId> {
    LeafLayout::from_fabric(&cache.fabric_layout(), &[0], 1, false).leaves
}

/// Refuses a decoder share whose hand-off digest is not `digest`, the one
/// this pipeline's export advertises, so no stage reads KV of another
/// checkpoint or KV layout as its own.
///
/// # Errors
/// A digest that differs.
pub fn check_decoder(digest: &[u8], decoder: &DecoderShare) -> Result<(), String> {
    let expected = handoff_hex(digest);
    if decoder.handoff_digest.eq_ignore_ascii_case(&expected) {
        Ok(())
    } else {
        Err(format!(
            "the decoder share's hand-off digest {} is not this pipeline's {expected}, so the \
             decoder holds KV of another checkpoint or layout",
            decoder.handoff_digest
        ))
    }
}

/// Each paged leaf stage `stage` holds, in hand-off order, with its pool
/// leaf (`pool_leaves[i]` is the pool leaf of the stage's own leaf `i`), as a
/// slice of the decoder's page of it. `layout` is the stage's own class
/// layout. A row leaf has no slice: a KV group's ring never reaches dKV, and
/// a recurrent state row is a dKV unit only in a rung layout, which a stage
/// does not use. A decoder's share names each of its cacheable pool leaves
/// by id (pool leaf + 1), in the pool's cache order, and the stages' pool
/// leaves are the decoder's by place in the agreed plan, so a leaf matches
/// its group by pool leaf, not by its place in the hand-off: an artifact
/// stage hands its rings off after its paged leaves, and a `DSpark` draft's
/// leaf, last in the pool, before them.
///
/// # Errors
/// A leaf whose stage page is not its class page, a paged leaf the decoder
/// share does not name, or a decoder block too small for the complete page.
pub fn decoder_slices(
    contract: &PipelineContract,
    stage: usize,
    layout: &KVLayout,
    pool_leaves: &[LeafId],
    decoder: &DecoderShare,
) -> Result<Vec<(LeafId, LayerSlice)>, String> {
    let held = contract.held_leaves(stage);
    if pool_leaves.len() < held.len() {
        return Err(format!(
            "stage {stage} names the pool leaves of {} of its {} leaves",
            pool_leaves.len(),
            held.len()
        ));
    }
    let mut slices = Vec::with_capacity(held.len());
    for ((group, &leaf), &pool) in layout.groups.iter().zip(&held).zip(pool_leaves) {
        if contract.is_row_leaf(leaf) {
            continue;
        }
        // A GLM stage's group holds its slots of the leaf, spare ones
        // included, which may be more than its layers of it, or none of them.
        let slots = contract.slots[stage][leaf];
        if group.num_layers != slots || group.arity == 0 || slots == 0 {
            return Err(format!(
                "stage {stage} leaf {leaf} holds {} layer slots, but the contract assigns it \
                 {slots}",
                group.num_layers
            ));
        }
        let layer_bytes = group.bytes_per_page_per_device / group.arity / slots;
        let slice = contract.stage_slice(stage, leaf, group.arity, layer_bytes);
        // By wire id, not position: a share may advertise groups past the
        // pipeline's leaves (a decoder's rung groups).
        let block = decoder
            .groups
            .iter()
            .find(|g| g.id == i32::from(pool.0) + 1)
            .ok_or_else(|| {
                format!(
                    "the decoder share names no group for leaf {leaf} (pool leaf {})",
                    pool.0
                )
            })?
            .block_bytes;
        let complete = slice.arity * slice.complete_layers * slice.layer_bytes;
        if slice.page_bytes() != group.bytes_per_page_per_device
            || u64::try_from(complete).map_err(|e| e.to_string())? > block
        {
            return Err(format!(
                "leaf {leaf}'s {complete}-byte complete page does not fit the decoder's \
                 {block}-byte block"
            ));
        }
        slices.push((pool, slice));
    }
    Ok(slices)
}

/// For each of the stage's dKV units in order, by pool leaf (`units`), its
/// place among them and its slice of the decoder's page: the units the stage
/// reads of the decoder's share.
///
/// # Errors
/// A slice of a pool leaf that is no dKV unit of the stage.
#[cfg(any(feature = "dkv", test))]
fn read_units<'s>(
    units: &[u16],
    slices: &'s [(LeafId, LayerSlice)],
) -> Result<Vec<(usize, &'s LayerSlice)>, String> {
    if let Some((pool, _)) = (slices.iter()).find(|(pool, _)| !units.contains(&pool.0)) {
        return Err(format!(
            "the stage exports pool leaf {}, which has no dKV unit",
            pool.0
        ));
    }
    Ok((units.iter().enumerate())
        .filter_map(|(i, unit)| {
            (slices.iter())
                .find(|(pool, _)| pool.0 == *unit)
                .map(|(_, slice)| (i, slice))
        })
        .collect())
}

/// One stage's tier: the backend, what its connectors registered on, and the
/// leaves the stage holds.
pub struct StageTier {
    pub backend: Arc<LeafTier>,
    /// What the backend's connectors registered on (the fabric, the pinned
    /// region), dropped only after the backend.
    pub registered: Box<dyn Send>,
    /// The backend orders a save's copies behind the device's compute
    /// itself (the host tier's copy engine gates each batch on an event it
    /// records on the compute stream), so a save is served without a fence
    /// wait. A dKV save reads the arena as it is, so it waits.
    pub orders_saves: bool,
    /// Leaf ids from here on are another stage's (`NextN`'s, which only the
    /// last stage holds): this stage answers their pages as present
    /// and their transfers as done, so the joint answer is the holder's.
    pub held_leaves: u16,
    /// The stage's own dKV share, which its export names on every hand-off
    /// so a decoder can reload pages from it. `None` for a host tier.
    pub share: Option<engine_disagg::DkvShare>,
}

/// A stage executor that also serves the coordinator's tier calls: loads,
/// saves and exports on its execution thread, and the calls that move no
/// device bytes on its tier thread ([`StageExecution::tier_service`]).
pub struct TieredStage<E> {
    inner: E,
    shared: Shared,
    /// With a tier: what its connectors registered on, dropped after the
    /// backend.
    registered: Option<Box<dyn Send>>,
    /// With an export or a tier: the fence after the latest step of each
    /// request, so an export or a save waits for that step alone rather than
    /// the whole device.
    fences: std::collections::HashMap<u64, u64>,
    /// With a tier whose saves wait: a fence after every plan this stage
    /// completed and before any plan started behind them, for a save that
    /// names no request's step. 0 until a step records one.
    completed: u64,
    /// The latest fence waited for. Fences mark steps in order, so every
    /// fence up to it has passed. The inner stage drops a fence once waited
    /// on, and a second wait would wait for later work.
    passed: u64,
    /// The plan to complete next was launched first, its forward queued.
    launched: bool,
}

/// The tier state both of a stage's threads use. The backend is shared as
/// is: it serves calls from several threads on the complete engine too.
#[derive(Clone)]
struct Shared {
    backend: Option<Arc<LeafTier>>,
    held_leaves: u16,
    orders_saves: bool,
    /// Transfers settled without the backend, reported by the next poll:
    /// refused without a tier, or done because they move only leaves another
    /// stage holds.
    refused: Arc<Mutex<Vec<TierDone>>>,
    /// The stage's PP disaggregation export (`--disagg-export`).
    export: Option<Arc<Mutex<super::export::StageExport>>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn wire_holds(holds: &engine_kv::WritebackHolds) -> WireHolds {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a sum of hold times, never negative, and the cast saturates"
    )]
    let held_us = (holds.held_ms * 1000.0).round() as u64;
    WireHolds {
        held: holds.held,
        held_us,
        expired: holds.expired,
    }
}

impl Shared {
    /// Answers a call that moves no device bytes; `None` for one that does.
    fn answer(&self, call: TierCall) -> Option<TierReply> {
        Some(match call {
            TierCall::PollExports {
                releases,
                unpublished,
            } => TierReply::Released {
                requests: self
                    .export
                    .as_ref()
                    .map_or_else(Vec::new, |e| lock(e).poll(&releases, &unpublished)),
            },
            TierCall::Lookup { keys, asks, hint } => TierReply::Presence {
                masks: self.backend.as_ref().map_or_else(Vec::new, |backend| {
                    let (held, others): (Vec<_>, Vec<_>) =
                        asks.into_iter().partition(|a| a.leaf < self.held_leaves);
                    let mut presence =
                        backend.lookup(0, &query_from_call(&keys, &held), hint.as_deref());
                    for ask in others {
                        for &page in &ask.pages {
                            presence.set(engine_kv::pool::LeafId(ask.leaf), page);
                        }
                    }
                    presence.masks
                }),
            },
            TierCall::Touch {
                request,
                mut leaves,
            } => {
                if let Some(backend) = &self.backend {
                    leaves.retain(|(leaf, _)| *leaf < self.held_leaves);
                    backend.touch(0, &touch_from_call(request, &leaves), &Vec::new());
                }
                TierReply::Accepted
            }
            TierCall::Poll => {
                let mut done = std::mem::take(&mut *lock(&self.refused));
                let mut holds = WireHolds::default();
                if let Some(backend) = &self.backend {
                    done.extend(backend.poll().into_iter().map(|c| match c {
                        engine_kv::TierCompletion::Load {
                            id,
                            ok,
                            landed,
                            remote,
                            ..
                        } => TierDone {
                            load: true,
                            id: id.0,
                            ok,
                            landed: landed.into_iter().map(|(leaf, n)| (leaf.0, n)).collect(),
                            remote: remote.into_iter().map(|(leaf, p)| (leaf.0, p)).collect(),
                        },
                        engine_kv::TierCompletion::Save { id, ok, .. } => TierDone {
                            load: false,
                            id: id.0,
                            ok,
                            landed: Vec::new(),
                            remote: Vec::new(),
                        },
                    }));
                    // Read after the poll, which releases held saves.
                    holds = wire_holds(&backend.writeback_holds());
                }
                TierReply::Completions { done, holds }
            }
            TierCall::Load { .. } | TierCall::Save { .. } | TierCall::Export { .. } => return None,
        })
    }

    fn refuse(&self, done: TierDone) {
        lock(&self.refused).push(done);
    }

    /// Posts the saves of this stage's leaves as one batch; the device has
    /// finished the steps that wrote them, or the backend orders the copies
    /// behind them.
    fn save(&self, items: &[WireSaveItem]) -> TierReply {
        if let Some(backend) = &self.backend {
            for item in items {
                if item.leaf < self.held_leaves {
                    backend.start_save(0, &save_from_wire(item));
                } else {
                    self.refuse(TierDone {
                        load: false,
                        id: item.id,
                        ok: true,
                        landed: Vec::new(),
                        remote: Vec::new(),
                    });
                }
            }
            backend.flush_saves(0);
        } else {
            for it in items {
                self.refuse(TierDone {
                    load: false,
                    id: it.id,
                    ok: false,
                    landed: Vec::new(),
                    remote: Vec::new(),
                });
            }
        }
        TierReply::Accepted
    }
}

/// Serves the stage's off-device tier calls on its tier thread.
struct TierThreadService {
    shared: Shared,
}

impl TierService for TierThreadService {
    fn serve(&mut self, call: &[u8], queued: Duration) -> Result<Vec<u8>, String> {
        instrumented(call, queued, |call| {
            self.shared
                .answer(call)
                .ok_or_else(|| "a load, save or export reached the tier thread".to_owned())
        })
    }
}

/// Decodes `call`, serves it with `serve` under its probes and profiler
/// range, and encodes the reply.
fn instrumented(
    call: &[u8],
    queued: Duration,
    serve: impl FnOnce(TierCall) -> Result<TierReply, String>,
) -> Result<Vec<u8>, String> {
    let call = decode::<TierCall>(call)?;
    let (queue, serving) = probes(&call);
    probe::record_elapsed(queue, queued);
    let reply = {
        // A call on the execution thread runs while a plan computes, so a
        // slow one can outlast it and delay the next; name it on the
        // timeline.
        let _range = engine_core::nvtx::Range::with_dynamic_name(
            || format!("pp.tier {}", describe(&call)),
            engine_core::nvtx::color::EXECUTOR_EXECUTE,
        );
        let _serving = probe::time(serving);
        serve(call)
    };
    // Nothing else reports a stage's probes: it runs no scheduler.
    probe::maybe_report();
    encode(&reply?)
}

impl<E: StageExecution> TieredStage<E> {
    /// `tier` is `None` when the stage serves without one; it then reports
    /// every lookup as a miss and every transfer as failed, so the
    /// coordinator recomputes rather than trusting a partial tier.
    pub fn new(inner: E, tier: Option<StageTier>) -> Self {
        let (backend, registered, held_leaves, orders_saves) = match tier {
            Some(t) => (
                Some(t.backend),
                Some(t.registered),
                t.held_leaves,
                t.orders_saves,
            ),
            None => (None, None, 0, false),
        };
        Self {
            inner,
            shared: Shared {
                backend,
                held_leaves,
                orders_saves,
                refused: Arc::default(),
                export: None,
            },
            registered,
            fences: std::collections::HashMap::new(),
            completed: 0,
            passed: 0,
            launched: false,
        }
    }

    /// Serves `--disagg-export` exports through `export`.
    #[must_use]
    pub fn with_export(mut self, export: super::export::StageExport) -> Self {
        self.shared.export = Some(Arc::new(Mutex::new(export)));
        self
    }

    fn serve(&mut self, call: TierCall) -> Result<TierReply, String> {
        Ok(match call {
            TierCall::Export {
                request,
                tokens,
                tables,
                reservation,
                lease_ms,
                media_digest,
            } => {
                let export = self
                    .shared
                    .export
                    .clone()
                    .ok_or("this pipeline stage does not export")?;
                // Every stage computed the prompt (its last chunk committed);
                // the device may still be finishing that step.
                match self.fences.remove(&request) {
                    Some(fence) => self.pass(fence),
                    None => self.inner.synchronize(),
                }
                TierReply::Exported {
                    handle: lock(&export).export(
                        request,
                        &tokens,
                        &tables,
                        &reservation,
                        lease_ms,
                        &media_digest,
                    )?,
                }
            }
            TierCall::Load {
                id,
                request,
                items,
                hint,
            } => {
                match &self.shared.backend {
                    Some(backend) => {
                        let items: Vec<_> = items
                            .into_iter()
                            .filter(|it| it.leaf < self.shared.held_leaves)
                            .collect();
                        if items.is_empty() {
                            self.shared.refuse(TierDone {
                                load: true,
                                id,
                                ok: true,
                                landed: Vec::new(),
                                remote: Vec::new(),
                            });
                        } else {
                            // The landing pages' previous owner retired, but
                            // its last step may still be running on the device.
                            self.inner.synchronize();
                            backend.start_load(
                                0,
                                &load_from_call(id, request, &items),
                                hint.as_deref(),
                            );
                        }
                    }
                    None => self.shared.refuse(TierDone {
                        load: true,
                        id,
                        ok: false,
                        landed: Vec::new(),
                        remote: Vec::new(),
                    }),
                }
                TierReply::Accepted
            }
            TierCall::Save { items, requests } => {
                if self.shared.backend.is_some() && !self.shared.orders_saves {
                    // The coordinator saves a page only once every stage ran
                    // the step that wrote it, and this thread already returned
                    // from that step; the device may still be finishing it.
                    // Wait for the committing requests' latest steps alone.
                    // A save that names no step, such as one of write-backs
                    // alone, waits for the steps completed here: its pages
                    // were written by one of them or by a finished load.
                    match requests.iter().filter_map(|r| self.fences.get(r)).max() {
                        Some(&fence) => self.pass(fence),
                        None if self.completed != 0 => self.pass(self.completed),
                        None => self.inner.synchronize(),
                    }
                }
                self.shared.save(&items)
            }
            call => self.shared.answer(call).ok_or("an unrouted PP tier call")?,
        })
    }

    /// Returns once the steps `fence` marks have finished, at once if it or
    /// a later fence already passed.
    fn pass(&mut self, fence: u64) {
        if fence > self.passed {
            self.inner.wait_fence(fence);
            self.passed = fence;
        }
    }

    /// Waits (bounded) for posted transfers, then drops the connectors before
    /// the arena they registered goes away. The tier thread has stopped.
    fn settle(&mut self) {
        if let Some(export) = self.shared.export.take() {
            let deadline = std::time::Instant::now() + DRAIN_DEADLINE;
            while lock(&export).pending() && std::time::Instant::now() < deadline {
                let _ = lock(&export).poll(&[], &[]);
                std::thread::sleep(Duration::from_millis(10));
            }
            if lock(&export).pending() {
                // A reader may still read the arena: keep its registration.
                tracing::warn!("PP stage exports did not settle before the drain deadline");
                std::mem::forget(export);
            }
        }
        let (Some(registered), Some(backend)) =
            (self.registered.take(), self.shared.backend.take())
        else {
            return;
        };
        let deadline = std::time::Instant::now() + DRAIN_DEADLINE;
        while backend.in_flight() != (0, 0) {
            if std::time::Instant::now() >= deadline {
                tracing::warn!(
                    in_flight = ?backend.in_flight(),
                    "PP stage dKV transfers did not settle before the drain deadline"
                );
                break;
            }
            let _ = backend.poll();
            std::thread::sleep(Duration::from_millis(1));
        }
        // The connectors go before the fabric they registered on.
        drop(backend);
        drop(registered);
    }
}

impl<E: StageExecution> StageExecution for TieredStage<E> {
    fn execute(&mut self, plan: &PipelinePlan) -> Result<Option<PipelineSamples>, String> {
        self.complete(plan, None)
    }

    fn launch(&mut self, plan: &PipelinePlan) -> Result<(), String> {
        self.inner.launch(plan)?;
        self.launched = true;
        Ok(())
    }

    fn complete(
        &mut self,
        plan: &PipelinePlan,
        next: Option<&PipelinePlan>,
    ) -> Result<Option<PipelineSamples>, String> {
        let saves_wait = self.shared.backend.is_some() && !self.shared.orders_saves;
        // A launched plan's forward is queued, and the inner stage may start
        // `next` behind it before it returns, so a fence now marks this plan
        // and not `next`. A plan the inner stage launches here is marked only
        // by the fence after it.
        let before = if std::mem::take(&mut self.launched) && saves_wait {
            self.inner.record_fence()
        } else {
            0
        };
        let result = self.inner.complete(plan, next)?;
        // The fence follows any part of `next` the inner stage started, so a
        // transfer waiting on it waits for both plans.
        if self.shared.export.is_some() || self.shared.backend.is_some() {
            let fence = self.inner.record_fence();
            if fence != 0 {
                // A request that never exports (cancelled) leaves its entry;
                // a missing entry only costs a device synchronize.
                if self.fences.len() > MAX_TRACKED_FENCES {
                    self.fences.clear();
                }
                for row in &plan.rows {
                    self.fences.insert(row.request_id, fence);
                }
                if saves_wait {
                    self.completed = if before == 0 { fence } else { before };
                }
            }
        }
        Ok(result)
    }

    fn drain(&mut self) -> Result<(), String> {
        self.settle();
        self.inner.drain()
    }

    fn tier(&mut self, call: &[u8], queued: Duration) -> Result<Vec<u8>, String> {
        instrumented(call, queued, |call| self.serve(call))
    }

    fn tier_service(&mut self) -> Option<Box<dyn TierService>> {
        Some(Box::new(TierThreadService {
            shared: self.shared.clone(),
        }))
    }

    fn synchronize(&mut self) {
        self.inner.synchronize();
    }

    fn record_fence(&mut self) -> u64 {
        self.inner.record_fence()
    }

    fn wait_fence(&mut self, fence: u64) {
        self.inner.wait_fence(fence);
    }
}

/// A tier call's queue-wait and service probes.
fn probes(call: &TierCall) -> (Probe, Probe) {
    match call {
        TierCall::Lookup { .. } => (Probe::PpTierQueueLookup, Probe::PpTierServeLookup),
        TierCall::Load { .. } => (Probe::PpTierQueueLoad, Probe::PpTierServeLoad),
        TierCall::Save { .. } => (Probe::PpTierQueueSave, Probe::PpTierServeSave),
        TierCall::Poll => (Probe::PpTierQueuePoll, Probe::PpTierServePoll),
        TierCall::Touch { .. } => (Probe::PpTierQueueTouch, Probe::PpTierServeTouch),
        TierCall::Export { .. } => (Probe::PpTierQueueExport, Probe::PpTierServeExport),
        TierCall::PollExports { .. } => {
            (Probe::PpTierQueuePollExports, Probe::PpTierServePollExports)
        }
    }
}

/// A tier call's kind and size, for its profiler range.
fn describe(call: &TierCall) -> String {
    match call {
        TierCall::Lookup { keys, asks, .. } => format!(
            "lookup keys={} pages={}",
            keys.len(),
            asks.iter().map(|a| a.pages.len()).sum::<usize>()
        ),
        TierCall::Load { request, items, .. } => {
            format!("load request={request} blocks={}", items.len())
        }
        TierCall::Save { items, .. } => format!("save blocks={}", items.len()),
        TierCall::Poll => "poll".to_owned(),
        TierCall::Touch { request, .. } => format!("touch request={request}"),
        TierCall::Export { request, .. } => format!("export request={request}"),
        TierCall::PollExports {
            releases,
            unpublished,
        } => format!(
            "poll_exports releases={} unpublished={}",
            releases.len(),
            unpublished.len()
        ),
    }
}

/// The store hash a stage's dKV share keys on: the stage's
/// layout and layer range beside the pipeline's `identity`. The single
/// construction `bring_up` hashes with; the identity tests hash through it
/// too, so they pin the share a stage actually keys.
#[cfg(feature = "dkv")]
fn share_hash(
    layout: &engine_kv::FabricLayout,
    layers: (usize, usize),
    identity: &StageIdentity<'_>,
) -> u64 {
    engine_dkv::fabric_glue::kv_config_hash_for_layout(
        layout,
        1,
        Some(layers),
        Some(&identity.hash_input()),
    )
}

/// Brings up the stage's dKV tier over its arena: one connector per cacheable
/// leaf, the arena registered on a fabric of its own, the store keyed by this
/// stage's `layers` and the pipeline's `identity`. With `decoders`'
/// shares, a page the stage's own share misses is read from the decoder share
/// that held the most of it, each leaf's layers of it only. Every share's
/// loads take `load_guard`'s bounds. The stage connects to its dKV at
/// `endpoint` and names `advertise_endpoint` for its share in its hand-offs,
/// the address a decoder on another node reaches that dKV at.
///
/// # Errors
/// Any bring-up failure; the stage then serves without a tier. A decoder
/// share that cannot come up is left out, and with none the stage reads its
/// own share alone.
#[cfg(feature = "dkv")]
#[allow(clippy::too_many_arguments)] // each is one fact of the stage's tier
pub fn bring_up(
    rt: &dyn engine_core::RuntimeBridge,
    cache: &UnifiedKvCache,
    identity: &StageIdentity<'_>,
    endpoint: &str,
    advertise_endpoint: &str,
    (stage, layers): (usize, (usize, usize)),
    switches: super::startup::DkvSwitches,
    decoders: Vec<DecoderRead<'_>>,
    load_guard: engine_dkv::DkvLoadGuard,
) -> Result<StageTier, String> {
    use engine_disagg::nixl::{Fabric, FabricConfig, Topology};

    let tenant_id = std::env::var("MODULAR_DKV_TENANT_ID").unwrap_or_default();
    if tenant_id.is_empty() {
        return Err("MODULAR_DKV_TENANT_ID is unset; the dKV server rejects the handshake".into());
    }
    let layout = cache.fabric_layout();
    let page_manager_page_bytes =
        engine_dkv::fabric_glue::page_manager_page_bytes_for_layout(&layout);
    let arena = crate::dkv_arena_memory(&cache.backed_arena_tensor(rt, 0))?;
    let stream = rt.compute_stream_handle(0);
    let single = crate::unified_boot::arena_single_allocation();
    let buffers = engine_dkv::fabric_glue::replica_buffers(&layout, &[(0, arena)], single)?;
    let streams = if stream == 0 {
        std::collections::HashMap::new()
    } else {
        std::collections::HashMap::from([(0, stream)])
    };
    let (mut control_plane, reader_planes) = control_planes(
        &layout,
        endpoint,
        tenant_id,
        streams,
        switches,
        decoders.iter().map(|decoder| decoder.share),
        load_guard,
    );
    let reader_buffers = (!decoders.is_empty()).then(|| buffers.clone());
    control_plane.page_manager_page_bytes = page_manager_page_bytes;
    // The share keys on the pipeline's identity beside the stage's layer
    // range: a stage restarting on a revised checkpoint or draft rekeys (the
    // store purges the old share) instead of reattaching KV the old bytes
    // wrote, and the layer range keeps two stages of one pipeline on
    // distinct shares — and, the canonical form folding `pipeline_layers`
    // only for a stage, a stage's share never aliases a decoder's.
    control_plane.kv_config_hash = share_hash(&layout, layers, identity);
    // One device's buffers (device 0 above), so the advertised block sizes
    // are the whole block's. The complete engine records its decoder share
    // only when every replica holds one shard for the same reason.
    let share = own_share(
        advertise_endpoint,
        &control_plane,
        engine_dkv::share_groups(&buffers, &control_plane),
    );
    let fabric = Fabric::new(FabricConfig {
        name_prefix: "mach-pp-dkv".to_owned(),
        backend: None,
        devices: vec![0],
        topology: Topology::PerDevice,
        listen: false,
        libfabric_post_queue_size: None,
    })
    .map_err(|err| format!("building the NIXL fabric: {err}"))?;
    let own = engine_dkv::ConnectorStore::bring_up(
        &[(buffers, control_plane)],
        cache.plan().leaves.len(),
        Some(&fabric),
    )
    .map_err(|e| e.to_string())?;
    if let Some(page) = page_manager_page_bytes {
        engine_dkv::fabric_glue::log_page_manager_page_choice(&layout, page);
    }
    let leaves = cache.plan().leaves.len();
    // Each reader comes up on a thread of its own, so a decoder whose dKV
    // does not answer holds up the stage's boot for one admission budget
    // rather than one per named share.
    let readers: Vec<_> = match &reader_buffers {
        None => Vec::new(),
        Some(buffers) => std::thread::scope(|scope| {
            let started: Vec<_> = (decoders.into_iter().zip(reader_planes))
                .map(|(DecoderRead { share, slices }, plane)| {
                    let (layout, fabric) = (&layout, &fabric);
                    let started = std::thread::Builder::new()
                        .name("mach-pp-dkv-share".to_owned())
                        .spawn_scoped(scope, move || {
                            slices
                                .and_then(|slices| {
                                    decoder_reader(layout, buffers, plane, share, &slices)
                                })
                                .and_then(|(buffers, plane)| {
                                    engine_dkv::ConnectorStore::bring_up(
                                        &[(buffers, plane)],
                                        leaves,
                                        Some(fabric),
                                    )
                                    .map_err(|e| e.to_string())
                                })
                        });
                    (share, started)
                })
                .collect();
            (started.into_iter().enumerate())
                .filter_map(|(at, (share, started))| {
                    started
                        .map_err(|e| e.to_string())
                        .and_then(|reader| {
                            reader
                                .join()
                                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                        })
                        .inspect(|_| {
                            tracing::info!(
                                stage,
                                share = at,
                                endpoint = %share.endpoint,
                                kv_config_hash = share.kv_config_hash,
                                "the stage reads its layers of the decoder's dKV share past its own"
                            );
                        })
                        .inspect_err(|error| {
                            tracing::warn!(
                                stage,
                                share = at,
                                endpoint = %share.endpoint,
                                %error,
                                "the decoder's dKV share did not come up; the stage reads without it"
                            );
                        })
                        .ok()
                        .map(|reader| DecoderShareReader::new(reader, at))
                })
                .collect()
        }),
    };
    let held_leaves = u16::try_from(cache.plan().leaves.len()).map_err(|e| e.to_string())?;
    let mask = engine_dkv::fabric_glue::cacheable_mask(&layout);
    Ok(if readers.is_empty() {
        tier_over(own, mask, fabric, held_leaves, share)
    } else {
        tier_over(
            engine_dkv::ChainedStore::new(own, engine_dkv::ShareSet::new(readers)),
            mask,
            fabric,
            held_leaves,
            share,
        )
    })
}

/// The stage's own share as a decoder's reader attaches to it, which its
/// export names on every hand-off, at `endpoint`, the address the decoder
/// reaches the stage's dKV at, with the `groups` its connectors advertise:
/// the decoder can derive neither the hash, which folds this stage's layer
/// range and executable, nor the padded blocks.
#[cfg(feature = "dkv")]
fn own_share(
    endpoint: &str,
    plane: &engine_dkv::DkvControlPlane,
    groups: Vec<engine_dkv::DkvShareGroup>,
) -> engine_disagg::DkvShare {
    engine_disagg::DkvShare {
        endpoint: endpoint.to_owned(),
        tenant_id: plane.tenant_id.clone(),
        kv_config_hash: plane.kv_config_hash,
        groups: groups.into_iter().map(wire_group).collect(),
    }
}

/// `group` as a hand-off names it. engine-disagg does not depend on
/// engine-dkv, so its wire type mirrors engine-dkv's field for field.
#[cfg(feature = "dkv")]
fn wire_group(group: engine_dkv::DkvShareGroup) -> engine_disagg::ShareGroup {
    engine_disagg::ShareGroup {
        id: group.id,
        block_bytes: group.block_bytes,
        recency: group.recency,
    }
}

#[cfg(feature = "dkv")]
impl From<engine_dkv::DkvShareGroup> for DecoderGroup {
    fn from(group: engine_dkv::DkvShareGroup) -> Self {
        Self {
            id: group.id,
            block_bytes: group.block_bytes,
            recency: group.recency,
        }
    }
}

/// The control planes of the stage's own share and of a reader of each of
/// `decoders`' shares. All take `load_guard`, the bounds the coordinator's
/// flags set.
#[cfg(feature = "dkv")]
fn control_planes<'a>(
    layout: &engine_kv::FabricLayout,
    endpoint: &str,
    tenant_id: String,
    streams: std::collections::HashMap<u64, u64>,
    switches: super::startup::DkvSwitches,
    decoders: impl IntoIterator<Item = &'a DecoderShare>,
    load_guard: engine_dkv::DkvLoadGuard,
) -> (
    engine_dkv::DkvControlPlane,
    Vec<engine_dkv::DkvControlPlane>,
) {
    let readers = (decoders.into_iter())
        .map(|decoder| {
            let mut plane = engine_dkv::DkvControlPlane::new_with(
                decoder.endpoint.clone(),
                decoder.tenant.clone().unwrap_or_else(|| tenant_id.clone()),
                streams.clone(),
                vec![0],
            );
            plane.load_guard = load_guard;
            plane
        })
        .collect();
    let mut own = engine_dkv::fabric_glue::control_plane(
        layout,
        engine_dkv::DkvControlPlane::new_with(endpoint.to_owned(), tenant_id, streams, vec![0]),
    );
    own.tp_degree = 1;
    own.load_guard = load_guard;
    switches.apply(&mut own);
    (own, readers)
}

/// Brings up the stage's in-process host/disk tier over its arena: its own
/// pinned staging and disk directory, one connector over the stage's leaves,
/// recurrent rungs included (a hybrid's state offloads and reloads through
/// it, which dKV's tier never holds). The pinned region and the directory
/// live as long as the tier.
///
/// # Errors
/// A budget the machine cannot hold, a disk directory the tier cannot take,
/// or a runtime that cannot pin host memory.
pub fn bring_up_host(
    rt: &mut dyn engine_core::RuntimeBridge,
    cache: &UnifiedKvCache,
    tier: &engine_core::HostTierConfig,
    stage: usize,
) -> Result<StageTier, String> {
    use std::path::{Path, PathBuf};

    use engine_host_tier::HostDevice;

    let layout = cache.fabric_layout();
    // The disk level is on unless its cap is 0; an unset cap is twice the
    // device page pool.
    let disk_bytes = match tier.disk_max_bytes {
        Some(0) => None,
        Some(bytes) => Some(bytes),
        None => Some(2 * engine_host_tier::device_pool_bytes(&layout)),
    };
    let direct_io = tier.disk_direct_io;
    if direct_io && disk_bytes.is_none() {
        return Err("disk direct I/O is set with no disk level to apply it to".to_owned());
    }
    // Each stage keeps its own directory, so a configured one takes a
    // per-stage subdirectory and no two stages share slot files.
    let configured: Option<PathBuf> = tier
        .disk_dir
        .as_deref()
        .map(|dir| Path::new(dir).join(format!("stage-{stage}")));
    let offload_dir = disk_bytes
        .map(|_| engine_host_tier::OffloadDir::acquire(configured.as_deref()))
        .transpose()?;
    let disk = offload_dir
        .as_ref()
        .zip(disk_bytes)
        .map(|(dir, bytes)| (dir.path(), bytes));
    let alloc = tier.staging_alloc;
    engine_host_tier::check_capacity(
        tier.host_bytes,
        disk,
        alloc == engine_core::HostStagingAlloc::Driver,
    )?;
    // A stage process sees its one device as ordinal 0.
    let devices = vec![HostDevice {
        ordinal: 0,
        // SAFETY: a read-only address query, stored as an integer.
        arena_base: unsafe { rt.tensor_data(cache.arena_tensor(0)) } as usize,
        compute_stream: rt.compute_stream_handle(0),
    }];
    let replica = engine_host_tier::ReplicaShape::tp(1);
    let geometry =
        engine_host_tier::staging_geometry(&layout, &devices, replica, tier.host_bytes, direct_io)?;
    let mlock = tier.staging_mlock;
    if mlock && crate::compact_unevictable_allowed() == Some(true) {
        tracing::warn!(
            stage,
            "--host-staging-mlock locks the staging pages, but with \
             vm.compact_unevictable_allowed=1 (the kernel default) compaction still \
             migrates them; set it to 0 on the node for the lock to protect the region"
        );
    }
    let staged = geometry.bytes();
    let chunk_bytes = match alloc {
        engine_core::HostStagingAlloc::Registered => 0,
        engine_core::HostStagingAlloc::Driver => engine_host_tier::DRIVER_STAGING_CHUNK_BYTES,
    };
    let (region, placed) = rt
        .alloc_host_region(
            staged,
            geometry.huge_block_bytes,
            chunk_bytes,
            0,
            alloc,
            mlock,
        )
        .map_err(|e| format!("the runtime cannot allocate pinned host memory: {e}"))?;
    let chunks = engine_host_tier::staging_chunks(geometry, &placed.bases, placed.chunk_bytes);
    // Connector-only mode reads every hit from the last level, as on a
    // complete engine: the disk when there is one, else the host.
    let only_tier_hits = engine_kv::pool::EngineConfig::from_env().only_tier_hits;
    let store = engine_host_tier::HostTierStore::bring_up(
        &layout,
        &devices,
        replica,
        &chunks,
        disk,
        engine_host_tier::TierOptions {
            direct_io,
            encrypt: tier.disk_encryption,
            only_last_level: only_tier_hits && disk.is_some(),
            onload_lanes: tier
                .onload_lanes
                .unwrap_or(engine_host_tier::DEFAULT_ONLOAD_LANES),
            disk_workers: tier
                .disk_workers
                .unwrap_or(engine_host_tier::DEFAULT_DISK_WORKERS),
        },
    )?;
    store.report_transfer_bytes(Duration::from_secs(5), |(h2d, d2h, read, write)| {
        engine_telemetry::metrics::record_host_tier_transfer_bytes(h2d, d2h, read, write);
    });
    let served = engine_host_tier::served_mask(&layout);
    let leaves = served.iter().filter(|s| **s).count();
    let held_leaves = u16::try_from(cache.plan().leaves.len()).map_err(|e| e.to_string())?;
    tracing::info!(
        stage,
        leaves,
        host_bytes = staged,
        disk_dir = ?disk.map(|(dir, _)| dir.display().to_string()),
        disk_bytes = ?disk.map(|(_, bytes)| bytes),
        direct_io,
        "stage host/disk tier: one connector over the stage's leaves"
    );
    Ok(StageTier {
        backend: Arc::new(LeafTier::new(store, served)),
        registered: Box::new((region, offload_dir)),
        orders_saves: true,
        held_leaves,
        share: None,
    })
}

/// The stage's tier over `store`, which holds the `fabric` its connectors
/// registered on.
#[cfg(feature = "dkv")]
fn tier_over<S: engine_dkv::LeafStore + 'static>(
    store: S,
    cacheable: Vec<bool>,
    fabric: Arc<engine_disagg::nixl::Fabric>,
    held_leaves: u16,
    share: engine_disagg::DkvShare,
) -> StageTier {
    StageTier {
        backend: Arc::new(LeafTier::new(store, cacheable)),
        registered: Box::new(fabric),
        orders_saves: false,
        held_leaves,
        share: Some(share),
    }
}

/// The reader of a decoder's share, counting the lookups it answered and the
/// ones it could not (`max.pipeline.decoder_share_lookups`). A share that never
/// attaches answers none, which an operator can alert on.
///
/// It drops the request's cache hint: the hint names peers of the stage's own
/// share, which hold none of the decoder's blocks.
#[cfg(feature = "dkv")]
struct DecoderShareReader<R> {
    store: R,
    /// The share's place among the stage's `--dkv-decoder-share` flags, the
    /// `share` its lookups are counted under.
    share: usize,
    /// Counts one lookup's answers: [`record_decoder_share_lookups`], or a
    /// test's tally.
    count: CountLookups,
}

#[cfg(feature = "dkv")]
type CountLookups = fn(usize, &[Option<Vec<bool>>]);

#[cfg(feature = "dkv")]
impl<R> DecoderShareReader<R> {
    fn new(store: R, share: usize) -> Self {
        Self {
            store,
            share,
            count: record_decoder_share_lookups,
        }
    }
}

#[cfg(feature = "dkv")]
impl<R: engine_dkv::LeafStore> engine_dkv::LeafStore for DecoderShareReader<R> {
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[engine_dkv::LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        let answers = self.store.lookup_leaves(replica, asks, None);
        (self.count)(self.share, &answers);
        answers
    }

    /// Started on the inner store's runtime, as the inner store starts it,
    /// and counted when its answer is read.
    fn prefetch_leaves(
        &self,
        replica: u32,
        asks: &[engine_dkv::LeafLookup<'_>],
        _hint: Option<&[u8]>,
    ) -> Box<dyn engine_dkv::PendingLookup> {
        Box::new(CountedLookup {
            lookup: self.store.prefetch_leaves(replica, asks, None),
            share: self.share,
            count: self.count,
        })
    }

    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[engine_dkv::LeafPost<'_>],
        _hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn engine_dkv::StoreHandle>, engine_dkv::PostFailure>> {
        self.store.post_load_leaves(replica, loads, None)
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: engine_kv::pool::LeafId,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> Result<Box<dyn engine_dkv::StoreHandle>, engine_dkv::PostFailure> {
        self.store
            .post_save(replica, leaf, hashes, src, placement_keys)
    }
}

/// Counts a lookup of the decoder's share by how many of its leaves the
/// share answered.
#[cfg(feature = "dkv")]
fn record_decoder_share_lookups(share: usize, answers: &[Option<Vec<bool>>]) {
    let answered = answers.iter().filter(|answer| answer.is_some()).count() as u64;
    engine_telemetry::metrics::record_pipeline_decoder_share_lookups(
        share,
        answered,
        answers.len() as u64 - answered,
    );
}

/// A [`DecoderShareReader`] lookup started by `prefetch_leaves`, counted
/// as [`DecoderShareReader::lookup_leaves`] counts one when it is read.
#[cfg(feature = "dkv")]
struct CountedLookup {
    lookup: Box<dyn engine_dkv::PendingLookup>,
    share: usize,
    count: CountLookups,
}

#[cfg(feature = "dkv")]
impl engine_dkv::PendingLookup for CountedLookup {
    fn ready(&self) -> bool {
        self.lookup.ready()
    }

    fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
        let answers = self.lookup.wait();
        (self.count)(self.share, &answers);
        answers
    }

    fn abort(&self) {
        self.lookup.abort();
    }
}

/// The buffers and control plane of a reader of `decoder`'s share. It reads
/// into the stage's own pages of each leaf it slices, picked by pool leaf,
/// and keys them as the decoder does.
#[cfg(feature = "dkv")]
fn decoder_reader(
    layout: &engine_kv::FabricLayout,
    buffers: &engine_dkv::DkvDeviceBuffers,
    plane: engine_dkv::DkvControlPlane,
    decoder: &DecoderShare,
    slices: &[(LeafId, LayerSlice)],
) -> Result<(engine_dkv::DkvDeviceBuffers, engine_dkv::DkvControlPlane), String> {
    let units = engine_dkv::fabric_glue::leaf_units(layout);
    let read = read_units(
        &units.iter().map(|unit| unit.leaf).collect::<Vec<_>>(),
        slices,
    )?;
    let mut buffers = buffers.clone();
    buffers.groups = read
        .iter()
        .map(|&(i, _)| buffers.groups[i].clone())
        .collect();
    let read_leaves: Vec<_> = read.iter().map(|&(i, _)| units[i]).collect();
    let mut plane = plane.for_leaves(&read_leaves);
    plane.tp_degree = 1;
    plane.kv_config_hash = decoder.kv_config_hash;
    plane.sliced_read = Some(engine_dkv::DkvSlicedRead {
        writer_groups: (decoder.groups.iter())
            .map(|group| engine_dkv::DkvShareGroup {
                id: group.id,
                block_bytes: group.block_bytes,
                recency: group.recency,
            })
            .collect(),
        runs: (read.iter())
            .map(|(_, slice)| {
                (slice.spans().into_iter())
                    .map(|span| engine_dkv::DkvByteRun {
                        source: span.complete,
                        destination: span.slice,
                        len: span.len,
                    })
                    .collect()
            })
            .collect(),
        partial: false,
    });
    Ok((buffers, plane))
}

#[cfg(test)]
mod tests {
    use std::{collections::VecDeque, sync::Mutex};

    use engine_kv::{pool::LeafId, test_util::MemStore};
    use engine_pp::tier::{WireAsk, WireLoadItem, WireSaveItem, key_to_wire};
    use engine_proto::v1::PipelineRow;

    use super::*;

    /// The first stage's runner, as far as the device goes: with no receive
    /// to wait for, it queues `next`'s forward before `complete` returns.
    #[derive(Default)]
    struct Stage {
        syncs: usize,
        /// The work ids whose forwards the device queued, in order.
        queued: Vec<u64>,
        recorded: u64,
        /// The fences kept, oldest first, each with the forwards queued
        /// before it.
        fences: VecDeque<(u64, usize)>,
        /// Per fence wait, the forwards it waited for.
        waited: Vec<usize>,
    }
    impl Stage {
        fn queue(&mut self, plan: &PipelinePlan) {
            if !self.queued.contains(&plan.work_id) {
                self.queued.push(plan.work_id);
            }
        }
    }
    impl StageExecution for Stage {
        fn execute(&mut self, plan: &PipelinePlan) -> Result<Option<PipelineSamples>, String> {
            self.complete(plan, None)
        }
        fn launch(&mut self, plan: &PipelinePlan) -> Result<(), String> {
            self.queue(plan);
            Ok(())
        }
        fn complete(
            &mut self,
            plan: &PipelinePlan,
            next: Option<&PipelinePlan>,
        ) -> Result<Option<PipelineSamples>, String> {
            self.queue(plan);
            if let Some(next) = next {
                self.queue(next);
            }
            Ok(None)
        }
        fn drain(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn synchronize(&mut self) {
            self.syncs += 1;
        }
        fn record_fence(&mut self) -> u64 {
            self.recorded += 1;
            self.fences.push_back((self.recorded, self.queued.len()));
            self.recorded
        }
        /// As the runner: the first kept fence at or after `fence`, dropped
        /// with every older one once waited on. With none kept, the device.
        fn wait_fence(&mut self, fence: u64) {
            match self.fences.iter().position(|&(id, _)| id >= fence) {
                Some(kept) => {
                    self.waited.push(self.fences[kept].1);
                    self.fences.drain(..=kept);
                }
                None => self.syncs += 1,
            }
        }
    }

    /// Work `work`, a step of request `request`.
    fn plan(work: u64, request: u64) -> PipelinePlan {
        PipelinePlan {
            work_id: work,
            rows: vec![PipelineRow {
                request_id: request,
                ..PipelineRow::default()
            }],
            ..PipelinePlan::default()
        }
    }

    /// A stage tier over a store that holds leaf 0's page for key 7 and
    /// records what it was asked to move.
    fn store_tier(
        store: MemStore,
        orders_saves: bool,
        held_leaves: u16,
    ) -> (Arc<LeafTier<MemStore>>, StageTier) {
        store.hold(LeafId(0), [7]);
        let tier = Arc::new(LeafTier::new(store, vec![true, true]));
        let stage = StageTier {
            backend: tier.clone(),
            registered: Box::new(()),
            orders_saves,
            held_leaves,
            share: None,
        };
        (tier, stage)
    }

    fn call(stage: &mut TieredStage<Stage>, call: &TierCall) -> TierReply {
        decode(&stage.tier(&encode(call).unwrap(), Duration::ZERO).unwrap()).unwrap()
    }

    fn lookup() -> TierCall {
        TierCall::Lookup {
            keys: vec![key_to_wire(7), key_to_wire(8)],
            asks: vec![
                WireAsk {
                    leaf: 0,
                    pages: vec![0, 1],
                },
                WireAsk {
                    leaf: 1,
                    pages: vec![0],
                },
            ],
            hint: None,
        }
    }

    fn load() -> TierCall {
        TierCall::Load {
            id: 3,
            request: 1,
            items: vec![WireLoadItem {
                leaf: 0,
                key: key_to_wire(7),
                page_index: 0,
                dst: 5,
            }],
            hint: None,
        }
    }

    fn save() -> TierCall {
        save_of(vec![1])
    }

    /// A save of one page that commits `requests`' latest steps, or a
    /// write-back when it commits none.
    fn save_of(requests: Vec<u64>) -> TierCall {
        TierCall::Save {
            items: vec![WireSaveItem {
                id: 9,
                leaf: 0,
                key: key_to_wire(8),
                page_index: 1,
                src: 6,
                placement_key: 0,
                parent: None,
                writeback: requests.is_empty(),
            }],
            requests,
        }
    }

    /// The router's hint reaches the stage's tier on both the lookup and
    /// the load, so a stage can read pages from the peers it names.
    #[test]
    fn a_stage_passes_the_request_hint_to_its_tier() {
        let (store, tier) = store_tier(MemStore::default(), false, 2);
        let mut stage = TieredStage::new(Stage::default(), Some(tier));
        let hint = br#"{"version":2}"#.to_vec();
        let with_hint = |call: TierCall| match call {
            TierCall::Lookup { keys, asks, .. } => TierCall::Lookup {
                keys,
                asks,
                hint: Some(hint.clone()),
            },
            TierCall::Load {
                id, request, items, ..
            } => TierCall::Load {
                id,
                request,
                items,
                hint: Some(hint.clone()),
            },
            other => other,
        };
        call(&mut stage, &lookup());
        call(&mut stage, &with_hint(lookup()));
        call(&mut stage, &with_hint(load()));
        assert_eq!(
            *store.store().hints.lock().unwrap(),
            vec![
                ("lookup", None),
                ("lookup", Some(hint.clone())),
                ("load", Some(hint)),
            ]
        );
    }

    #[test]
    fn a_tier_range_names_the_call_and_its_size() {
        assert_eq!(describe(&lookup()), "lookup keys=2 pages=3");
        assert_eq!(describe(&load()), "load request=1 blocks=1");
        assert_eq!(describe(&save()), "save blocks=1");
        assert_eq!(describe(&TierCall::Poll), "poll");
    }

    #[test]
    fn a_stage_answers_from_its_tier_and_moves_bytes_only_once_the_device_is_idle() {
        let (store, tier) = store_tier(MemStore::default(), false, 2);
        let mut stage = TieredStage::new(Stage::default(), Some(tier));
        assert_eq!(
            call(&mut stage, &lookup()),
            TierReply::Presence { masks: vec![0b01] }
        );
        assert_eq!(call(&mut stage, &load()), TierReply::Accepted);
        assert_eq!(store.store().loads.lock().unwrap()[0][0].2, [5]);
        assert_eq!(stage.inner.syncs, 1);
        assert_eq!(call(&mut stage, &save()), TierReply::Accepted);
        assert_eq!(stage.inner.syncs, 2);
        assert_eq!(store.store().saves.lock().unwrap()[0].3, 6);
        assert_eq!(
            call(&mut stage, &TierCall::Poll),
            TierReply::Completions {
                done: vec![
                    TierDone {
                        load: true,
                        id: 3,
                        ok: true,
                        landed: Vec::new(),
                        remote: Vec::new(),
                    },
                    TierDone {
                        load: false,
                        id: 9,
                        ok: true,
                        landed: Vec::new(),
                        remote: Vec::new(),
                    },
                ],
                holds: WireHolds::default(),
            }
        );
        stage.drain().unwrap();
        assert!(stage.shared.backend.is_none() && stage.registered.is_none());
    }

    /// A save that commits no step waits for the steps the stage completed,
    /// once, and neither for the plan the first stage started behind them nor
    /// for the whole device. A plan `complete` launches itself is covered by
    /// the fence after it.
    #[test]
    fn a_save_that_commits_nothing_waits_for_completed_steps_not_the_plan_in_flight() {
        let (_, tier) = store_tier(MemStore::default(), false, 2);
        let mut stage = TieredStage::new(Stage::default(), Some(tier));
        let plans: Vec<_> = (0..3).map(|work| plan(work, work + 1)).collect();
        for (plan, next) in plans.iter().zip(&plans[1..]) {
            stage.launch(plan).unwrap();
            stage.complete(plan, Some(next)).unwrap();
        }
        stage.launch(&plans[2]).unwrap();
        assert_eq!(stage.inner.queued, [0, 1, 2], "plan 2 is in flight");
        call(&mut stage, &save_of(Vec::new()));
        call(&mut stage, &save_of(Vec::new()));
        // Plan 0's step, which the first wait covered.
        call(&mut stage, &save_of(vec![1]));
        assert_eq!(stage.inner.syncs, 0);
        assert_eq!(stage.inner.waited, [2], "plans 0 and 1, once");
        stage.complete(&plans[2], None).unwrap();
        stage.execute(&plan(3, 4)).unwrap();
        call(&mut stage, &save_of(Vec::new()));
        assert_eq!(stage.inner.syncs, 0);
        assert_eq!(stage.inner.waited, [2, 4], "through plan 3");
    }

    /// A tier that orders its own copies is served its saves with no device
    /// wait; they still run on the execution thread, never the tier thread.
    #[test]
    fn a_tier_that_orders_its_own_copies_saves_without_a_device_wait() {
        let (store, tier) = store_tier(MemStore::default(), true, 2);
        let mut stage = TieredStage::new(Stage::default(), Some(tier));
        assert_eq!(call(&mut stage, &save()), TierReply::Accepted);
        assert_eq!(stage.inner.syncs, 0);
        assert_eq!(store.store().saves.lock().unwrap()[0].3, 6);
        let mut service = stage.tier_service().unwrap();
        assert!(
            service
                .serve(&encode(&save()).unwrap(), Duration::ZERO)
                .is_err()
        );
    }

    /// The tier thread answers lookups and polls from the same tier, and a
    /// poll there reports what the execution thread settled without the
    /// backend; loads, saves and exports never run there.
    #[test]
    fn the_tier_thread_answers_lookups_and_polls_and_moves_no_bytes() {
        let (store, tier) = store_tier(MemStore::default(), false, 2);
        let mut stage = TieredStage::new(Stage::default(), Some(tier));
        let mut service = stage.tier_service().unwrap();
        let mut ask = |call: &TierCall| -> Result<TierReply, String> {
            decode(&service.serve(&encode(call).unwrap(), Duration::ZERO)?)
        };
        assert_eq!(
            ask(&lookup()),
            Ok(TierReply::Presence { masks: vec![0b01] })
        );
        assert!(ask(&load()).is_err());
        assert!(ask(&save()).is_err());
        assert!(store.store().loads.lock().unwrap().is_empty());
        // A load of a leaf this stage does not hold settles on the
        // execution thread without the backend.
        let elsewhere = TierCall::Load {
            id: 3,
            request: 1,
            items: vec![WireLoadItem {
                leaf: 2,
                key: key_to_wire(7),
                page_index: 0,
                dst: 5,
            }],
            hint: None,
        };
        assert_eq!(call(&mut stage, &elsewhere), TierReply::Accepted);
        assert_eq!(
            ask(&TierCall::Poll),
            Ok(TierReply::Completions {
                done: vec![TierDone {
                    load: true,
                    id: 3,
                    ok: true,
                    landed: Vec::new(),
                    remote: Vec::new(),
                }],
                holds: WireHolds::default(),
            })
        );
    }

    #[test]
    fn a_stage_answers_for_a_leaf_only_another_stage_holds_as_present_and_done() {
        let (store, tier) = store_tier(MemStore::default(), false, 1);
        let mut stage = TieredStage::new(Stage::default(), Some(tier));
        // Leaf 1 is another stage's: present wherever asked, so the holder's
        // answer decides the joint one.
        assert_eq!(
            call(&mut stage, &lookup()),
            TierReply::Presence { masks: vec![0b11] }
        );
        let others = |call: TierCall| match call {
            TierCall::Load {
                id,
                request,
                items,
                hint,
            } => TierCall::Load {
                id,
                request,
                items: items
                    .into_iter()
                    .map(|it| WireLoadItem { leaf: 1, ..it })
                    .collect(),
                hint,
            },
            TierCall::Save { items, requests } => TierCall::Save {
                items: items
                    .into_iter()
                    .map(|it| WireSaveItem { leaf: 1, ..it })
                    .collect(),
                requests,
            },
            other => other,
        };
        assert_eq!(call(&mut stage, &others(load())), TierReply::Accepted);
        assert_eq!(call(&mut stage, &others(save())), TierReply::Accepted);
        assert!(store.store().loads.lock().unwrap().is_empty());
        assert!(store.store().saves.lock().unwrap().is_empty());
        assert_eq!(
            call(&mut stage, &TierCall::Poll),
            TierReply::Completions {
                done: vec![
                    TierDone {
                        load: true,
                        id: 3,
                        ok: true,
                        landed: Vec::new(),
                        remote: Vec::new(),
                    },
                    TierDone {
                        load: false,
                        id: 9,
                        ok: true,
                        landed: Vec::new(),
                        remote: Vec::new(),
                    },
                ],
                holds: WireHolds::default(),
            }
        );
    }

    /// A short load reports each leaf's landed run, for the coordinator to
    /// join across stages.
    #[test]
    fn a_short_load_reports_the_landed_run_of_each_leaf() {
        let (_store, tier) = store_tier(
            MemStore {
                short_loads: Mutex::new(Some(vec![(LeafId(0), 1)])),
                ..MemStore::default()
            },
            false,
            2,
        );
        let mut stage = TieredStage::new(Stage::default(), Some(tier));
        assert_eq!(call(&mut stage, &load()), TierReply::Accepted);
        assert_eq!(
            call(&mut stage, &TierCall::Poll),
            TierReply::Completions {
                done: vec![TierDone {
                    load: true,
                    id: 3,
                    ok: false,
                    landed: vec![(0, 1)],
                    remote: Vec::new(),
                }],
                holds: WireHolds::default(),
            }
        );
    }

    #[test]
    fn a_stage_without_a_tier_misses_and_fails_every_transfer() {
        let mut stage = TieredStage::new(Stage::default(), None);
        assert_eq!(
            call(&mut stage, &lookup()),
            TierReply::Presence { masks: vec![] }
        );
        assert_eq!(call(&mut stage, &load()), TierReply::Accepted);
        assert_eq!(call(&mut stage, &save()), TierReply::Accepted);
        assert_eq!(stage.inner.syncs, 0);
        assert_eq!(
            call(&mut stage, &TierCall::Poll),
            TierReply::Completions {
                done: vec![
                    TierDone {
                        load: true,
                        id: 3,
                        ok: false,
                        landed: Vec::new(),
                        remote: Vec::new(),
                    },
                    TierDone {
                        load: false,
                        id: 9,
                        ok: false,
                        landed: Vec::new(),
                        remote: Vec::new(),
                    },
                ],
                holds: WireHolds::default(),
            }
        );
        assert!(stage.tier(b"garbage", Duration::ZERO).is_err());
    }
}

/// A stage's dKV control planes.
#[cfg(all(test, feature = "dkv"))]
mod identity_tests {
    use engine_core::{Dtype, LeafDeclKind, LeafId};
    use engine_kv::{FabricLayout, FabricLeaf};

    use super::{DecoderShare, control_planes};

    /// The geometry every stage of one pipeline shares: one FP8 full leaf of
    /// 128-token pages, as a stage's real layout carries.
    fn layout() -> FabricLayout {
        FabricLayout {
            arena_len: 1 << 32,
            page_size: 128,
            leaves: vec![FabricLeaf {
                leaf: LeafId(0),
                name: "msa".into(),
                kind: LeafDeclKind::Full,
                carries_state: false,
                cacheable: true,
                replicated_across_tp: false,
                page_bytes: 1 << 20,
                data_bytes: 1 << 20,
                blocks: 8,
                offset: 0,
                len: 8 << 20,
                ratio: 4,
                row_bytes: 2048,
                rows_per_page: 8,
                dtype: Dtype::Float8E4M3fn,
                window_tokens: 0,
            }],
        }
    }

    /// The stage's own plane and a reader per named decoder share, in the
    /// order named, all take the stage's load guard rather than engine-dkv's
    /// defaults.
    #[test]
    fn every_one_of_a_stages_control_planes_takes_its_load_guard() {
        let guard = engine_dkv::DkvLoadGuard {
            timeout: std::time::Duration::from_millis(1_000),
            failure_threshold: 5,
            cooldown: std::time::Duration::from_millis(1_500),
            retry_shed_presence: true,
            max_pending_lookups: 0,
        };
        let decoder = |endpoint: &str| DecoderShare {
            endpoint: endpoint.into(),
            tenant: None,
            kv_config_hash: 7,
            groups: Vec::new(),
            handoff_digest: String::new(),
        };
        let two = [decoder("tcp://d1:7000"), decoder("tcp://d2:7000")];
        for decoders in [&two[..], &two[..1], &[]] {
            let (own, readers) = control_planes(
                &layout(),
                "ipc:///dkv",
                "tenant".into(),
                std::collections::HashMap::new(),
                crate::pipeline::startup::DkvSwitches::default(),
                decoders,
                guard,
            );
            assert_eq!(own.load_guard, guard);
            let endpoints: Vec<_> = readers
                .iter()
                .map(|plane| plane.block_store_endpoint.as_str())
                .collect();
            let named: Vec<_> = decoders
                .iter()
                .map(|share| share.endpoint.as_str())
                .collect();
            assert_eq!(endpoints, named, "a reader per named share, in order");
            assert!(readers.iter().all(|plane| plane.load_guard == guard));
        }
    }
}

/// The share a stage names in its hand-offs, as `bring_up` builds it.
#[cfg(all(test, feature = "dkv"))]
mod own_share_tests {
    use super::{DecoderGroup, own_share};

    #[test]
    fn a_stage_names_its_advertise_endpoint_tenant_hash_and_padded_groups() {
        let plane = engine_dkv::DkvControlPlane {
            tenant_id: "glm-prefill".into(),
            kv_config_hash: 0xfeed,
            block_store_endpoint: "ipc:///run/dkv.sock".into(),
            ..Default::default()
        };
        let groups = vec![
            engine_dkv::DkvShareGroup {
                id: 1,
                block_bytes: 4352,
                recency: 1,
            },
            engine_dkv::DkvShareGroup {
                id: 3,
                block_bytes: 640,
                recency: 2,
            },
        ];
        let share = own_share("tcp://[fd00::7]:5556", &plane, groups.clone());
        assert_eq!(
            share,
            engine_disagg::DkvShare {
                endpoint: "tcp://[fd00::7]:5556".into(),
                tenant_id: "glm-prefill".into(),
                kv_config_hash: 0xfeed,
                groups: vec![
                    engine_disagg::ShareGroup {
                        id: 1,
                        block_bytes: 4352,
                        recency: 1,
                    },
                    engine_disagg::ShareGroup {
                        id: 3,
                        block_bytes: 640,
                        recency: 2,
                    },
                ],
            },
            "the share names the advertised address, not the one the stage connects at"
        );
        assert!(share.is_attachable());
        assert_eq!(
            DecoderGroup::from(groups[1]),
            DecoderGroup {
                id: 3,
                block_bytes: 640,
                recency: 2,
            }
        );
    }

    /// engine-disagg cannot depend on dKV, so it mirrors dKV's recency bound:
    /// a share is attachable at every recency up to `RECENCY_RECURRENT`, which
    /// engine-dkv pins to the wire enum, and refused one past it. The group id
    /// range (`1..=u16::MAX`) is engine-disagg's own copy of dkv-connector's,
    /// checked here at its edges but not tied to it, and `MAX_SHARE_GROUPS`
    /// has no dKV counterpart.
    #[test]
    fn a_share_takes_dkvs_recencies_and_its_own_id_range() {
        assert_eq!(
            engine_disagg::MAX_SHARE_RECENCY,
            engine_dkv::RECENCY_RECURRENT
        );
        let plane = engine_dkv::DkvControlPlane {
            tenant_id: "glm-prefill".into(),
            kv_config_hash: 0xfeed,
            ..Default::default()
        };
        let share = |id, recency| {
            own_share(
                "tcp://[fd00::7]:5556",
                &plane,
                vec![engine_dkv::DkvShareGroup {
                    id,
                    block_bytes: 4352,
                    recency,
                }],
            )
        };
        let widest_id = i32::from(u16::MAX);
        for recency in 0..=engine_dkv::RECENCY_RECURRENT {
            assert!(share(1, recency).is_attachable(), "recency {recency}");
        }
        assert!(share(widest_id, engine_dkv::RECENCY_RECURRENT).is_attachable());
        assert!(!share(0, 1).is_attachable());
        assert!(!share(widest_id + 1, 1).is_attachable());
        assert!(!share(1, engine_dkv::RECENCY_RECURRENT + 1).is_attachable());
    }

    /// What `max.pipeline.decoder_share_lookups` counts: one lookup when its
    /// answer is read, and none for a lookup polled or dropped unread.
    #[cfg(feature = "dkv")]
    mod share_lookups {
        use std::{
            cell::RefCell,
            sync::{
                Arc,
                atomic::{AtomicBool, Ordering},
            },
        };

        use engine_dkv::{
            ChainedStore, LeafLookup, LeafPost, LeafStore, PendingLookup, PostFailure, StoreHandle,
        };
        use engine_kv::pool::LeafId;

        use super::super::{CountLookups, DecoderShareReader};

        thread_local! {
            /// `(share, answered, unanswered)` leaves, one entry per lookup
            /// counted.
            static COUNTED: RefCell<Vec<(usize, usize, usize)>> = const { RefCell::new(Vec::new()) };
        }

        fn tally(share: usize, answers: &[Option<Vec<bool>>]) {
            let answered = answers.iter().filter(|answer| answer.is_some()).count();
            COUNTED.with(|counted| {
                counted
                    .borrow_mut()
                    .push((share, answered, answers.len() - answered));
            });
        }

        fn counted() -> Vec<(usize, usize, usize)> {
            COUNTED.with(|counted| counted.borrow().clone())
        }

        /// A lookup whose answer is in once `arrived` is set.
        struct Gated {
            arrived: Arc<AtomicBool>,
            aborted: Arc<AtomicBool>,
            answers: Vec<Option<Vec<bool>>>,
        }

        impl PendingLookup for Gated {
            fn ready(&self) -> bool {
                self.arrived.load(Ordering::SeqCst)
            }
            fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
                self.answers
            }
            fn abort(&self) {
                self.aborted.store(true, Ordering::SeqCst);
            }
        }

        /// A share that holds every page of leaf 0 and cannot answer for
        /// any other leaf; it records which leaves it was asked about.
        #[derive(Default)]
        struct Share {
            arrived: Arc<AtomicBool>,
            aborted: Arc<AtomicBool>,
            asked: std::sync::Mutex<Vec<u16>>,
        }

        impl Share {
            fn answer(&self, asks: &[LeafLookup<'_>]) -> Vec<Option<Vec<bool>>> {
                let mut asked = self.asked.lock().unwrap();
                (asks.iter())
                    .map(|ask| {
                        asked.push(ask.leaf.0);
                        (ask.leaf == LeafId(0)).then(|| vec![true; ask.hashes.len()])
                    })
                    .collect()
            }
        }

        impl LeafStore for Share {
            fn lookup_leaves(
                &self,
                _: u32,
                asks: &[LeafLookup<'_>],
                _: Option<&[u8]>,
            ) -> Vec<Option<Vec<bool>>> {
                self.answer(asks)
            }
            fn prefetch_leaves(
                &self,
                _: u32,
                asks: &[LeafLookup<'_>],
                _: Option<&[u8]>,
            ) -> Box<dyn PendingLookup> {
                Box::new(Gated {
                    arrived: Arc::clone(&self.arrived),
                    aborted: Arc::clone(&self.aborted),
                    answers: self.answer(asks),
                })
            }
            fn post_load_leaves(
                &self,
                _: u32,
                _: &[LeafPost<'_>],
                _: Option<&[u8]>,
            ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
                unreachable!("a lookup posts no load")
            }
            fn post_save(
                &self,
                _: u32,
                _: LeafId,
                _: &[u64],
                _: &[u32],
                _: &[u64],
            ) -> Result<Box<dyn StoreHandle>, PostFailure> {
                unreachable!("a lookup posts no save")
            }
        }

        /// An own store that holds the first page of every leaf.
        struct Own;

        impl LeafStore for Own {
            fn lookup_leaves(
                &self,
                _: u32,
                asks: &[LeafLookup<'_>],
                _: Option<&[u8]>,
            ) -> Vec<Option<Vec<bool>>> {
                (asks.iter())
                    .map(|ask| Some((0..ask.hashes.len()).map(|i| i == 0).collect()))
                    .collect()
            }
            fn post_load_leaves(
                &self,
                _: u32,
                _: &[LeafPost<'_>],
                _: Option<&[u8]>,
            ) -> Vec<Result<Box<dyn StoreHandle>, PostFailure>> {
                unreachable!("a lookup posts no load")
            }
            fn post_save(
                &self,
                _: u32,
                _: LeafId,
                _: &[u64],
                _: &[u32],
                _: &[u64],
            ) -> Result<Box<dyn StoreHandle>, PostFailure> {
                unreachable!("a lookup posts no save")
            }
        }

        /// The reader of the stage's third named share.
        fn reader(share: Share) -> DecoderShareReader<Share> {
            let count: CountLookups = tally;
            DecoderShareReader {
                store: share,
                share: 2,
                count,
            }
        }

        const HASHES: [u64; 2] = [11, 12];

        fn asks() -> [LeafLookup<'static>; 2] {
            [0, 1].map(|leaf| LeafLookup {
                leaf: LeafId(leaf),
                hashes: &HASHES,
                page_indices: &[],
            })
        }

        #[test]
        fn a_prefetched_lookup_counts_once_when_its_answer_is_read() {
            let share = Share::default();
            let arrived = Arc::clone(&share.arrived);
            let reader = reader(share);
            let lookup = reader.prefetch_leaves(0, &asks(), None);
            assert!(counted().is_empty(), "starting a lookup counts nothing");
            assert!(!lookup.ready());
            arrived.store(true, Ordering::SeqCst);
            assert!(lookup.ready() && lookup.ready());
            assert!(counted().is_empty(), "polling a lookup counts nothing");
            lookup.wait();
            assert_eq!(counted(), [(2, 1, 1)]);
        }

        #[test]
        fn an_aborted_lookup_counts_nothing() {
            let share = Share::default();
            let aborted = Arc::clone(&share.aborted);
            let reader = reader(share);
            let lookup = reader.prefetch_leaves(0, &asks(), None);
            lookup.abort();
            drop(lookup);
            assert!(
                aborted.load(Ordering::SeqCst),
                "the share's lookup is aborted"
            );
            assert!(counted().is_empty());
        }

        #[test]
        fn a_chained_lookup_counts_only_the_pages_the_own_store_missed() {
            let store = ChainedStore::new(Own, reader(Share::default()));
            store.reader.store.arrived.store(true, Ordering::SeqCst);
            store.prefetch_leaves(0, &asks(), None).wait();
            assert_eq!(
                counted(),
                [(2, 1, 1)],
                "one lookup, about the missed leaves"
            );
            let mut asked = store.reader.store.asked.lock().unwrap().clone();
            asked.sort_unstable();
            assert_eq!(asked, [0, 1]);

            let one = [LeafLookup {
                leaf: LeafId(1),
                hashes: &HASHES[..1],
                page_indices: &[],
            }];
            store.prefetch_leaves(0, &one, None).wait();
            assert_eq!(counted().len(), 1, "an own hit asks the share nothing");
        }
    }
}

/// How a stage reads a decoder's dKV share past its own.
#[cfg(test)]
mod share_slice_tests {
    use super::*;

    /// A stage's own class layout of one plane per layer slot, `layers`
    /// slots of 64 bytes for each leaf.
    fn stage_layout(layers: &[usize]) -> KVLayout {
        KVLayout {
            groups: (layers.iter().enumerate())
                .map(|(group_index, &num_layers)| engine_kv::KVGroupLayout {
                    group_index,
                    arity: 1,
                    num_layers,
                    slots_per_page: 4,
                    page_size: 4,
                    kv_heads_per_device: 1,
                    head_dim: 32,
                    dtype: engine_core::Dtype::Bfloat16,
                    pages: 0,
                    null_page_id: 0,
                    bytes_per_page_per_device: num_layers * 64,
                    scales: None,
                })
                .collect(),
            n_devices: 1,
        }
    }

    /// A decoder share naming the pool leaves `leaves`, each by id (pool
    /// leaf + 1), with blocks that fit any complete page here.
    fn share_of(leaves: &[u16]) -> DecoderShare {
        DecoderShare {
            endpoint: "tcp://decoder:5556".into(),
            tenant: None,
            kv_config_hash: 7,
            groups: (leaves.iter())
                .map(|&leaf| DecoderGroup {
                    id: i32::from(leaf) + 1,
                    block_bytes: 1 << 20,
                    recency: 1,
                })
                .collect(),
            handoff_digest: String::new(),
        }
    }

    /// A pipeline whose indexer keeps `tail_k` and `tail_pos` rings and whose
    /// last stage writes a `DSpark` draft's context reads a decoder's share
    /// by pool leaf. Both stages hand off `[main, index]` (pool leaves 0 and
    /// 1), the last stage then the
    /// draft (pool leaf 4), and both the rings (pool leaves 2 and 3), which
    /// are rows. A ring decoder's share names its cacheable pool leaves only,
    /// main, index and the draft, as ids 1, 2 and 5. So the rings take no
    /// slice and the draft, the last stage's leaf 2, reads group 5.
    #[test]
    fn a_stage_reads_a_decoders_share_by_pool_leaf_past_a_hole_and_its_rings() {
        let split = [vec![3, 3, 0, 3, 3], vec![2, 2, 1, 2, 2]];
        let contract = PipelineContract::from_stage_leaves("pipeline/pro".into(), &split, None, 2)
            .expect("the carried split");
        let pool = |leaves: &[u16]| leaves.iter().map(|&l| LeafId(l)).collect::<Vec<_>>();
        let share = share_of(&[0, 1, 4]);
        let pools = |slices: &[(LeafId, LayerSlice)]| {
            slices.iter().map(|(pool, _)| pool.0).collect::<Vec<_>>()
        };

        let earlier = decoder_slices(
            &contract,
            0,
            &stage_layout(&[3, 3, 3, 3]),
            &pool(&[0, 1, 2, 3]),
            &share,
        )
        .expect("stage 0 reads the share");
        assert_eq!(pools(&earlier), [0, 1]);
        assert_eq!(earlier[1].1.layers, [0, 1, 2]);
        let last = decoder_slices(
            &contract,
            1,
            &stage_layout(&[2, 2, 1, 2, 2]),
            &pool(&[0, 1, 4, 2, 3]),
            &share,
        )
        .expect("the last stage reads the share");
        assert_eq!(pools(&last), [0, 1, 4]);
        assert_eq!(last[1].1.layers, [3, 4]);
        assert_eq!(
            (last[2].1.layers.clone(), last[2].1.complete_layers),
            (vec![0], 1)
        );

        // The stages' dKV units are their cacheable pool leaves, in pool
        // order; each reads the slice of its own pool leaf.
        let read = read_units(&[0, 1, 4], &last).expect("the last stage's units");
        assert_eq!(
            read.iter()
                .map(|(i, slice)| (*i, slice.layers.clone()))
                .collect::<Vec<_>>(),
            [(0, vec![3, 4]), (1, vec![3, 4]), (2, vec![0])]
        );
        assert_eq!(
            read_units(&[0, 1], &earlier)
                .expect("stage 0's units")
                .len(),
            2
        );
        assert!(read_units(&[0, 1], &last).is_err(), "the draft has no unit");

        let error = decoder_slices(
            &contract,
            1,
            &stage_layout(&[2, 2, 1, 2, 2]),
            &pool(&[0, 1, 4, 2, 3]),
            &share_of(&[0, 1]),
        )
        .expect_err("a share without the draft");
        assert!(error.contains("leaf 2 (pool leaf 4)"), "{error}");
    }
}
