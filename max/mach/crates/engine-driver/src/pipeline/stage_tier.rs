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
//! The PP-only dKV tier, stage side (design 3.15, Appendix C).
//!
//! A stage hosts the same per-leaf dKV tier a complete engine attaches to its
//! cache (`engine_dkv::LeafTier`), built over the stage's own arena and leaf
//! views, but it decides nothing: it answers the coordinator's lookups and
//! moves the bytes of the loads and saves the coordinator's pool planned. The
//! stage-mode cache never sees the tier. Each stage keys its store by its own
//! layer range (`kv_config_hash`'s `pipeline_layers`), so stages never read
//! each other's pages, and by its verified manifest's identity, so a restart
//! on a revised checkpoint or draft rekeys rather than reattaches stale stage
//! KV.

use std::{
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::Duration,
};

use engine_disagg::pipeline::PipelineContract;
use engine_kv::{KVLayout, LayerSlice, TierBackend, UnifiedKvCache};
use engine_pp::{
    manifest::PipelineManifest,
    tier::{TierCall, TierDone, TierReply, WireSaveItem, decode, encode},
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
    // TODO(MXSERV-817): every stage reads the one dKV this names, because a
    // request's cache hint does not reach the stages yet. Read where the hint
    // points once it does.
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
pub enum StageIdentity<'a> {
    /// A manifest pipeline: its verified manifest, and the first stage's
    /// encoder identity when the pipeline encodes images.
    Manifest {
        manifest: &'a PipelineManifest,
        vision: Option<&'a str>,
    },
    /// A pipeline artifact: the model id it records, the digest of its
    /// export digest ([`artifact_digest`](super::startup::artifact_digest)),
    /// which covers every graph it carries, a drafter's and an encoder's
    /// among them, and whether it serves images.
    Artifact {
        model_id: &'a str,
        digest: &'a [u8],
        images: bool,
    },
}

impl StageIdentity<'_> {
    #[cfg(feature = "dkv")]
    fn hash_input(&self) -> engine_dkv::IdentityHashInput {
        match *self {
            Self::Manifest { manifest, vision } => stage_identity(manifest, vision),
            Self::Artifact {
                model_id,
                digest,
                images,
            } => engine_dkv::fabric_glue::artifact_identity(model_id, &handoff_hex(digest), images),
        }
    }
}

/// A decoder's dKV share that a stage reads its layers of past its own.
pub struct DecoderRead<'a> {
    pub share: &'a DecoderShare,
    /// Each leaf's slice of the decoder's complete page that the stage's
    /// layers hold ([`decoder_slices`]), or why the stage cannot read the
    /// share.
    pub slices: Result<Vec<LayerSlice>, String>,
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

/// Each target leaf stage `stage` holds, in leaf order, as a slice of the
/// decoder's page of it. `layout` is the stage's own class layout. A
/// `DSpark` draft's leaf has no slice, because the decoder's drafter keeps
/// its own context.
///
/// # Errors
/// A leaf whose stage page is not its class page, or a decoder block too
/// small for the complete page.
pub fn decoder_slices(
    contract: &PipelineContract,
    stage: usize,
    layout: &KVLayout,
    decoder: &DecoderShare,
) -> Result<Vec<LayerSlice>, String> {
    let held = contract.stage_leaves(stage).min(layout.groups.len());
    let mut slices = Vec::with_capacity(held);
    for (leaf, group) in layout.groups.iter().enumerate().take(held) {
        if contract.draft_leaf == Some(leaf) {
            break;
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
            .find(|g| usize::try_from(g.id - 1).is_ok_and(|id| id == leaf))
            .ok_or_else(|| format!("the decoder share names no group for leaf {leaf}"))?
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
        slices.push(slice);
    }
    Ok(slices)
}

/// One stage's tier: the backend, how many of its transfers are still
/// tracked (a drain waits for them before the connectors go away), and the
/// leaves the stage holds.
pub struct StageTier {
    pub backend: Arc<dyn TierBackend>,
    pub in_flight: Box<dyn Fn() -> (usize, usize) + Send>,
    /// The backend orders a save's copies behind the device's compute
    /// itself (the host tier's copy engine gates each batch on an event it
    /// records on the compute stream), so a save is served without a fence
    /// wait. A dKV save reads the arena as it is, so it waits.
    pub orders_saves: bool,
    /// Leaf ids from here on are another stage's (a `DSpark` draft's, which
    /// only the last stage holds): this stage answers their pages as present
    /// and their transfers as done, so the joint answer is the holder's.
    pub held_leaves: u16,
}

/// A stage executor that also serves the coordinator's tier calls: loads,
/// saves and exports on its execution thread, and the calls that move no
/// device bytes on its tier thread ([`StageExecution::tier_service`]).
pub struct TieredStage<E> {
    inner: E,
    shared: Shared,
    /// With a tier: how many of its transfers are still tracked. It owns the
    /// fabric the connectors registered on, so it drops after the backend.
    in_flight: Option<Box<dyn Fn() -> (usize, usize) + Send>>,
    /// With an export or a tier: the fence after the latest step of each
    /// request, so an export or a save waits for that step alone rather than
    /// the whole device.
    fences: std::collections::HashMap<u64, u64>,
}

/// The tier state both of a stage's threads use. The backend is shared as
/// is: it serves calls from several threads on the complete engine too.
#[derive(Clone)]
struct Shared {
    backend: Option<Arc<dyn TierBackend>>,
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
            TierCall::Lookup { keys, asks } => TierReply::Presence {
                masks: self.backend.as_ref().map_or_else(Vec::new, |backend| {
                    let (held, others): (Vec<_>, Vec<_>) =
                        asks.into_iter().partition(|a| a.leaf < self.held_leaves);
                    let mut presence = backend.lookup(0, &query_from_call(&keys, &held));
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
                if let Some(backend) = &self.backend {
                    done.extend(backend.poll().into_iter().map(|c| match c {
                        engine_kv::TierCompletion::Load { id, ok, landed, .. } => TierDone {
                            load: true,
                            id: id.0,
                            ok,
                            landed: landed.into_iter().map(|(leaf, n)| (leaf.0, n)).collect(),
                        },
                        engine_kv::TierCompletion::Save { id, ok, .. } => TierDone {
                            load: false,
                            id: id.0,
                            ok,
                            landed: Vec::new(),
                        },
                    }));
                }
                TierReply::Completions { done }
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
        let (backend, in_flight, held_leaves, orders_saves) = match tier {
            Some(t) => (
                Some(t.backend),
                Some(t.in_flight),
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
            in_flight,
            fences: std::collections::HashMap::new(),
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
                    Some(fence) => self.inner.wait_fence(fence),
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
            TierCall::Load { id, request, items } => {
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
                            });
                        } else {
                            // The landing pages' previous owner retired, but
                            // its last step may still be running on the device.
                            self.inner.synchronize();
                            backend.start_load(0, &load_from_call(id, request, &items));
                        }
                    }
                    None => self.shared.refuse(TierDone {
                        load: true,
                        id,
                        ok: false,
                        landed: Vec::new(),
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
                    match requests.iter().filter_map(|r| self.fences.get(r)).max() {
                        Some(&fence) => self.inner.wait_fence(fence),
                        None => self.inner.synchronize(),
                    }
                }
                self.shared.save(&items)
            }
            call => self.shared.answer(call).ok_or("an unrouted PP tier call")?,
        })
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
        let (Some(in_flight), Some(backend)) = (self.in_flight.take(), self.shared.backend.take())
        else {
            return;
        };
        let deadline = std::time::Instant::now() + DRAIN_DEADLINE;
        while in_flight() != (0, 0) {
            if std::time::Instant::now() >= deadline {
                tracing::warn!(
                    in_flight = ?in_flight(),
                    "PP stage dKV transfers did not settle before the drain deadline"
                );
                break;
            }
            let _ = backend.poll();
            std::thread::sleep(Duration::from_millis(1));
        }
        // The connectors go before the fabric they registered on.
        drop(backend);
        drop(in_flight);
    }
}

impl<E: StageExecution> StageExecution for TieredStage<E> {
    fn execute(&mut self, plan: &PipelinePlan) -> Result<Option<PipelineSamples>, String> {
        self.complete(plan, None)
    }

    fn launch(&mut self, plan: &PipelinePlan) -> Result<(), String> {
        self.inner.launch(plan)
    }

    fn complete(
        &mut self,
        plan: &PipelinePlan,
        next: Option<&PipelinePlan>,
    ) -> Result<Option<PipelineSamples>, String> {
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
        TierCall::Lookup { keys, asks } => format!(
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

/// The identity a stage's dKV share keys on beside its layout
/// (`kv_config_hash` v5): what computed the blocks, folded from the
/// verified manifest. The model term is the manifest's architecture — a
/// stage has no registry id, and the checkpoint term tells two checkpoints
/// of one architecture apart. That checkpoint term is the manifest's own
/// checkpoint identity — revision, config, and the shard digests
/// `checkpoint_weights` checks before the stage loads them (`load_stage`
/// verifies artifacts, not checkpoint shards) — the deliberate complement
/// to a complete engine's MEF-binding term: this load verifies the
/// checkpoint's own bytes, so the term keys on weight content and keeps
/// the share across a recompile, where a complete engine's load hashes
/// none of the checkpoint and its term keys on the MEF binding instead
/// (each tier keys on what its load verifies cheaply; see dkv.md's
/// `kv_config_hash` v5). Stronger than a complete engine's term on weight
/// bytes while shards are recorded; a manifest
/// recording none folds the `unrecorded-shards` marker, which keys its
/// share apart from every recorded checkpoint's instead of claiming bytes
/// it never verified. The drafter term is the `DSpark` draft's identity,
/// folded for every stage — conservative by design: one identity per
/// pipeline. Only the last stage's stored KV depends on the draft (a
/// non-last stage writes its context only into the boundary, which the
/// tier never stores), so the rest pay a one-time purge on a
/// plain↔drafted transition or a draft revision; the no-drafter term
/// without one. The vision term is the first stage's encoder identity
/// (`vision`), folded for every stage for the same reason: an image page's
/// KV on every stage descends from the encoder's rows. A text pipeline
/// folds the `no-vision` marker, so its share never aliases a vision
/// boot's.
#[cfg(feature = "dkv")]
fn stage_identity(
    manifest: &PipelineManifest,
    vision: Option<&str>,
) -> engine_dkv::IdentityHashInput {
    engine_dkv::IdentityHashInput {
        model: manifest.architecture.clone(),
        target_checkpoint: manifest.checkpoint_identity_digest(),
        drafter: manifest
            .dspark_draft_identity_digest()
            .unwrap_or_else(|| engine_dkv::IdentityHashInput::NO_DRAFTER.to_owned()),
        vision_checkpoint: vision
            .unwrap_or(engine_dkv::IdentityHashInput::NO_VISION)
            .to_owned(),
    }
}

/// The store hash a stage's dKV share keys on (design 4.3): the stage's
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
/// stage's `layers` and the pipeline's `identity` (design 4.3). Mirrors the
/// complete engine's bring-up. With a `decoder` share, a page the stage's own
/// share misses is read from the decoder's, each leaf's layers of it only.
/// Both shares' loads take `load_guard`'s bounds, as the complete engine's
/// take its `--dkv-load-*` flags.
///
/// # Errors
/// Any bring-up failure; the stage then serves without a tier. A decoder
/// share that cannot come up leaves the stage its own share alone.
#[cfg(feature = "dkv")]
#[allow(clippy::too_many_arguments)] // each is one fact of the stage's tier
pub fn bring_up(
    rt: &dyn engine_core::RuntimeBridge,
    cache: &UnifiedKvCache,
    identity: &StageIdentity<'_>,
    endpoint: &str,
    (stage, layers): (usize, (usize, usize)),
    switches: super::startup::DkvSwitches,
    decoder: Option<DecoderRead<'_>>,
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
    let (mut control_plane, reader_plane) = control_planes(
        &layout,
        endpoint,
        tenant_id,
        streams,
        switches,
        decoder.as_ref().map(|decoder| decoder.share),
        load_guard,
    );
    let reader_buffers = decoder.as_ref().map(|_| buffers.clone());
    control_plane.page_manager_page_bytes = page_manager_page_bytes;
    // The share keys on the pipeline's identity beside the stage's layer
    // range: a stage restarting on a revised checkpoint or draft rekeys (the
    // store purges the old share) instead of reattaching KV the old bytes
    // wrote, and the layer range keeps two stages of one pipeline on
    // distinct shares — and, the canonical form folding `pipeline_layers`
    // only for a stage, a stage's share never aliases a decoder's.
    control_plane.kv_config_hash = share_hash(&layout, layers, identity);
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
    let reader = match (decoder, reader_plane, reader_buffers) {
        (Some(DecoderRead { share, slices }), Some(plane), Some(buffers)) => slices
            .and_then(|slices| decoder_reader(&layout, &buffers, plane, share, &slices))
            .and_then(|(buffers, plane)| {
                engine_dkv::ConnectorStore::bring_up(
                    &[(buffers, plane)],
                    cache.plan().leaves.len(),
                    Some(&fabric),
                )
                .map_err(|e| e.to_string())
            })
            .inspect(|_| {
                tracing::info!(
                    stage,
                    kv_config_hash = share.kv_config_hash,
                    "the stage reads its layers of the decoder's dKV share past its own"
                );
            })
            .inspect_err(|error| {
                tracing::warn!(
                    stage,
                    %error,
                    "the decoder's dKV share did not come up; the stage reads its own share only"
                );
            })
            .ok(),
        _ => None,
    };
    let held_leaves = u16::try_from(cache.plan().leaves.len()).map_err(|e| e.to_string())?;
    let mask = engine_dkv::fabric_glue::cacheable_mask(&layout);
    Ok(match reader {
        Some(reader) => tier_over(
            engine_dkv::ChainedStore::new(own, DecoderShareReader(reader)),
            mask,
            fabric,
            held_leaves,
        ),
        None => tier_over(own, mask, fabric, held_leaves),
    })
}

/// The control planes of the stage's own share and, with a `decoder`, of the
/// decoder share's reader. Both take `load_guard`, the bounds the
/// coordinator's flags set.
#[cfg(feature = "dkv")]
fn control_planes(
    layout: &engine_kv::FabricLayout,
    endpoint: &str,
    tenant_id: String,
    streams: std::collections::HashMap<u64, u64>,
    switches: super::startup::DkvSwitches,
    decoder: Option<&DecoderShare>,
    load_guard: engine_dkv::DkvLoadGuard,
) -> (
    engine_dkv::DkvControlPlane,
    Option<engine_dkv::DkvControlPlane>,
) {
    let reader = decoder.map(|decoder| {
        let mut plane = engine_dkv::DkvControlPlane::new_with(
            decoder.endpoint.clone(),
            decoder.tenant.clone().unwrap_or_else(|| tenant_id.clone()),
            streams.clone(),
            vec![0],
        );
        plane.load_guard = load_guard;
        plane
    });
    let mut own = engine_dkv::fabric_glue::control_plane(
        layout,
        engine_dkv::DkvControlPlane::new_with(endpoint.to_owned(), tenant_id, streams, vec![0]),
    );
    own.tp_degree = 1;
    own.load_guard = load_guard;
    switches.apply(&mut own);
    (own, reader)
}

/// Brings up the stage's in-process host/disk tier over its arena: its own
/// pinned staging and disk directory, one connector over the stage's leaves,
/// recurrent rungs included (a hybrid's state offloads and reloads through
/// it, which dKV's tier never holds). Mirrors the complete engine's
/// bring-up. The pinned region and the directory live as long as the tier.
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
    let chunks = engine_host_tier::staging_chunks(
        geometry,
        &placed.bases,
        placed.chunk_bytes,
        alloc == engine_core::HostStagingAlloc::Registered,
    );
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
    let tier = Arc::new(engine_kv::LeafTier::new(store, served));
    let tracked = Arc::clone(&tier);
    Ok(StageTier {
        backend: tier,
        in_flight: Box::new(move || {
            // The pinned region and the disk directory outlive the connector.
            let _ = (&region, &offload_dir);
            tracked.in_flight()
        }),
        orders_saves: true,
        held_leaves,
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
) -> StageTier {
    let tier = Arc::new(engine_dkv::LeafTier::new(store, cacheable));
    let tracked = Arc::clone(&tier);
    StageTier {
        backend: tier,
        in_flight: Box::new(move || {
            // The fabric outlives the connectors registered on it.
            let _ = &fabric;
            tracked.in_flight()
        }),
        orders_saves: false,
        held_leaves,
    }
}

/// The buffers and control plane of a reader of `decoder`'s share. It reads
/// into the stage's own pages of each sliced leaf, which come first among its
/// dKV leaves, and keys them as the decoder does.
/// The reader of a decoder's share, counting the lookups it answered and the
/// ones it could not (`max.pipeline.decoder_share_lookups`). A share that never
/// attaches answers none, which an operator can alert on.
#[cfg(feature = "dkv")]
struct DecoderShareReader<R>(R);

#[cfg(feature = "dkv")]
impl<R: engine_dkv::LeafStore> engine_dkv::LeafStore for DecoderShareReader<R> {
    fn lookup(
        &self,
        replica: u32,
        leaf: engine_kv::pool::LeafId,
        hashes: &[u64],
    ) -> Option<Vec<bool>> {
        self.lookup_hinted(replica, leaf, hashes, &[], None)
    }

    fn lookup_hinted(
        &self,
        replica: u32,
        leaf: engine_kv::pool::LeafId,
        hashes: &[u64],
        page_indices: &[u32],
        hint: Option<&[u8]>,
    ) -> Option<Vec<bool>> {
        let ask = engine_dkv::LeafLookup {
            leaf,
            hashes,
            page_indices,
        };
        self.lookup_leaves(replica, &[ask], hint).pop().flatten()
    }

    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[engine_dkv::LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        let answers = self.0.lookup_leaves(replica, asks, hint);
        let answered = answers.iter().filter(|answer| answer.is_some()).count() as u64;
        engine_telemetry::metrics::record_pipeline_decoder_share_lookups(
            answered,
            answers.len() as u64 - answered,
        );
        answers
    }

    fn post_load(
        &self,
        replica: u32,
        leaf: engine_kv::pool::LeafId,
        hashes: &[u64],
        dst: &[u32],
    ) -> Result<Box<dyn engine_dkv::StoreHandle>, engine_dkv::PostFailure> {
        self.0.post_load(replica, leaf, hashes, dst)
    }

    fn post_load_hinted(
        &self,
        replica: u32,
        leaf: engine_kv::pool::LeafId,
        hashes: &[u64],
        page_indices: &[u32],
        dst: &[u32],
        hint: Option<&[u8]>,
    ) -> Result<Box<dyn engine_dkv::StoreHandle>, engine_dkv::PostFailure> {
        self.0
            .post_load_hinted(replica, leaf, hashes, page_indices, dst, hint)
    }

    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[engine_dkv::LeafPost<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Result<Box<dyn engine_dkv::StoreHandle>, engine_dkv::PostFailure>> {
        self.0.post_load_leaves(replica, loads, hint)
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: engine_kv::pool::LeafId,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> Result<Box<dyn engine_dkv::StoreHandle>, engine_dkv::PostFailure> {
        self.0.post_save(replica, leaf, hashes, src, placement_keys)
    }
}

#[cfg(feature = "dkv")]
fn decoder_reader(
    layout: &engine_kv::FabricLayout,
    buffers: &engine_dkv::DkvDeviceBuffers,
    plane: engine_dkv::DkvControlPlane,
    decoder: &DecoderShare,
    slices: &[LayerSlice],
) -> Result<(engine_dkv::DkvDeviceBuffers, engine_dkv::DkvControlPlane), String> {
    let units = engine_dkv::fabric_glue::leaf_units(layout);
    let leaves = slices.len();
    if units.len() < leaves
        || (units.iter().take(leaves).enumerate()).any(|(i, unit)| usize::from(unit.leaf) != i)
    {
        return Err("the stage's leading pool leaves are not its exported leaves".into());
    }
    let mut buffers = buffers.clone();
    buffers.groups.truncate(leaves);
    let mut plane = plane.for_leaves(&units[..leaves]);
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
        runs: (slices.iter())
            .map(|slice| {
                (slice.spans().into_iter())
                    .map(|span| engine_dkv::DkvByteRun {
                        source: span.complete,
                        destination: span.slice,
                        len: span.len,
                    })
                    .collect()
            })
            .collect(),
    });
    Ok((buffers, plane))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use engine_kv::{
        TierCompletion,
        pool::{LeafId, LoadPlan, SaveItem, TierPresence, TierQuery},
    };
    use engine_pp::tier::{WireAsk, WireLoadItem, WireSaveItem, key_to_wire};

    use super::*;

    #[derive(Default)]
    struct Stage {
        syncs: usize,
    }
    impl StageExecution for Stage {
        fn execute(&mut self, _: &PipelinePlan) -> Result<Option<PipelineSamples>, String> {
            Ok(None)
        }
        fn drain(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn synchronize(&mut self) {
            self.syncs += 1;
        }
    }

    /// Holds leaf 0's page for key 7; records what it was asked to move.
    #[derive(Default)]
    struct Store {
        loads: Mutex<Vec<LoadPlan>>,
        saves: Mutex<Vec<SaveItem>>,
        flushed: Mutex<usize>,
        /// When set, every load comes back short with these landed runs.
        short: Option<Vec<(LeafId, u32)>>,
    }
    impl TierBackend for Store {
        fn lookup(&self, _: u32, query: &TierQuery) -> TierPresence {
            let mut out = TierPresence::default();
            for ask in &query.asks {
                for &p in &ask.pages {
                    if ask.leaf == LeafId(0) && query.keys[p as usize].0 == 7 {
                        out.set(ask.leaf, p);
                    }
                }
            }
            out
        }
        fn start_load(&self, _: u32, plan: &LoadPlan) {
            self.loads.lock().unwrap().push(plan.clone());
        }
        fn start_save(&self, _: u32, item: &SaveItem) {
            self.saves.lock().unwrap().push(*item);
        }
        fn flush_saves(&self, _: u32) {
            *self.flushed.lock().unwrap() += 1;
        }
        fn poll(&self) -> Vec<TierCompletion> {
            let mut out: Vec<_> = self
                .loads
                .lock()
                .unwrap()
                .drain(..)
                .map(|p| TierCompletion::Load {
                    replica: 0,
                    id: p.id,
                    ok: self.short.is_none(),
                    landed: self.short.clone().unwrap_or_default(),
                    remote: Vec::new(),
                })
                .collect();
            out.extend(
                self.saves
                    .lock()
                    .unwrap()
                    .drain(..)
                    .map(|s| TierCompletion::Save {
                        replica: 0,
                        id: s.id,
                        ok: true,
                    }),
            );
            out
        }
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
        }
    }

    fn save() -> TierCall {
        TierCall::Save {
            items: vec![WireSaveItem {
                id: 9,
                leaf: 0,
                key: key_to_wire(8),
                page_index: 1,
                src: 6,
                placement_key: 0,
            }],
            requests: vec![1],
        }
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
        let store = Arc::new(Store::default());
        let mut stage = TieredStage::new(
            Stage::default(),
            Some(StageTier {
                backend: store.clone(),
                in_flight: Box::new(|| (0, 0)),
                orders_saves: false,
                held_leaves: 2,
            }),
        );
        assert_eq!(
            call(&mut stage, &lookup()),
            TierReply::Presence { masks: vec![0b01] }
        );
        assert_eq!(call(&mut stage, &load()), TierReply::Accepted);
        assert_eq!(store.loads.lock().unwrap()[0].items[0].dst.0, 5);
        assert_eq!(stage.inner.syncs, 1);
        assert_eq!(call(&mut stage, &save()), TierReply::Accepted);
        assert_eq!(stage.inner.syncs, 2);
        assert_eq!(*store.flushed.lock().unwrap(), 1);
        assert_eq!(store.saves.lock().unwrap()[0].src.0, 6);
        assert_eq!(
            call(&mut stage, &TierCall::Poll),
            TierReply::Completions {
                done: vec![
                    TierDone {
                        load: true,
                        id: 3,
                        ok: true,
                        landed: Vec::new(),
                    },
                    TierDone {
                        load: false,
                        id: 9,
                        ok: true,
                        landed: Vec::new(),
                    },
                ]
            }
        );
        stage.drain().unwrap();
        assert!(stage.shared.backend.is_none() && stage.in_flight.is_none());
    }

    /// A tier that orders its own copies is served its saves with no device
    /// wait; they still run on the execution thread, never the tier thread.
    #[test]
    fn a_tier_that_orders_its_own_copies_saves_without_a_device_wait() {
        let store = Arc::new(Store::default());
        let mut stage = TieredStage::new(
            Stage::default(),
            Some(StageTier {
                backend: store.clone(),
                in_flight: Box::new(|| (0, 0)),
                orders_saves: true,
                held_leaves: 2,
            }),
        );
        assert_eq!(call(&mut stage, &save()), TierReply::Accepted);
        assert_eq!(stage.inner.syncs, 0);
        assert_eq!(*store.flushed.lock().unwrap(), 1);
        assert_eq!(store.saves.lock().unwrap()[0].src.0, 6);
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
        let store = Arc::new(Store::default());
        let mut stage = TieredStage::new(
            Stage::default(),
            Some(StageTier {
                backend: store.clone(),
                in_flight: Box::new(|| (0, 0)),
                orders_saves: false,
                held_leaves: 2,
            }),
        );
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
        assert!(store.loads.lock().unwrap().is_empty());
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
                }]
            })
        );
    }

    #[test]
    fn a_stage_answers_for_a_leaf_only_another_stage_holds_as_present_and_done() {
        let store = Arc::new(Store::default());
        let mut stage = TieredStage::new(
            Stage::default(),
            Some(StageTier {
                backend: store.clone(),
                in_flight: Box::new(|| (0, 0)),
                orders_saves: false,
                held_leaves: 1,
            }),
        );
        // Leaf 1 is another stage's: present wherever asked, so the holder's
        // answer decides the joint one.
        assert_eq!(
            call(&mut stage, &lookup()),
            TierReply::Presence { masks: vec![0b11] }
        );
        let others = |call: TierCall| match call {
            TierCall::Load { id, request, items } => TierCall::Load {
                id,
                request,
                items: items
                    .into_iter()
                    .map(|it| WireLoadItem { leaf: 1, ..it })
                    .collect(),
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
        assert!(store.loads.lock().unwrap().is_empty());
        assert!(store.saves.lock().unwrap().is_empty());
        assert_eq!(
            call(&mut stage, &TierCall::Poll),
            TierReply::Completions {
                done: vec![
                    TierDone {
                        load: true,
                        id: 3,
                        ok: true,
                        landed: Vec::new(),
                    },
                    TierDone {
                        load: false,
                        id: 9,
                        ok: true,
                        landed: Vec::new(),
                    },
                ]
            }
        );
    }

    /// A short load reports each leaf's landed run, for the coordinator to
    /// join across stages.
    #[test]
    fn a_short_load_reports_the_landed_run_of_each_leaf() {
        let store = Arc::new(Store {
            short: Some(vec![(LeafId(0), 1), (LeafId(1), 0)]),
            ..Store::default()
        });
        let mut stage = TieredStage::new(
            Stage::default(),
            Some(StageTier {
                backend: store,
                in_flight: Box::new(|| (0, 0)),
                orders_saves: false,
                held_leaves: 2,
            }),
        );
        assert_eq!(call(&mut stage, &load()), TierReply::Accepted);
        assert_eq!(
            call(&mut stage, &TierCall::Poll),
            TierReply::Completions {
                done: vec![TierDone {
                    load: true,
                    id: 3,
                    ok: false,
                    landed: vec![(0, 1), (1, 0)],
                }]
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
                    },
                    TierDone {
                        load: false,
                        id: 9,
                        ok: false,
                        landed: Vec::new(),
                    },
                ]
            }
        );
        assert!(stage.tier(b"garbage", Duration::ZERO).is_err());
    }
}

/// The manifest identity's reach into the stage's store hash, through the
/// `share_hash` `bring_up` itself keys the store with: a fixed stage
/// geometry, so only the identity terms and the stage's layer range move
/// the hash.
#[cfg(all(test, feature = "dkv"))]
mod identity_tests {
    use engine_core::{Dtype, LeafDeclKind, LeafId};
    use engine_dkv::fabric_glue::kv_config_hash_for_layout;
    use engine_kv::{FabricLayout, FabricLeaf};
    use engine_pp::{
        manifest::{PipelineManifest, digest_hex},
        testing::{M31_STAGE_LAYERS, minimax_m3_manifest, with_m31_dspark_draft},
    };

    use super::{DecoderShare, StageIdentity, control_planes, stage_identity};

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

    /// The stage's own plane and the decoder share's reader both take the
    /// stage's load guard rather than engine-dkv's defaults.
    #[test]
    fn both_of_a_stages_control_planes_take_its_load_guard() {
        let guard = engine_dkv::DkvLoadGuard {
            timeout: std::time::Duration::from_millis(1_000),
            failure_threshold: 5,
            cooldown: std::time::Duration::from_millis(1_500),
            retry_shed_presence: true,
        };
        let decoder = DecoderShare {
            endpoint: "tcp://decoder:7000".into(),
            tenant: None,
            kv_config_hash: 7,
            groups: Vec::new(),
            handoff_digest: String::new(),
        };
        for decoder in [Some(&decoder), None] {
            let (own, reader) = control_planes(
                &layout(),
                "ipc:///dkv",
                "tenant".into(),
                std::collections::HashMap::new(),
                crate::pipeline::startup::DkvSwitches::default(),
                decoder,
                guard,
            );
            assert_eq!(own.load_guard, guard);
            assert_eq!(
                reader.map(|plane| plane.load_guard),
                decoder.map(|_| guard),
                "a decoder share, and only one, has a reader"
            );
        }
    }

    /// `bring_up`'s share hash over the fixed geometry.
    fn share_hash(manifest: &PipelineManifest, layers: (usize, usize)) -> u64 {
        let identity = StageIdentity::Manifest {
            manifest,
            vision: None,
        };
        super::share_hash(&layout(), layers, &identity)
    }

    #[test]
    fn a_revised_checkpoint_rekeys_the_stage_share_and_the_same_manifest_keeps_it() {
        let manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        let layers = (manifest.stages[0].layer_start, manifest.stages[0].layer_end);
        let share = share_hash(&manifest, layers);
        assert_eq!(
            stage_identity(&manifest, None).model,
            "minimax_m3",
            "the model term is the manifest's architecture"
        );
        assert_eq!(
            share,
            share_hash(&manifest, layers),
            "the same manifest keys the same share: a restart must not rekey"
        );
        let mut revised = manifest.clone();
        revised.checkpoint_revision = "preview3".into();
        assert_ne!(
            share,
            share_hash(&revised, layers),
            "a stage restarting on a revised checkpoint must rekey its share"
        );
        revised = manifest.clone();
        revised.checkpoint_weights_sha256.insert(
            "model-00001-of-00002.safetensors".into(),
            digest_hex(b"revised shard"),
        );
        assert_ne!(
            share,
            share_hash(&revised, layers),
            "a stage restarting on revised checkpoint bytes must rekey its share"
        );
    }

    #[test]
    fn a_manifest_without_recorded_shards_keys_apart_from_a_recorded_one_and_the_none_identity() {
        // An older or hand-built manifest: no shard digests, so the stage
        // loads its checkpoint without checking any, and the checkpoint term
        // folds the `unrecorded-shards` marker rather than claiming verified
        // shard bytes.
        let unrecorded = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        assert!(unrecorded.checkpoint_weights_sha256.is_empty());
        let mut recorded = unrecorded.clone();
        recorded.checkpoint_weights_sha256.insert(
            "model-00001-of-00002.safetensors".into(),
            digest_hex(b"recorded shard"),
        );
        let layers = manifest_layers(&unrecorded, 0);
        let share = share_hash(&unrecorded, layers);
        assert_ne!(
            share,
            share_hash(&recorded, layers),
            "an unrecorded-shards manifest must not key a recorded checkpoint's share"
        );
        // The share still folds a real identity: it must not alias the
        // none-identity share a boot that folds no identity at all gets.
        let none = kv_config_hash_for_layout(&layout(), 1, Some(layers), None);
        assert_ne!(
            share, none,
            "an unrecorded-shards manifest is not the none identity: it must key its own share"
        );
    }

    #[test]
    fn two_stages_of_one_pipeline_keep_distinct_shares() {
        let manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        let first = share_hash(&manifest, (0, 8));
        let second = share_hash(&manifest, (8, 16));
        assert_ne!(
            first, second,
            "the layer range must keep two stages of one pipeline apart"
        );
        // The identity moves a stage's share without moving its layers, so
        // the combined key separates both ways.
        let mut revised = manifest.clone();
        revised.config_sha256 = digest_hex(b"revised config");
        assert_ne!(second, share_hash(&revised, (8, 16)));
        assert_ne!(first, share_hash(&revised, (0, 8)));
    }

    #[test]
    fn a_revised_or_newly_absent_dspark_draft_rekeys_the_stage_share() {
        let plain = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        let drafted = with_m31_dspark_draft(plain.clone());
        let last = manifest_layers(&drafted, drafted.stages.len() - 1);
        assert_eq!(
            stage_identity(&plain, None).drafter,
            engine_dkv::IdentityHashInput::NO_DRAFTER,
            "a pipeline without a draft folds the no-drafter term"
        );
        assert_eq!(
            stage_identity(&plain, None).vision_checkpoint,
            engine_dkv::IdentityHashInput::NO_VISION,
            "a text pipeline folds the no-vision term"
        );
        assert_ne!(
            share_hash(&plain, last),
            share_hash(&drafted, last),
            "a pipeline whose restart gained a draft must rekey the share"
        );
        let mut revised = drafted.clone();
        revised
            .dspark_draft
            .as_mut()
            .expect("the drafted manifest has a draft")
            .checkpoint_weights_sha256
            .insert("model.safetensors".into(), digest_hex(b"revised draft"));
        assert_ne!(
            share_hash(&drafted, last),
            share_hash(&revised, last),
            "a stage restarting on a revised draft must rekey its share"
        );
    }

    #[test]
    fn a_vision_encoder_rekeys_every_stage_share() {
        let manifest = minimax_m3_manifest(&M31_STAGE_LAYERS, 128);
        let vision_share = |stage: usize, vision: &str| {
            let identity = StageIdentity::Manifest {
                manifest: &manifest,
                vision: Some(vision),
            };
            super::share_hash(&layout(), manifest_layers(&manifest, stage), &identity)
        };
        for stage in [0, manifest.stages.len() - 1] {
            let text = share_hash(&manifest, manifest_layers(&manifest, stage));
            assert_ne!(
                text,
                vision_share(stage, "encoder-a"),
                "a stage's image pages descend from the encoder's rows, even a stage that loads none"
            );
            assert_eq!(
                vision_share(stage, "encoder-a"),
                vision_share(stage, "encoder-a"),
                "a restart on the same encoder keeps its share"
            );
            assert_ne!(
                vision_share(stage, "encoder-a"),
                vision_share(stage, "encoder-b"),
                "a revised encoder export must rekey the share"
            );
        }
    }

    fn manifest_layers(manifest: &PipelineManifest, stage: usize) -> (usize, usize) {
        (
            manifest.stages[stage].layer_start,
            manifest.stages[stage].layer_end,
        )
    }
}
