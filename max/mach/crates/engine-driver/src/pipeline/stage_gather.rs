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
//! A pipeline decoder's reload of the pages its stages saved: one reader of
//! each stage's dKV share, gathered into whole decoder pages
//! (`--dkv-stage-shares`).
//!
//! A decoder does not save the imported pages a stage loaded from its own
//! share, because the decoder can reload them. Across a layout change it can
//! do so only through the stages' shares: each holds the stage's layers of a
//! page, keyed as the decoder keys it, under a hash of the stage's layout.
//! The decoder learns the shares from the hand-off and brings up a sliced
//! reader of each, which lands the stage's layers at their place in the
//! decoder's page. A page reloads only when every stage holds it.

use std::{
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    thread::JoinHandle,
    time::{Duration, Instant},
};

use engine_disagg::{
    DkvShare,
    pipeline::{ShareListener, StageShares},
};
use engine_kv::{GatherEvent, GatherOutcome, GatherPart, GatherStore, LayerSlice};
use tracing::{info, warn};

/// The leading leaves a stage's reader serves: through the last leaf that
/// holds layers of the stage. A GLM stage of only shared layers reserves an
/// indexer slot it holds no layer in, which its reader skips.
///
/// # Errors
/// A leaf with none of the stage's layers before one with some: its reader
/// would fill none of that leaf's page, which a partial reader refuses.
pub fn held_leaves(slices: &[LayerSlice]) -> Result<usize, String> {
    let held = slices
        .iter()
        .rposition(|slice| !slice.layers.is_empty())
        .map_or(0, |last| last + 1);
    match slices[..held]
        .iter()
        .position(|slice| slice.layers.is_empty())
    {
        Some(leaf) => Err(format!(
            "leaf {leaf} holds none of the stage's layers but a later leaf does"
        )),
        None => Ok(held),
    }
}

/// The sliced read of `share` that lands each of `slices`, the stage's
/// layers of a leaf, at their place in the decoder's page.
#[must_use]
pub fn stage_read(share: &DkvShare, slices: &[LayerSlice]) -> engine_dkv::DkvSlicedRead {
    engine_dkv::DkvSlicedRead {
        writer_groups: (share.groups.iter())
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
                        source: span.slice,
                        destination: span.complete,
                        len: span.len,
                    })
                    .collect()
            })
            .collect(),
        partial: true,
    }
}

/// One stage's reader to bring up: which stage, the leading leaves it
/// serves, its share and the sliced read of it.
#[derive(Clone, Debug)]
pub struct StageRead {
    pub stage: usize,
    /// The leading leaves the reader serves ([`held_leaves`]).
    pub held: usize,
    pub share: DkvShare,
    pub read: engine_dkv::DkvSlicedRead,
}

/// The reader of each stage that holds any layer, checked to tile every
/// leaf's page together.
///
/// # Errors
/// A stage that holds layers but names no share, a stage whose leaves leave
/// a gap, or reads that do not tile a page.
pub fn stage_reads(
    shares: &[Option<DkvShare>],
    slices: &[Vec<LayerSlice>],
) -> Result<Vec<StageRead>, String> {
    if shares.len() != slices.len() {
        return Err(format!(
            "the hand-off names {} stage shares for {} stages",
            shares.len(),
            slices.len()
        ));
    }
    let mut reads = Vec::with_capacity(shares.len());
    for (stage, (share, slices)) in shares.iter().zip(slices).enumerate() {
        let held = held_leaves(slices).map_err(|e| format!("stage {stage}: {e}"))?;
        if held == 0 {
            continue;
        }
        let share = share
            .as_ref()
            .ok_or_else(|| format!("stage {stage} names no dKV share"))?;
        reads.push(StageRead {
            stage,
            held,
            share: share.clone(),
            read: stage_read(share, &slices[..held]),
        });
    }
    let leaves = reads.iter().map(|read| read.held).max().unwrap_or(0);
    let page_bytes: Vec<usize> = (0..leaves)
        .map(|leaf| {
            (slices.iter().find_map(|slices| slices.get(leaf))).map_or(0, |slice| {
                slice.arity * slice.complete_layers * slice.layer_bytes
            })
        })
        .collect();
    let tiles: Vec<&engine_dkv::DkvSlicedRead> = reads.iter().map(|read| &read.read).collect();
    engine_dkv::check_gather_tiles(&page_bytes, &tiles).map_err(|e| e.to_string())?;
    Ok(reads)
}

/// Records one event of the stage share readers' gather store, each reader
/// named by its stage.
fn record_gather_event(event: GatherEvent) {
    use engine_telemetry::metrics as m;
    match event {
        GatherEvent::Lookup { asked, held } => m::record_stage_gather_lookup(asked, held),
        GatherEvent::Unanswered { id } => m::record_stage_gather_reader_fault(id, "unanswered"),
        GatherEvent::PostShort { id } => m::record_stage_gather_reader_fault(id, "post_short"),
        GatherEvent::PartFailed { id } => m::record_stage_gather_reader_fault(id, "load_failed"),
        GatherEvent::Load { outcome, blocks } => m::record_stage_gather_load(
            match outcome {
                GatherOutcome::Landed => "landed",
                GatherOutcome::Failed => "failed",
                GatherOutcome::Doomed => "doomed",
            },
            blocks,
        ),
    }
}

/// Brings up one reader of each stage's share, as [`GatherPart`]s: the
/// decoder's dKV readers ([`DkvStageReaders`]), or a fake in tests.
pub trait StageReaders: Send + Sync {
    /// Readers of `shares`, `slices[stage]` being the stage's leaves as
    /// slices of the decoder's pages.
    ///
    /// # Errors
    /// A share set the readers cannot serve, or a reader that did not come
    /// up.
    fn bring_up(
        &self,
        shares: &[Option<DkvShare>],
        slices: &[Vec<LayerSlice>],
    ) -> Result<Vec<GatherPart>, BringUpError>;
}

/// Why the readers of a share set did not come up.
#[derive(Debug)]
pub enum BringUpError {
    /// The set cannot be served as named, by its shares, its slices or the
    /// decoder's layout, so trying it again cannot help.
    Invalid(String),
    /// A reader did not connect or register, which a later try may fix.
    Unreachable(String),
}

impl std::fmt::Display for BringUpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(error) | Self::Unreachable(error) => f.write_str(error),
        }
    }
}

/// What the decoder needs to bring up a dKV reader of each stage's share:
/// its own replicas' buffers and planes, which each reader copies and
/// rekeys, and the fabric they register its pages on.
pub struct DkvStageReaders {
    replicas: Vec<(engine_dkv::DkvDeviceBuffers, engine_dkv::DkvControlPlane)>,
    units: Vec<engine_dkv::DkvLeafUnit>,
    n_pool_leaves: usize,
    fabric: Arc<engine_disagg::nixl::Fabric>,
}

impl DkvStageReaders {
    #[must_use]
    pub fn new(
        replicas: Vec<(engine_dkv::DkvDeviceBuffers, engine_dkv::DkvControlPlane)>,
        layout: &engine_kv::FabricLayout,
        n_pool_leaves: usize,
        fabric: Arc<engine_disagg::nixl::Fabric>,
    ) -> Self {
        Self {
            replicas,
            units: engine_dkv::fabric_glue::leaf_units(layout),
            n_pool_leaves,
            fabric,
        }
    }

    /// Each decoder replica's buffers and plane, as a reader of `share` that
    /// fills the `held` leading leaves of the decoder's pages.
    fn stage_replicas(
        &self,
        share: &DkvShare,
        held: usize,
        read: &engine_dkv::DkvSlicedRead,
    ) -> Result<Vec<(engine_dkv::DkvDeviceBuffers, engine_dkv::DkvControlPlane)>, String> {
        if self.units.len() < held
            || (self.units.iter().take(held).enumerate())
                .any(|(i, unit)| usize::from(unit.leaf) != i)
        {
            return Err("the decoder's leading pool leaves are not the pipeline's leaves".into());
        }
        Ok((self.replicas.iter())
            .map(|(buffers, plane)| {
                let mut buffers = buffers.clone();
                buffers.groups.truncate(held);
                let mut reader = engine_dkv::DkvControlPlane::new_with(
                    share.endpoint.clone(),
                    share.tenant_id.clone(),
                    plane.compute_streams.clone(),
                    plane.tenant_gpu_device_ids.clone(),
                )
                .for_leaves(&self.units[..held]);
                reader.tp_degree = 1;
                reader.load_guard = plane.load_guard;
                reader.plan_ttl = plane.plan_ttl;
                reader.under_overlap = plane.under_overlap;
                reader.kv_config_hash = share.kv_config_hash;
                reader.sliced_read = Some(read.clone());
                (buffers, reader)
            })
            .collect())
    }
}

impl StageReaders for DkvStageReaders {
    fn bring_up(
        &self,
        shares: &[Option<DkvShare>],
        slices: &[Vec<LayerSlice>],
    ) -> Result<Vec<GatherPart>, BringUpError> {
        stage_reads(shares, slices)
            .map_err(BringUpError::Invalid)?
            .into_iter()
            .map(
                |StageRead {
                     stage,
                     held,
                     share,
                     read,
                 }| {
                    let replicas = (self.stage_replicas(&share, held, &read))
                        .map_err(BringUpError::Invalid)?;
                    let store = engine_dkv::ConnectorStore::bring_up(
                        &replicas,
                        self.n_pool_leaves,
                        Some(&self.fabric),
                    )
                    .map_err(|e| {
                        BringUpError::Unreachable(format!(
                            "a reader of the share at {}: {e}",
                            share.endpoint
                        ))
                    })?;
                    let invalid =
                        |e: std::num::TryFromIntError| BringUpError::Invalid(e.to_string());
                    Ok(GatherPart {
                        store: Arc::new(store),
                        held_leaves: u16::try_from(held).map_err(invalid)?,
                        id: u16::try_from(stage).map_err(invalid)?,
                    })
                },
            )
            .collect()
    }
}

/// How long a failed bring-up waits before it is tried again: `first`,
/// doubling up to `most`.
#[derive(Clone, Copy, Debug)]
pub struct Backoff {
    pub first: Duration,
    pub most: Duration,
}

impl Backoff {
    /// The wait after the `failures`th failure in a row.
    fn after(self, failures: u32) -> Duration {
        let doublings = failures.saturating_sub(1).min(16);
        self.first.saturating_mul(1 << doublings).min(self.most)
    }
}

impl Default for Backoff {
    fn default() -> Self {
        Self {
            first: Duration::from_secs(1),
            most: Duration::from_secs(60),
        }
    }
}

/// How often the worker looks for retired readers it can stop.
const REAP_EVERY: Duration = Duration::from_millis(500);

/// How long shutdown waits for a bring-up in progress before leaving it.
const SHUTDOWN_WAIT: Duration = Duration::from_secs(5);

/// The share set the worker is to bring up next.
struct Wanted {
    generation: u64,
    shares: Vec<Option<DkvShare>>,
    slices: Arc<Vec<Vec<LayerSlice>>>,
    failures: u32,
    not_before: Instant,
}

struct State {
    /// Bumped for each share set a hand-off names, and at shutdown, so a
    /// bring-up of an older set never installs over a newer one.
    generation: u64,
    /// The latest set not yet up: a newer one replaces it, so at most one
    /// bring-up runs however often the sets change.
    wanted: Option<Wanted>,
    /// `None` once shutdown has taken them.
    readers: Option<Arc<dyn StageReaders>>,
    /// Sets the store no longer serves, stopped by the worker once nothing
    /// else holds them, so a load that outlived its set never stops it on
    /// the engine thread.
    retired: Vec<Arc<[GatherPart]>>,
    shutdown: bool,
    /// Set when shutdown stopped waiting for a bring-up: the device context
    /// may then go before it ends, so it leaks what it built.
    abandoned: bool,
}

/// A decoder's readers of its pipeline stages' shares, brought up and
/// replaced on a worker thread of their own as hand-offs name new share
/// sets (`--dkv-stage-shares`).
pub struct StageGather {
    gather: GatherStore,
    backoff: Backoff,
    state: Mutex<State>,
    wake: Condvar,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl StageGather {
    /// Starts the worker that brings up `readers` into `gather`, the store
    /// the decoder's tier reads through.
    ///
    /// # Errors
    /// The worker thread did not start.
    pub fn start(
        gather: GatherStore,
        readers: Arc<dyn StageReaders>,
        backoff: Backoff,
    ) -> Result<Arc<Self>, String> {
        gather.observe(Arc::new(record_gather_event));
        engine_telemetry::metrics::record_stage_gather_readers(0);
        let this = Arc::new(Self {
            gather,
            backoff,
            state: Mutex::new(State {
                generation: 0,
                wanted: None,
                readers: Some(readers),
                retired: Vec::new(),
                shutdown: false,
                abandoned: false,
            }),
            wake: Condvar::new(),
            worker: Mutex::new(None),
        });
        let worker = Arc::clone(&this);
        let handle = std::thread::Builder::new()
            .name("mach-stage-gather".to_owned())
            .spawn(move || worker.work())
            .map_err(|e| format!("the stage share readers' thread did not start: {e}"))?;
        *this.worker() = Some(handle);
        Ok(this)
    }

    /// The listener a pipeline import tells each new share set, with each
    /// stage's leaves as slices of the decoder's pages. It only hands the set
    /// to the worker, so the thread that plans imports never waits on a
    /// bring-up. The readers of the old set serve until the new ones are up.
    #[must_use]
    pub fn listener(self: &Arc<Self>) -> ShareListener {
        let this = Arc::clone(self);
        Arc::new(move |set: &StageShares| {
            let mut state = this.lock();
            if state.shutdown {
                return;
            }
            state.generation += 1;
            state.wanted = Some(Wanted {
                generation: state.generation,
                shares: set.shares.clone(),
                slices: Arc::clone(&set.slices),
                failures: 0,
                not_before: Instant::now(),
            });
            drop(state);
            this.wake.notify_all();
        })
    }

    /// How many readers the store gathers from.
    #[must_use]
    pub fn readers(&self) -> usize {
        self.gather.readers()
    }

    /// The first half of shutdown, before the tier drains: no set installs
    /// from here on, and the store stops serving its readers.
    pub fn stop(&self) {
        let mut state = self.lock();
        state.shutdown = true;
        state.generation += 1;
        state.wanted = None;
        let current = self.gather.clear();
        if !current.is_empty() {
            state.retired.push(current);
        }
        drop(state);
        self.wake.notify_all();
        engine_telemetry::metrics::record_stage_gather_readers(0);
    }

    /// The second half, once the tier is detached and before the fabric and
    /// the runtime go: joins the worker and stops every reader here, with
    /// the buffers and the fabric the readers were brought up on. A bring-up
    /// that ends within [`SHUTDOWN_WAIT`] hands what it built to this call to
    /// stop; one still running past it is left, and then leaks what it built
    /// rather than release it after the device context.
    pub fn release(&self) {
        self.stop();
        if let Some(worker) = self.worker().take() {
            let deadline = Instant::now() + SHUTDOWN_WAIT;
            while !worker.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            if worker.is_finished() {
                if worker.join().is_err() {
                    warn!("the stage share readers' thread panicked");
                }
            } else {
                self.lock().abandoned = true;
                warn!(
                    "a bring-up of the stage share readers outlasted shutdown; it leaks what it \
                     built"
                );
            }
        }
        let (retired, readers) = {
            let mut state = self.lock();
            (std::mem::take(&mut state.retired), state.readers.take())
        };
        drop(retired);
        drop(readers);
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn worker(&self) -> MutexGuard<'_, Option<JoinHandle<()>>> {
        self.worker.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The worker: brings up the wanted set, retries one that failed, and
    /// stops retired readers nothing else holds.
    fn work(&self) {
        let mut state = self.lock();
        loop {
            let reaped = reap(&mut state.retired);
            if !reaped.is_empty() {
                drop(state);
                drop(reaped);
                state = self.lock();
                continue;
            }
            if state.shutdown {
                return;
            }
            let now = Instant::now();
            let due = state.wanted.as_ref().map(|wanted| wanted.not_before);
            match due {
                Some(due) if due <= now => {
                    let Some(readers) = state.readers.clone() else {
                        return;
                    };
                    let wanted = state.wanted.as_ref().expect("a wanted set");
                    let (generation, shares, slices) = (
                        wanted.generation,
                        wanted.shares.clone(),
                        Arc::clone(&wanted.slices),
                    );
                    drop(state);
                    let built = readers.bring_up(&shares, &slices);
                    state = self.lock();
                    if state.shutdown {
                        if state.abandoned {
                            // Released after the device context would abort
                            // the process, so leaked instead.
                            std::mem::forget(built);
                            std::mem::forget(readers);
                        } else {
                            // `release` is still waiting, and stops them.
                            if let Ok(parts) = built
                                && !parts.is_empty()
                            {
                                state.retired.push(parts.into());
                            }
                            drop(state);
                            drop(readers);
                        }
                        return;
                    }
                    drop(readers);
                    self.settle(&mut state, generation, built);
                }
                _ => {
                    let wait = match (due, state.retired.is_empty()) {
                        (Some(due), true) => due - now,
                        (Some(due), false) => (due - now).min(REAP_EVERY),
                        (None, false) => REAP_EVERY,
                        (None, true) => Duration::MAX,
                    };
                    state = if wait == Duration::MAX {
                        self.wake
                            .wait(state)
                            .unwrap_or_else(PoisonError::into_inner)
                    } else {
                        (self.wake.wait_timeout(state, wait))
                            .unwrap_or_else(PoisonError::into_inner)
                            .0
                    };
                }
            }
        }
    }

    /// Installs a bring-up of `generation`'s set, or schedules its retry.
    fn settle(
        &self,
        state: &mut State,
        generation: u64,
        built: Result<Vec<GatherPart>, BringUpError>,
    ) {
        if state.generation != generation {
            // A newer set is wanted: these readers never served, and stop
            // with the next reap.
            if let Ok(parts) = built
                && !parts.is_empty()
            {
                state.retired.push(parts.into());
            }
            return;
        }
        match built {
            Ok(parts) => {
                state.wanted = None;
                let readers = parts.len();
                let old = self.gather.install(parts);
                if !old.is_empty() {
                    state.retired.push(old);
                }
                engine_telemetry::metrics::record_stage_gather_readers(readers);
                info!(
                    readers,
                    "the decoder reloads the pages its pipeline stages saved from their dKV shares"
                );
            }
            Err(BringUpError::Invalid(error)) => {
                state.wanted = None;
                warn!(
                    %error,
                    "the decoder cannot read the dKV shares its pipeline stages named; it \
                     recomputes the imported pages it did not save until a hand-off names a \
                     set it can read"
                );
            }
            Err(BringUpError::Unreachable(error)) => {
                let wanted = state.wanted.as_mut().expect("the set brought up");
                wanted.failures += 1;
                let retry = self.backoff.after(wanted.failures);
                wanted.not_before = Instant::now() + retry;
                warn!(
                    %error,
                    failures = wanted.failures,
                    retry_in_ms = retry.as_millis() as u64,
                    "the decoder's readers of its pipeline stages' dKV shares did not come up; \
                     it recomputes the imported pages it did not save until they do"
                );
            }
        }
    }
}

/// Takes the retired sets nothing but the list holds, to stop them.
fn reap(retired: &mut Vec<Arc<[GatherPart]>>) -> Vec<Arc<[GatherPart]>> {
    let unheld = |set: &Arc<[GatherPart]>| {
        Arc::strong_count(set) == 1 && set.iter().all(|part| Arc::strong_count(&part.store) == 1)
    };
    let (reaped, kept) = std::mem::take(retired).into_iter().partition(unheld);
    *retired = kept;
    reaped
}

#[cfg(test)]
mod tests {
    use engine_disagg::ShareGroup;
    use engine_kv::{GatherPart, GatherStore};

    use super::*;

    /// A two-leaf page of four layers, `arity` 1, 16 bytes a layer, of which
    /// the stage holds `layers` in `slots` slots of each leaf.
    fn slices(layers: &[usize], slots: usize, leaves: usize) -> Vec<LayerSlice> {
        (0..leaves)
            .map(|_| LayerSlice {
                arity: 1,
                layer_bytes: 16,
                complete_layers: 4,
                slots,
                layers: layers.to_vec(),
            })
            .collect()
    }

    fn share(stage: u64) -> DkvShare {
        DkvShare {
            endpoint: format!("tcp://stage-{stage}:5555"),
            tenant_id: "t".into(),
            kv_config_hash: 100 + stage,
            groups: (1..=2)
                .map(|id| ShareGroup {
                    id,
                    block_bytes: 64,
                    recency: 1,
                })
                .collect(),
        }
    }

    #[test]
    fn a_stage_read_lands_its_layers_at_their_place_in_the_decoder_page() {
        let read = stage_read(&share(1), &slices(&[2, 3], 2, 1));
        assert!(read.partial);
        assert_eq!(read.writer_groups.len(), 2);
        assert_eq!(
            read.runs,
            vec![vec![engine_dkv::DkvByteRun {
                source: 0,
                destination: 32,
                len: 32,
            }]]
        );
    }

    #[test]
    fn stages_that_tile_every_page_gather() {
        let stages = vec![slices(&[0, 1], 2, 2), slices(&[2, 3], 2, 2)];
        let reads = stage_reads(&[Some(share(0)), Some(share(1))], &stages).expect("they tile");
        assert_eq!(reads.len(), 2);
        assert_eq!(reads[1].share.kv_config_hash, 101);
    }

    #[test]
    fn a_stage_without_a_share_leaves_nothing_to_gather() {
        let stages = vec![slices(&[0, 1], 2, 2), slices(&[2, 3], 2, 2)];
        let error = stage_reads(&[Some(share(0)), None], &stages).unwrap_err();
        assert!(error.contains("stage 1 names no dKV share"), "{error}");
    }

    #[test]
    fn stages_that_miss_a_layer_do_not_gather() {
        let stages = vec![slices(&[0, 1], 2, 2), slices(&[2], 2, 2)];
        let error = stage_reads(&[Some(share(0)), Some(share(1))], &stages).unwrap_err();
        assert!(error.contains("do not tile"), "{error}");
    }

    /// A reader that answers held for the hash equal to its id, and logs
    /// the thread it was stopped on.
    struct Probe {
        id: u16,
        drops: Arc<Mutex<Vec<(u16, String)>>>,
    }

    impl Drop for Probe {
        fn drop(&mut self) {
            let thread = std::thread::current().name().unwrap_or("").to_owned();
            self.drops.lock().unwrap().push((self.id, thread));
        }
    }

    struct Landed;

    impl engine_kv::StoreHandle for Landed {
        fn poll(&mut self) -> engine_kv::HandleState {
            engine_kv::HandleState::Landed
        }
    }

    impl engine_kv::LeafStore for Probe {
        fn lookup_leaves(
            &self,
            _: u32,
            asks: &[engine_kv::LeafLookup<'_>],
            _: Option<&[u8]>,
        ) -> Vec<Option<Vec<bool>>> {
            (asks.iter())
                .map(|ask| {
                    Some(
                        ask.hashes
                            .iter()
                            .map(|&h| h == u64::from(self.id))
                            .collect(),
                    )
                })
                .collect()
        }
        fn post_load_leaves(
            &self,
            _: u32,
            loads: &[engine_kv::LeafPost<'_>],
            _: Option<&[u8]>,
        ) -> Vec<Result<Box<dyn engine_kv::StoreHandle>, engine_kv::PostFailure>> {
            (loads.iter())
                .map(|_| Ok(Box::new(Landed) as Box<dyn engine_kv::StoreHandle>))
                .collect()
        }
        fn post_save(
            &self,
            _: u32,
            _: engine_kv::pool::LeafId,
            _: &[u64],
            _: &[u32],
            _: &[u64],
        ) -> Result<Box<dyn engine_kv::StoreHandle>, engine_kv::PostFailure> {
            unreachable!("readers never save")
        }
    }

    /// Brings up one [`Probe`] per set, its id the first share's hash. A
    /// bring-up of `hold` waits for `gate`; the first `failures` fail.
    #[derive(Default)]
    struct Fake {
        calls: Mutex<Vec<u64>>,
        drops: Arc<Mutex<Vec<(u16, String)>>>,
        hold: Option<u64>,
        gate: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        failures: std::sync::atomic::AtomicUsize,
        /// Every bring-up names a set it can never serve.
        invalid: bool,
    }

    impl StageReaders for Fake {
        fn bring_up(
            &self,
            shares: &[Option<DkvShare>],
            _: &[Vec<LayerSlice>],
        ) -> Result<Vec<GatherPart>, BringUpError> {
            let hash = shares[0].as_ref().unwrap().kv_config_hash;
            self.calls.lock().unwrap().push(hash);
            if self.hold == Some(hash)
                && let Some(gate) = self.gate.lock().unwrap().take()
            {
                gate.recv().unwrap();
            }
            let failures = &self.failures;
            if failures.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                failures.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                return Err(BringUpError::Unreachable("unreachable".into()));
            }
            if self.invalid {
                return Err(BringUpError::Invalid("no such share".into()));
            }
            Ok(vec![GatherPart {
                store: Arc::new(Probe {
                    id: u16::try_from(hash).unwrap(),
                    drops: Arc::clone(&self.drops),
                }),
                held_leaves: 1,
                id: 0,
            }])
        }
    }

    fn fast() -> Backoff {
        Backoff {
            first: Duration::from_millis(5),
            most: Duration::from_millis(20),
        }
    }

    fn eventually(what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn set(hash: u64) -> StageShares {
        let mut share = share(0);
        share.kv_config_hash = hash;
        StageShares::new(vec![Some(share)], Vec::new())
    }

    fn serves(store: &GatherStore, hash: u64) -> bool {
        use engine_kv::LeafStore as _;
        let ask = engine_kv::LeafLookup {
            leaf: engine_kv::pool::LeafId(0),
            hashes: &[hash],
            page_indices: &[],
        };
        store.lookup_leaves(0, &[ask], None) == [Some(vec![true])]
    }

    const WORKER: &str = "mach-stage-gather";

    #[test]
    fn a_slow_bring_up_of_an_older_set_never_replaces_a_newer_one() {
        let (open, gate) = std::sync::mpsc::channel();
        let fake = Arc::new(Fake {
            hold: Some(1),
            gate: Mutex::new(Some(gate)),
            ..Fake::default()
        });
        let store = GatherStore::default();
        let gather = StageGather::start(store.clone(), fake.clone(), fast()).unwrap();
        let listen = gather.listener();
        listen(&set(1));
        eventually("the first bring-up", || {
            fake.calls.lock().unwrap().len() == 1
        });
        listen(&set(2));
        open.send(()).unwrap();
        eventually("the newer set", || serves(&store, 2));
        assert_eq!(*fake.calls.lock().unwrap(), vec![1, 2]);
        eventually("the stale readers stopped", || {
            fake.drops.lock().unwrap().contains(&(1, WORKER.to_owned()))
        });
        gather.release();
    }

    #[test]
    fn old_readers_serve_until_new_ones_are_up_and_stop_off_the_engine_thread() {
        let fake = Arc::new(Fake::default());
        let store = GatherStore::default();
        let gather = StageGather::start(store.clone(), fake.clone(), fast()).unwrap();
        let listen = gather.listener();
        listen(&set(1));
        eventually("the first set", || serves(&store, 1));
        let mut load = {
            use engine_kv::LeafStore as _;
            let load = engine_kv::LeafPost {
                leaf: engine_kv::pool::LeafId(0),
                hashes: &[1],
                page_indices: &[],
                dst: &[0],
            };
            (store.post_load_leaves(0, &[load], None).pop())
                .expect("one result per load")
                .unwrap()
        };
        listen(&set(2));
        eventually("the second set", || serves(&store, 2));
        assert_eq!(load.poll(), engine_kv::HandleState::Landed);
        std::thread::sleep(REAP_EVERY * 2);
        assert!(
            fake.drops.lock().unwrap().is_empty(),
            "the load holds set 1"
        );
        drop(load);
        eventually("set 1 stopped", || !fake.drops.lock().unwrap().is_empty());
        assert_eq!(*fake.drops.lock().unwrap(), vec![(1, WORKER.to_owned())]);
        gather.release();
    }

    #[test]
    fn a_failed_bring_up_is_retried() {
        let fake = Arc::new(Fake::default());
        fake.failures.store(2, std::sync::atomic::Ordering::SeqCst);
        let store = GatherStore::default();
        let gather = StageGather::start(store.clone(), fake.clone(), fast()).unwrap();
        gather.listener()(&set(5));
        eventually("the readers after two failures", || serves(&store, 5));
        assert_eq!(*fake.calls.lock().unwrap(), vec![5, 5, 5]);
        gather.release();
    }

    /// A set the readers can never serve is tried once, not again on every
    /// backoff; the next set the hand-offs name is still brought up.
    #[test]
    fn an_invalid_set_is_not_retried() {
        let fake = Arc::new(Fake {
            invalid: true,
            ..Fake::default()
        });
        let store = GatherStore::default();
        let gather = StageGather::start(store.clone(), fake.clone(), fast()).unwrap();
        let listen = gather.listener();
        listen(&set(5));
        eventually("the first bring-up", || {
            fake.calls.lock().unwrap().len() == 1
        });
        std::thread::sleep(fast().most * 5);
        assert_eq!(*fake.calls.lock().unwrap(), vec![5], "never retried");
        assert!(!serves(&store, 5));
        listen(&set(6));
        eventually("the next set's bring-up", || {
            fake.calls.lock().unwrap().len() == 2
        });
        gather.release();
    }

    /// A bring-up that ends while shutdown waits for it hands its readers
    /// to `release`, which stops them, rather than leaking them.
    #[test]
    fn a_bring_up_ending_within_the_shutdown_wait_is_stopped_not_leaked() {
        let (open, gate) = std::sync::mpsc::channel();
        let fake = Arc::new(Fake {
            hold: Some(7),
            gate: Mutex::new(Some(gate)),
            ..Fake::default()
        });
        let store = GatherStore::default();
        let gather = StageGather::start(store.clone(), fake.clone(), fast()).unwrap();
        gather.listener()(&set(7));
        eventually("the bring-up", || fake.calls.lock().unwrap().len() == 1);
        let opener = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            open.send(()).unwrap();
        });
        gather.release();
        opener.join().unwrap();
        let drops = fake.drops.lock().unwrap().clone();
        assert_eq!(drops.len(), 1, "release stopped the late readers");
        assert_eq!(drops[0].0, 7);
        assert_eq!(gather.readers(), 0, "nothing installed after shutdown");
    }

    #[test]
    fn shutdown_stops_the_readers_and_installs_nothing_after() {
        let fake = Arc::new(Fake::default());
        let store = GatherStore::default();
        let gather = StageGather::start(store.clone(), fake.clone(), fast()).unwrap();
        let listen = gather.listener();
        listen(&set(3));
        eventually("the readers", || serves(&store, 3));
        gather.release();
        assert_eq!(gather.readers(), 0);
        assert_eq!(fake.drops.lock().unwrap().len(), 1, "stopped by release");
        listen(&set(4));
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(*fake.calls.lock().unwrap(), vec![3]);
        assert_eq!(
            Arc::strong_count(&fake),
            1,
            "the worker let go of the readers"
        );
    }

    #[test]
    fn the_retry_wait_doubles_to_its_bound() {
        let backoff = Backoff {
            first: Duration::from_secs(1),
            most: Duration::from_secs(5),
        };
        let waits: Vec<u64> = (1..=5).map(|n| backoff.after(n).as_secs()).collect();
        assert_eq!(waits, vec![1, 2, 4, 5, 5]);
    }

    #[test]
    fn a_trailing_leaf_without_layers_is_not_read() {
        let mut stage = slices(&[0, 1, 2, 3], 4, 2);
        stage[1].layers.clear();
        assert_eq!(held_leaves(&stage), Ok(1));
        stage.swap(0, 1);
        assert!(held_leaves(&stage).is_err(), "a gap before a held leaf");
    }
}
