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
//! The transfer connector: leases on the export side, reads on the import
//! side, over any [`KvTransport`].
//!
//! Export. A minted export holds its pages until the first of: every device's
//! read notification (each read carries one, delivered once its data moved),
//! a `drop` from a reader that gave up before reading, the router's
//! `ReleaseKvExport`, or the lease deadline. A page-aligned reader of another
//! layout sends `cover` with how many reads it posted and the lease settles
//! after that many notices instead: a DCP reader pulls replicated prefill
//! pages, and a DP reader of a DCP export reads only the ranks that hold its
//! pages, so neither reads every prefill device. Nothing ever revokes a lease early, so a reader
//! can only see reused pages after its own deadline.
//!
//! Import. A planned import validates the handle and attaches the peer; a
//! started one queues one read per device, which the transport posts off the
//! engine loop. An import abandoned before its read posted is cancelled in the
//! queue and never writes. A read that lands after the lease
//! deadline (minus a margin for clock skew between the engines) is a failure,
//! and so is one still pending at its deadline. A failed read's pages stay
//! held until the transport reports it terminal, and are leaked rather than
//! reused if it never does; the leaked read keeps its transfer and peer
//! attachment until the transport settles it.

use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use engine_core::{
    disagg::{DisaggCapabilities, DisaggConfig, DisaggRole, ImportOutcome, KvTransferError},
    request::RequestId,
};
use engine_kv::{
    ExportSnapshot, ImportTargets, KVLayout, KvTransferConnector, LayerSlice, TransferPoll,
};
use tracing::{debug, warn};

use crate::{
    handle::{
        DeviceAgent, DkvShare, GroupExport, KvHandle, MAX_HANDLE_BYTES, SCHEMA_VERSION,
        token_digest,
    },
    layout::{TransferLayout, compat_digest, page_geometry_digest},
    notice,
    transport::{Desc, KvTransport, PeerId, PeerSpec, ReadPart, TransferId, TransferState},
};

/// A handle's `u64` address or size as a native one.
#[allow(clippy::cast_possible_truncation)] // Mach builds for 64-bit targets only.
fn native(value: u64) -> usize {
    value as usize
}

/// Local and wall-clock time, injectable so tests can expire leases.
pub trait Clock: Send + Sync {
    fn now(&self) -> Instant;
    /// Milliseconds since the Unix epoch: the only time two engines share.
    fn unix_ms(&self) -> u64;
}

pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn unix_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }
}

/// What a connector needs to know about its engine.
#[derive(Clone)]
pub struct ConnectorSetup {
    pub role: DisaggRole,
    pub config: DisaggConfig,
    /// The served model's id, folded into the compatibility digest.
    pub model_id: String,
    /// The KV geometry, for the digest and the per-page byte counts.
    pub kv_layout: KVLayout,
    /// Per-group sliding window, parallel to `kv_layout.groups`.
    pub windows: Vec<Option<usize>>,
    /// Where each group's tensor lives on each device.
    pub transfer: TransferLayout,
}

/// Whether planning an import still has to match the handle's token digest
/// against the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenDigest {
    Check,
    /// The caller matched it already: a pipeline import checks every stage's
    /// fragment against the one digest it verified.
    Verified,
}

/// A transfer connector over `transport`.
pub struct DisaggConnector {
    role: DisaggRole,
    config: DisaggConfig,
    transport: Arc<dyn KvTransport>,
    transfer: TransferLayout,
    digest: [u8; 32],
    instance: Vec<u8>,
    capabilities: DisaggCapabilities,
    clock: Arc<dyn Clock>,
    state: Mutex<State>,
    scatter: Option<Vec<ScatterGroup>>,
    /// Set for a pipeline stage's exports: how long past its original lease
    /// deadline an export no reader settled is still held.
    unread_grace: Option<Duration>,
    pipeline_stage: Option<(Vec<u8>, u32)>,
    /// This exporter's own dKV share, stamped on every handle it mints so a
    /// reader can reload the pages from it later. See [`Self::with_dkv_share`].
    dkv_share: Option<DkvShare>,
    /// Devices of one data-parallel replica: the layout's TP degree. The
    /// transfer layout spans every replica's devices, replica by replica.
    replica_devices: usize,
    /// Decode context parallel degree of this engine. 1 is unsharded, and the
    /// value [`Self::with_dcp`] has not been called with.
    dcp_size: usize,
    /// Consecutive positions one rank owns. 1 is a token stripe.
    dcp_interleave: usize,
    /// Scheduler tokens per page on this engine.
    scheduler_page: usize,
    /// Device-page geometry, compared when the scheduler page differs.
    page_geometry: [u8; 32],
    /// Set for a pipeline stage read by a DCP decoder: the stage's digest is
    /// the decoder's per-rank one, so a digest match still needs the stride.
    /// See [`Self::with_page_stride`].
    page_stride: Option<usize>,
}

/// Validated class-local layer assembly into a complete decoder page. It
/// holds a stage's slice of the page and the decoder's page stride, which may
/// be padded.
pub(crate) struct ScatterGroup {
    pub slice: LayerSlice,
    pub destination_page_bytes: usize,
}

struct Export {
    id: RequestId,
    /// When the export expires if nothing settles it first. An ordinary
    /// export's is its lease deadline, which a renewal moves later;
    /// `ReleaseKvExport` settles one directly and leaves this alone. A
    /// pipeline stage's is fixed at `unread_grace` past the deadline its handle
    /// carries, since importers judge reads by that deadline whatever happens
    /// to the lease.
    deadline: Instant,
    /// Bit `d` is set once device `d`'s read notification arrived.
    devices_read: u64,
    /// How the lease settled, once it has: a `max.disagg.export_lease_outcome`
    /// label.
    settled: Option<&'static str>,
    /// Read notices seen. A page-aligned import names how many to expect.
    read_notices: u32,
    /// Set by a `cover` notice. `None` keeps the per-device settle rule.
    expected_reads: Option<u32>,
}

#[derive(Clone, Copy)]
enum ImportPhase {
    Planned,
    Reading {
        transfer: TransferId,
        posted: Instant,
        /// Bytes the reads move, summed over devices.
        bytes: u64,
    },
    /// Failed or aborted while its read may still write. The scheduler
    /// releases it promptly, which moves it to quarantine.
    Abandoned {
        transfer: TransferId,
    },
}

struct Import {
    handle: KvHandle,
    peer: PeerId,
    /// The exporter's lease deadline, on this engine's clock.
    deadline: Instant,
    next_renew: Instant,
    phase: ImportPhase,
    /// How this handle's pages map onto the local ones.
    layout: ImportLayout,
}

/// How an importer pairs an export's pages with its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImportLayout {
    /// Rank `r`'s slot `k` is the exporter's slot `k`.
    Same,
    /// Local DCP owns whole device pages. Rank `r`'s logical page `k` is the
    /// unsharded exporter's page `k * dcp + r`.
    PageStride { dcp: usize },
    /// The reverse: a one-device DP replica reads a DCP export whose ranks
    /// own whole device pages. Local page `m` is remote rank `m % dcp`'s
    /// device page `page_ids[m / dcp]`: a DCP engine stores logical page `j`
    /// at device page `j` on every rank (MAX's `ContextParallelLayout`).
    PageGather { dcp: usize },
}

impl ImportLayout {
    /// Whether the reader settles the lease by `cover` rather than by the
    /// per-device rule.
    fn covers(self) -> bool {
        !matches!(self, Self::Same)
    }
}

struct Quarantined {
    peer: PeerId,
    transfer: TransferId,
    since: Instant,
    lease_id: u64,
}

#[derive(Default)]
struct State {
    next_lease: u64,
    exports: HashMap<u64, Export>,
    export_leases: HashMap<RequestId, u64>,
    imports: HashMap<RequestId, Import>,
    quarantine: HashMap<RequestId, Quarantined>,
    /// Reads still pending past quarantine. Their pages are leaked, but the
    /// transfer and the peer stay held until the transport reports the read
    /// terminal: a one-sided read may need both while it still writes. Not
    /// [`KvTransferConnector::pending`], so an idle engine parks over them;
    /// [`KvTransferConnector::settling`], which only the shutdown drain waits
    /// on.
    stuck: Vec<Quarantined>,
    outcomes: Vec<(RequestId, ImportOutcome)>,
    released: Vec<RequestId>,
    leaked: Vec<RequestId>,
}

impl DisaggConnector {
    fn export_devices(
        &self,
        replica: usize,
    ) -> Result<(Range<usize>, Vec<DeviceAgent>), KvTransferError> {
        if !self.role.exports() {
            return Err(KvTransferError::Unsupported);
        }
        let range = replica_range(replica, self.replica_devices, self.transfer.devices())?;
        let devices = self
            .transport
            .local_agents()
            .get(range.clone())
            .ok_or(KvTransferError::LayoutMismatch)?
            .to_vec();
        Ok((range, devices))
    }

    #[must_use]
    pub fn new(setup: ConnectorSetup, transport: Arc<dyn KvTransport>) -> Self {
        Self::with_clock(setup, transport, Arc::new(SystemClock))
    }

    #[must_use]
    pub fn with_clock(
        setup: ConnectorSetup,
        transport: Arc<dyn KvTransport>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let digest = compat_digest(&setup.model_id, &setup.kv_layout, &setup.windows);
        let page_geometry = page_geometry_digest(&setup.kv_layout, &setup.windows);
        let scheduler_page = setup.kv_layout.groups.first().map_or(0, |g| g.page_size);
        let capabilities = DisaggCapabilities {
            kv_export: setup.role.exports(),
            kv_import: setup.role.imports(),
            schema_version: SCHEMA_VERSION,
            transport: transport.backend(),
            compat_digest: digest.to_vec(),
            tp_degree: u32::try_from(setup.kv_layout.n_devices).unwrap_or(u32::MAX),
            page_size: setup
                .kv_layout
                .groups
                .first()
                .map_or(0, |g| u32::try_from(g.page_size).unwrap_or(u32::MAX)),
            media: false,
            // `with_dcp` overwrites these. Until it runs the engine is the
            // unsharded cache every existing caller is.
            dcp_size: 1,
            dcp_interleave: 1,
            page_geometry: page_geometry.to_vec(),
        };
        Self {
            role: setup.role,
            config: setup.config,
            transport,
            transfer: setup.transfer,
            digest,
            instance: uuid::Uuid::new_v4().as_bytes().to_vec(),
            capabilities,
            clock,
            state: Mutex::new(State {
                next_lease: 1,
                ..State::default()
            }),
            scatter: None,
            unread_grace: None,
            pipeline_stage: None,
            dkv_share: None,
            replica_devices: setup.kv_layout.n_devices.max(1),
            dcp_size: 1,
            dcp_interleave: 1,
            scheduler_page,
            page_geometry,
            page_stride: None,
        }
    }

    /// The engine's decode context parallel layout. Unset, the connector
    /// reports an unsharded cache, which is what every existing caller is.
    #[must_use]
    pub fn with_dcp(mut self, dcp_size: usize, dcp_interleave: usize) -> Self {
        self.dcp_size = dcp_size.max(1);
        self.dcp_interleave = dcp_interleave.max(1);
        self.capabilities.dcp_size = u32::try_from(self.dcp_size).unwrap_or(u32::MAX);
        self.capabilities.dcp_interleave = u32::try_from(self.dcp_interleave).unwrap_or(u32::MAX);
        self
    }

    /// Holds PP source exports past their lease until a reader settles them,
    /// `grace` past the original deadline at most.
    ///
    /// Expiry does not prove a remote one-sided read has stopped, so an export
    /// is never freed at its deadline. It need not be: a read only reads these
    /// pages, an importer posts none within `post_margin` of the original
    /// deadline, and it discards one that lands within `landing_margin` of it,
    /// however its lease was renewed. Past the deadline no importer can use the
    /// pages, alive or not, provided the two clocks disagree by less than
    /// `grace`. Without the bound, an importer that died holding the handle
    /// kept the pages and the prefill seat for the life of the process.
    #[must_use]
    pub fn hold_exports_past_lease(mut self, grace: Duration) -> Self {
        self.unread_grace = Some(grace);
        self
    }

    /// Scatters each imported page's layers into the destination page's
    /// layer slices (a PP stage's fragment of a complete decoder's page).
    pub(crate) fn with_scatter(mut self, scatter: Vec<ScatterGroup>) -> Self {
        self.scatter = Some(scatter);
        self
    }

    /// Reads a one-device exporter's pages into `dcp` page-aligned ranks
    /// ([`ImportLayout::PageStride`]) in place of the layout
    /// [`decide_import_layout`] would pick. The compat digest must still match.
    ///
    /// This connector's layout is one rank's: one device, `rank_page`-token
    /// pages, the same digest as the exporter's. Its transfer layout spans the
    /// `dcp` ranks, whose scheduler page is `dcp` of these pages. A PP stage
    /// hands off to a DCP decoder this way: the stage digest must match the
    /// decoder's per-rank geometry, so [`decide_import_layout`] would pick
    /// [`ImportLayout::Same`].
    pub(crate) fn with_page_stride(mut self, dcp: usize, rank_page: usize) -> Self {
        self.replica_devices = dcp;
        self.scheduler_page = rank_page * dcp;
        self.page_stride = Some(dcp);
        self
    }

    /// [`KvTransferConnector::plan_import`] of a handle already decoded.
    /// `digest` is [`TokenDigest::Verified`] when the caller matched the
    /// handle's token digest against `tokens` itself.
    pub(crate) fn plan_decoded(
        &self,
        id: RequestId,
        handle: KvHandle,
        tokens: &[i64],
        images: &[engine_core::request::RequestImage],
        digest: TokenDigest,
    ) -> Result<usize, KvTransferError> {
        let (exported, layout) = self.validate(&handle, tokens, images, digest)?;
        // A stride maps exporter pages from token 0 ([`stride_suffix_ok`]), so
        // a strided handle that starts past slot 0 is refused here, before
        // [`KvTransferConnector::import_origins`] divides its first slot.
        if matches!(layout, ImportLayout::PageStride { .. })
            && handle.groups.iter().any(|group| group.first_slot != 0)
        {
            return Err(KvTransferError::LayoutMismatch);
        }

        let remaining = Duration::from_millis(
            handle
                .lease_deadline_unix_ms
                .saturating_sub(self.clock.unix_ms()),
        );
        if remaining < self.config.post_margin {
            return Err(KvTransferError::LeaseExpired);
        }
        let peer = self
            .transport
            .attach(&PeerSpec {
                instance: &handle.source_instance,
                devices: &handle.devices,
            })
            .map_err(KvTransferError::Transport)?;
        let now = self.clock.now();
        self.lock().imports.insert(
            id,
            Import {
                handle,
                peer,
                deadline: now + remaining,
                next_renew: now + self.config.renew_every,
                phase: ImportPhase::Planned,
                layout,
            },
        );
        Ok(exported)
    }

    /// Tells the exporter of a handle this connector will never read that its
    /// lease can go.
    pub(crate) fn drop_unread_handle(&self, handle: &KvHandle) {
        if let Ok(peer) = self.transport.attach(&PeerSpec {
            instance: &handle.source_instance,
            devices: &handle.devices,
        }) {
            let _ = self
                .transport
                .notify(peer, &Self::message("drop", handle.lease_id, 0));
            self.transport.detach(peer);
        }
    }

    /// Binds exported fragments to their artifact and ordered stage.
    #[must_use]
    pub fn with_pipeline_stage(mut self, contract: Vec<u8>, stage: u32) -> Self {
        self.pipeline_stage = Some((contract, stage));
        self
    }

    /// Names the exporter's own dKV `share` on every handle it mints. A
    /// pipeline stage's share keys on its own layout and executable, which
    /// its reader cannot derive, so the reader learns it here. A share no
    /// reader could attach to is left off, with a warning: its hand-offs
    /// then name no share, and no decoder can reload from it.
    #[must_use]
    pub fn with_dkv_share(mut self, share: Option<DkvShare>) -> Self {
        self.dkv_share = share.filter(|share| {
            let attachable = share.is_attachable();
            if !attachable {
                warn!(
                    endpoint = %share.endpoint,
                    tenant = %share.tenant_id,
                    kv_config_hash = share.kv_config_hash,
                    groups = ?share.groups,
                    "the exporter's dKV share is incomplete, so its hand-offs name none \
                     and no decoder can reload its pages from it"
                );
            }
            attachable
        });
        self
    }

    /// Retires a lease the coordinator has never published to a reader.
    /// The caller must retain exclusive ownership of the handle.
    pub fn release_unpublished_export(&self, bytes: &[u8]) -> bool {
        let Ok(handle) = KvHandle::decode_checked(bytes) else {
            return false;
        };
        if handle.source_instance != self.instance {
            return false;
        }
        let mut state = self.lock();
        let Some(export) = state.exports.get_mut(&handle.lease_id) else {
            return false;
        };
        export.settled.get_or_insert("released_drop");
        true
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("disagg connector state poisoned")
    }

    /// Whether a leaked read is still pending. Only this connector's polls
    /// settle it, so a connector holding one must not be dropped.
    pub(crate) fn has_stuck(&self) -> bool {
        !self.lock().stuck.is_empty()
    }

    fn message(kind: &str, lease: u64, value: impl std::fmt::Display) -> Vec<u8> {
        notice::message(notice::DI_PREFIX, kind, lease, value)
    }

    /// Tell an exporter its lease can go: the reader will never read it.
    fn drop_lease(&self, import: &Import) {
        let message = Self::message("drop", import.handle.lease_id, 0);
        if let Err(err) = self.transport.notify(import.peer, &message) {
            debug!("could not release an abandoned export early: {err}");
        }
    }

    fn apply_notification(&self, state: &mut State, message: &[u8], now: Instant) {
        let Some(notice::Notice { kind, lease, value }) = notice::parse(notice::DI_PREFIX, message)
        else {
            return;
        };
        let devices = self.replica_devices;
        let Some(export) = state.exports.get_mut(&lease) else {
            return;
        };
        match kind {
            "read" => {
                export.read_notices = export.read_notices.saturating_add(1);
                // A page-stride or gather reader numbers its notices from 64,
                // so they cannot settle the lease through the per-device rule
                // before `cover` says how many reads it posted.
                if value < 64 {
                    export.devices_read |= 1 << value;
                    if export.expected_reads.is_none()
                        && export.devices_read.count_ones() as usize >= devices
                    {
                        export.settled.get_or_insert("released_read");
                    }
                }
                if export
                    .expected_reads
                    .is_some_and(|n| export.read_notices >= n)
                {
                    export.settled.get_or_insert("released_read");
                }
            }
            "cover" => {
                export.expected_reads = Some(u32::try_from(value).unwrap_or(u32::MAX));
                if export.read_notices >= export.expected_reads.unwrap_or(u32::MAX) {
                    export.settled.get_or_insert("released_read");
                }
            }
            "drop" => {
                export.settled.get_or_insert("released_drop");
            }
            "renew" if self.unread_grace.is_none() => {
                let extend = Duration::from_millis(value).min(self.config.max_lease);
                export.deadline = export.deadline.max(now + extend);
            }
            _ => {}
        }
    }

    fn validate(
        &self,
        handle: &KvHandle,
        tokens: &[i64],
        images: &[engine_core::request::RequestImage],
        digest: TokenDigest,
    ) -> Result<(usize, ImportLayout), KvTransferError> {
        if handle.backend != self.capabilities.transport {
            return Err(KvTransferError::Transport(format!(
                "the exporter uses {}, this engine {}",
                handle.backend, self.capabilities.transport
            )));
        }
        let layout = self.import_layout(handle)?;
        let exported = handle.num_tokens as usize;
        if exported + 1 != tokens.len()
            || (digest == TokenDigest::Check
                && token_digest(&tokens[..exported]) != handle.token_digest)
        {
            return Err(KvTransferError::TokenMismatch);
        }
        // Decode replays the tail without vision rows; every image must be in KV.
        if images.iter().any(|image| {
            image
                .image_token_indices
                .iter()
                .any(|&index| usize::try_from(index).map_or(true, |index| index >= exported))
        }) || handle.media_digest != crate::handle::media_digest(images)
        {
            return Err(KvTransferError::TokenMismatch);
        }
        let devices = match layout {
            ImportLayout::Same => self.replica_devices,
            // Replicated prefill: every remote device holds every page, so
            // the device count need not equal this engine's. A gather reads
            // one rank's pages from each of the exporter's devices.
            ImportLayout::PageStride { .. } | ImportLayout::PageGather { .. } => {
                handle.devices.len()
            }
        };
        if devices == 0
            || (matches!(layout, ImportLayout::Same) && handle.devices.len() != devices)
            // A gather would scatter each rank's page into the same device.
            || matches!(layout, ImportLayout::PageGather { .. }) && self.scatter.is_some()
            // Every local device would need every gathered page; a DP replica
            // of one device is the layout this serves.
            || matches!(layout, ImportLayout::PageGather { .. }) && self.replica_devices != 1
            || handle.groups.len() != self.transfer.groups.len()
        {
            return Err(KvTransferError::LayoutMismatch);
        }
        for (i, (group, local)) in handle.groups.iter().zip(&self.transfer.groups).enumerate() {
            if !group.checked_origins() {
                return Err(KvTransferError::InvalidHandle(
                    "invalid KV origin routing metadata".into(),
                ));
            }
            if !group.checked_ordinary_geometry()
                || group.group_index as usize != i
                || native(group.page_bytes) != local.page_bytes
                || group.base_addrs.len() != devices
            {
                return Err(KvTransferError::LayoutMismatch);
            }
        }
        Ok((exported, layout))
    }

    /// Same digest, an unsharded prefill feeding a page-aligned DCP decode, or
    /// a page-aligned DCP prefill feeding a DP decode. A connector fixed to a
    /// stride takes only a same-digest unsharded handle of one rank's page.
    fn import_layout(&self, handle: &KvHandle) -> Result<ImportLayout, KvTransferError> {
        if let Some(dcp) = self.page_stride {
            let unsharded = handle.dcp_size <= 1 && handle.dcp_interleave <= 1;
            return (handle.compat_digest.as_slice() == self.digest
                && unsharded
                && dcp > 1
                && handle.page_size as usize * dcp == self.scheduler_page
                && !handle.devices.is_empty())
            .then_some(ImportLayout::PageStride { dcp })
            .ok_or(KvTransferError::LayoutMismatch);
        }
        decide_import_layout(
            &self.digest,
            &self.page_geometry,
            self.dcp_size,
            self.dcp_interleave,
            self.scheduler_page,
            handle,
        )
    }

    /// The parts this import reads, each a local device with the exporter
    /// device it reads and every page it copies. A [`ImportLayout::Same`]
    /// import gives every rank a part. Rank `r` of a [`ImportLayout::Same`] import
    /// reads the exporter's rank `r`; the other layouts are described at
    /// [`stride_plan`] and [`gather_plan`]. A scatter applies on top.
    fn read_parts(
        &self,
        handle: &KvHandle,
        targets: &ImportTargets,
        layout: ImportLayout,
    ) -> Vec<ReadPart> {
        let first = targets.replica * self.replica_devices;
        let plans = match layout {
            ImportLayout::Same => same_plan(handle, targets, first, self.replica_devices),
            ImportLayout::PageStride { dcp } => {
                stride_plan(handle, targets, first, self.replica_devices, dcp)
            }
            ImportLayout::PageGather { dcp } => gather_plan(handle, targets, first, dcp),
        };
        let spans: Option<Vec<_>> = self
            .scatter
            .as_ref()
            .map(|scatter| scatter.iter().map(|map| map.slice.spans()).collect());
        plans
            .into_iter()
            .map(|plan| ReadPart {
                local_device: plan.local_device,
                remote_device: plan.remote_device,
                descs: self.plan_descs(handle, &plan, spans.as_deref()),
            })
            .collect()
    }

    /// The descriptors of `plan`: whole pages, or each page's layer spans
    /// into the decoder's complete page when this connector scatters.
    fn plan_descs(
        &self,
        handle: &KvHandle,
        plan: &PartPlan,
        spans: Option<&[Vec<engine_kv::SliceSpan>]>,
    ) -> Vec<Desc> {
        let mut descs = Vec::new();
        for &PagePair {
            group: g,
            local: local_page,
            remote: remote_page,
        } in &plan.pages
        {
            let remote = &handle.groups[g];
            let page_bytes = native(remote.page_bytes);
            let source = native(remote.base_addrs[plan.remote_device]) + remote_page * page_bytes;
            match (spans, &self.scatter) {
                (Some(spans), Some(scatter)) => {
                    let page = self.transfer.groups[g].bases[plan.local_device]
                        + local_page * scatter[g].destination_page_bytes;
                    descs.extend(spans[g].iter().map(|span| Desc {
                        local: page + span.complete,
                        remote: source + span.slice,
                        len: span.len,
                    }));
                }
                _ => descs.push(Desc {
                    local: self.transfer.page_addr(g, plan.local_device, local_page),
                    remote: source,
                    len: page_bytes,
                }),
            }
        }
        descs
    }

    fn renew_due(&self, import: &mut Import, now: Instant) {
        if now < import.next_renew {
            return;
        }
        import.next_renew = now + self.config.renew_every;
        let ms = u64::try_from(self.config.renew_for.as_millis()).unwrap_or(u64::MAX);
        let message = Self::message("renew", import.handle.lease_id, ms);
        if let Err(err) = self.transport.notify(import.peer, &message) {
            debug!("could not renew an export lease: {err}");
        }
    }

    /// Advance one import. Returns whether it leaves the import table, and
    /// the outcome to report, if any.
    fn progress_import(&self, import: &mut Import, now: Instant) -> (bool, Option<ImportOutcome>) {
        match import.phase {
            ImportPhase::Planned => {
                self.renew_due(import, now);
                (false, None)
            }
            ImportPhase::Reading {
                transfer,
                posted,
                bytes,
            } => match self.transport.state(transfer) {
                TransferState::Done => {
                    self.transport.forget(transfer);
                    engine_telemetry::metrics::record_disagg_import_read(
                        bytes,
                        now.duration_since(posted).as_secs_f64() * 1e3,
                    );
                    if now + self.config.landing_margin > import.deadline {
                        warn!(
                            lease = import.handle.lease_id,
                            "a KV read landed too close to its lease deadline to trust"
                        );
                        (
                            true,
                            Some(ImportOutcome::Failed(KvTransferError::LeaseExpired)),
                        )
                    } else {
                        (true, Some(ImportOutcome::Landed))
                    }
                }
                TransferState::Failed(why) => {
                    self.drop_lease(import);
                    self.transport.forget(transfer);
                    (
                        true,
                        Some(ImportOutcome::Failed(KvTransferError::Transport(why))),
                    )
                }
                TransferState::Pending => {
                    if now.duration_since(posted) >= self.config.read_deadline {
                        self.transport.cancel(transfer);
                        import.phase = ImportPhase::Abandoned { transfer };
                        (
                            false,
                            Some(ImportOutcome::Failed(KvTransferError::TimedOut)),
                        )
                    } else {
                        self.renew_due(import, now);
                        (false, None)
                    }
                }
            },
            ImportPhase::Abandoned { transfer } => {
                if self.transport.state(transfer) == TransferState::Pending {
                    (false, None)
                } else {
                    self.drop_lease(import);
                    self.transport.forget(transfer);
                    (true, None)
                }
            }
        }
    }
}

/// Where `target` starts within `handle`'s pages, when it reads a suffix of
/// them: it starts at or past the handle's first slot, ends where the handle
/// ends, and reads at least one page of a non-empty group.
fn suffix_offset(handle: &GroupExport, target: &engine_kv::GroupPages) -> Option<usize> {
    let skip = target.first_slot.checked_sub(handle.first_slot as usize)?;
    let ends = skip.checked_add(target.pages.len())? == handle.page_ids.len();
    (ends && !target.pages.is_empty()).then_some(skip)
}

/// One local page and the exporter page it copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PagePair {
    group: usize,
    local: usize,
    remote: usize,
}

/// The pages one local device reads from one exporter device.
#[derive(Debug, PartialEq, Eq)]
struct PartPlan {
    local_device: usize,
    remote_device: usize,
    pages: Vec<PagePair>,
}

/// Rank `r` reads the exporter's rank `r`, slot for slot from the target's
/// first slot on. Every rank gets a part, read or not: the per-device settle
/// rule counts one notice per exporter device.
fn same_plan(
    handle: &KvHandle,
    targets: &ImportTargets,
    first: usize,
    devices: usize,
) -> Vec<PartPlan> {
    (0..devices)
        .map(|rank| PartPlan {
            local_device: first + rank,
            remote_device: rank,
            pages: handle
                .groups
                .iter()
                .zip(&targets.groups)
                .enumerate()
                .flat_map(|(group, (remote, local))| {
                    let skip = local.first_slot - remote.first_slot as usize;
                    remote.page_ids[skip..].iter().zip(&local.pages).map(
                        move |(&remote, &local)| PagePair {
                            group,
                            local,
                            remote: remote as usize,
                        },
                    )
                })
                .collect(),
        })
        .collect()
}

/// One part per local rank that owns a page. Rank `r` reads exporter page
/// `k * dcp + r` for its logical page `k` from exporter device `r % n`: the
/// exporter's copy is replicated, so any of its devices holds every page.
fn stride_plan(
    handle: &KvHandle,
    targets: &ImportTargets,
    first: usize,
    devices: usize,
    dcp: usize,
) -> Vec<PartPlan> {
    let n_remote = handle.devices.len();
    (0..devices)
        .filter_map(|rank| {
            let pages: Vec<PagePair> = handle
                .groups
                .iter()
                .zip(&targets.groups)
                .enumerate()
                .flat_map(|(group, (remote, local))| {
                    local
                        .pages
                        .iter()
                        .enumerate()
                        .filter_map(move |(i, &local_page)| {
                            let src = stride_source_index(dcp, rank, local.first_slot + i);
                            Some(PagePair {
                                group,
                                local: local_page,
                                remote: *remote.page_ids.get(src)? as usize,
                            })
                        })
                })
                .collect();
            (!pages.is_empty()).then(|| PartPlan {
                local_device: first + rank,
                remote_device: rank % n_remote,
                pages,
            })
        })
        .collect()
}

/// One part per exporter rank that holds a local page, all into the
/// replica's one device. Local page `m` comes from rank `m % dcp`, at the
/// rank's device page `page_ids[m / dcp]`.
fn gather_plan(
    handle: &KvHandle,
    targets: &ImportTargets,
    device: usize,
    dcp: usize,
) -> Vec<PartPlan> {
    (0..dcp)
        .filter_map(|rank| {
            let pages: Vec<PagePair> = handle
                .groups
                .iter()
                .zip(&targets.groups)
                .enumerate()
                .flat_map(|(group, (remote, local))| {
                    local
                        .pages
                        .iter()
                        .enumerate()
                        .filter_map(move |(i, &local_page)| {
                            let (src, owner) = gather_source(dcp, local.first_slot + i);
                            if owner != rank {
                                return None;
                            }
                            Some(PagePair {
                                group,
                                local: local_page,
                                remote: *remote.page_ids.get(src)? as usize,
                            })
                        })
                })
                .collect();
            (!pages.is_empty()).then_some(PartPlan {
                local_device: device,
                remote_device: rank,
                pages,
            })
        })
        .collect()
}

/// Exporter page-list index for rank `rank`'s logical page `logical`.
fn stride_source_index(dcp: usize, rank: usize, logical: usize) -> usize {
    logical * dcp + rank
}

/// Exporter page-list index and rank for a DP reader's local page `local`.
fn gather_source(dcp: usize, local: usize) -> (usize, usize) {
    (local / dcp, local % dcp)
}

/// Whether `targets` is the page suffix the planned import can write.
fn targets_cover(
    handle: &KvHandle,
    targets: &ImportTargets,
    layout: ImportLayout,
    replica_devices: usize,
    transfer_devices: usize,
    scheduler_page: usize,
) -> bool {
    targets.num_tokens == handle.num_tokens as usize
        && (targets.replica + 1) * replica_devices <= transfer_devices
        && targets.groups.len() == handle.groups.len()
        && match layout {
            ImportLayout::Same => targets
                .groups
                .iter()
                .zip(&handle.groups)
                .all(|(target, group)| suffix_offset(group, target).is_some()),
            ImportLayout::PageStride { dcp } => {
                let num_tokens = handle.num_tokens as usize;
                targets
                    .groups
                    .iter()
                    .zip(&handle.groups)
                    .all(|(target, group)| {
                        stride_suffix_ok(
                            dcp,
                            scheduler_page,
                            num_tokens,
                            group.first_slot as usize,
                            group.page_ids.len(),
                            target.first_slot,
                            target.pages.len(),
                        )
                    })
            }
            ImportLayout::PageGather { dcp } => {
                let num_tokens = handle.num_tokens as usize;
                targets
                    .groups
                    .iter()
                    .zip(&handle.groups)
                    .all(|(target, group)| {
                        gather_suffix_ok(
                            dcp,
                            scheduler_page,
                            num_tokens,
                            group.first_slot as usize,
                            group.page_ids.len(),
                            target.first_slot,
                            target.pages.len(),
                        )
                    })
            }
        }
}

/// Device field of a read notice. Page-stride and gather notices start at 64
/// so they cannot settle a lease through the per-device rule before `cover`
/// arrives.
fn read_notice_device(layout: ImportLayout, remote_device: usize) -> u64 {
    if layout.covers() {
        64 + remote_device as u64
    } else {
        remote_device as u64
    }
}

/// Whether the local logical pages are the suffix of an unsharded export.
///
/// The export lists every device page from token 0. A local prefix hit drops
/// whole scheduler pages, which land on a device-page boundary because the
/// scheduler page is `dcp` device pages. An export that itself starts past
/// slot 0 is refused: the index would no longer be the token page.
fn stride_suffix_ok(
    dcp: usize,
    page_size: usize,
    num_tokens: usize,
    remote_first_slot: usize,
    remote_pages: usize,
    local_first_slot: usize,
    local_pages: usize,
) -> bool {
    if dcp == 0 || page_size == 0 || !page_size.is_multiple_of(dcp) || remote_first_slot != 0 {
        return false;
    }
    let rows = page_size / dcp;
    let remote_expected = num_tokens.div_ceil(rows);
    let logical = num_tokens.div_ceil(page_size);
    remote_pages == remote_expected
        && local_first_slot <= logical
        && local_pages == logical - local_first_slot
        && local_pages > 0
}

/// Whether the local pages are the suffix of a page-aligned DCP export.
///
/// `rows` is this engine's scheduler page, which is one device page of the
/// exporter's ranks. The export lists every logical page from token 0, `dcp`
/// device pages each; the local engine needs one page per `rows` tokens. A
/// local prefix hit drops whole local pages, each one rank's device page. An
/// export that itself starts past slot 0 is refused: its index would no
/// longer be the token page.
fn gather_suffix_ok(
    dcp: usize,
    rows: usize,
    num_tokens: usize,
    remote_first_slot: usize,
    remote_pages: usize,
    local_first_slot: usize,
    local_pages: usize,
) -> bool {
    if dcp == 0 || rows == 0 || remote_first_slot != 0 {
        return false;
    }
    let remote_expected = num_tokens.div_ceil(rows * dcp);
    let logical = num_tokens.div_ceil(rows);
    remote_pages == remote_expected
        && local_first_slot <= logical
        && local_pages == logical - local_first_slot
        && local_pages > 0
}

fn decide_import_layout(
    local_digest: &[u8],
    local_geometry: &[u8],
    dcp_size: usize,
    dcp_interleave: usize,
    scheduler_page: usize,
    handle: &KvHandle,
) -> Result<ImportLayout, KvTransferError> {
    if handle.compat_digest.as_slice() == local_digest {
        return Ok(ImportLayout::Same);
    }
    let rows = scheduler_page.checked_div(dcp_size).unwrap_or(0);
    let aligned = dcp_size > 1
        && rows > 0
        && scheduler_page.is_multiple_of(dcp_size)
        && dcp_interleave == rows;
    if aligned
        && handle.dcp_size == 1
        && handle.dcp_interleave == 1
        && handle.page_size as usize == rows
        && handle.page_geometry.as_slice() == local_geometry
        && !handle.devices.is_empty()
    {
        return Ok(ImportLayout::PageStride { dcp: dcp_size });
    }
    // A page-aligned DCP export into an unsharded engine whose page is one of
    // the exporter's device pages.
    let remote_dcp = handle.dcp_size as usize;
    let remote_page = handle.page_size as usize;
    if dcp_size == 1
        && scheduler_page > 0
        && remote_dcp > 1
        && remote_page == scheduler_page * remote_dcp
        && handle.dcp_interleave as usize == scheduler_page
        && handle.page_geometry.as_slice() == local_geometry
        && !handle.devices.is_empty()
        && handle.devices.len().is_multiple_of(remote_dcp)
    {
        return Ok(ImportLayout::PageGather { dcp: remote_dcp });
    }
    Err(KvTransferError::LayoutMismatch)
}

fn replica_range(
    replica: usize,
    replica_devices: usize,
    total_devices: usize,
) -> Result<Range<usize>, KvTransferError> {
    let first = replica
        .checked_mul(replica_devices)
        .ok_or(KvTransferError::LayoutMismatch)?;
    let end = first
        .checked_add(replica_devices)
        .ok_or(KvTransferError::LayoutMismatch)?;
    (end <= total_devices)
        .then_some(first..end)
        .ok_or(KvTransferError::LayoutMismatch)
}

impl KvTransferConnector for DisaggConnector {
    fn capabilities(&self) -> DisaggCapabilities {
        self.capabilities.clone()
    }

    fn export(
        &self,
        id: RequestId,
        snapshot: &ExportSnapshot,
        tokens: &[i64],
        lease: Option<Duration>,
        images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        let (range, devices) = self.export_devices(snapshot.replica)?;
        if snapshot.groups.len() != self.transfer.groups.len()
            || snapshot.num_tokens != tokens.len()
        {
            return Err(KvTransferError::NotResident);
        }
        let lease = self.config.lease_for(lease);
        let now = self.clock.now();
        let groups = snapshot
            .groups
            .iter()
            .zip(&self.transfer.groups)
            .map(|(group, local)| {
                if group.origins.len() != group.pages.len() {
                    return Err(KvTransferError::NotResident);
                }
                let (origins, sources) = crate::handle::encode_origins(&group.origins);
                if origins
                    .iter()
                    .any(|origin| origin.source_indices.len() > crate::handle::MAX_PAGE_SOURCES)
                {
                    return Err(KvTransferError::NoCapacity);
                }
                let exported = GroupExport {
                    group_index: u32::try_from(group.group_index)
                        .map_err(|_| KvTransferError::NotResident)?,
                    page_bytes: local.page_bytes as u64,
                    tensor_bytes: local.tensor_bytes as u64,
                    origins,
                    sources,
                    base_addrs: local.bases[range.clone()]
                        .iter()
                        .map(|&b| b as u64)
                        .collect(),
                    first_slot: u32::try_from(group.first_slot)
                        .map_err(|_| KvTransferError::NotResident)?,
                    page_ids: group
                        .pages
                        .iter()
                        .map(|&p| u32::try_from(p).map_err(|_| KvTransferError::NotResident))
                        .collect::<Result<_, _>>()?,
                };
                if !exported.checked_origins() {
                    return Err(KvTransferError::InvalidHandle(
                        "invalid KV origin routing metadata".into(),
                    ));
                }
                Ok(exported)
            })
            .collect::<Result<Vec<_>, KvTransferError>>()?;
        let mut state = self.lock();
        let lease_id = state.next_lease;
        let (pipeline_contract, pipeline_stage) = self.pipeline_stage.clone().unwrap_or_default();
        let handle = KvHandle {
            schema_version: SCHEMA_VERSION,
            source_instance: self.instance.clone(),
            backend: self.capabilities.transport.clone(),
            devices,
            lease_id,
            lease_deadline_unix_ms: self.clock.unix_ms()
                + u64::try_from(lease.as_millis()).unwrap_or(u64::MAX),
            compat_digest: self.digest.to_vec(),
            num_tokens: u32::try_from(tokens.len()).map_err(|_| KvTransferError::NotResident)?,
            token_digest: token_digest(tokens),
            media_digest: crate::handle::media_digest(images),
            pipeline_contract,
            pipeline_stage,
            dkv_share: self.dkv_share.clone(),
            reservation: Vec::new(),
            groups,
            dcp_size: u32::try_from(self.dcp_size).unwrap_or(u32::MAX),
            dcp_interleave: u32::try_from(self.dcp_interleave).unwrap_or(u32::MAX),
            page_size: u32::try_from(self.scheduler_page).unwrap_or(u32::MAX),
            page_geometry: self.page_geometry.to_vec(),
        };
        let bytes = handle.encode_to_bytes();
        // Every reader refuses a handle past the bound, so fail the export here
        // before holding anything for it.
        if bytes.len() > MAX_HANDLE_BYTES {
            warn!(
                request_id = id.0,
                bytes = bytes.len(),
                "a KV handle would exceed the wire bound; not exporting"
            );
            return Err(KvTransferError::NoCapacity);
        }
        state.next_lease += 1;
        state.exports.insert(
            lease_id,
            Export {
                id,
                deadline: now + lease + self.unread_grace.unwrap_or_default(),
                devices_read: 0,
                settled: None,
                read_notices: 0,
                expected_reads: None,
            },
        );
        state.export_leases.insert(id, lease_id);
        engine_telemetry::metrics::record_disagg_handle_bytes(bytes.len());
        Ok(Arc::from(bytes))
    }

    fn on_release(&self, id: RequestId) -> bool {
        let now = self.clock.now();
        let mut state = self.lock();
        if let Some(lease) = state.export_leases.remove(&id) {
            // An export the poll already settled has no hold left to take.
            return state.exports.contains_key(&lease);
        }
        if state.quarantine.contains_key(&id) {
            // The local prefill that replaced a failed import owns new pages.
            return false;
        }
        let Some(import) = state.imports.remove(&id) else {
            return false;
        };
        match import.phase {
            ImportPhase::Planned => {
                self.transport.detach(import.peer);
                false
            }
            ImportPhase::Reading { transfer, .. } | ImportPhase::Abandoned { transfer, .. } => {
                self.transport.cancel(transfer);
                state.quarantine.insert(
                    id,
                    Quarantined {
                        peer: import.peer,
                        transfer,
                        since: now,
                        lease_id: import.handle.lease_id,
                    },
                );
                true
            }
        }
    }

    fn release_export(&self, handle: &[u8]) -> bool {
        let Ok(handle) = KvHandle::decode_checked(handle) else {
            return false;
        };
        if handle.source_instance != self.instance {
            return false;
        }
        let mut state = self.lock();
        match state.exports.get_mut(&handle.lease_id) {
            Some(export) if export.settled.is_none() => {
                if self.unread_grace.is_none() {
                    export.settled = Some("released_rpc");
                }
                true
            }
            _ => false,
        }
    }

    fn plan_import(
        &self,
        id: RequestId,
        handle: &[u8],
        tokens: &[i64],
        images: &[engine_core::request::RequestImage],
    ) -> Result<usize, KvTransferError> {
        if !self.role.imports() {
            return Err(KvTransferError::Unsupported);
        }
        let handle = KvHandle::decode_checked(handle)?;
        self.plan_decoded(id, handle, tokens, images, TokenDigest::Check)
    }

    fn import_origins(&self, id: RequestId) -> Vec<engine_kv::GroupPages> {
        self.lock()
            .imports
            .get(&id)
            .map_or_else(Vec::new, |import| {
                // Origins are reported per local scheduler page. A gathered
                // exporter page is `dcp` local pages, each with its origin. A
                // strided local page holds `dcp` exporter pages (rank `r`'s
                // device page `k` is exporter page `k * dcp + r`), so their
                // origins fold into one.
                import
                    .handle
                    .groups
                    .iter()
                    .map(|group| {
                        let origins = group.page_origins();
                        let (first_slot, origins) = match import.layout {
                            ImportLayout::PageGather { dcp } => (
                                group.first_slot as usize * dcp,
                                origins
                                    .into_iter()
                                    .flat_map(|origin| std::iter::repeat_n(origin, dcp))
                                    .collect(),
                            ),
                            // Planning refused a strided handle past slot 0.
                            ImportLayout::PageStride { dcp } => {
                                (0, origins.chunks(dcp).map(fold_origins).collect())
                            }
                            ImportLayout::Same => (group.first_slot as usize, origins),
                        };
                        engine_kv::GroupPages {
                            group_index: group.group_index as usize,
                            first_slot,
                            pages: Vec::new(),
                            origins,
                        }
                    })
                    .collect()
            })
    }

    fn reads_suffix(&self) -> bool {
        true
    }

    fn start_import(&self, id: RequestId, targets: &ImportTargets) -> Result<(), KvTransferError> {
        let now = self.clock.now();
        let mut state = self.lock();
        let Some(import) = state.imports.get(&id) else {
            return Err(KvTransferError::InvalidHandle(
                "the import was never planned".to_owned(),
            ));
        };
        if !matches!(import.phase, ImportPhase::Planned) {
            return Err(KvTransferError::InvalidHandle(
                "the import already started".to_owned(),
            ));
        }
        let fail = |state: &mut State, err: KvTransferError| {
            if let Some(import) = state.imports.remove(&id) {
                self.drop_lease(&import);
                self.transport.detach(import.peer);
            }
            Err(err)
        };
        if import.deadline.saturating_duration_since(now) < self.config.post_margin {
            return fail(&mut state, KvTransferError::LeaseExpired);
        }
        let layout = import.layout;
        let covers = targets_cover(
            &import.handle,
            targets,
            layout,
            self.replica_devices,
            self.transfer.devices(),
            self.scheduler_page,
        );
        if !covers {
            return fail(&mut state, KvTransferError::LayoutMismatch);
        }
        let parts = self.read_parts(&import.handle, targets, layout);
        if layout.covers() && parts.is_empty() {
            return fail(&mut state, KvTransferError::LayoutMismatch);
        }
        let bytes: u64 = parts
            .iter()
            .flat_map(|part| &part.descs)
            .map(|desc| desc.len as u64)
            .sum();
        let notifications: Vec<Vec<u8>> = parts
            .iter()
            .map(|part| {
                Self::message(
                    "read",
                    import.handle.lease_id,
                    read_notice_device(layout, part.remote_device),
                )
            })
            .collect();
        // A short prompt touches fewer exporter ranks than the export holds,
        // so the reader names how many reads settle the lease.
        if layout.covers() {
            let lease_id = import.handle.lease_id;
            let peer = import.peer;
            let n = u64::try_from(parts.len()).unwrap_or(u64::MAX);
            if let Err(err) = self
                .transport
                .notify(peer, &Self::message("cover", lease_id, n))
            {
                return fail(&mut state, KvTransferError::Transport(err));
            }
        }
        let post_by = import
            .deadline
            .checked_sub(self.config.post_margin)
            .unwrap_or(now);
        match self
            .transport
            .post_read(import.peer, parts, notifications, post_by)
        {
            Ok(transfer) => {
                if let Some(import) = state.imports.get_mut(&id) {
                    import.phase = ImportPhase::Reading {
                        transfer,
                        posted: now,
                        bytes,
                    };
                }
                Ok(())
            }
            Err(why) => fail(&mut state, KvTransferError::Transport(why)),
        }
    }

    fn abort_import(&self, id: RequestId) {
        let mut state = self.lock();
        let Some(import) = state.imports.get_mut(&id) else {
            return;
        };
        match import.phase {
            ImportPhase::Planned => {
                if let Some(import) = state.imports.remove(&id) {
                    self.drop_lease(&import);
                    self.transport.detach(import.peer);
                }
            }
            ImportPhase::Reading { transfer, .. } => {
                self.transport.cancel(transfer);
                import.phase = ImportPhase::Abandoned { transfer };
            }
            ImportPhase::Abandoned { .. } => {}
        }
    }

    fn poll(&self) -> TransferPoll {
        let now = self.clock.now();
        // Peers only notify an exporter (reads, drops and renewals of its
        // leases). An import-only connector would drop every message, and on
        // NIXL each drain takes every agent's lock exclusively.
        let notifications = if self.role.exports() {
            self.transport.take_notifications()
        } else {
            Vec::new()
        };
        let mut state = self.lock();
        let state = &mut *state;
        for message in &notifications {
            self.apply_notification(state, message, now);
        }

        let mut settled = Vec::new();
        state.exports.retain(|&lease, export| {
            let outcome = export
                .settled
                .or_else(|| (now >= export.deadline).then_some("expired"));
            let Some(outcome) = outcome else {
                return true;
            };
            if outcome == "expired" {
                if self.unread_grace.is_some() {
                    warn!(
                        lease,
                        request_id = export.id.0,
                        "no reader settled a pipeline export by its lease deadline; releasing it"
                    );
                } else {
                    debug!(lease, "a KV export lease expired with no reader release");
                }
            }
            engine_telemetry::metrics::record_disagg_export_outcome(outcome);
            settled.push(export.id);
            false
        });
        if self.role.exports() {
            engine_telemetry::metrics::record_disagg_export_leases(state.exports.len() as u64);
        }
        for id in settled {
            // Held only once its request released the pages; before that the
            // release finds no export and frees them itself.
            if !state.export_leases.contains_key(&id) {
                state.released.push(id);
            }
        }

        let mut finished = Vec::new();
        for (&id, import) in &mut state.imports {
            let (done, outcome) = self.progress_import(import, now);
            if let Some(outcome) = outcome {
                state.outcomes.push((id, outcome));
            }
            if done {
                finished.push(id);
            }
        }
        for id in finished {
            if let Some(import) = state.imports.remove(&id) {
                self.transport.detach(import.peer);
            }
        }

        let quarantine = self.config.quarantine;
        let mut settled = Vec::new();
        for (&id, q) in &state.quarantine {
            match self.transport.state(q.transfer) {
                TransferState::Pending if now.duration_since(q.since) < quarantine => {}
                TransferState::Pending => settled.push((id, true)),
                _ => settled.push((id, false)),
            }
        }
        for (id, leak) in settled {
            if let Some(q) = state.quarantine.remove(&id) {
                if leak {
                    state.stuck.push(q);
                    state.leaked.push(id);
                } else {
                    let _ = self
                        .transport
                        .notify(q.peer, &Self::message("drop", q.lease_id, 0));
                    self.transport.forget(q.transfer);
                    self.transport.detach(q.peer);
                    state.released.push(id);
                }
            }
        }
        state.stuck.retain(|q| {
            if self.transport.state(q.transfer) == TransferState::Pending {
                return true;
            }
            let _ = self
                .transport
                .notify(q.peer, &Self::message("drop", q.lease_id, 0));
            self.transport.forget(q.transfer);
            self.transport.detach(q.peer);
            false
        });

        TransferPoll {
            released: std::mem::take(&mut state.released),
            leaked: std::mem::take(&mut state.leaked),
            imports: std::mem::take(&mut state.outcomes),
        }
    }

    fn imports_in_flight(&self) -> bool {
        self.lock()
            .imports
            .values()
            .any(|import| matches!(import.phase, ImportPhase::Reading { .. }))
    }

    fn pending(&self) -> bool {
        let state = self.lock();
        !state.exports.is_empty() || !state.imports.is_empty() || !state.quarantine.is_empty()
    }

    fn settling(&self) -> bool {
        self.has_stuck()
    }
}

/// One local page's origin from the exporter pages it holds: restored or
/// unknown if any of them is (never offload bytes that came from dKV), with
/// every source kept for recency touches.
fn fold_origins(pages: &[engine_kv::PageOrigin]) -> engine_kv::PageOrigin {
    let mut folded = engine_kv::PageOrigin::default();
    for origin in pages {
        folded.loaded_from_dkv |= origin.loaded_from_dkv;
        folded.unknown |= origin.unknown;
        for source in &origin.sources {
            if !folded.sources.contains(source) {
                folded.sources.push(Arc::clone(source));
            }
        }
    }
    folded
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    #[test]
    fn fold_origins_merges_flags_and_dedups_sources() {
        let source = |name: &str| {
            Arc::new(engine_kv::DkvSource {
                instance_name: name.into(),
                ..engine_kv::DkvSource::default()
            })
        };
        let (a, b) = (source("a"), source("b"));
        let page =
            |sources: Vec<Arc<engine_kv::DkvSource>>, from_dkv: bool| engine_kv::PageOrigin {
                loaded_from_dkv: from_dkv,
                unknown: false,
                sources,
            };
        let folded = super::fold_origins(&[
            page(vec![Arc::clone(&a)], false),
            page(vec![Arc::new((*a).clone()), Arc::clone(&b)], true),
            page(Vec::new(), false),
        ]);
        assert!(folded.loaded_from_dkv);
        assert!(!folded.unknown);
        // An equal source from another page is kept once, in first-seen order.
        assert_eq!(folded.sources, vec![a, b]);
    }

    use engine_core::{
        Dtype,
        disagg::{DisaggConfig, DisaggRole},
        request::RequestId,
    };
    use engine_kv::{
        ExportSnapshot, GroupPages, ImportTargets, KVGroupLayout, KVLayout, KvTransferConnector,
        PageOrigin,
    };

    use super::{
        DisaggConnector, ImportLayout, SystemClock, TokenDigest, decide_import_layout,
        gather_source, gather_suffix_ok, stride_source_index, stride_suffix_ok,
    };
    use crate::{
        ConnectorSetup, GroupTransferLayout, LoopbackFabric, LoopbackTransport, TransferLayout,
        handle::{DeviceAgent, KvHandle},
    };

    const PAGE_BYTES: usize = 64;
    const DCP: usize = 8;

    fn group(page_size: usize) -> KVGroupLayout {
        KVGroupLayout {
            group_index: 0,
            arity: 1,
            num_layers: 2,
            page_size,
            slots_per_page: 128,
            kv_heads_per_device: 1,
            head_dim: 4,
            dtype: Dtype::Bfloat16,
            pages: 16,
            null_page_id: 16,
            bytes_per_page_per_device: PAGE_BYTES,
            scales: None,
        }
    }

    fn connector(
        role: DisaggRole,
        model_id: &str,
        page_size: usize,
        devices: usize,
        transport: Arc<LoopbackTransport>,
        bases: &[usize],
    ) -> DisaggConnector {
        let dcp = if page_size == 128 { 1 } else { DCP };
        let interleave = if dcp == 1 { 1 } else { 128 };
        DisaggConnector::with_clock(
            ConnectorSetup {
                role,
                config: DisaggConfig {
                    role: Some(role),
                    ..DisaggConfig::default()
                },
                model_id: model_id.to_owned(),
                kv_layout: KVLayout {
                    groups: vec![group(page_size)],
                    n_devices: devices,
                },
                windows: vec![None],
                transfer: TransferLayout {
                    groups: vec![GroupTransferLayout {
                        page_bytes: PAGE_BYTES,
                        data_bytes: PAGE_BYTES,
                        tensor_bytes: 0,
                        bases: bases.to_vec(),
                    }],
                    ..TransferLayout::default()
                },
            },
            transport,
            Arc::new(SystemClock),
        )
        .with_dcp(dcp, interleave)
    }

    fn unsharded_handle(geometry: &[u8]) -> KvHandle {
        KvHandle {
            dcp_size: 1,
            dcp_interleave: 1,
            page_size: 128,
            page_geometry: geometry.to_vec(),
            dkv_share: None,
            devices: vec![DeviceAgent {
                name: "prefill".into(),
                metadata: Vec::new(),
                device_id: 0,
                region_starts: Vec::new(),
            }],
            ..KvHandle::default()
        }
    }

    #[test]
    fn stride_source_is_the_prefill_page_of_that_rank() {
        assert_eq!(stride_source_index(8, 0, 0), 0);
        assert_eq!(stride_source_index(8, 7, 0), 7);
        assert_eq!(stride_source_index(8, 3, 2), 19);
    }

    #[test]
    fn a_partial_prompt_publishes_only_the_device_pages_it_fills() {
        // 200 tokens: two 128-token prefill pages, one 1024-token logical page.
        assert!(stride_suffix_ok(8, 1024, 200, 0, 2, 0, 1));
        assert!(!stride_suffix_ok(8, 1024, 200, 0, 8, 0, 1));
        assert!(!stride_suffix_ok(8, 1024, 200, 1, 2, 0, 1));
    }

    #[test]
    fn a_page_aligned_decode_advertises_the_prefill_geometry() {
        let fabric = LoopbackFabric::new();
        // SAFETY: the transports outlive this assertion, and nothing is read.
        let (prefill_transport, decode_transport) = unsafe {
            (
                LoopbackTransport::new(Arc::clone(&fabric), 1),
                LoopbackTransport::new(fabric, DCP),
            )
        };
        let page = [0u8; PAGE_BYTES];
        let prefill = connector(
            DisaggRole::Export,
            "test/prefill",
            128,
            1,
            Arc::new(prefill_transport),
            &[page.as_ptr() as usize],
        );
        let decode = connector(
            DisaggRole::Import,
            "test/decode-dcp8",
            1024,
            DCP,
            Arc::new(decode_transport),
            &[page.as_ptr() as usize],
        );
        let prefill = prefill.capabilities();
        let decode = decode.capabilities();
        assert_eq!(
            (prefill.dcp_size, prefill.dcp_interleave, prefill.page_size),
            (1, 1, 128)
        );
        assert_eq!(
            (decode.dcp_size, decode.dcp_interleave, decode.page_size),
            (8, 128, 1024)
        );
        assert_eq!(prefill.page_geometry, decode.page_geometry);
        assert_ne!(prefill.compat_digest, decode.compat_digest);
    }

    #[test]
    fn a_page_aligned_decode_accepts_an_unsharded_prefill() {
        let geometry = [9u8; 32];
        let local = [1u8; 32];
        let handle = unsharded_handle(&geometry);
        assert_eq!(
            decide_import_layout(&local, &geometry, 8, 128, 1024, &handle).unwrap(),
            ImportLayout::PageStride { dcp: 8 }
        );
    }

    #[test]
    fn a_token_stripe_or_a_legacy_handle_does_not_cross_layouts() {
        let geometry = [9u8; 32];
        let local = [1u8; 32];
        let handle = unsharded_handle(&geometry);
        assert!(decide_import_layout(&local, &geometry, 8, 1, 1024, &handle).is_err());
        let mut legacy = handle.clone();
        legacy.dcp_size = 0;
        legacy.dcp_interleave = 0;
        legacy.page_size = 0;
        legacy.page_geometry.clear();
        assert!(decide_import_layout(&local, &geometry, 8, 128, 1024, &legacy).is_err());
    }

    #[test]
    fn a_matching_digest_stays_rank_to_rank() {
        let digest = vec![3u8; 32];
        let mut handle = unsharded_handle(&[0; 32]);
        handle.compat_digest = digest.clone();
        assert_eq!(
            decide_import_layout(&digest, &[9; 32], 8, 1, 1024, &handle).unwrap(),
            ImportLayout::Same
        );
    }

    /// An unsharded prefill's page `8k + r` lands on DCP8 rank `r`'s page `k`,
    /// and the prefill lease settles once those reads finish. Ranks past the
    /// prompt's last device page are left untouched.
    #[test]
    fn an_unsharded_prefill_lands_on_page_aligned_ranks() {
        let fabric = LoopbackFabric::new();
        // SAFETY: the only read copies from `src` into `dst`, which outlive
        // the transports, and the two ranges do not overlap.
        let (prefill_transport, decode_transport) = unsafe {
            (
                LoopbackTransport::new(Arc::clone(&fabric), 1),
                LoopbackTransport::new(fabric, DCP),
            )
        };
        let mut src = vec![0u8; 10 * PAGE_BYTES];
        src[5 * PAGE_BYTES..6 * PAGE_BYTES].fill(0x11);
        src[9 * PAGE_BYTES..10 * PAGE_BYTES].fill(0x22);
        let dst = vec![vec![0u8; PAGE_BYTES]; DCP];
        let prefill = connector(
            DisaggRole::Export,
            "test/prefill",
            128,
            1,
            Arc::new(prefill_transport),
            &[src.as_ptr() as usize],
        );
        let decode = connector(
            DisaggRole::Import,
            "test/decode-dcp8",
            1024,
            DCP,
            Arc::new(decode_transport),
            &dst.iter()
                .map(|page| page.as_ptr() as usize)
                .collect::<Vec<_>>(),
        );

        let tokens: Vec<i64> = (0..200).collect();
        let mut prompt = tokens.clone();
        prompt.push(200);
        let id = RequestId(7);
        let bytes = prefill
            .export(
                id,
                &ExportSnapshot {
                    num_tokens: tokens.len(),
                    replica: 0,
                    groups: vec![GroupPages {
                        group_index: 0,
                        first_slot: 0,
                        pages: vec![5, 9],
                        origins: vec![PageOrigin::default(); 2],
                    }],
                },
                &tokens,
                None,
                &[],
            )
            .unwrap();
        let handle = KvHandle::decode_checked(&bytes).unwrap();
        assert_eq!(handle.dcp_size, 1);
        assert_eq!(handle.page_size, 128);
        decode
            .plan_decoded(id, handle, &prompt, &[], TokenDigest::Check)
            .unwrap();
        decode
            .start_import(
                id,
                &ImportTargets {
                    num_tokens: tokens.len(),
                    replica: 0,
                    groups: vec![GroupPages {
                        group_index: 0,
                        first_slot: 0,
                        pages: vec![0],
                        origins: Vec::new(),
                    }],
                },
            )
            .unwrap();

        assert_eq!(dst[0], vec![0x11; PAGE_BYTES]);
        assert_eq!(dst[1], vec![0x22; PAGE_BYTES]);
        assert!(dst[2..].iter().all(|page| page.iter().all(|&b| b == 0)));
        // The export leaves the table once every posted read has reported.
        // `released` stays empty until the request itself drops the lease.
        prefill.poll();
        assert!(!prefill.pending());
    }

    /// A strided local page holds `DCP` prefill pages, so their origins fold
    /// into one per 1024-token scheduler page: a page is restored or unknown
    /// if any prefill page in it is.
    #[test]
    fn strided_origins_fold_into_scheduler_pages() {
        let fabric = LoopbackFabric::new();
        // SAFETY: nothing is read; the buffers outlive the transports.
        let (prefill_transport, decode_transport) = unsafe {
            (
                LoopbackTransport::new(Arc::clone(&fabric), 1),
                LoopbackTransport::new(fabric, DCP),
            )
        };
        let src = vec![0u8; 16 * PAGE_BYTES];
        let dst = vec![vec![0u8; 2 * PAGE_BYTES]; DCP];
        let prefill = connector(
            DisaggRole::Export,
            "test/prefill",
            128,
            1,
            Arc::new(prefill_transport),
            &[src.as_ptr() as usize],
        );
        let decode = connector(
            DisaggRole::Import,
            "test/decode-dcp8",
            1024,
            DCP,
            Arc::new(decode_transport),
            &dst.iter()
                .map(|page| page.as_ptr() as usize)
                .collect::<Vec<_>>(),
        );
        // 2000 tokens: 16 prefill pages, 2 scheduler pages (the last partial).
        let tokens: Vec<i64> = (0..2000).collect();
        let mut prompt = tokens.clone();
        prompt.push(2000);
        let mut origins = vec![PageOrigin::default(); 16];
        origins[3].loaded_from_dkv = true;
        origins[12].unknown = true;
        let id = RequestId(8);
        let bytes = prefill
            .export(
                id,
                &ExportSnapshot {
                    num_tokens: tokens.len(),
                    replica: 0,
                    groups: vec![GroupPages {
                        group_index: 0,
                        first_slot: 0,
                        pages: (0..16).collect(),
                        origins,
                    }],
                },
                &tokens,
                None,
                &[],
            )
            .unwrap();
        let handle = KvHandle::decode_checked(&bytes).unwrap();
        decode
            .plan_decoded(id, handle, &prompt, &[], TokenDigest::Check)
            .unwrap();
        let folded = decode.import_origins(id);
        assert_eq!(folded.len(), 1);
        assert_eq!(folded[0].first_slot, 0);
        let flags: Vec<(bool, bool)> = folded[0]
            .origins
            .iter()
            .map(|o| (o.loaded_from_dkv, o.unknown))
            .collect();
        assert_eq!(flags, vec![(true, false), (false, true)]);
    }

    fn dcp8_i128_handle(geometry: &[u8]) -> KvHandle {
        KvHandle {
            dcp_size: 8,
            dcp_interleave: 128,
            page_size: 1024,
            page_geometry: geometry.to_vec(),
            dkv_share: None,
            devices: (0..DCP)
                .map(|d| DeviceAgent {
                    name: format!("prefill{d}"),
                    metadata: Vec::new(),
                    device_id: d as u64,
                    region_starts: Vec::new(),
                })
                .collect(),
            ..KvHandle::default()
        }
    }

    #[test]
    fn gather_source_is_the_rank_page_of_that_local_page() {
        assert_eq!(gather_source(8, 0), (0, 0));
        assert_eq!(gather_source(8, 7), (0, 7));
        assert_eq!(gather_source(8, 19), (2, 3));
    }

    /// A DP engine (DCP 1, 128-token pages) gathers only from a DCP export
    /// whose ranks each own one of its pages, with the same device page.
    #[test]
    fn a_dp_decode_gathers_only_a_page_aligned_dcp_export() {
        let geometry = [9u8; 32];
        let local = [1u8; 32];
        let handle = dcp8_i128_handle(&geometry);
        let decide = |dcp, interleave, page, handle: &KvHandle| {
            decide_import_layout(&local, &geometry, dcp, interleave, page, handle)
        };
        assert_eq!(
            decide(1, 1, 128, &handle).unwrap(),
            ImportLayout::PageGather { dcp: 8 }
        );
        // A token stripe puts 16 rows of each page on every rank.
        let mut stripe = handle.clone();
        stripe.dcp_interleave = 1;
        assert!(decide(1, 1, 128, &stripe).is_err());
        // The local page must be one device page of the exporter's ranks.
        assert!(decide(1, 1, 64, &handle).is_err());
        let mut wide = handle.clone();
        wide.page_size = 2048;
        assert!(decide(1, 1, 128, &wide).is_err());
        let mut other = handle.clone();
        other.page_geometry = vec![8; 32];
        assert!(decide(1, 1, 128, &other).is_err());
        // Each rank's pages must come from one of the exporter's devices.
        let mut short = handle.clone();
        short.devices.truncate(4);
        assert!(decide(1, 1, 128, &short).is_err());
        // DCP to DCP stays a digest match.
        assert!(decide(8, 128, 1024, &handle).is_err());
        let mut legacy = handle.clone();
        legacy.dcp_size = 0;
        legacy.dcp_interleave = 0;
        legacy.page_size = 0;
        assert!(decide(1, 1, 128, &legacy).is_err());
    }

    #[test]
    fn a_gather_reads_the_local_suffix_of_every_rank_page() {
        // 1500 tokens: two 1024-token logical pages, twelve local pages.
        assert!(gather_suffix_ok(8, 128, 1500, 0, 2, 0, 12));
        // A local prefix of two pages leaves ten, the last one partial.
        assert!(gather_suffix_ok(8, 128, 1500, 0, 2, 2, 10));
        assert!(!gather_suffix_ok(8, 128, 1500, 0, 2, 2, 12));
        assert!(!gather_suffix_ok(8, 128, 1500, 0, 3, 0, 12));
        // An export past slot 0 no longer indexes token pages.
        assert!(!gather_suffix_ok(8, 128, 1500, 1, 1, 8, 4));
        // Nothing left to read.
        assert!(!gather_suffix_ok(8, 128, 1500, 0, 2, 12, 0));
    }

    /// The loopback pair for a DCP8 interleave-128 exporter and a one-device
    /// DP importer: rank `r`'s device page `p` holds `0x10 * p + r` in every
    /// byte, and the importer has `local_pages` zeroed pages.
    struct GatherPair {
        prefill: DisaggConnector,
        decode: DisaggConnector,
        _src: Vec<Vec<u8>>,
        dst: Vec<u8>,
    }

    fn gather_pair(local_pages: usize) -> GatherPair {
        let fabric = LoopbackFabric::new();
        // SAFETY: the only reads copy from `src` into `dst`, which the pair
        // keeps alive with the transports, and the ranges do not overlap.
        let (prefill_transport, decode_transport) = unsafe {
            (
                LoopbackTransport::new(Arc::clone(&fabric), DCP),
                LoopbackTransport::new(fabric, 1),
            )
        };
        let src: Vec<Vec<u8>> = (0..DCP)
            .map(|rank| {
                (0..8)
                    .flat_map(|page| [u8::try_from(0x10 * page + rank).unwrap(); PAGE_BYTES])
                    .collect()
            })
            .collect();
        let dst = vec![0u8; local_pages * PAGE_BYTES];
        let prefill = connector(
            DisaggRole::Export,
            "test/prefill-dcp8-i128",
            1024,
            DCP,
            Arc::new(prefill_transport),
            &src.iter().map(|s| s.as_ptr() as usize).collect::<Vec<_>>(),
        );
        let decode = connector(
            DisaggRole::Import,
            "test/decode-dp",
            128,
            1,
            Arc::new(decode_transport),
            &[dst.as_ptr() as usize],
        );
        GatherPair {
            prefill,
            decode,
            _src: src,
            dst,
        }
    }

    impl GatherPair {
        /// Exports `tokens` tokens on logical pages `remote`, then imports
        /// them into local pages `local` from local slot `first_slot` on.
        fn transfer(
            &self,
            tokens: usize,
            remote: Vec<usize>,
            first_slot: usize,
            local: Vec<usize>,
        ) {
            let prompt: Vec<i64> = (0..=i64::try_from(tokens).unwrap()).collect();
            let id = RequestId(11);
            let n = remote.len();
            let bytes = self
                .prefill
                .export(
                    id,
                    &ExportSnapshot {
                        num_tokens: tokens,
                        replica: 0,
                        groups: vec![GroupPages {
                            group_index: 0,
                            first_slot: 0,
                            pages: remote,
                            origins: vec![PageOrigin::default(); n],
                        }],
                    },
                    &prompt[..tokens],
                    None,
                    &[],
                )
                .unwrap();
            let handle = KvHandle::decode_checked(&bytes).unwrap();
            assert_eq!(
                (handle.dcp_size, handle.dcp_interleave, handle.page_size),
                (8, 128, 1024)
            );
            assert_eq!(handle.devices.len(), DCP);
            self.decode
                .plan_decoded(id, handle, &prompt, &[], TokenDigest::Check)
                .unwrap();
            // Each exporter page's origin covers its `DCP` local pages.
            let origins = self.decode.import_origins(id);
            assert_eq!(origins[0].origins.len(), n * DCP);
            self.decode
                .start_import(
                    id,
                    &ImportTargets {
                        num_tokens: tokens,
                        replica: 0,
                        groups: vec![GroupPages {
                            group_index: 0,
                            first_slot,
                            pages: local,
                            origins: Vec::new(),
                        }],
                    },
                )
                .unwrap();
        }

        fn local_page(&self, page: usize) -> &[u8] {
            &self.dst[page * PAGE_BYTES..(page + 1) * PAGE_BYTES]
        }
    }

    /// A DCP8 interleave-128 export's logical page `j` lands rank by rank on
    /// a DP replica's pages `8j..8j + 8`, the last one partial, and the
    /// prefill lease settles once every rank read has reported.
    #[test]
    fn a_page_aligned_dcp_prefill_lands_on_one_dp_device() {
        let pair = gather_pair(12);
        // 1500 tokens: logical pages 3 and 6, twelve local pages.
        pair.transfer(1500, vec![3, 6], 0, (0..12).collect());
        for m in 0..12 {
            let (j, rank) = (m / DCP, m % DCP);
            let page = [3, 6][j];
            let expected = u8::try_from(0x10 * page + rank).unwrap();
            assert_eq!(pair.local_page(m), vec![expected; PAGE_BYTES], "page {m}");
        }
        pair.prefill.poll();
        assert!(!pair.prefill.pending());
    }

    /// A local prefix skips whole local pages, each one rank's device page:
    /// the import reads only the suffix.
    #[test]
    fn a_local_prefix_skips_rank_pages() {
        let pair = gather_pair(12);
        // Local slots 2..12 into local pages 0..10.
        pair.transfer(1500, vec![3, 6], 2, (0..10).collect());
        for (i, m) in (2..12).enumerate() {
            let (j, rank) = (m / DCP, m % DCP);
            let expected = u8::try_from(0x10 * [3, 6][j] + rank).unwrap();
            assert_eq!(pair.local_page(i), vec![expected; PAGE_BYTES], "slot {m}");
        }
        assert!(pair.local_page(10).iter().all(|&b| b == 0));
        pair.prefill.poll();
        assert!(!pair.prefill.pending());
    }

    /// A 300-token prompt sits on ranks 0 to 2 only. The reader names three
    /// reads in `cover`, so the lease settles without the other five ranks.
    #[test]
    fn a_short_prompt_settles_after_the_ranks_it_read() {
        let pair = gather_pair(4);
        pair.transfer(300, vec![5], 0, vec![0, 1, 2]);
        for rank in 0..3 {
            let expected = u8::try_from(0x10 * 5 + rank).unwrap();
            assert_eq!(pair.local_page(rank), vec![expected; PAGE_BYTES]);
        }
        assert!(pair.local_page(3).iter().all(|&b| b == 0));
        pair.prefill.poll();
        assert!(!pair.prefill.pending());
    }
}
