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
//! Prefill/decode disaggregation: what a request asks of the KV transfer path
//! and what that path reports back.
//!
//! A prefill engine *exports*: it computes a prompt's KV, holds the pages under
//! a lease, and reports an opaque handle in place of the token it sampled. A
//! decode engine *imports*: it reads those pages through the handle into pages
//! of its own, then decodes. The handle's bytes belong to the transfer
//! connector (`engine-disagg`); nothing in the scheduler or the service parses
//! them, so a schema change reaches neither.

use std::{
    fmt,
    io::{self, Write as _},
    path::{Path, PathBuf},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use engine_telemetry::metrics::ReservationOutcome;

/// Turns a pipeline export leg into a closed sink: no decoder is needed, so
/// exports carry no decoder grant and every minted export settles at once, as
/// the router's `ReleaseKvExport{no_import_sent}` would settle it.
///
/// Benchmarking only. Off by default: without it, an export holds its pages
/// until a reader reads them or the lease deadline plus the unread grace
/// passes, which is the honest behaviour when a decoder exists.
pub const SIM_KV_EXPORT_SINK_ENV: &str = "MACH_ENGINE_SIM_KV_EXPORT_SINK";

/// Whether [`SIM_KV_EXPORT_SINK_ENV`] is set to `1`.
#[must_use]
pub fn sim_kv_export_sink() -> bool {
    std::env::var_os(SIM_KV_EXPORT_SINK_ENV).is_some_and(|value| value == "1")
}

/// A request's part in a disaggregated hand-off. `None` on
/// [`Request::disaggregation`](crate::request::Request::disaggregation) for a
/// colocated request, which takes the unchanged path.
#[derive(Clone, Debug)]
pub enum Disaggregation {
    /// Compute the prompt's KV, hold it for a reader, and publish a handle.
    Export(Arc<KvExport>),
    /// Read the prompt's KV through a handle, then decode.
    Import(Arc<KvImport>),
}

impl Disaggregation {
    /// The export half, if this request exports.
    #[must_use]
    pub fn export(&self) -> Option<&Arc<KvExport>> {
        match self {
            Self::Export(export) => Some(export),
            Self::Import(_) => None,
        }
    }

    /// The import half, if this request imports.
    #[must_use]
    pub fn import(&self) -> Option<&Arc<KvImport>> {
        match self {
            Self::Import(import) => Some(import),
            Self::Export(_) => None,
        }
    }
}

/// Which half of a hand-off an engine serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisaggRole {
    /// Prefill: accepts `KvExport` requests.
    Export,
    /// Decode: accepts `KvImport` requests.
    Import,
    /// Both, for tests and for a pool that serves either leg.
    Both,
}

impl DisaggRole {
    #[must_use]
    pub fn exports(self) -> bool {
        matches!(self, Self::Export | Self::Both)
    }

    #[must_use]
    pub fn imports(self) -> bool {
        matches!(self, Self::Import | Self::Both)
    }
}

/// How a decoder holds KV for an import's output, from
/// `--disagg-import-output-reserve`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImportOutputReserve {
    /// A grant claims the prompt and the client's whole `max_new_tokens`, and
    /// admission prices every row at its cap.
    #[default]
    Full,
    /// A grant claims the prompt and one decode step; every row is priced at
    /// a flat output budget ([`DisaggConfig::output_budget_tokens`]) and
    /// grows past it through extend.
    Incremental,
}

impl ImportOutputReserve {
    /// The flag value, and the `startup_mode` tag of
    /// `max.disagg.output_reserve_mode`.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Incremental => "incremental",
        }
    }

    /// Parses a flag value.
    ///
    /// # Errors
    /// Anything but `full` or `incremental`.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "full" => Ok(Self::Full),
            "incremental" => Ok(Self::Incremental),
            other => Err(format!("expected full or incremental, got {other:?}")),
        }
    }
}

/// Where a decoder reads the contract of the pipeline prefill it imports
/// from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineImport {
    /// A `gen_mef_pp` pipeline manifest (`--disagg-pipeline-manifest`).
    Manifest(String),
    /// A pipeline artifact's stages, whose hand-offs carry their split
    /// (`--disagg-pipeline-artifact`), so the decoder needs only its own
    /// artifact.
    Artifact,
}

/// Engine-side knobs for disaggregation. Every value is a flag; the defaults
/// are listed in `max/mach/docs/disaggregation.md`, "Flags".
#[derive(Clone, Debug, PartialEq)]
pub struct DisaggConfig {
    /// Reuse a decoder-resident prefix when importing the remaining KV.
    pub import_reuse: bool,
    /// Where an import reads the contract of the pipeline prefill whose
    /// stages' KV it assembles; `None` imports only complete engines'
    /// handles.
    pub pipeline: Option<PipelineImport>,
    /// `None` leaves disaggregation off: both roles are refused.
    pub role: Option<DisaggRole>,
    /// How long an export holds its pages when the request names no lease.
    pub default_lease: Duration,
    /// The longest lease a request may ask for.
    pub max_lease: Duration,
    /// How often an importer renews the exporter's lease while it waits or
    /// reads, and how far ahead each renewal reaches.
    pub renew_every: Duration,
    pub renew_for: Duration,
    /// An importer posts no read with less lease than this left.
    pub post_margin: Duration,
    /// A read landing later than the lease deadline minus this is a failure:
    /// the two engines' clocks may disagree by up to it.
    pub landing_margin: Duration,
    /// How long a posted read may take before the import fails.
    pub read_deadline: Duration,
    /// How long an import may wait for pages before it computes its prompt
    /// locally instead.
    pub admission_wait: Duration,
    /// End an import that found no pages within [`Self::admission_wait`]
    /// with `RESOURCE_EXHAUSTED` instead of computing its prompt locally: a
    /// whole prefill on a decoder that is out of room deepens the shortage.
    pub import_shed: bool,
    /// The most prompt tokens an import-role engine queues for whole
    /// prefills: requests served whole and imports falling back to a local
    /// prefill. One that would pass it is ended with `RESOURCE_EXHAUSTED`
    /// unless none are queued. Each whole prefill stalls every decode row, so
    /// without a bound a burst of fallbacks (an exporter dying mid-transfer)
    /// starves decode. Zero leaves it unbounded.
    pub whole_prefill_budget_tokens: usize,
    /// How long a failed read that never settles keeps its pages out of the
    /// pool before they are leaked for good.
    pub quarantine: Duration,
    /// How long shutdown waits for held exports and in-flight reads.
    pub shutdown_drain: Duration,
    /// How a grant holds KV for an import's output from startup: the flag,
    /// or [`ImportOutputReserve::Full`] when [`Self::runtime_state_dir`]
    /// recorded a downgrade. Startup checks and the scheduler read this.
    pub output_reserve: ImportOutputReserve,
    /// The output each row is priced at under
    /// [`ImportOutputReserve::Incremental`]. Pricing only: it never stops
    /// generation.
    pub output_budget_tokens: usize,
    /// How long a recompute waiter may go unadmitted under
    /// [`ImportOutputReserve::Incremental`].
    pub recompute_wait_max: Duration,
    /// A directory living as long as the pod, where a runtime downgrade of
    /// [`Self::output_reserve`] is persisted. Required by
    /// [`ImportOutputReserve::Incremental`].
    pub runtime_state_dir: Option<PathBuf>,
    /// The flag, when a downgrade recorded in [`Self::runtime_state_dir`]
    /// (see [`read_output_reserve_state`]) overrode it at startup. Only
    /// reported, as [`Self::startup_output_reserve`].
    pub overridden_output_reserve: Option<ImportOutputReserve>,
}

impl Default for DisaggConfig {
    fn default() -> Self {
        Self {
            import_reuse: false,
            pipeline: None,
            role: None,
            default_lease: Duration::from_secs(30),
            max_lease: Duration::from_mins(2),
            renew_every: Duration::from_secs(5),
            renew_for: Duration::from_secs(20),
            post_margin: Duration::from_secs(5),
            landing_margin: Duration::from_secs(2),
            read_deadline: Duration::from_secs(10),
            admission_wait: Duration::from_secs(5),
            import_shed: false,
            whole_prefill_budget_tokens: 0,
            quarantine: Duration::from_mins(1),
            shutdown_drain: Duration::from_secs(30),
            output_reserve: ImportOutputReserve::Full,
            output_budget_tokens: 8192,
            recompute_wait_max: Duration::from_mins(2),
            runtime_state_dir: None,
            overridden_output_reserve: None,
        }
    }
}

impl DisaggConfig {
    /// The lease an export holds its pages under: the request's ask, capped,
    /// or the default.
    #[must_use]
    pub fn lease_for(&self, asked: Option<Duration>) -> Duration {
        asked.map_or(self.default_lease, |lease| lease.min(self.max_lease))
    }

    /// The `--disagg-import-output-reserve` flag, reported as the startup
    /// mode even when a recorded downgrade started the engine in `full`.
    #[must_use]
    pub fn startup_output_reserve(&self) -> ImportOutputReserve {
        self.overridden_output_reserve
            .unwrap_or(self.output_reserve)
    }
}

/// How long a replica's oldest recompute waiter goes unadmitted under
/// [`ImportOutputReserve::Incremental`] before the replica takes no new work
/// but it. [`DisaggConfig::recompute_wait_max`] must be longer.
pub const CLOSE_REPLICA_AFTER: Duration = Duration::from_secs(2);

/// The file under [`DisaggConfig::runtime_state_dir`] recording a runtime
/// downgrade of the import output reserve. It holds `full`; nothing else is
/// ever written.
pub const OUTPUT_RESERVE_STATE_FILE: &str = "disagg-import-output-reserve";

/// What [`OUTPUT_RESERVE_STATE_FILE`] said at startup.
#[derive(Debug, PartialEq, Eq)]
pub enum OutputReserveState {
    /// No file: the flag stands.
    Absent,
    /// A recorded downgrade.
    Full,
    /// A file that could not be read or holds something other than `full`.
    /// The engine starts in `full`: a state file is only ever written by a
    /// downgrade.
    Invalid(String),
}

/// Reads the downgrade a previous container of this pod recorded in `dir`.
#[must_use]
pub fn read_output_reserve_state(dir: &Path) -> OutputReserveState {
    match std::fs::read_to_string(dir.join(OUTPUT_RESERVE_STATE_FILE)) {
        Ok(contents) if contents.trim() == ImportOutputReserve::Full.label() => {
            OutputReserveState::Full
        }
        Ok(contents) => OutputReserveState::Invalid(format!("unexpected contents {contents:?}")),
        Err(err) if err.kind() == io::ErrorKind::NotFound => OutputReserveState::Absent,
        Err(err) => OutputReserveState::Invalid(err.to_string()),
    }
}

/// Creates `dir` if it is missing and checks that a file can be written in
/// it, once per boot of an engine that may persist a downgrade there. A
/// memory-backed `emptyDir` keeps the directory across container restarts,
/// so only a pod's first boot creates it.
///
/// # Errors
/// Any failure to create the directory or to write and remove the probe.
pub fn prepare_runtime_state_dir(dir: &Path) -> io::Result<()> {
    static PROBES: AtomicU64 = AtomicU64::new(0);
    std::fs::create_dir_all(dir)?;
    let probe = dir.join(format!(
        ".write-probe-{}-{}",
        std::process::id(),
        PROBES.fetch_add(1, Ordering::Relaxed),
    ));
    std::fs::write(&probe, b"")?;
    std::fs::remove_file(&probe)
}

/// Records a downgrade to `full` in `dir`, atomically: a temporary file
/// named uniquely per write, fsynced, then renamed over the state file, so a
/// reader at startup sees the old file or the whole new one.
///
/// # Errors
/// Any failure to write, sync or rename; the temporary file is removed.
pub fn persist_output_reserve_downgrade(dir: &Path) -> io::Result<()> {
    static WRITES: AtomicU64 = AtomicU64::new(0);
    // The time keeps the name unique across containers of the pod: a
    // container restarted after a crash can reuse the pid of the one that
    // left a temporary file behind.
    let temp = dir.join(format!(
        ".{OUTPUT_RESERVE_STATE_FILE}.{}.{}.{}.tmp",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        WRITES.fetch_add(1, Ordering::Relaxed),
    ));
    let written = (|| {
        let mut file = std::fs::File::create_new(&temp)?;
        file.write_all(ImportOutputReserve::Full.label().as_bytes())?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        std::fs::rename(&temp, dir.join(OUTPUT_RESERVE_STATE_FILE))?;
        // The rename is durable once the directory entry is.
        std::fs::File::open(dir)?.sync_all()
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    written
}

/// An export request's parameters and its one-shot result slot.
///
/// The scheduler publishes the handle (or the reason there is none) when the
/// request finishes, before its stream completes, so the service reads it
/// after the stream ends without racing the engine loop.
#[derive(Debug, Default)]
pub struct KvExport {
    pub reservation: Vec<u8>,
    /// How long the exporter holds the pages for a reader. `None` takes the
    /// connector's default.
    pub lease: Option<Duration>,
    result: OnceLock<Result<Arc<[u8]>, KvTransferError>>,
}

impl KvExport {
    #[must_use]
    pub fn new(lease: Option<Duration>) -> Self {
        Self {
            reservation: Vec::new(),
            lease,
            result: OnceLock::new(),
        }
    }

    /// Records the export's outcome. Only the first call counts: a request
    /// finishes once.
    pub fn publish(&self, result: Result<Arc<[u8]>, KvTransferError>) {
        let _ = self.result.set(result);
    }

    /// The published outcome, `None` until the request finished.
    #[must_use]
    pub fn result(&self) -> Option<&Result<Arc<[u8]>, KvTransferError>> {
        self.result.get()
    }
}

/// An import request's handle, exactly as the exporter produced it.
#[derive(Debug)]
pub struct KvImport {
    pub handle: Arc<[u8]>,
    pub reservation: Vec<u8>,
    pub admission:
        std::sync::Mutex<Option<tokio::sync::oneshot::Sender<Result<(), crate::EngineError>>>>,
    pub admission_owner: Arc<ImportAdmission>,
}

impl KvImport {
    #[must_use]
    pub fn new(handle: Arc<[u8]>) -> Self {
        Self {
            handle,
            reservation: Vec::new(),
            admission: std::sync::Mutex::new(None),
            admission_owner: Arc::default(),
        }
    }
}

/// Resolves cancellation against admission for one submission attempt.
#[derive(Debug, Default)]
pub struct ImportAdmission(AtomicU8);

impl ImportAdmission {
    /// Claims this attempt unless its handler already disconnected.
    #[must_use]
    pub fn accept(&self) -> bool {
        self.0
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Cancels this attempt, returning whether it owned an admitted request.
    #[must_use]
    pub fn cancel(&self) -> bool {
        self.0.swap(2, Ordering::AcqRel) == 1
    }
}

/// A decoder seat and initial prompt allocation held before PP work begins.
#[derive(Clone, Debug)]
pub struct ImportReservation {
    pub token: Vec<u8>,
    pub expires_unix_ms: u64,
}

/// An import-role engine's decode seats, summed over its data-parallel
/// replicas. `busy` counts rows holding a seat (decoding, or between prefill
/// chunks) and the seats imports hold: grants, consumed grants waiting, and
/// reads in flight or landed. A grant has no replica until its import starts,
/// so the scheduler judges seats engine-wide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeOccupancy {
    pub busy: usize,
    /// `--max-batch-size`: every replica's seats.
    pub seats: usize,
}

impl DecodeOccupancy {
    /// Whether a new grant finds no seat: the scheduler's `no_seat` rule.
    #[must_use]
    pub fn full(self) -> bool {
        self.busy >= self.seats
    }
}

/// The `mach-decode-occupancy` metadata value.
impl fmt::Display for DecodeOccupancy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "busy={} seats={}", self.busy, self.seats)
    }
}

/// Why a decoder refused to reserve an import. The refusal's
/// `RESOURCE_EXHAUSTED` message names it, and it is counted under
/// `max.disagg.reservation_outcome`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportRefusal {
    NoSeat,
    NoKvBudget,
    NoKvPages,
    ReplicaClosed,
    QueueFull,
    ProofCap,
    Duplicate,
}

impl ImportRefusal {
    #[must_use]
    pub fn outcome(self) -> ReservationOutcome {
        match self {
            Self::NoSeat => ReservationOutcome::NoSeat,
            Self::NoKvBudget => ReservationOutcome::NoKvBudget,
            Self::NoKvPages => ReservationOutcome::NoKvPages,
            Self::ReplicaClosed => ReservationOutcome::ReplicaClosed,
            Self::QueueFull => ReservationOutcome::QueueFull,
            Self::ProofCap => ReservationOutcome::ProofCap,
            Self::Duplicate => ReservationOutcome::Duplicate,
        }
    }
}

impl fmt::Display for ImportRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.outcome().label())
    }
}

/// What a replica supports in a hand-off, and the layout facts a router checks
/// before pairing a prefill replica with a decode replica. Reported through
/// `GetModelInfo`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DisaggCapabilities {
    pub kv_export: bool,
    pub kv_import: bool,
    /// Version of the handle schema; a pair must agree on it.
    pub schema_version: u32,
    /// The active transport, such as a NIXL plugin name; a pair must agree.
    pub transport: String,
    /// Digest over the model id, the scheduler page and the per-device KV
    /// layout. A pair whose digests match hands off rank to rank.
    pub compat_digest: Vec<u8>,
    pub tp_degree: u32,
    /// Scheduler tokens per page. A DCP engine's page covers `dcp_size`
    /// device pages.
    pub page_size: u32,
    /// Whether this replica accepts media on its hand-off roles. The engine
    /// sets it, since only it knows its vision and media prefix-cache config.
    pub media: bool,
    /// Decode context parallel degree. 0 means the engine did not report one,
    /// and a router then pairs it only by [`Self::compat_digest`].
    pub dcp_size: u32,
    /// Consecutive positions one rank owns. 0 means the engine did not
    /// report one.
    pub dcp_interleave: u32,
    /// Digest of one device page. A page-aligned DCP decode compares this
    /// with an unsharded prefill instead of [`Self::compat_digest`]. Empty
    /// when the engine did not report one.
    pub page_geometry: Vec<u8>,
}

/// Why an export or import did not happen. Every variant is per request: a
/// transfer fault never takes the engine down, and an import that fails falls
/// back to computing the prompt locally.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvTransferError {
    /// No transfer connector is attached, or it does not serve this direction.
    Unsupported,
    /// The handle could not be decoded, or names a version this engine lacks.
    InvalidHandle(String),
    /// The exporter's KV layout (dtype, heads per device, page geometry, TP
    /// degree) differs from this engine's.
    LayoutMismatch,
    /// The handle describes different tokens than the request carries.
    TokenMismatch,
    /// The exporter's lease ran out, or would before a read could finish.
    LeaseExpired,
    /// The request's pages could not be claimed or described.
    NoCapacity,
    /// The exporting request no longer holds every page a reader needs.
    NotResident,
    /// The transport refused or failed the transfer.
    Transport(String),
    /// The transfer did not finish within its deadline.
    TimedOut,
    /// The request was cancelled while the transfer was in flight.
    Cancelled,
}

impl KvTransferError {
    /// A short, stable label for metrics.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Unsupported => "unsupported",
            Self::InvalidHandle(_) => "invalid_handle",
            Self::LayoutMismatch => "layout_mismatch",
            Self::TokenMismatch => "token_mismatch",
            Self::LeaseExpired => "lease_expired",
            Self::NoCapacity => "no_capacity",
            Self::NotResident => "not_resident",
            Self::Transport(_) => "transport",
            Self::TimedOut => "timed_out",
            Self::Cancelled => "cancelled",
        }
    }
}

impl fmt::Display for KvTransferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => f.write_str("KV transfer is not enabled on this engine"),
            Self::InvalidHandle(why) => write!(f, "invalid KV handle: {why}"),
            Self::LayoutMismatch => {
                f.write_str("the exporter's KV layout does not match this engine's")
            }
            Self::TokenMismatch => {
                f.write_str("the KV handle describes different tokens than the request")
            }
            Self::LeaseExpired => f.write_str("the exporter's KV lease expired"),
            Self::NoCapacity => f.write_str("no KV pages to hold the transfer"),
            Self::NotResident => f.write_str("the request's KV is no longer resident to export"),
            Self::Transport(why) => write!(f, "KV transfer failed: {why}"),
            Self::TimedOut => f.write_str("KV transfer timed out"),
            Self::Cancelled => f.write_str("KV transfer cancelled"),
        }
    }
}

impl std::error::Error for KvTransferError {}

/// How an import a scheduler started ended, reported once per request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportOutcome {
    /// Every page landed; the request may run.
    Landed,
    /// The import cannot complete. A transfer may still be writing the pages
    /// it claimed, so the request must not compute into them: release its
    /// claim through the KV cache manager, which keeps the pages out of the
    /// pool until the transfer settles, and let a local prefill claim fresh
    /// ones.
    Failed(KvTransferError),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_export_publishes_once() {
        let export = KvExport::new(None);
        assert!(export.result().is_none());
        export.publish(Ok(Arc::from(&b"first"[..])));
        export.publish(Err(KvTransferError::Cancelled));
        assert_eq!(
            export.result().unwrap().as_deref().unwrap(),
            &b"first"[..],
            "a request finishes once, so the first outcome stands",
        );
    }

    fn state_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mach-output-reserve-state-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A downgrade written by one container is what the next one reads, and
    /// writing it again leaves one state file and no temporary file.
    #[test]
    fn a_persisted_downgrade_is_read_back_at_startup() {
        let dir = state_dir("roundtrip");
        assert_eq!(read_output_reserve_state(&dir), OutputReserveState::Absent);
        persist_output_reserve_downgrade(&dir).unwrap();
        persist_output_reserve_downgrade(&dir).unwrap();
        assert_eq!(read_output_reserve_state(&dir), OutputReserveState::Full);
        let names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, [OUTPUT_RESERVE_STATE_FILE]);
        assert_eq!(
            std::fs::read_to_string(dir.join(OUTPUT_RESERVE_STATE_FILE)).unwrap(),
            "full\n"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Only a downgrade writes the file, so anything but `full` in it, an
    /// upgrade included, is a fault that starts the engine in `full`.
    #[test]
    fn a_state_file_that_is_not_full_is_invalid() {
        let dir = state_dir("invalid");
        for contents in ["incremental", "", "ful", "full full"] {
            std::fs::write(dir.join(OUTPUT_RESERVE_STATE_FILE), contents).unwrap();
            assert!(
                matches!(
                    read_output_reserve_state(&dir),
                    OutputReserveState::Invalid(_)
                ),
                "{contents:?}"
            );
        }
        std::fs::remove_file(dir.join(OUTPUT_RESERVE_STATE_FILE)).unwrap();
        std::fs::create_dir(dir.join(OUTPUT_RESERVE_STATE_FILE)).unwrap();
        assert!(matches!(
            read_output_reserve_state(&dir),
            OutputReserveState::Invalid(_)
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A temporary file a crashed container left behind, under the pid this
    /// one now has, does not refuse the next write.
    #[test]
    fn a_temporary_file_a_crashed_container_left_does_not_block_the_write() {
        let dir = state_dir("leftover");
        let leftovers: Vec<_> = (0..256)
            .map(|write| {
                format!(
                    ".{OUTPUT_RESERVE_STATE_FILE}.{}.{write}.tmp",
                    std::process::id()
                )
            })
            .collect();
        for name in &leftovers {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        persist_output_reserve_downgrade(&dir).unwrap();
        assert_eq!(read_output_reserve_state(&dir), OutputReserveState::Full);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_failed_write_reports_its_error_and_leaves_no_temporary_file() {
        let dir = state_dir("unwritable");
        assert!(persist_output_reserve_downgrade(&dir.join("missing")).is_err());
        // The rename cannot replace a directory.
        std::fs::create_dir(dir.join(OUTPUT_RESERVE_STATE_FILE)).unwrap();
        assert!(persist_output_reserve_downgrade(&dir).is_err());
        let names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, [OUTPUT_RESERVE_STATE_FILE]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A missing state dir, nested too, is created; one that cannot be is
    /// refused; the probe leaves nothing behind.
    #[test]
    fn preparing_the_state_dir_creates_it_and_leaves_no_probe() {
        let dir = std::env::temp_dir().join(format!("mach-state-prepare-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let nested = dir.join("mach-state");
        prepare_runtime_state_dir(&nested).unwrap();
        assert_eq!(std::fs::read_dir(&nested).unwrap().count(), 0);
        prepare_runtime_state_dir(&nested).unwrap();

        std::fs::write(dir.join("a-file"), b"").unwrap();
        assert!(prepare_runtime_state_dir(&dir.join("a-file")).is_err());
        assert!(prepare_runtime_state_dir(&dir.join("a-file").join("below")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_startup_mode_reports_the_flag_a_recorded_downgrade_overrode() {
        let config = DisaggConfig {
            output_reserve: ImportOutputReserve::Full,
            overridden_output_reserve: Some(ImportOutputReserve::Incremental),
            ..DisaggConfig::default()
        };
        assert_eq!(
            config.startup_output_reserve(),
            ImportOutputReserve::Incremental
        );
        let flag = DisaggConfig {
            output_reserve: ImportOutputReserve::Incremental,
            ..DisaggConfig::default()
        };
        assert_eq!(
            flag.startup_output_reserve(),
            ImportOutputReserve::Incremental
        );
    }

    #[test]
    fn halves_are_exclusive() {
        let export = Disaggregation::Export(Arc::new(KvExport::new(None)));
        assert!(export.export().is_some() && export.import().is_none());
        let import = Disaggregation::Import(Arc::new(KvImport::new(Arc::from(&b""[..]))));
        assert!(import.import().is_some() && import.export().is_none());
    }

    #[test]
    fn a_decoder_is_full_once_every_seat_is_busy() {
        let occupancy = |busy| DecodeOccupancy { busy, seats: 4 };
        assert!(!occupancy(3).full());
        assert!(occupancy(4).full());
        // Local admission can seat rows past outstanding grants.
        assert!(occupancy(5).full());
        assert_eq!(occupancy(5).to_string(), "busy=5 seats=4");
    }

    #[test]
    fn each_refusal_names_its_own_outcome() {
        for (refusal, label) in [
            (ImportRefusal::NoSeat, "no_seat"),
            (ImportRefusal::NoKvBudget, "no_kv_budget"),
            (ImportRefusal::NoKvPages, "no_kv_pages"),
            (ImportRefusal::ReplicaClosed, "replica_closed"),
            (ImportRefusal::QueueFull, "queue_full"),
            (ImportRefusal::ProofCap, "proof_cap"),
            (ImportRefusal::Duplicate, "duplicate"),
        ] {
            assert_eq!(refusal.outcome().label(), label);
            assert_eq!(refusal.to_string(), label);
            assert_eq!(
                crate::EngineError::ImportCapacityExhausted(refusal).to_string(),
                format!("decoder import seats or KV capacity exhausted ({label})"),
            );
        }
    }
}
