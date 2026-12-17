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
//! The memory ledger: every byte a boot needs on a device beyond the resident
//! model, each with an owner and the place its size came from. The KV pool is
//! what the ledger leaves.
//!
//! The sizes come from measurement, not from formulas that predict what other
//! code will allocate. Every boot measures, once, in the same process —
//! except an artifact boot on a runtime that reports no allocation
//! statistics, which cannot measure and claims the fixed fallback eager peak
//! ([`DEFAULT_FALLBACK_EAGER_PEAK_BYTES`]) in the measured peak's place: the
//! engine first builds a stand-in KV cache of each leaf's pinned huge page
//! whose warmup rows all read and write the leaf's null page, so any batch and
//! context length fits.
//! With the MLRT memory manager's allocation statistics on, it runs each eager
//! warmup shape (the widest prefill on every data-parallel replica: a
//! replica's budget over the most rows a step holds from an empty cache, one
//! row at the tail of the longest sequence, and the most rows sharing that
//! tail; the widest decode batch at the longest context; and on a vision boot
//! the widest prefill chunk at that tail filled with the largest images it
//! holds, the encoder and the text forward in one step as serving runs them)
//! and records each shape's peak above the stand-in arena ([`DeviceProbe`]).
//! The ledger claims the largest of them ([`Measurement`]); with graph capture
//! on it also claims the decode peak again, because captured graphs keep their
//! workspaces in a pool of their own for the life of the process while eager
//! prefills still allocate theirs. The pool is sized from what is left, the
//! executor rewires every input it wired from the stand-in's views to the
//! sized arena's, the stand-in's arena is freed, and capture runs once,
//! against the final addresses. Every capture holds the rest of the claims
//! free (`RuntimeBridge::set_capture_headroom`), so a shape that would eat the
//! eager room is not captured and runs eager.
//!
//! Why measure rather than ask the graph compiler: the compiler plans each
//! subgraph's pool from tensor shapes, but context length reaches the kernels
//! as values (`cache_lengths`, the `max_lengths` scalars), and many kernels
//! allocate their own workspaces at run time (`ctx.enqueue_create_buffer`),
//! sized from those values. Neither is visible to a static plan.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{kv_manager::KvMemoryBudget, kv_sizing::DeviceMemory};

const GIB: u64 = 1 << 30;

/// Per-device headroom the ledger keeps beyond every claim, in bytes.
pub const MARGIN_ENV: &str = "MACH_MEMORY_LEDGER_MARGIN_BYTES";
/// The margin when [`MARGIN_ENV`] is unset: room for what a measurement
/// cannot see (allocator rounding between steps, a slightly different
/// interleaving of frees), not for unmeasured terms.
pub const DEFAULT_MARGIN_BYTES: u64 = GIB;

/// Default for `--fallback-eager-peak-bytes`.
pub const DEFAULT_FALLBACK_EAGER_PEAK_BYTES: u64 = 6 * GIB;

/// What the MLRT memory manager reports about one device's allocations
/// (MLRT `MemoryManager::AllocationStats`). Live bytes are allocations not yet
/// freed; peaks run from the last reset.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocStats {
    pub live_bytes: u64,
    pub peak_live_bytes: u64,
    pub max_request_bytes: u64,
    /// Requests the manager missed and the device driver served past its
    /// budget, and their bytes (cumulative since the reset).
    pub driver_fallbacks: u64,
    pub driver_fallback_bytes: u64,
    /// Distinct request sizes of at least 256 MiB since the reset, ascending.
    pub request_sizes: Vec<u64>,
}

/// What one device allocated from a mark ([`AllocStats`] taken right after
/// a peak reset): one warmup shape, or graph capture.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceProbe {
    /// The most bytes live at once after the mark: what the measured work
    /// allocated on top of everything live before it.
    pub after_arena_peak_bytes: u64,
    /// What was still live at the end: the persistent part.
    pub after_arena_resident_bytes: u64,
    pub max_request_bytes: u64,
    pub request_sizes: Vec<u64>,
    pub driver_fallbacks: u64,
    pub driver_fallback_bytes: u64,
}

impl DeviceProbe {
    /// The figures from the statistics at the mark (`at_arena`, right after a
    /// peak reset: its peaks are the live bytes then) and at the end (`end`,
    /// peaks since the reset).
    #[must_use]
    pub fn from_stats(at_arena: &AllocStats, end: &AllocStats) -> Self {
        let base = at_arena.live_bytes;
        Self {
            // A driver fallback is memory the manager could not serve: count
            // it, since serving has no more room than the warmup had.
            after_arena_peak_bytes: end
                .peak_live_bytes
                .saturating_sub(base)
                .saturating_add(end.driver_fallback_bytes),
            after_arena_resident_bytes: end.live_bytes.saturating_sub(base),
            max_request_bytes: end.max_request_bytes,
            request_sizes: end.request_sizes.clone(),
            driver_fallbacks: end.driver_fallbacks,
            driver_fallback_bytes: end.driver_fallback_bytes,
        }
    }
}

/// The eager shape a mixed verify step runs, per device, from the two shapes
/// that bound it: `prefill` (the widest prefill, measured from the stand-in
/// arena, so the persistent inputs are in it) and `decode` (the widest verify
/// decode, measured from its own mark, so only its transients are).
///
/// A mixed verify step (`Config::mixed_verify_in_effect`) is one eager forward
/// carrying a replica's whole prefill chunk and its decode rows' verify spans
/// at their contexts: the per-replica grid `(budget + K * max_batch) / dp`.
/// Neither warmup runs that forward, and its peak is above both of theirs: the
/// chunk's activations and the deep rows' attention, indexer and sampling
/// workspaces are live at once. Until a warmup runs the step itself, its
/// claim is the two measured peaks together, which covers the chunk's tokens
/// and every verify token over the decode rows' contexts. Without it the
/// capture floor holds only the larger of the two, and graph capture takes
/// everything above that floor into a pool it never returns, so a full mixed
/// step on a loaded server runs out of eager room on the tightest device.
#[must_use]
pub fn mixed_verify_bound(prefill: &[DeviceProbe], decode: &[DeviceProbe]) -> Vec<DeviceProbe> {
    prefill
        .iter()
        .zip(decode)
        .map(|(p, d)| DeviceProbe {
            after_arena_peak_bytes: p
                .after_arena_peak_bytes
                .saturating_add(d.after_arena_peak_bytes),
            // The persistent inputs are the prefill shape's; the decode
            // shape's transients are freed with its step.
            after_arena_resident_bytes: p.after_arena_resident_bytes,
            max_request_bytes: p.max_request_bytes.max(d.max_request_bytes),
            request_sizes: Vec::new(),
            driver_fallbacks: p.driver_fallbacks.saturating_add(d.driver_fallbacks),
            driver_fallback_bytes: p
                .driver_fallback_bytes
                .saturating_add(d.driver_fallback_bytes),
        })
        .collect()
}

/// What one boot measured on each device before sizing its pool.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Measurement {
    /// Per device, the largest peak of any eager warmup shape above the
    /// stand-in arena: what eager forwards need while serving.
    pub eager_peak_bytes: Vec<u64>,
    /// Per device, the eager decode peak at the widest batch, claimed again
    /// when graph capture is on: captured graphs keep their workspaces in a
    /// pool of their own. Zero without capture.
    pub capture_share_bytes: Vec<u64>,
    /// Per device, what the warmups left allocated above the stand-in arena
    /// (the persistent inputs): the part of `eager_peak_bytes` that is already
    /// in use when graph capture runs.
    pub resident_bytes: Vec<u64>,
    /// Per device, what graph capture holds, measured by a boot that captures
    /// before it sizes the pool (`vmm_grow`, [`crate::kv_arena`]): its live
    /// peak, or the headroom it took when the free list captured graphs keep
    /// holds more than that peak. Claimed in `capture_share_bytes`' place;
    /// empty on a boot that captures after sizing.
    pub capture_pool_bytes: Vec<u64>,
    /// Per device, the largest single request any eager warmup shape made:
    /// a step's arena, which must fit one free block, not only the free
    /// bytes in all.
    pub widest_request_bytes: Vec<u64>,
}

impl Measurement {
    /// The measurement of `shapes` (one [`DeviceProbe`] per device for each
    /// eager warmup shape, at least one of them a forward) with
    /// `capture_share` (the decode shape's, or `None` when graph capture is
    /// off).
    #[must_use]
    pub fn new(shapes: &[Vec<DeviceProbe>], capture_share: Option<&[DeviceProbe]>) -> Self {
        let n = shapes.iter().map(Vec::len).max().unwrap_or(0);
        let eager_peak_bytes = (0..n)
            .map(|d| {
                shapes
                    .iter()
                    .filter_map(|s| s.get(d))
                    .map(|p| p.after_arena_peak_bytes)
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        let capture_share_bytes = (0..n)
            .map(|d| {
                capture_share
                    .and_then(|s| s.get(d))
                    .map_or(0, |p| p.after_arena_peak_bytes)
            })
            .collect();
        let resident_bytes = (0..n)
            .map(|d| {
                shapes
                    .last()
                    .and_then(|s| s.get(d))
                    .map_or(0, |p| p.after_arena_resident_bytes)
            })
            .collect();
        let widest_request_bytes = (0..n)
            .map(|d| {
                shapes
                    .iter()
                    .filter_map(|s| s.get(d))
                    .map(|p| p.max_request_bytes)
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        Self {
            eager_peak_bytes,
            capture_share_bytes,
            resident_bytes,
            capture_pool_bytes: Vec::new(),
            widest_request_bytes,
        }
    }

    /// This measurement with graph capture's own, taken before the pool was
    /// sized (one [`DeviceProbe`] per device, from a mark before capture):
    /// its peaks replace the eager decode's share as capture's claim.
    #[must_use]
    pub fn with_capture(mut self, capture: &[DeviceProbe]) -> Self {
        self.capture_share_bytes = Vec::new();
        self.capture_pool_bytes = capture.iter().map(|p| p.after_arena_peak_bytes).collect();
        self
    }

    /// This measurement with the eager shapes run again after capture
    /// (`eager`, one [`DeviceProbe`] per device, peaks above a mark taken
    /// once capture ended): captured graphs keep their pool on a free list
    /// eager allocations never draw from, so an eager forward may need more
    /// room beside it than it did before. That mark comes after the
    /// persistent inputs, which the eager peaks count, so each device adds
    /// its `resident_bytes` back to the new peak and claims the larger.
    #[must_use]
    pub fn with_eager_after_capture(mut self, eager: &[DeviceProbe]) -> Self {
        for (device, probe) in eager.iter().enumerate() {
            let resident = self.resident_bytes.get(device).copied().unwrap_or(0);
            if let Some(peak) = self.eager_peak_bytes.get_mut(device) {
                *peak = (*peak).max(resident.saturating_add(probe.after_arena_peak_bytes));
            }
        }
        self
    }
}

/// Where a claim's size came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaimSource {
    /// Measured by this boot's warmups ([`Measurement`]).
    Measured,
    /// Computed by the code that allocates it.
    Engine,
    /// A fixed figure for what a measurement cannot see: the margin, and
    /// the fallback eager peak an artifact boot claims on a runtime that
    /// reports no statistics.
    Fallback,
}

impl fmt::Display for ClaimSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Measured => "measured",
            Self::Engine => "engine",
            Self::Fallback => "fallback",
        })
    }
}

/// Bytes the ledger holds back from the KV pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Claim {
    pub owner: String,
    /// `None` claims the same bytes on every device.
    pub device: Option<usize>,
    pub bytes: u64,
    pub source: ClaimSource,
}

/// Every claim of one boot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ledger {
    n_devices: usize,
    claims: Vec<Claim>,
    /// Pinned host memory the boot holds, which no device's budget pays
    /// for; reported beside the device claims.
    host_claims: Vec<Claim>,
    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// On a boot that takes `--device-resident-bytes`, whether it is set;
    /// `None` names no such flag in a refusal.
    resident_override: Option<bool>,
}

/// The pool cannot be sized: a device's claims meet or exceed its offer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LedgerRefusal {
    NoDevices,
    NoRoom {
        device: usize,
        offered_bytes: u64,
        claimed_bytes: u64,
        table: String,
        /// When the ledger holds a fallback eager peak claim, the sentence
        /// naming it: the batch flags do not change that claim.
        fallback_claim: Option<String>,
        // TODO(HWB-1202): remove once the runtime's free-memory reading
        // reflects its allocations.
        /// On a boot that takes `--device-resident-bytes`, the sentence on
        /// it when the device's free reading was 0: the reading, not the
        /// claims, emptied the offer.
        resident_hint: Option<&'static str>,
    },
}

impl fmt::Display for LedgerRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDevices => write!(f, "no device memory was reported"),
            Self::NoRoom {
                device,
                offered_bytes,
                claimed_bytes,
                table,
                fallback_claim,
                resident_hint,
            } => write!(
                f,
                "device {device} offers {} (total * --device-memory-utilization - resident) but \
                 the memory ledger claims {} before the KV pool:\n{table}\nRaise \
                 --device-memory-utilization, lower --max-batch-input-tokens or \
                 --max-batch-size, or serve on more devices.{}{}",
                fmt_gib(*offered_bytes),
                fmt_gib(*claimed_bytes),
                fallback_claim.as_deref().unwrap_or(""),
                resident_hint.unwrap_or(""),
            ),
        }
    }
}

impl std::error::Error for LedgerRefusal {}

#[allow(clippy::cast_precision_loss)]
fn fmt_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / GIB as f64)
}

impl Ledger {
    #[must_use]
    pub fn new(n_devices: usize) -> Self {
        Self {
            n_devices: n_devices.max(1),
            claims: Vec::new(),
            host_claims: Vec::new(),
            resident_override: None,
        }
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// Marks a boot that takes `--device-resident-bytes`, `set` or not, so a
    /// device whose free reading is 0 refuses with a sentence on the flag.
    #[must_use]
    pub fn with_resident_override(mut self, set: bool) -> Self {
        self.resident_override = Some(set);
        self
    }

    /// Adds a claim on pinned host memory. It reduces no device's pool; the
    /// table reports it apart.
    pub fn claim_host(&mut self, owner: impl Into<String>, bytes: u64, source: ClaimSource) {
        self.host_claims.push(Claim {
            owner: owner.into(),
            device: None,
            bytes,
            source,
        });
    }

    /// Pinned host bytes claimed.
    #[must_use]
    pub fn host_claimed(&self) -> u64 {
        (self.host_claims.iter())
            .map(|c| c.bytes)
            .fold(0, u64::saturating_add)
    }

    /// Adds a claim. Zero-byte claims are kept, so the report names every
    /// owner the boot considered.
    pub fn claim(
        &mut self,
        owner: impl Into<String>,
        device: Option<usize>,
        bytes: u64,
        source: ClaimSource,
    ) {
        self.claims.push(Claim {
            owner: owner.into(),
            device,
            bytes,
            source,
        });
    }

    #[must_use]
    pub fn claims(&self) -> &[Claim] {
        &self.claims
    }

    /// The ledger of a measured boot: each device's eager peak, its capture
    /// share when graph capture is on, and the margin.
    #[must_use]
    pub fn from_measurement(m: &Measurement, n_devices: usize) -> Self {
        let mut ledger = Self::new(n_devices);
        for (device, &bytes) in m.eager_peak_bytes.iter().enumerate() {
            ledger.claim(
                "eager peak (persistent inputs, the widest warmup's transients)",
                Some(device),
                bytes,
                ClaimSource::Measured,
            );
        }
        for (device, &bytes) in m.capture_share_bytes.iter().enumerate() {
            if bytes > 0 {
                ledger.claim(
                    "graph capture share (eager decode at the widest batch)",
                    Some(device),
                    bytes,
                    ClaimSource::Measured,
                );
            }
        }
        for (device, &bytes) in m.capture_pool_bytes.iter().enumerate() {
            if bytes > 0 {
                ledger.claim(
                    "graph capture pool (captured before sizing)",
                    Some(device),
                    bytes,
                    ClaimSource::Measured,
                );
            }
        }
        ledger.claim("margin", None, margin_bytes(), ClaimSource::Fallback);
        ledger
    }

    /// Bytes claimed on `device`.
    #[must_use]
    pub fn claimed_on(&self, device: usize) -> u64 {
        self.claims
            .iter()
            .filter(|c| c.device.is_none_or(|d| d == device))
            .map(|c| c.bytes)
            .fold(0, u64::saturating_add)
    }

    /// `pool_bytes = min over devices of total * utilization - resident -
    /// claimed`. The fraction applies to total memory, not free: against free
    /// memory it over-budgets by `resident * (1 - utilization)`.
    ///
    /// # Errors
    /// [`LedgerRefusal`] when no device reported memory or the limiting
    /// device has nothing left for the pool.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn budget(
        &self,
        devices: &[DeviceMemory],
        utilization: f64,
    ) -> Result<KvMemoryBudget, LedgerRefusal> {
        let util = utilization.clamp(0.0, 1.0);
        let offers: Vec<u64> = devices
            .iter()
            .map(|d| {
                ((d.total_bytes as f64 * util) as u64).saturating_sub(d.resident_bytes() as u64)
            })
            .collect();
        let safe: Vec<(u64, u64)> = offers
            .iter()
            .enumerate()
            .map(|(i, &offered)| (offered, self.claimed_on(i)))
            .collect();
        let (device, &(offered, claimed)) = safe
            .iter()
            .enumerate()
            .min_by_key(|(_, (o, c))| o.saturating_sub(*c))
            .ok_or(LedgerRefusal::NoDevices)?;
        if offered <= claimed {
            // The batch flags the refusal suggests do not change a fallback
            // eager peak claim, so name the flag that does. The claim's
            // owner spells the flag (`fallback_ledger`'s label).
            let fallback_claim = self
                .claims
                .iter()
                .find(|c| c.source == ClaimSource::Fallback && c.owner.contains("fallback"))
                .map(|_| {
                    " Lower --fallback-eager-peak-bytes to shrink the fallback eager peak \
                     claim; the batch flags do not change it."
                        .to_owned()
                });
            return Err(LedgerRefusal::NoRoom {
                device,
                offered_bytes: offered,
                claimed_bytes: claimed,
                table: self.table(),
                fallback_claim,
                // TODO(HWB-1202): remove once the runtime's free-memory
                // reading reflects its allocations.
                resident_hint: self
                    .resident_override
                    .filter(|_| devices[device].free_bytes == 0)
                    .map(|set| {
                        if set {
                            " --device-resident-bytes leaves the device no free memory: \
                             it is at or above the device's total."
                        } else {
                            " The device reports no free memory, so all of it counts as \
                             resident; if that reading is wrong, pass \
                             --device-resident-bytes."
                        }
                    }),
            });
        }
        Ok(KvMemoryBudget {
            limiting_device: device,
            pool_bytes: offered - claimed,
            device_safe_bytes: safe.iter().map(|(o, c)| o.saturating_sub(*c)).collect(),
        })
    }

    /// The claims as a table, one line each: owner, device, bytes, source.
    #[must_use]
    pub fn table(&self) -> String {
        let mut lines = Vec::with_capacity(self.claims.len() + 1);
        lines.push(format!(
            "  {:<70} {:>6} {:>12} {}",
            "claim", "device", "bytes", "source"
        ));
        for c in &self.claims {
            lines.push(format!(
                "  {:<70} {:>6} {:>12} {}",
                c.owner,
                c.device.map_or_else(|| "all".to_owned(), |d| d.to_string()),
                fmt_gib(c.bytes),
                c.source,
            ));
        }
        for d in 0..self.n_devices {
            lines.push(format!(
                "  {:<70} {:>6} {:>12}",
                "total",
                d,
                fmt_gib(self.claimed_on(d))
            ));
        }
        for c in &self.host_claims {
            lines.push(format!(
                "  {:<70} {:>6} {:>12} {}",
                c.owner,
                "host",
                fmt_gib(c.bytes),
                c.source,
            ));
        }
        if !self.host_claims.is_empty() {
            lines.push(format!(
                "  {:<70} {:>6} {:>12}",
                "total",
                "host",
                fmt_gib(self.host_claimed())
            ));
        }
        lines.join("\n")
    }
}

/// The per-device headroom kept beyond every claim ([`MARGIN_ENV`]).
#[must_use]
pub fn margin_bytes() -> u64 {
    std::env::var(MARGIN_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_MARGIN_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(total_gib: u64, free_gib: u64) -> DeviceMemory {
        DeviceMemory {
            total_bytes: usize::try_from(total_gib * GIB).unwrap(),
            free_bytes: usize::try_from(free_gib * GIB).unwrap(),
        }
    }

    fn probe(peak_gib: u64) -> DeviceProbe {
        DeviceProbe {
            after_arena_peak_bytes: peak_gib * GIB,
            ..DeviceProbe::default()
        }
    }

    #[test]
    fn the_pool_is_what_the_tightest_device_leaves_after_its_claims() {
        let mut ledger = Ledger::new(2);
        ledger.claim("a", None, 10 * GIB, ClaimSource::Measured);
        ledger.claim("b", Some(1), 5 * GIB, ClaimSource::Engine);
        // Both offer 100 * 0.9 - 20 = 70 GiB; device 1 claims 5 GiB more.
        let budget = ledger.budget(&[dev(100, 80), dev(100, 80)], 0.9).unwrap();
        assert_eq!(budget.limiting_device, 1);
        assert_eq!(budget.pool_bytes, 55 * GIB);
        assert_eq!(budget.device_safe_bytes, vec![60 * GIB, 55 * GIB]);
    }

    /// Pinned host memory is reported apart and draws on no device's pool.
    #[test]
    fn a_host_claim_leaves_every_device_pool_alone() {
        let mut ledger = Ledger::new(2);
        ledger.claim("a", None, 10 * GIB, ClaimSource::Measured);
        let before = ledger.budget(&[dev(100, 80), dev(100, 80)], 0.9).unwrap();
        ledger.claim_host("static buffers", 189 * GIB, ClaimSource::Engine);
        let after = ledger.budget(&[dev(100, 80), dev(100, 80)], 0.9).unwrap();
        assert_eq!(after, before);
        assert_eq!(ledger.host_claimed(), 189 * GIB);
        assert_eq!(ledger.claimed_on(0), 10 * GIB);
        let table = ledger.table();
        assert!(table.contains("static buffers"), "{table}");
        assert!(table.contains("189.00 GiB"), "{table}");
    }

    #[test]
    fn claims_past_the_offer_refuse_and_name_every_claim() {
        let mut ledger = Ledger::new(1);
        ledger.claim("forward transients", None, 80 * GIB, ClaimSource::Measured);
        let err = ledger.budget(&[dev(100, 80)], 0.9).unwrap_err();
        let LedgerRefusal::NoRoom {
            device,
            offered_bytes,
            claimed_bytes,
            ..
        } = &err
        else {
            panic!("expected NoRoom, got {err:?}");
        };
        assert_eq!(
            (*device, *offered_bytes, *claimed_bytes),
            (0, 70 * GIB, 80 * GIB)
        );
        assert!(err.to_string().contains("forward transients"));
        assert_eq!(
            Ledger::new(1).budget(&[], 0.9).unwrap_err(),
            LedgerRefusal::NoDevices
        );
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// A device whose free reading is 0 names `--device-resident-bytes` only
    /// on a boot that takes it, asking for it when unset and blaming it when
    /// set; any other boot's refusal is unchanged.
    #[test]
    fn a_zero_free_reading_names_the_resident_flag_only_where_the_boot_takes_it() {
        let refusal = |ledger: Ledger| ledger.budget(&[dev(100, 0)], 0.9).unwrap_err().to_string();
        let other = refusal(Ledger::new(1));
        assert!(other.ends_with("or serve on more devices."), "{other}");
        assert!(!other.contains("--device-resident-bytes"), "{other}");
        let unset = refusal(Ledger::new(1).with_resident_override(false));
        assert!(unset.contains("pass --device-resident-bytes"), "{unset}");
        let set = refusal(Ledger::new(1).with_resident_override(true));
        assert!(
            set.contains("--device-resident-bytes leaves the device no free memory"),
            "{set}"
        );
        // A free reading above 0 names no flag, whatever the boot.
        let mut ledger = Ledger::new(1).with_resident_override(false);
        ledger.claim("transients", None, 80 * GIB, ClaimSource::Measured);
        let err = ledger.budget(&[dev(100, 80)], 0.9).unwrap_err().to_string();
        assert!(!err.contains("--device-resident-bytes"), "{err}");
    }

    #[test]
    fn a_measurement_claims_the_largest_eager_shape_and_the_capture_share() {
        // Two shapes on two devices: the prefill tail is the larger on device
        // 0, the decode on device 1.
        let prefill = vec![probe(12), probe(9)];
        let decode = vec![probe(4), probe(10)];
        let m = Measurement::new(&[prefill.clone(), decode.clone()], Some(&decode));
        assert_eq!(m.eager_peak_bytes, vec![12 * GIB, 10 * GIB]);
        assert_eq!(m.capture_share_bytes, vec![4 * GIB, 10 * GIB]);
        let ledger = Ledger::from_measurement(&m, 2);
        assert_eq!(ledger.claimed_on(0), 16 * GIB + margin_bytes());
        assert_eq!(ledger.claimed_on(1), 20 * GIB + margin_bytes());
        // Without capture, no share is claimed and the table names none.
        let off = Measurement::new(&[prefill, decode], None);
        let ledger = Ledger::from_measurement(&off, 2);
        assert_eq!(ledger.claimed_on(0), 12 * GIB + margin_bytes());
        assert!(!ledger.table().contains("graph capture share"));
    }

    /// A boot that captures before sizing claims capture's measured pool in
    /// place of the eager decode's share, and names it in the table.
    #[test]
    fn a_capture_measured_before_sizing_replaces_the_capture_share() {
        let prefill = vec![probe(12), probe(9)];
        let decode = vec![probe(4), probe(10)];
        let m = Measurement::new(&[prefill, decode.clone()], Some(&decode))
            .with_capture(&[probe(2), probe(3)]);
        assert!(m.capture_share_bytes.is_empty());
        assert_eq!(m.capture_pool_bytes, vec![2 * GIB, 3 * GIB]);
        let ledger = Ledger::from_measurement(&m, 2);
        assert_eq!(ledger.claimed_on(0), 14 * GIB + margin_bytes());
        assert_eq!(ledger.claimed_on(1), 13 * GIB + margin_bytes());
        let table = ledger.table();
        assert!(
            table.contains("graph capture pool (captured before sizing)"),
            "{table}"
        );
        assert!(!table.contains("graph capture share"), "{table}");
    }

    /// Eager shapes run again after capture raise a device's eager claim
    /// only where they peaked higher than before it.
    #[test]
    fn eager_shapes_after_capture_claim_the_larger_peak() {
        let m = Measurement::new(&[vec![probe(5), probe(4)]], None)
            .with_eager_after_capture(&[probe(3), probe(6)]);
        assert_eq!(m.eager_peak_bytes, vec![5 * GIB, 6 * GIB]);
    }

    /// The peaks after capture are marked after the persistent inputs, so
    /// the inputs are added back before comparing: with 2 GiB resident and
    /// 3 GiB of transients before capture, 4 GiB of transients after it
    /// claim 6 GiB, though 4 GiB alone is under the 5 GiB peak before.
    #[test]
    fn eager_shapes_after_capture_count_the_persistent_inputs() {
        let shape = DeviceProbe {
            after_arena_peak_bytes: 5 * GIB,
            after_arena_resident_bytes: 2 * GIB,
            ..DeviceProbe::default()
        };
        let m = Measurement::new(&[vec![shape]], None).with_eager_after_capture(&[probe(4)]);
        assert_eq!(m.eager_peak_bytes, vec![6 * GIB]);
    }

    /// A mixed verify step runs the prefill chunk and the verify rows in one
    /// forward: its shape is the prefill's peak (persistent inputs included)
    /// plus the decode's own transients, and it raises the eager claim and so
    /// the capture floor above either shape alone.
    #[test]
    fn a_mixed_verify_step_claims_the_prefill_and_the_decode_transients_together() {
        // Device 0: prefill 5 GiB from the arena (1 GiB of it persistent),
        // decode 5 GiB above its own mark. Device 1: 3 and 2.
        let prefill = vec![
            DeviceProbe {
                after_arena_peak_bytes: 5 * GIB,
                after_arena_resident_bytes: GIB,
                max_request_bytes: 2 * GIB,
                ..DeviceProbe::default()
            },
            probe(3),
        ];
        let decode_from_arena = vec![probe(6), probe(3)];
        let decode_transients = vec![
            DeviceProbe {
                after_arena_peak_bytes: 5 * GIB,
                max_request_bytes: 3 * GIB,
                ..DeviceProbe::default()
            },
            probe(2),
        ];
        let mixed = mixed_verify_bound(&prefill, &decode_transients);
        assert_eq!(mixed[0].after_arena_peak_bytes, 10 * GIB);
        assert_eq!(mixed[0].after_arena_resident_bytes, GIB);
        assert_eq!(mixed[0].max_request_bytes, 3 * GIB);
        assert_eq!(mixed[1].after_arena_peak_bytes, 5 * GIB);

        let without = Measurement::new(
            &[prefill.clone(), decode_from_arena.clone()],
            Some(&decode_transients),
        );
        let with = Measurement::new(
            &[prefill, mixed, decode_from_arena],
            Some(&decode_transients),
        );
        assert_eq!(without.eager_peak_bytes, vec![6 * GIB, 3 * GIB]);
        assert_eq!(with.eager_peak_bytes, vec![10 * GIB, 5 * GIB]);
        // The share capture claims again and the persistent inputs stay put.
        assert_eq!(with.capture_share_bytes, without.capture_share_bytes);
        assert_eq!(with.resident_bytes, without.resident_bytes);
        assert_eq!(
            Ledger::from_measurement(&with, 2).claimed_on(0)
                - Ledger::from_measurement(&without, 2).claimed_on(0),
            4 * GIB
        );
    }

    #[test]
    fn a_device_probe_counts_from_the_arena_and_adds_driver_fallbacks() {
        // 50 GiB live at the arena.
        let at_arena = AllocStats {
            live_bytes: 50 * GIB,
            peak_live_bytes: 50 * GIB,
            ..AllocStats::default()
        };
        let end = AllocStats {
            live_bytes: 53 * GIB,
            peak_live_bytes: 68 * GIB,
            driver_fallbacks: 2,
            driver_fallback_bytes: GIB,
            ..AllocStats::default()
        };
        let p = DeviceProbe::from_stats(&at_arena, &end);
        assert_eq!(p.after_arena_peak_bytes, 19 * GIB);
        assert_eq!(p.after_arena_resident_bytes, 3 * GIB);
    }
}
