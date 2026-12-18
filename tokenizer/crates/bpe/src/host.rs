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
//! What this machine is, read once per process.
//!
//! Every size in this crate that a reader would otherwise have to take on
//! faith -- how many piece-cache slots a thread keeps, how many of them share
//! a set -- is derived from these numbers instead of written down. A host with
//! 64-byte lines and 512 KB of L2 per core gets a different geometry from one
//! with 128-byte lines and 2.7 MB, from the same binary: the shipped staticlib
//! is not built with `target-cpu=native` and runs on machines nobody measured.
//!
//! Every field has a documented fallback. A probe that cannot answer must not
//! panic on an unfamiliar platform, and a wrong answer must still leave a
//! working cache, so values are clamped to a plausible range.
//!
//! Overrides, for a benchmark that needs to pin a configuration rather than
//! inherit the host's (production never sets them):
//! `TOKENIZER_HOST_CACHE_LINE_BYTES`, `TOKENIZER_HOST_L1D_BYTES`,
//! `TOKENIZER_HOST_L2_BYTES_PER_CORE`, `TOKENIZER_HOST_CORES`,
//! `TOKENIZER_HOST_MEMORY_BYTES`.

use std::sync::OnceLock;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux::probe_os;

/// The host's memory hierarchy, as the few numbers a tokenizer's data
/// structures are sized from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Host {
    /// Bytes fetched per cache miss, and therefore the size a set of cache
    /// slots is built to so that probing one costs one line.
    pub cache_line_bytes: usize,
    /// First-level data cache per core, the budget a hot loop's working set
    /// competes for.
    pub l1d_bytes: usize,
    /// Last-level-before-memory share of one core: the cache level's size
    /// divided by the cores that share it, which is what a per-thread
    /// structure may spend without evicting its neighbours' data.
    pub l2_bytes_per_core: usize,
    /// Threads this process may run in parallel (cgroup-aware).
    pub cores: usize,
    /// Physical memory, for a caller sizing something against the machine
    /// rather than against a cache.
    pub memory_bytes: u64,
}

/// 64 bytes: the narrowest line on any platform we ship to, so a set built to
/// it is never larger than one line.
const FALLBACK_LINE: usize = 64;
/// 32 KB: the smallest L1D in the shipped platform set (x86-64 server cores).
const FALLBACK_L1D: usize = 32 << 10;
/// 1 MB: below every measured per-core share here, so a cache sized from it is
/// conservative rather than optimistic.
const FALLBACK_L2_PER_CORE: usize = 1 << 20;
/// 4 GB, a container's typical floor. Only a caller sizing against total
/// memory reads this, and none does today.
const FALLBACK_MEMORY: u64 = 4 << 30;

impl Host {
    /// This host, probed on first call and shared afterwards.
    #[must_use]
    pub fn get() -> &'static Self {
        static HOST: OnceLock<Host> = OnceLock::new();
        HOST.get_or_init(|| Self::probe(|name| std::env::var(name).ok()))
    }

    /// The probe, with the environment injected so a test can drive the
    /// override path without mutating a process-global.
    fn probe(env: impl Fn(&str) -> Option<String>) -> Self {
        Self::probe_with_os(env, probe_os())
    }

    fn probe_with_os(env: impl Fn(&str) -> Option<String>, os: OsProbe) -> Self {
        let over = |name: &str| env(name).and_then(|v| v.trim().parse::<u64>().ok());

        let cache_line_bytes = over("TOKENIZER_HOST_CACHE_LINE_BYTES")
            .map(|v| v as usize)
            .or(os.line)
            // A line size that is not a power of two, or is outside the range
            // any shipping CPU uses, would make `sets * ways` arithmetic lie.
            .filter(|v| v.is_power_of_two() && (16..=256).contains(v))
            .unwrap_or(FALLBACK_LINE);
        let l1d_bytes = over("TOKENIZER_HOST_L1D_BYTES")
            .map(|v| v as usize)
            .or(os.l1d)
            .filter(|v| *v >= 8 << 10)
            .unwrap_or(FALLBACK_L1D);
        let l2_bytes_per_core = over("TOKENIZER_HOST_L2_BYTES_PER_CORE")
            .map(|v| v as usize)
            .or(os.l2_per_core)
            // A share smaller than L1D means the probe misread a level; a
            // share above 64 MB means it read a whole shared cache as one
            // core's. Either way the fallback is the honest answer.
            .filter(|v| *v >= l1d_bytes && *v <= 64 << 20)
            .unwrap_or(FALLBACK_L2_PER_CORE);
        let cores = over("TOKENIZER_HOST_CORES")
            .map(|v| v as usize)
            .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
            .filter(|v| *v >= 1)
            .unwrap_or(1);
        let memory_bytes = over("TOKENIZER_HOST_MEMORY_BYTES")
            .filter(|v| *v > 0)
            .or(os.memory)
            .filter(|v| *v > 0)
            .unwrap_or(FALLBACK_MEMORY);

        Self {
            cache_line_bytes,
            l1d_bytes,
            l2_bytes_per_core,
            cores,
            memory_bytes,
        }
    }
}

/// What the operating system could answer. `None` per field, so one
/// unavailable value does not cost the others.
#[derive(Default)]
struct OsProbe {
    line: Option<usize>,
    l1d: Option<usize>,
    l2_per_core: Option<usize>,
    memory: Option<u64>,
}

#[cfg(target_vendor = "apple")]
fn probe_os() -> OsProbe {
    // Apple silicon reports per-performance-level topology; `perflevel0` is the
    // P-core cluster, which is where a tokenizer thread wants to be sized for.
    // Intel Macs have only the unprefixed names, so each is tried in turn.
    let l2 = sysctl("hw.perflevel0.l2cachesize").or_else(|| sysctl("hw.l2cachesize"));
    let per_l2 = sysctl("hw.perflevel0.cpusperl2").unwrap_or(1).max(1);
    OsProbe {
        line: sysctl("hw.cachelinesize").map(|v| v as usize),
        l1d: sysctl("hw.perflevel0.l1dcachesize")
            .or_else(|| sysctl("hw.l1dcachesize"))
            .map(|v| v as usize),
        l2_per_core: l2.map(|v| (v / per_l2) as usize),
        memory: sysctl("hw.memsize"),
    }
}

/// One `sysctl` integer by name.
#[cfg(target_vendor = "apple")]
fn sysctl(name: &str) -> Option<u64> {
    let name = std::ffi::CString::new(name).ok()?;
    let mut value = 0u64;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `name` is a NUL-terminated C string that outlives the call, and
    // `value`/`len` point at live locals of the size `len` declares. The new
    // value is null with length 0, which asks for a read and no write.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    match len {
        // A 32-bit sysctl wrote the low half of a little-endian u64; every
        // platform this compiles for is little-endian.
        4 => Some(u64::from(value as u32)),
        8 => Some(value),
        _ => None,
    }
}

#[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
fn probe_os() -> OsProbe {
    OsProbe::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The probe has to answer on whatever machine runs the suite, so this
    /// checks the shape of the answer rather than a value.
    #[test]
    fn this_host_reports_a_usable_hierarchy() {
        let host = Host::get();
        assert!(host.cache_line_bytes.is_power_of_two());
        assert!((16..=256).contains(&host.cache_line_bytes));
        assert!(host.l1d_bytes >= 8 << 10);
        assert!(host.l2_bytes_per_core >= host.l1d_bytes);
        assert!(host.cores >= 1);
        assert!(host.memory_bytes >= 256 << 20);
    }

    #[test]
    fn an_override_replaces_the_probe() {
        let host = Host::probe_with_os(
            |name| match name {
                "TOKENIZER_HOST_CACHE_LINE_BYTES" => Some("64".to_string()),
                "TOKENIZER_HOST_L1D_BYTES" => Some("65536".to_string()),
                "TOKENIZER_HOST_L2_BYTES_PER_CORE" => Some("524288".to_string()),
                "TOKENIZER_HOST_CORES" => Some("4".to_string()),
                "TOKENIZER_HOST_MEMORY_BYTES" => Some((2u64 << 30).to_string()),
                _ => None,
            },
            OsProbe {
                memory: Some(512 << 20),
                ..OsProbe::default()
            },
        );
        assert_eq!(host.cache_line_bytes, 64);
        assert_eq!(host.l1d_bytes, 64 << 10);
        assert_eq!(host.l2_bytes_per_core, 512 << 10);
        assert_eq!(host.cores, 4);
        assert_eq!(host.memory_bytes, 2 << 30);
    }

    /// A value no CPU has means the probe (or the override) is wrong, and a
    /// geometry derived from it would be worse than one derived from the
    /// documented floor.
    #[test]
    fn an_implausible_value_falls_back() {
        let host = Host::probe(|name| match name {
            "TOKENIZER_HOST_CACHE_LINE_BYTES" => Some("100".to_string()),
            "TOKENIZER_HOST_L1D_BYTES" => Some("512".to_string()),
            "TOKENIZER_HOST_L2_BYTES_PER_CORE" => Some("0".to_string()),
            _ => None,
        });
        assert_eq!(host.cache_line_bytes, FALLBACK_LINE);
        assert_eq!(host.l1d_bytes, FALLBACK_L1D);
        assert_eq!(host.l2_bytes_per_core, FALLBACK_L2_PER_CORE);
    }

    #[test]
    fn a_missing_memory_probe_uses_the_documented_fallback() {
        let host = Host::probe_with_os(|_| None, OsProbe::default());
        assert_eq!(host.memory_bytes, FALLBACK_MEMORY);
    }
}
