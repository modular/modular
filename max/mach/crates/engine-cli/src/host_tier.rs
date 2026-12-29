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
//! The in-process host/disk KV tier's flags, which the complete engine and
//! every pipeline stage take alike.

use engine_core::{HostStagingAlloc, HostTierConfig};

use crate::parse_gigabytes;

/// The host tier's flags. Under pipeline parallelism each stage brings up its
/// own tier from them, so every budget is per stage.
#[derive(clap::Args, Debug, Default)]
pub(crate) struct HostTierArgs {
    /// GiB of pinned host memory for the in-process host/disk KV tier, which
    /// offloads and reloads cache pages — a hybrid's recurrent state included
    /// — without an external dKV store. Unset leaves the tier off. Needs
    /// prefix caching and never `--dkv-endpoint`: one tier serves a cache.
    /// Rounds down to whole huge blocks, so the tier keeps what fits. Under
    /// pipeline parallelism the budget is per stage, so a node pins stages
    /// times this.
    #[arg(long, value_parser = parse_gigabytes)]
    pub(crate) host_offload_max_gb: Option<f64>,

    /// Directory of the host tier's disk last level, deleted at shutdown.
    /// Unset auto-creates one under the system temp dir. Pipeline stages
    /// each take a `stage-N` subdirectory of it.
    #[arg(long)]
    pub(crate) disk_offload_dir: Option<String>,

    /// GiB cap of the host tier's disk last level. Unset is twice the device
    /// page pool; 0 turns the disk level off.
    #[arg(long, value_parser = parse_disk_gigabytes)]
    pub(crate) disk_offload_max_gb: Option<f64>,

    /// Open the disk level with `O_DIRECT`, padding each leaf's host row and
    /// disk slot to a multiple of 4096 bytes. No buffered fallback: the boot
    /// fails if direct I/O does not work. Needs a disk level; refused with
    /// `--dkv-endpoint`.
    #[arg(long)]
    pub(crate) disk_offload_direct_io: bool,

    /// Encrypt every block the disk level writes with AES-256-GCM under a
    /// per-process key held only in memory. Needs a disk level.
    #[arg(long)]
    pub(crate) disk_offload_encryption: bool,

    /// `mlock` the host tier's registered staging. Only protects it from
    /// compaction when the node sets `vm.compact_unevictable_allowed=0`.
    #[arg(long)]
    pub(crate) host_staging_mlock: bool,

    /// How the host tier allocates its pinned staging: `registered` (default)
    /// or `driver`, which compaction cannot migrate. On AMD, `driver` needs
    /// `HSA_USERPTR_FOR_PAGED_MEM=0` and refuses `O_DIRECT`.
    #[arg(long, value_parser = parse_host_staging_alloc)]
    pub(crate) host_staging_alloc: Option<HostStagingAlloc>,

    /// Concurrent host-to-device onload copies for the host tier. Unset is 1.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) num_h2d_onload_lanes: Option<u32>,

    /// Disk I/O worker threads for the host tier's disk level. Unset is 32.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) num_disk_workers: Option<u32>,
}

impl HostTierArgs {
    /// The tier these flags ask for: `--host-offload-max-gb` turns it on, and
    /// its disk level's and staging's flags belong to it.
    ///
    /// # Errors
    /// A tuning flag without the host budget, or flags that contradict each
    /// other.
    pub(crate) fn config(&self) -> Result<Option<HostTierConfig>, String> {
        let Some(host_gb) = self.host_offload_max_gb else {
            let tuned = [
                ("--disk-offload-dir", self.disk_offload_dir.is_some()),
                ("--disk-offload-max-gb", self.disk_offload_max_gb.is_some()),
                ("--disk-offload-direct-io", self.disk_offload_direct_io),
                ("--disk-offload-encryption", self.disk_offload_encryption),
                ("--host-staging-mlock", self.host_staging_mlock),
                ("--host-staging-alloc", self.host_staging_alloc.is_some()),
                (
                    "--num-h2d-onload-lanes",
                    self.num_h2d_onload_lanes.is_some(),
                ),
                ("--num-disk-workers", self.num_disk_workers.is_some()),
            ];
            return match tuned.iter().find(|(_, set)| *set) {
                Some((flag, _)) => Err(format!(
                    "{flag} belongs to the host tier: set --host-offload-max-gb to serve one"
                )),
                None => Ok(None),
            };
        };
        let to_bytes = |gb: f64| (gb * 1024.0 * 1024.0 * 1024.0).round() as usize;
        let tier = HostTierConfig {
            host_bytes: to_bytes(host_gb),
            disk_dir: self.disk_offload_dir.clone(),
            disk_max_bytes: self.disk_offload_max_gb.map(to_bytes),
            disk_direct_io: self.disk_offload_direct_io,
            disk_encryption: self.disk_offload_encryption,
            staging_mlock: self.host_staging_mlock,
            staging_alloc: self.host_staging_alloc.unwrap_or_default(),
            onload_lanes: self.num_h2d_onload_lanes.map(|n| n as usize),
            disk_workers: self.num_disk_workers.map(|n| n as usize),
        };
        if tier.staging_mlock && tier.staging_alloc == HostStagingAlloc::Driver {
            return Err(
                "--host-staging-mlock applies to --host-staging-alloc=registered; \
                 driver-allocated staging is already owned by the driver"
                    .to_owned(),
            );
        }
        if tier.disk_max_bytes == Some(0) {
            if tier.disk_workers.is_some() {
                return Err("--num-disk-workers sets the disk level's I/O threads, and \
                     --disk-offload-max-gb 0 turns the disk level off"
                    .to_owned());
            }
            if tier.disk_direct_io {
                return Err(
                    "--disk-offload-direct-io needs a disk level, and --disk-offload-max-gb 0 \
                     turns it off"
                        .to_owned(),
                );
            }
        }
        Ok(Some(tier))
    }
}

fn parse_host_staging_alloc(value: &str) -> Result<HostStagingAlloc, String> {
    match value {
        "registered" => Ok(HostStagingAlloc::Registered),
        "driver" => Ok(HostStagingAlloc::Driver),
        other => Err(format!("expected registered or driver, got {other:?}")),
    }
}

/// `--disk-offload-max-gb`: a finite GiB count; 0 turns the disk level off.
fn parse_disk_gigabytes(value: &str) -> Result<f64, String> {
    let gb: f64 = value
        .parse()
        .map_err(|_| format!("expected a GiB count, got {value:?}"))?;
    if !gb.is_finite() || gb < 0.0 {
        return Err(format!(
            "expected a positive or zero GiB count, got {value:?}"
        ));
    }
    Ok(gb)
}
