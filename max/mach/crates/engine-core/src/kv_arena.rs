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
//! How a boot backs the KV arena while it sizes the pool: what the devices
//! offer decides, never the vendor's name.
//!
//! - [`KvArenaBacking::VmmGrow`]: a reserved driver buffer holds address
//!   space for the whole reference arena, with only the stand-in's pages
//!   committed. The boot captures its graphs against the final addresses
//!   before it sizes the pool, so the ledger claims capture's measured pool,
//!   then takes the sized pool's budget from the memory manager and commits
//!   it in place. Nothing is rewired. Needs a memory manager that can hand its
//!   budget back (MLRT's VMM arena on CUDA). HIP's cannot, with or without
//!   `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM`: the driver keeps a released
//!   page's physical memory while its address range stays reserved.
//! - [`KvArenaBacking::Reallocate`]: the stand-in arena is one allocation;
//!   sizing allocates the sized arena beside it, rewires every input, frees
//!   the stand-in and captures afterwards, claiming capture's share as the
//!   eager decode's transients again. Every runtime that can rewire.
//! - [`KvArenaBacking::StaticallySized`]: the pool is sized before any warmup,
//!   from the fallback eager peak, and allocated once at its final size;
//!   nothing is measured, rewired or grown. For a runtime that can neither
//!   reserve nor rebind tensors after load. No runtime mach serves needs it
//!   today, so only [`OVERRIDE_ENV`] picks it.
//!
//! `vmm_grow` is the default wherever every device grows tensors in place
//! (`RuntimeBridge::supports_growable_on`) and the boot measures; everything
//! else (HIP, among others) takes `reallocate`.
//! [`OVERRIDE_ENV`]`=reallocate` is the kill switch. Fabrics and tiers (dKV,
//! disaggregation, the host tier) register only the backed pool
//! (`UnifiedKvCache::backed_arena_tensor`, `FabricLayout`), so they take
//! `vmm_grow` too, and so does a boot without graph capture, which then
//! skips the rewire.

use std::fmt;

/// Overrides the backing the devices would get, for an A/B, a backend
/// bring-up, or as a kill switch: `vmm_grow`, `reallocate` or
/// `statically_sized`. A backing the devices cannot give refuses the boot.
pub const OVERRIDE_ENV: &str = "MACH_KV_ARENA_BACKING";

/// How the KV arena is backed while the pool is sized; see the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvArenaBacking {
    VmmGrow,
    Reallocate,
    StaticallySized,
}

impl KvArenaBacking {
    /// The name [`OVERRIDE_ENV`] takes and the logs print.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VmmGrow => "vmm_grow",
            Self::Reallocate => "reallocate",
            Self::StaticallySized => "statically_sized",
        }
    }

    fn parse(name: &str) -> Option<Self> {
        match name.trim() {
            "vmm_grow" => Some(Self::VmmGrow),
            "reallocate" => Some(Self::Reallocate),
            "statically_sized" => Some(Self::StaticallySized),
            _ => None,
        }
    }
}

impl fmt::Display for KvArenaBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What decides a boot's backing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackingFacts {
    /// Per device, whether it can allocate a growable tensor
    /// (`RuntimeBridge::supports_growable_on`).
    pub growable: Vec<bool>,
    /// Whether the boot measures its warmups (the memory manager reports
    /// allocation statistics).
    pub measuring: bool,
}

/// The backing picked, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackingChoice {
    pub backing: KvArenaBacking,
    pub reason: String,
}

impl BackingFacts {
    /// Why `vmm_grow` cannot back this boot, or `None` when it can.
    #[must_use]
    pub fn vmm_grow_blocker(&self) -> Option<String> {
        if self.growable.is_empty() {
            return Some("the boot has no device".to_owned());
        }
        if let Some(device) = self.growable.iter().position(|&g| !g) {
            return Some(format!(
                "device {device} cannot grow a tensor in place (its memory manager is off, \
                 runs without its VMM arena, or cannot hand memory back, as on HIP)"
            ));
        }
        if !self.measuring {
            return Some(
                "the runtime reports no allocation statistics, so capture's pool cannot be \
                 measured"
                    .to_owned(),
            );
        }
        None
    }

    /// The backing for these facts: [`OVERRIDE_ENV`]'s value `requested` when
    /// set, else the strongest the devices offer.
    ///
    /// # Errors
    /// A requested name that is not a backing, or `vmm_grow` requested where
    /// it cannot back the boot.
    pub fn choose(&self, requested: Option<&str>) -> Result<BackingChoice, String> {
        let blocker = self.vmm_grow_blocker();
        if let Some(name) = requested.filter(|n| !n.trim().is_empty()) {
            let backing = KvArenaBacking::parse(name).ok_or_else(|| {
                format!(
                    "{OVERRIDE_ENV}={name:?} is not a KV arena backing; use vmm_grow, \
                     reallocate or statically_sized"
                )
            })?;
            if backing == KvArenaBacking::VmmGrow
                && let Some(why) = blocker
            {
                return Err(format!(
                    "{OVERRIDE_ENV}=vmm_grow cannot back this boot: {why}"
                ));
            }
            return Ok(BackingChoice {
                backing,
                reason: format!("{OVERRIDE_ENV} asked for it"),
            });
        }
        Ok(match blocker {
            None => BackingChoice {
                backing: KvArenaBacking::VmmGrow,
                reason: "every device grows tensors in place".to_owned(),
            },
            Some(why) => BackingChoice {
                backing: KvArenaBacking::Reallocate,
                reason: why,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> BackingFacts {
        BackingFacts {
            growable: vec![true, true],
            measuring: true,
        }
    }

    #[test]
    fn every_device_reserving_grows_in_place() {
        let choice = facts().choose(None).unwrap();
        assert_eq!(choice.backing, KvArenaBacking::VmmGrow);
    }

    #[test]
    fn anything_missing_reallocates_and_says_why() {
        let cases: [(BackingFacts, &str); 2] = [
            (
                BackingFacts {
                    growable: vec![true, false],
                    ..facts()
                },
                "device 1 cannot grow a tensor in place",
            ),
            (
                BackingFacts {
                    measuring: false,
                    ..facts()
                },
                "no allocation statistics",
            ),
        ];
        for (facts, why) in cases {
            let choice = facts.choose(None).unwrap();
            assert_eq!(choice.backing, KvArenaBacking::Reallocate);
            assert!(choice.reason.contains(why), "{}", choice.reason);
        }
    }

    #[test]
    fn the_override_picks_any_backing_the_devices_can_give() {
        for (name, backing) in [
            ("vmm_grow", KvArenaBacking::VmmGrow),
            ("reallocate", KvArenaBacking::Reallocate),
            (" statically_sized ", KvArenaBacking::StaticallySized),
        ] {
            assert_eq!(facts().choose(Some(name)).unwrap().backing, backing);
        }
        assert_eq!(
            facts().choose(Some("")).unwrap().backing,
            KvArenaBacking::VmmGrow,
            "an empty override is unset"
        );
    }

    #[test]
    fn the_override_refuses_what_the_devices_cannot_give() {
        let no_vmm = BackingFacts {
            growable: vec![false],
            ..facts()
        };
        let err = no_vmm.choose(Some("vmm_grow")).unwrap_err();
        assert!(err.contains("cannot grow a tensor in place"), "{err}");
        assert!(
            facts()
                .choose(Some("grow"))
                .unwrap_err()
                .contains("not a KV arena backing")
        );
        assert_eq!(
            no_vmm.choose(Some("reallocate")).unwrap().backing,
            KvArenaBacking::Reallocate
        );
    }
}
