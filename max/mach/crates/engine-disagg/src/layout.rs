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
//! Where an engine's KV pages live, and the digest two engines compare before
//! one reads the other's pages.

use engine_kv::KVLayout;
use sha2::{Digest, Sha256};

/// Version of the compatibility digest's canonical form. Bump it whenever a
/// field is added, removed or reordered.
const DIGEST_VERSION: u32 = 3;

/// The base address and page stride of each KV group's tensor on each device.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransferLayout {
    /// One entry per KV group, in group order. Under the unified cache a group
    /// is a leaf: its tensor is the leaf's unit in the arena.
    pub groups: Vec<GroupTransferLayout>,
    /// The whole KV arena of each device, in the same device order as
    /// [`GroupTransferLayout::bases`]; empty for the per-tensor layout. Every
    /// leaf unit overlaps the others, so a transport registers the arena first
    /// and the units are then no-ops (design 4.3).
    pub arenas: Vec<ArenaRange>,
}

/// One device's whole KV arena.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaRange {
    pub ptr: usize,
    pub len: usize,
    /// The arena is known to be one CUDA allocation (VMM off). `false` is a
    /// sub-range of MLRT's VMM arena, which UCX registers only with
    /// `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off`.
    pub single_allocation: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GroupTransferLayout {
    /// Bytes of one page on one device; also the tensor's row stride. A
    /// padded leaf's stride, so `>= data_bytes`.
    pub page_bytes: usize,
    /// Bytes of one page that hold data: what a KV class page of the group
    /// is, whatever the pad.
    pub data_bytes: usize,
    /// Bytes of the whole tensor on one device, null page included: what a
    /// transport registers.
    pub tensor_bytes: usize,
    /// Base address of the group's tensor on each device, in TP order.
    pub bases: Vec<usize>,
}

impl TransferLayout {
    /// Devices per group: the engine's TP degree.
    #[must_use]
    pub fn devices(&self) -> usize {
        self.groups.first().map_or(0, |group| group.bases.len())
    }

    /// Whether this is an arena layout (the arenas register first).
    #[must_use]
    pub fn has_arena(&self) -> bool {
        !self.arenas.is_empty()
    }

    /// Every group's tensor on every device lies inside that device's arena.
    ///
    /// # Errors
    /// A description of the first violation.
    pub fn validate_arenas(&self) -> Result<(), String> {
        if !self.has_arena() {
            return Ok(());
        }
        if self.arenas.len() != self.devices() {
            return Err(format!(
                "{} arenas for {} devices",
                self.arenas.len(),
                self.devices()
            ));
        }
        for (g, group) in self.groups.iter().enumerate() {
            for (d, (&base, arena)) in group.bases.iter().zip(&self.arenas).enumerate() {
                if base < arena.ptr || base + group.tensor_bytes > arena.ptr + arena.len {
                    return Err(format!(
                        "group {g}'s tensor on device {d} is not inside the arena"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Address of `page` of `group` on `device`.
    #[must_use]
    pub fn page_addr(&self, group: usize, device: usize, page: usize) -> usize {
        let group = &self.groups[group];
        group.bases[device] + page * group.page_bytes
    }
}

/// SHA-256 over everything that decides how a page's bytes are laid out and
/// what they mean. Two engines hand off only when theirs match.
///
/// Excludes page counts, max length and batch size, which differ between a
/// prefill and a decode engine, and the spec config: an MTP drafter that adds
/// no KV group of its own leaves the layout unchanged.
#[must_use]
pub fn compat_digest(model_id: &str, layout: &KVLayout, windows: &[Option<usize>]) -> [u8; 32] {
    let mut canonical = String::new();
    let mut push = |key: &str, value: &dyn std::fmt::Display| {
        canonical.push_str(key);
        canonical.push('=');
        canonical.push_str(&value.to_string());
        canonical.push('\n');
    };
    push("v", &DIGEST_VERSION);
    push("hasher", &block_hash::AHASH_ID);
    push("model", &model_id);
    push("tp", &layout.n_devices);
    push(
        "page_size",
        &layout.groups.first().map_or(0, |g| g.page_size),
    );
    for (i, group) in layout.groups.iter().enumerate() {
        push("group", &i);
        push("arity", &group.arity);
        push("dtype", &format!("{:?}", group.dtype));
        push("layers", &group.num_layers);
        push("heads_per_device", &group.kv_heads_per_device);
        push("head_dim", &group.head_dim);
        push(
            "window",
            &windows
                .get(i)
                .copied()
                .flatten()
                .map_or_else(|| "none".to_owned(), |w| w.to_string()),
        );
        push("page_bytes", &group.bytes_per_page_per_device);
    }
    push("mode", &"pull");
    Sha256::digest(canonical.as_bytes()).into()
}

/// SHA-256 over the bytes of one device page, ignoring which engine owns it.
///
/// A DCP decode engine and an unsharded prefill differ in model id, device
/// count and scheduler page size, so [`compat_digest`] does not match. This
/// digest is what a page-aligned handoff compares instead: the same device
/// page, whatever the scheduler calls a page. Pool size is excluded, as in
/// [`compat_digest`].
#[must_use]
pub fn page_geometry_digest(layout: &KVLayout, windows: &[Option<usize>]) -> [u8; 32] {
    let mut canonical = String::new();
    let mut push = |key: &str, value: &dyn std::fmt::Display| {
        canonical.push_str(key);
        canonical.push('=');
        canonical.push_str(&value.to_string());
        canonical.push('\n');
    };
    push("v", &1u32);
    for (i, group) in layout.groups.iter().enumerate() {
        push("group", &i);
        push("arity", &group.arity);
        push("dtype", &format!("{:?}", group.dtype));
        push("layers", &group.num_layers);
        push("heads_per_device", &group.kv_heads_per_device);
        push("head_dim", &group.head_dim);
        push("slots_per_page", &group.slots_per_page);
        push(
            "window",
            &windows
                .get(i)
                .copied()
                .flatten()
                .map_or_else(|| "none".to_owned(), |w| w.to_string()),
        );
        push("page_bytes", &group.bytes_per_page_per_device);
    }
    Sha256::digest(canonical.as_bytes()).into()
}

#[cfg(test)]
mod tests {
    use engine_core::{Dtype, test_models};
    use engine_kv::{KVGroupLayout, KVLayout};

    use super::*;

    fn hybrid_layout() -> (KVLayout, Vec<Option<usize>>) {
        let mut model = engine_core::test_models::windowed_full_hybrid();
        for group in &mut model.kv_cache_configs {
            group.dtype = Dtype::Float8E4M3fn;
        }
        let n_devices = 2;
        let layout = KVLayout {
            groups: model
                .kv_cache_configs
                .iter()
                .enumerate()
                .map(|(group_index, kv)| KVGroupLayout {
                    group_index,
                    arity: kv.arity,
                    num_layers: kv.num_layers,
                    slots_per_page: kv.slots_per_page(model.page_size),
                    page_size: model.page_size,
                    kv_heads_per_device: kv.kv_heads_per_device(n_devices),
                    head_dim: kv.head_dim,
                    dtype: kv.dtype,
                    pages: 100,
                    null_page_id: 100,
                    bytes_per_page_per_device: kv
                        .bytes_per_page_on_device(model.page_size, n_devices),
                    scales: None,
                })
                .collect(),
            n_devices,
        };
        let windows = model
            .kv_cache_configs
            .iter()
            .map(engine_core::KVCacheConfig::sliding_window)
            .collect();
        (layout, windows)
    }

    #[test]
    fn the_digest_sees_tp_dtype_and_model() {
        let id = engine_core::test_models::WINDOWED_FULL_HYBRID;
        let (layout, windows) = hybrid_layout();
        let digest = compat_digest(id, &layout, &windows);

        let mut tp1 = layout.clone();
        tp1.n_devices = 1;
        assert_ne!(digest, compat_digest(id, &tp1, &windows));

        let mut bf16 = layout.clone();
        bf16.groups[0].dtype = Dtype::Bfloat16;
        assert_ne!(digest, compat_digest(id, &bf16, &windows));

        assert_ne!(digest, compat_digest("other/model", &layout, &windows));
    }

    /// DP8 and DCP8 interleave-128 put the same bytes on one device page,
    /// including the NVFP4 scale groups. The compat digest still differs,
    /// because it includes the scheduler page and the TP degree.
    #[test]
    fn glm_5_3_dp8_and_dcp8_i128_share_a_device_page() {
        // The fixture's name keys no data-parallel degree, so each layout names
        // the devices one attention replica holds.
        let (dp, dp_windows) = glm_page_layout(test_models::glm_5_3_nvfp4_dp8(), 1);
        let (dcp, interleaved_windows) = glm_page_layout(test_models::glm_5_3_nvfp4_dcp(8, 128), 8);
        assert_eq!(
            page_geometry_digest(&dp, &dp_windows),
            page_geometry_digest(&dcp, &interleaved_windows),
        );
        assert_ne!(
            compat_digest(test_models::GLM_5_3_NVFP4, &dp, &dp_windows),
            compat_digest(test_models::GLM_5_3_NVFP4, &dcp, &interleaved_windows),
        );
    }

    fn glm_page_layout(
        mut model: engine_core::ModelParams,
        n_devices: usize,
    ) -> (KVLayout, Vec<Option<usize>>) {
        model.apply_kv_cache_format("float4_e2m1fn").expect("packs");
        let layout = KVLayout {
            groups: model
                .kv_cache_configs
                .iter()
                .enumerate()
                .map(|(group_index, kv)| KVGroupLayout {
                    group_index,
                    arity: kv.arity,
                    num_layers: kv.num_layers,
                    slots_per_page: kv.slots_per_page(model.page_size),
                    page_size: model.page_size,
                    kv_heads_per_device: kv.kv_heads_per_device(n_devices),
                    head_dim: kv.head_dim,
                    dtype: kv.dtype,
                    pages: 100,
                    null_page_id: 100,
                    bytes_per_page_per_device: kv
                        .bytes_per_page_on_device(model.page_size, n_devices),
                    scales: None,
                })
                .collect(),
            n_devices,
        };
        let windows = model
            .kv_cache_configs
            .iter()
            .map(engine_core::KVCacheConfig::sliding_window)
            .collect();
        (layout, windows)
    }

    /// A page-aligned handoff compares device pages, so the scheduler page
    /// size and the device count, which differ between a TP prefill and a
    /// DCP decode, stay out of this digest.
    #[test]
    fn page_geometry_ignores_scheduler_page_and_device_count() {
        let (layout, windows) = hybrid_layout();
        let digest = page_geometry_digest(&layout, &windows);
        let mut other = layout.clone();
        other.n_devices = 8;
        for group in &mut other.groups {
            group.page_size *= 8;
        }
        assert_eq!(digest, page_geometry_digest(&other, &windows));
        other.groups[0].slots_per_page += 1;
        assert_ne!(digest, page_geometry_digest(&other, &windows));
    }

    /// Page counts differ between a prefill and a decode engine; the digest
    /// must not.
    #[test]
    fn the_digest_ignores_pool_size() {
        let id = "m";
        let (layout, windows) = hybrid_layout();
        let mut bigger = layout.clone();
        for group in &mut bigger.groups {
            group.pages *= 2;
            group.null_page_id = group.pages;
        }
        assert_eq!(
            compat_digest(id, &layout, &windows),
            compat_digest(id, &bigger, &windows)
        );
    }

    #[test]
    fn a_page_address_is_base_plus_stride() {
        let layout = TransferLayout {
            arenas: Vec::new(),
            groups: vec![GroupTransferLayout {
                page_bytes: 100,
                data_bytes: 100,
                tensor_bytes: 1000,
                bases: vec![1000, 5000],
            }],
        };
        assert_eq!(layout.page_addr(0, 1, 3), 5300);
        assert_eq!(layout.devices(), 2);
    }
}
