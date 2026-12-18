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
//!
//! Under the unified cache a leaf is one transfer group ([`LeafLayout`]): its
//! unit in the arena (`ptr = arena_base + N - d_l`,
//! `len = (1 + M) * ratio_l * d_l`) is the group's tensor, a little page id is
//! a row of it, and the page stride is `d_l`. The whole arena is registered on
//! the fabric first ([`TransferLayout::arenas`], `nixl.rs`).

use engine_core::{LeafDeclKind, LeafId};
use engine_kv::{FabricLayout, KVGroupLayout, KVLayout};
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
    /// and the units are then no-ops.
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

/// What a leaf-view layout resolves to: the transfer layout, the legacy
/// geometry descriptor the connector digests, and the leaf behind each group.
pub struct LeafLayout {
    pub transfer: TransferLayout,
    pub kv_layout: KVLayout,
    /// Per-group sliding window, parallel to `kv_layout.groups`.
    pub windows: Vec<Option<usize>>,
    /// The pool leaf each transfer group is, in group order.
    pub leaves: Vec<LeafId>,
    /// Whether each transfer group carries one request row.
    pub rows: Vec<bool>,
    /// Whether each transfer group is a `Scratch` leaf that carries state:
    /// a KV group's per-request ring, which travels as a row, or a
    /// speculative artifact's verify ring after the recurrent state rows,
    /// which a pipeline hand-off never carries.
    pub scratch: Vec<bool>,
}

impl LeafLayout {
    /// Paged leaves first, then one transfer group per handoff row leaf.
    /// `arena_bases[d]` is device `d`'s arena base (all replicas'
    /// devices, replica by replica); `single_allocation` whether each arena is
    /// one CUDA allocation.
    ///
    /// # Panics
    /// A leaf unit past `usize`.
    #[must_use]
    pub fn from_fabric(
        layout: &FabricLayout,
        arena_bases: &[usize],
        n_devices_per_replica: usize,
        single_allocation: bool,
    ) -> Self {
        let mut groups = Vec::new();
        let mut kv_groups = Vec::new();
        let mut windows = Vec::new();
        let mut leaves = Vec::new();
        let mut rows = Vec::new();
        let mut scratch = Vec::new();
        for (i, l) in layout.transfer_leaves() {
            let row = l.handoff_row();
            let page_bytes = usize::try_from(l.page_bytes).expect("page bytes fit usize");
            let tensor_bytes = usize::try_from(l.len).expect("leaf bytes fit usize");
            groups.push(GroupTransferLayout {
                page_bytes,
                data_bytes: usize::try_from(l.data_bytes).expect("data bytes fit usize"),
                tensor_bytes,
                bases: arena_bases
                    .iter()
                    .map(|&b| layout.leaf_unit(i, b).ptr)
                    .collect(),
            });
            // The digest folds group geometry: a leaf stands in as a group whose
            // class is its id and whose "heads" are its row geometry.
            let elem = l.dtype.size_bytes().max(1);
            kv_groups.push(KVGroupLayout {
                group_index: kv_groups.len(),
                arity: 1,
                num_layers: l.rows_per_page as usize,
                // Each row of the stand-in is one storage slot.
                slots_per_page: l.rows_per_page as usize,
                page_size: layout.page_size as usize,
                kv_heads_per_device: 1,
                head_dim: usize::try_from(l.row_bytes).expect("row bytes fit usize") / elem,
                dtype: l.dtype,
                pages: usize::try_from(l.blocks - 1).expect("pages fit usize"),
                null_page_id: 0,
                bytes_per_page_per_device: page_bytes,
                scales: None,
            });
            windows.push(l.window());
            leaves.push(l.leaf);
            rows.push(row);
            scratch.push(matches!(l.kind, LeafDeclKind::Scratch));
        }
        Self {
            transfer: TransferLayout {
                groups,
                arenas: arena_bases
                    .iter()
                    .map(|&b| {
                        let a = layout.arena(b);
                        ArenaRange {
                            ptr: a.ptr,
                            len: a.len,
                            single_allocation,
                        }
                    })
                    .collect(),
            },
            kv_layout: KVLayout {
                groups: kv_groups,
                n_devices: n_devices_per_replica,
            },
            windows,
            leaves,
            rows,
            scratch,
        }
    }
}

#[cfg(test)]
mod tests {
    use engine_core::{
        Dtype,
        pipeline_artifact::{KVCache, KVCacheLayout, test_support},
    };
    use engine_kv::{KVGroupLayout, KVLayout, LayoutBounds};

    use super::*;

    /// The page layout of `layout`'s attention groups on `n_devices`
    /// devices, and their windows.
    fn page_layout(layout: &KVCacheLayout, n_devices: usize) -> (KVLayout, Vec<Option<usize>>) {
        let bounds = LayoutBounds {
            n_devices,
            ..LayoutBounds::for_test(4096, 4)
        };
        let (_, attention) =
            engine_kv::artifact::derive_layout(layout, &bounds).expect("the layout derives");
        let dcp = (layout.caches.iter())
            .find_map(|cache| match cache {
                KVCache::Mla(c) => c.context_parallel.as_ref(),
                KVCache::Mha(c) | KVCache::Msa(c) | KVCache::MsaIndex(c) => {
                    c.context_parallel.as_ref()
                }
                KVCache::Recurrent(_) => None,
            })
            .map_or(1, |cp| cp.degree);
        let page_size = layout.page_size * dcp;
        let kv_layout = KVLayout {
            groups: (attention.groups.iter().enumerate())
                .map(|(group_index, kv)| KVGroupLayout {
                    group_index,
                    arity: kv.arity,
                    num_layers: kv.num_layers,
                    slots_per_page: kv.slots_per_page(page_size),
                    page_size,
                    kv_heads_per_device: kv.kv_heads_per_device(n_devices),
                    head_dim: kv.head_dim,
                    dtype: kv.dtype,
                    pages: 100,
                    null_page_id: 100,
                    bytes_per_page_per_device: kv.bytes_per_page_on_device(page_size, n_devices),
                    scales: None,
                })
                .collect(),
            n_devices,
        };
        let windows = (attention.groups.iter())
            .map(engine_core::KVCacheConfig::sliding_window)
            .collect();
        (kv_layout, windows)
    }

    /// The windowed-plus-full hybrid at FP8 on two devices.
    fn hybrid_layout() -> (KVLayout, Vec<Option<usize>>) {
        let mut layout = test_support::windowed_full_hybrid();
        for cache in &mut layout.caches {
            let KVCache::Mha(cache) = cache else {
                unreachable!("the hybrid holds MHA caches")
            };
            cache.dtype = "float8_e4m3fn".into();
            // FP8 halves each page, and each device holds half the heads.
            for leaf in &mut cache.leaves {
                leaf.bytes_per_page /= 4;
            }
        }
        page_layout(&layout, 2)
    }

    #[test]
    fn the_digest_sees_tp_dtype_and_model() {
        let id = "test/windowed-full-hybrid";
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
        // Each layout names the devices one attention replica holds.
        let (dp, dp_windows) = page_layout(&test_support::glm_5_3_nvfp4(1, 1), 1);
        let (dcp, interleaved_windows) = page_layout(&test_support::glm_5_3_nvfp4(8, 128), 8);
        assert_eq!(
            page_geometry_digest(&dp, &dp_windows),
            page_geometry_digest(&dcp, &interleaved_windows),
        );
        let id = "test/glm-5.3-nvfp4";
        assert_ne!(
            compat_digest(id, &dp, &dp_windows),
            compat_digest(id, &dcp, &interleaved_windows),
        );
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
