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
//! The pinned host mirror of Hybrid `HiSparse`, which the registry boot and
//! the pipeline artifact boot both allocate and install on the KV pool.

use engine_core::{HostRegionToken, HostStagingAlloc, RuntimeBridge};

use crate::kv_leaves::UnifiedKv;

/// The pinned host mirror a Hybrid `HiSparse` boot allocated, its page count,
/// each replica's share of it, and the step tables' hot width. The mirror's
/// CPU input slot borrows the region's bytes, so whatever binds it owns this
/// for as long as the slot is wired.
pub struct HiSparseMirror {
    _region: HostRegionToken,
    /// The registered region's host base, as an integer so an input set that
    /// holds it stays `Send`; cast back at the one binding site.
    pub(crate) host_addr: usize,
    pub(crate) host_bytes: usize,
    host_pages: u32,
    /// Host pages each data-parallel replica hands out.
    share: u32,
    pub(crate) hot_pages: u32,
    page_bytes: u64,
}

/// Host pages in a mirror of `host_bytes`, cut into pages of `page_bytes`.
///
/// # Errors
/// A zero page size, a mirror shorter than one page, or a page count past
/// `u32`.
pub fn hisparse_host_pages(host_bytes: usize, page_bytes: u64) -> Result<u32, String> {
    if page_bytes == 0 {
        return Err("the sparse leaf has zero-byte pages".to_owned());
    }
    let pages = u64::try_from(host_bytes).unwrap_or(u64::MAX) / page_bytes;
    if pages == 0 {
        return Err(format!(
            "--hisparse-host-gb is smaller than one {page_bytes}-byte sparse page"
        ));
    }
    u32::try_from(pages)
        .map_err(|_| format!("--hisparse-host-gb asks for {pages} host pages, past u32"))
}

/// Host pages each of `replicas` data-parallel replicas hands out: an equal
/// share of the mirror's `host_pages`, any remainder left unused.
///
/// # Errors
/// A mirror with fewer pages than replicas.
pub fn hisparse_replica_share(host_pages: u32, replicas: u32) -> Result<u32, String> {
    let share = host_pages / replicas.max(1);
    if share == 0 {
        return Err(format!(
            "--hisparse-host-gb holds {host_pages} host pages, fewer than the {replicas} \
             data-parallel replicas that each need their own"
        ));
    }
    Ok(share)
}

/// Registration chunks end on sparse-page boundaries and stay at most 16 GiB.
#[must_use]
pub fn hisparse_chunk_bytes(page_bytes: usize) -> usize {
    const MAX_CHUNK_BYTES: usize = 16 * 1024 * 1024 * 1024;
    assert!(page_bytes > 0 && page_bytes <= MAX_CHUNK_BYTES);
    (MAX_CHUNK_BYTES / page_bytes) * page_bytes
}

impl HiSparseMirror {
    /// Allocates and registers a mirror of at most `host_bytes`, in whole
    /// pages of `unified`'s sparse leaf, and installs it on every replica's
    /// pool with a hot region of `hot_pages`.
    ///
    /// # Errors
    /// `unified` has no sparse leaf or no arena yet, the mirror holds fewer
    /// pages than there are replicas, or the runtime cannot register it.
    #[allow(clippy::similar_names, clippy::cast_precision_loss)] // the mirror's host and hot sizes
    pub fn allocate(
        rt: &mut dyn RuntimeBridge,
        unified: &UnifiedKv,
        host_bytes: usize,
        hot_pages: u32,
    ) -> Result<Self, String> {
        if hot_pages == 0 {
            return Err("a HiSparse hot region needs at least one page".to_owned());
        }
        let plan = unified.cache().plan();
        let leaf = (plan.leaves.iter())
            .find(|l| l.class.sparse_offload())
            .ok_or("the KV cache has no sparse offload leaf to mirror")?;
        let page_bytes = plan
            .layout
            .as_ref()
            .ok_or("the KV arena is laid out before its HiSparse mirror")?
            .leaves[leaf.id.index()]
        .data_bytes;
        let host_pages = hisparse_host_pages(host_bytes, page_bytes)?;
        let replicas = u32::try_from(unified.replicas()).expect("a replica count fits u32");
        let share = hisparse_replica_share(host_pages, replicas)?;
        let region_bytes = u64::from(host_pages)
            .checked_mul(page_bytes)
            .and_then(|b| usize::try_from(b).ok())
            .ok_or("--hisparse-host-gb host pages overflow usize")?;
        let page_bytes = usize::try_from(page_bytes).expect("a device page fits usize");
        let chunk_bytes = hisparse_chunk_bytes(page_bytes);
        let (region, chunks) = rt
            .alloc_host_region(
                region_bytes,
                page_bytes,
                chunk_bytes,
                0,
                HostStagingAlloc::Registered,
                false,
            )
            .map_err(|e| {
                format!("cannot allocate the HiSparse host mirror ({region_bytes} bytes): {e}")
            })?;
        let host_addr = chunks
            .bases
            .first()
            .copied()
            .expect("a host region has a base");
        assert_eq!(
            chunks.chunk_bytes, chunk_bytes,
            "host region changed chunk size"
        );
        assert_eq!(chunks.bases.len(), region_bytes.div_ceil(chunk_bytes));
        for (i, &base) in chunks.bases.iter().enumerate() {
            assert_eq!(
                base,
                host_addr + i * chunk_bytes,
                "HiSparse mirror chunks must be contiguous"
            );
        }
        let mirror = Self {
            _region: region,
            host_addr,
            host_bytes: region_bytes,
            host_pages,
            share,
            hot_pages,
            page_bytes: u64::try_from(page_bytes).expect("a sparse page size fits u64"),
        };
        mirror.install(rt, unified);
        let host_gb = region_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        tracing::info!(
            host_gb,
            host_pages,
            hot_pages,
            "HiSparse host mirror allocated"
        );
        Ok(mirror)
    }

    /// Installs the mirror on every DP replica's pool of `unified`: the host
    /// free list, the hot region's size and the copy path into the region.
    /// Each replica hands out its own equal share of the region's pages, so
    /// two replicas never copy into one host page.
    /// Sizing builds a new pool, so a boot that measured on a stand-in cache
    /// installs the mirror again on the sized one.
    pub fn install(&self, rt: &mut dyn RuntimeBridge, unified: &UnifiedKv) {
        let replicas = u32::try_from(unified.replicas()).expect("a replica count fits u32");
        assert_eq!(
            self.share,
            hisparse_replica_share(self.host_pages, replicas).expect("checked at allocation"),
            "the sized KV cache has another replica count than the HiSparse mirror"
        );
        for replica in 0..replicas {
            let base = replica * self.share;
            unified.cache().with_engine(replica, |eng| {
                eng.configure_sparse(
                    base..base + self.share,
                    self.hot_pages,
                    2 * (self.hot_pages + 1),
                );
            });
        }
        unified.cache().attach_sparse_mirror(
            rt,
            u64::try_from(self.host_addr).expect("a host address fits u64"),
            self.page_bytes,
        );
    }

    /// The registered region's host base address and length.
    #[must_use]
    pub fn mirror(&self) -> (usize, usize) {
        (self.host_addr, self.host_bytes)
    }

    /// The pages each request may hold hot on the device.
    #[must_use]
    pub fn hot_pages(&self) -> u32 {
        self.hot_pages
    }

    /// The mirror's whole sparse pages.
    #[must_use]
    pub fn host_pages(&self) -> u32 {
        self.host_pages
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hisparse_registration_chunks_cover_large_mirror_on_page_boundaries() {
        let page_bytes = 16_384;
        let chunk = hisparse_chunk_bytes(page_bytes);
        let mirror = 600_usize * 1024 * 1024 * 1024;
        assert_eq!(chunk, 16 * 1024 * 1024 * 1024);
        assert_eq!(chunk % page_bytes, 0);
        assert_eq!(mirror.div_ceil(chunk), 38);
        assert_eq!(
            hisparse_chunk_bytes(3 * 4096),
            16 * 1024 * 1024 * 1024 / (3 * 4096) * (3 * 4096)
        );

        let mut rt = engine_core::test_util::FakeBridge::new().with_host_regions();
        let (_region, chunks) = rt
            .alloc_host_region(
                3 * page_bytes,
                page_bytes,
                page_bytes,
                0,
                HostStagingAlloc::Registered,
                false,
            )
            .expect("fake registered region");
        assert_eq!(chunks.bases.len(), 3);
        assert_eq!(chunks.bases[1], chunks.bases[0] + page_bytes);
        assert_eq!(chunks.bases[2], chunks.bases[0] + 2 * page_bytes);
    }

    #[test]
    fn hisparse_host_pages_are_whole_leaf_pages() {
        assert_eq!(hisparse_host_pages(3 * 4096, 4096).unwrap(), 3);
        assert_eq!(hisparse_host_pages(3 * 4096 + 4095, 4096).unwrap(), 3);
        assert!(hisparse_host_pages(4095, 4096).is_err());
        assert!(hisparse_host_pages(4096, 0).is_err());
    }

    #[test]
    fn hisparse_replicas_split_the_host_pages() {
        assert_eq!(hisparse_replica_share(100, 1).unwrap(), 100);
        assert_eq!(hisparse_replica_share(100, 8).unwrap(), 12);
        assert_eq!(hisparse_replica_share(8, 8).unwrap(), 1);
        assert!(hisparse_replica_share(7, 8).is_err());
    }
}
