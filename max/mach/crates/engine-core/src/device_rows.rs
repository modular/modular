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

//! Embedding rows a disaggregated encoder's pull landed in GPU memory, so the
//! engine copies them into the model's input device to device instead of from
//! host bytes.
//!
//! The executor allocates one landing region at startup and publishes where
//! it is; the pull path registers it with its fabric and READs into it. Each
//! image's rows stay reserved while its [`DeviceRows`] lives, which the request
//! holds as its [`EmbeddingSource`](crate::request::EmbeddingSource).
//!
//! Rows the KV arena's embedding leaf holds are another region: a page's
//! rows are sharded across devices, so a span names the device whose view
//! holds it, and the request's hold on the pages keeps it.
//!
//! A step's own rows are the last: its fresh encodes and the cache entries
//! still copying to the host, written into a tensor the step owns.

use std::{
    any::Any,
    fmt,
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak},
};

use crate::TensorHandle;

/// GPU memory the executor set aside for pulled rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceLanding {
    /// Device address of the region's first byte.
    pub base: u64,
    /// Region size in bytes.
    pub len: usize,
    /// The CUDA ordinal the region is on.
    pub device: u32,
}

static LANDING: OnceLock<DeviceLanding> = OnceLock::new();

/// Publishes the executor's landing region. A process runs one executor, so
/// it has one landing: pulls land rows in it, and the input maps copy from it.
///
/// # Panics
///
/// When a landing is already published.
pub fn publish_landing(landing: DeviceLanding) {
    assert!(
        LANDING.set(landing).is_ok(),
        "a vision landing is already published: a process runs one executor"
    );
}

/// The executor's landing region, once it has one.
#[must_use]
pub fn landing() -> Option<DeviceLanding> {
    LANDING.get().copied()
}

/// Where a [`DeviceRows`] span lives: the pull landing, or one device's view
/// of the KV arena's embedding leaf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceRegion {
    /// The landing region: `offset` is from [`DeviceLanding::base`].
    Landing,
    /// The embedding leaf's view on `device`, in registration order: `offset`
    /// is from that view's base. A page's rows are sharded across devices, so
    /// the span names the one that holds it.
    Embedding { device: usize },
    /// An [`OwnedRows`] tensor: `offset` is from its base.
    Owned,
}

/// A device tensor a batch's rows were written into for that batch alone,
/// owned by its [`VisionBatchInputs::device_embeddings`]; its
/// [`DeviceRegion::Owned`] spans only refer to it.
///
/// [`VisionBatchInputs::device_embeddings`]: crate::VisionBatchInputs::device_embeddings
pub struct OwnedRows(Mutex<TensorHandle>);

impl OwnedRows {
    #[must_use]
    pub fn new(tensor: TensorHandle) -> Arc<Self> {
        Arc::new(Self(Mutex::new(tensor)))
    }

    /// The tensor, for the executor to copy rows into or out of.
    pub fn tensor(&self) -> MutexGuard<'_, TensorHandle> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One image's `[rows, hidden]` bf16 rows: `len` bytes at `offset` of
/// `region`, reserved while any clone lives.
#[derive(Clone)]
pub struct DeviceRows {
    /// Byte offset in `region`.
    pub offset: usize,
    /// Byte length.
    pub len: usize,
    /// Where the span lives.
    pub region: DeviceRegion,
    keep: Arc<dyn Any + Send + Sync>,
}

impl DeviceRows {
    /// Rows at `offset`, reserved while `keep` lives.
    #[must_use]
    pub fn new(offset: usize, len: usize, keep: Arc<dyn Any + Send + Sync>) -> Self {
        Self::in_region(offset, len, DeviceRegion::Landing, keep)
    }

    /// Rows at `offset` of `region`, reserved while `keep` lives.
    #[must_use]
    pub fn in_region(
        offset: usize,
        len: usize,
        region: DeviceRegion,
        keep: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        Self {
            offset,
            len,
            region,
            keep,
        }
    }

    /// Rows at `offset` of `owner`'s tensor, which they refer to without
    /// keeping it.
    #[must_use]
    pub fn owned(offset: usize, len: usize, owner: &Arc<OwnedRows>) -> Self {
        let owner: Weak<OwnedRows> = Arc::downgrade(owner);
        Self::in_region(offset, len, DeviceRegion::Owned, Arc::new(owner))
    }

    /// The tensor a [`DeviceRegion::Owned`] span lives in, while its owner
    /// keeps it. `None` for another region.
    #[must_use]
    pub fn owner(&self) -> Option<Arc<OwnedRows>> {
        if self.region != DeviceRegion::Owned {
            return None;
        }
        self.keep
            .downcast_ref::<Weak<OwnedRows>>()
            .and_then(Weak::upgrade)
    }
}

impl fmt::Debug for DeviceRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceRows")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl PartialEq for DeviceRows {
    fn eq(&self, other: &Self) -> bool {
        self.offset == other.offset
            && self.len == other.len
            && self.region == other.region
            && Arc::ptr_eq(&self.keep, &other.keep)
    }
}

impl Eq for DeviceRows {}

/// One device-to-device copy a batch needs: `len` bytes from `rows`' region
/// at `src_offset` into the batch's image embeddings at `dst_offset`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceRowsCopy {
    /// Byte offset into the batch's `[rows, hidden]` embeddings.
    pub dst_offset: usize,
    /// Byte offset in `rows`' region.
    pub src_offset: usize,
    /// Byte length.
    pub len: usize,
    /// The image's rows. The request holding them as its source keeps them
    /// reserved past the forward that reads the copy.
    pub rows: DeviceRows,
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn device_rows_new_means_the_landing() {
        let keep: Arc<dyn Any + Send + Sync> = Arc::new(());
        let rows = DeviceRows::new(8, 4, Arc::clone(&keep));
        assert_eq!(rows.region, DeviceRegion::Landing);
        assert_eq!(
            rows,
            DeviceRows::in_region(8, 4, DeviceRegion::Landing, keep)
        );
    }

    #[test]
    fn device_rows_regions_of_the_same_span_differ() {
        let keep: Arc<dyn Any + Send + Sync> = Arc::new(());
        let landing = DeviceRows::in_region(8, 4, DeviceRegion::Landing, Arc::clone(&keep));
        let leaf = DeviceRows::in_region(
            8,
            4,
            DeviceRegion::Embedding { device: 2 },
            Arc::clone(&keep),
        );
        assert_ne!(landing, leaf);
    }
}
