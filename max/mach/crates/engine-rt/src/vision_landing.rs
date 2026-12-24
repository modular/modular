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

//! The GPU region a disaggregated encoder's pulls READ embedding rows into,
//! and the copies from it into a batch's image embeddings.
//!
//! One region per process, on the primary device, allocated at executor init
//! and published through [`engine_core::device_rows`] for the pull path to
//! register. Every input map that feeds vision rows (the base map and the
//! speculative maps) copies from it with [`copy_rows`], so the region is not
//! owned by any one of them.
//!
//! [`copy_rows`] also moves rows the KV arena's embedding leaf holds, from
//! the per-device views the executor publishes with [`publish_embedding_views`].

use std::sync::OnceLock;

use engine_core::{
    Dtype, RuntimeBridge, TensorHandle,
    device_rows::{self, DeviceLanding, DeviceRegion, DeviceRowsCopy},
};
use tracing::{info, warn};

/// Never freed: the pull path's NIXL registrations of the region last as
/// long as the process.
struct Landing(TensorHandle);

// SAFETY: after init the handle is only read, as a copy source, by the
// executor thread that owns the bridge.
unsafe impl Sync for Landing {}

static LANDING: OnceLock<Landing> = OnceLock::new();

/// Allocates `bytes` of GPU memory on the executor's first device, CUDA
/// ordinal `ordinal`, for disaggregated encoder pulls to READ image rows
/// into, and publishes it ([`device_rows::publish_landing`]). Pulls attach
/// it on their next request and land rows in host memory until then. Every
/// READ overwrites the bytes it lands, so the memory starts uninitialized.
///
/// # Panics
///
/// When this process already has a landing: every input map copies from the
/// one region with its own bridge, so a process runs one executor. When the
/// device cannot allocate `bytes`: the flag asked for that memory, and boot
/// fails loud rather than serving without it.
pub fn init(rt: &mut dyn RuntimeBridge, bytes: usize, ordinal: u32) {
    assert!(
        LANDING.get().is_none(),
        "a vision landing already exists: a process runs one executor"
    );
    let Ok(elements) = i64::try_from(bytes / 2) else {
        warn!(
            bytes,
            "vision landing size out of range; pulled rows land in host memory"
        );
        return;
    };
    let landing =
        rt.alloc_gpu_tensor_uninitialized_on("_vision_landing", &[elements], Dtype::Bfloat16, 0);
    // SAFETY: a live tensor; only its address is read.
    let base = unsafe { rt.tensor_data(&landing) } as u64;
    if base == 0 {
        warn!("vision landing has no device address; pulled rows land in host memory");
        return;
    }
    let len = bytes / 2 * 2;
    device_rows::publish_landing(DeviceLanding {
        base,
        len,
        device: ordinal,
    });
    let _ = LANDING.set(Landing(landing));
    info!(
        bytes = len,
        ordinal, "vision landing ready for GPU-direct pulls"
    );
}

/// The embedding leaf's views, one per device in registration order.
struct EmbeddingViews(Vec<TensorHandle>);

// SAFETY: after publish the handles are only read, as copy sources, by the
// executor thread that owns the bridge.
unsafe impl Sync for EmbeddingViews {}

static EMBEDDING_VIEWS: OnceLock<EmbeddingViews> = OnceLock::new();

/// Publishes the KV arena's embedding-leaf views, one per device in
/// registration order, for [`copy_rows`] to copy arena-resident rows from.
/// A test's own views win over the process's, so tests in one process each
/// publish their own bridge's tensors.
///
/// # Panics
///
/// When views are already published: a process runs one executor, so one
/// arena.
pub fn publish_embedding_views(views: Vec<TensorHandle>) {
    #[cfg(test)]
    TEST_EMBEDDING_VIEWS.with_borrow_mut(|slot| *slot = Some(views));
    #[cfg(not(test))]
    assert!(
        EMBEDDING_VIEWS.set(EmbeddingViews(views)).is_ok(),
        "embedding leaf views are already published: a process runs one executor"
    );
}

#[cfg(test)]
thread_local! {
    /// The embedding views of the test running on this thread, so tests in
    /// one process each copy from their own bridge's tensors.
    static TEST_EMBEDDING_VIEWS: std::cell::RefCell<Option<Vec<TensorHandle>>> =
        const { std::cell::RefCell::new(None) };
}

/// Copies each of `copies` into `dst`, on `dst`'s stream, so they land after
/// any host copy into `dst` issued before. The copies' rows stay put until
/// the launched batch retires. A landing span is held until the request that
/// pulled it goes away, an embedding-leaf span until the request's hold is
/// released at the commit that follows retire, and an owned span until the
/// executor releases the batch's `device_embeddings`. So the caller keeps the
/// copies (in its batch) until the step that reads `dst` has finished,
/// whether the step ran synchronously or on an overlap chain.
///
/// Under TP and EP, `dst` may be on another of the executor's devices than
/// the rows. The bridge enables peer access between all of an executor's
/// GPUs at startup and exits when it cannot, so every such copy is between
/// peers.
///
/// # Panics
///
/// When a copy's region was never published: rows can only come from one
/// that was.
pub fn copy_rows(rt: &mut dyn RuntimeBridge, dst: &TensorHandle, copies: &[DeviceRowsCopy]) {
    for copy in copies {
        if copy.rows.region == DeviceRegion::Owned {
            let owner = (copy.rows.owner())
                .expect("a batch's own vision rows were released before its inputs were staged");
            let src = owner.tensor();
            rt.copy_tensor_range(dst, copy.dst_offset, &src, copy.src_offset, copy.len);
            continue;
        }
        with_region(copy.rows.region, |src| {
            rt.copy_tensor_range(dst, copy.dst_offset, src, copy.src_offset, copy.len);
        });
    }
}

/// Runs `f` against the tensor `region`'s offsets are into: the landing for
/// [`DeviceRegion::Landing`], the published view of `device` for
/// [`DeviceRegion::Embedding`]. A test's own views win over the process's,
/// so tests in one process each copy from their own bridge's tensors.
fn with_region<R>(region: DeviceRegion, f: impl FnOnce(&TensorHandle) -> R) -> R {
    #[cfg(test)]
    {
        if let DeviceRegion::Embedding { device } = region {
            let installed = TEST_EMBEDDING_VIEWS
                .with_borrow(|views| views.as_ref().is_some_and(|views| device < views.len()));
            if installed {
                return TEST_EMBEDDING_VIEWS
                    .with_borrow(|views| f(&views.as_ref().expect("installed")[device]));
            }
        }
    }
    let src = match region {
        DeviceRegion::Landing => &LANDING
            .get()
            .expect(
                "a batch carries GPU-resident vision rows but this engine has no vision landing",
            )
            .0,
        DeviceRegion::Embedding { device } => EMBEDDING_VIEWS
            .get()
            .and_then(|views| views.0.get(device))
            .unwrap_or_else(|| {
                panic!(
                    "a batch carries arena-resident vision rows but the executor has no \
                     embedding-leaf view for device {device}"
                )
            }),
        DeviceRegion::Owned => unreachable!("owned rows copy from their owner's tensor"),
    };
    f(src)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use engine_core::{
        TensorHandle,
        device_rows::{DeviceRegion, DeviceRows, DeviceRowsCopy},
        test_util::{CopyTensorRangeCall, FakeBridge},
    };

    use super::*;

    /// The landing publishes a GPU region of the asked size, on the asked
    /// ordinal, for encoder pulls to READ into.
    #[test]
    fn init_publishes_the_landing_for_pulls() {
        let mut rt = FakeBridge::new().with_tensor_addresses();
        init(&mut rt, 1 << 20, 3);
        let landing = engine_core::device_rows::landing().expect("a published landing");
        assert_eq!((landing.len, landing.device), (1 << 20, 3));
        assert_ne!(landing.base, 0);
        let calls = rt.alloc_calls();
        assert_eq!(calls.len(), 1);
        assert!(
            calls[0].uninitialized,
            "READs overwrite the landing; boot uploads no zeros"
        );
    }

    /// An embedding-leaf copy reads the view of the device its rows name,
    /// not the landing.
    #[test]
    fn vision_landing_copies_embedding_rows_from_the_device_view() {
        let mut rt = FakeBridge::new();
        let dst = TensorHandle::test_sentinel(1);
        publish_embedding_views(vec![
            TensorHandle::test_sentinel(2),
            TensorHandle::test_sentinel(3),
        ]);
        let rows =
            DeviceRows::in_region(64, 32, DeviceRegion::Embedding { device: 1 }, Arc::new(()));
        copy_rows(
            &mut rt,
            &dst,
            &[DeviceRowsCopy {
                dst_offset: 7,
                src_offset: 64,
                len: 32,
                rows,
            }],
        );
        assert_eq!(
            rt.copy_tensor_range_calls(),
            [CopyTensorRangeCall {
                dst_id: Some(1),
                dst_offset: 7,
                src_id: Some(3),
                src_offset: 64,
                byte_len: 32,
            }]
        );
    }
}
