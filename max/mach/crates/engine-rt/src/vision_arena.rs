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

//! Image rows to and from the KV arena's embedding leaf.
//!
//! The leaf is no graph input, so the executor moves its rows itself:
//! [`write_rows`] fills the pages a hold claimed from the rows an encode or a
//! pull produced, and [`hold_copies`] places a hold's rows in a batch's image
//! embeddings for [`crate::vision_landing::copy_rows`] to copy. A page's rows
//! are sharded across the replica's devices, so both split the rows into runs
//! that stay on one device and page, one copy per run.

use std::{ops::Range, sync::Arc};

use engine_core::{
    RuntimeBridge, TensorHandle,
    device_rows::{DeviceRegion, DeviceRows, DeviceRowsCopy},
    kv_manager::KvImageLayout,
};

/// One maximal run of image rows that stay on one device and page.
#[derive(Clone, Copy, Debug)]
struct Run {
    /// First image row of the run.
    start: usize,
    /// One past the run's last image row.
    end: usize,
    /// The device, in registration order, whose view holds the run.
    device: usize,
    /// Byte offset of `start` in the device's view.
    offset: usize,
}

/// Splits `rows` of an image into the runs that stay on one device and page,
/// in row order. A run ends where the next device's shard of the page begins,
/// which is also where the next page begins: one page spans one shard per
/// device.
fn runs<'a>(
    layout: &KvImageLayout,
    row_bytes: usize,
    pages: &'a [u32],
    rows: Range<usize>,
    device_base: usize,
) -> impl Iterator<Item = Run> + 'a {
    let rpd = layout.rows_per_device as usize;
    let devices = layout.devices as usize;
    assert!(
        rpd > 0 && devices > 0,
        "the embedding leaf's layout has no rows per device"
    );
    let stride = usize::try_from(layout.stride_bytes).expect("stride bytes fit the address space");
    let mut start = rows.start;
    std::iter::from_fn(move || {
        if start >= rows.end {
            return None;
        }
        let end = ((start / rpd + 1) * rpd).min(rows.end);
        let page = pages[start / (rpd * devices)];
        let run = Run {
            start,
            end,
            device: device_base + (start / rpd) % devices,
            offset: page as usize * stride + (start % rpd) * row_bytes,
        };
        start = end;
        Some(run)
    })
}

/// The copies that place image rows `rows` of the hold `pages` pins at row
/// `dst_row` of a batch's image embeddings, one per run, in row order.
///
/// Each copy's rows carry a no-op keep: the request's hold on the pages keeps
/// them until its commit, which follows the batch's retire.
pub fn hold_copies(
    layout: &KvImageLayout,
    row_bytes: usize,
    pages: &[u32],
    rows: Range<usize>,
    dst_row: usize,
    device_base: usize,
) -> Vec<DeviceRowsCopy> {
    runs(layout, row_bytes, pages, rows.clone(), device_base)
        .map(|run| {
            let len = (run.end - run.start) * row_bytes;
            DeviceRowsCopy {
                dst_offset: (dst_row + run.start - rows.start) * row_bytes,
                src_offset: run.offset,
                len,
                rows: DeviceRows::in_region(
                    run.offset,
                    len,
                    DeviceRegion::Embedding { device: run.device },
                    Arc::new(()),
                ),
            }
        })
        .collect()
}

/// Copies `rows` rows of `src` from row `src_row` into the image's pages, one
/// `copy_tensor_range` per run. `views` is the leaf's view per device, in
/// registration order, so the run's device indexes it directly.
#[allow(clippy::too_many_arguments)]
pub fn write_rows(
    rt: &mut dyn RuntimeBridge,
    layout: &KvImageLayout,
    row_bytes: usize,
    pages: &[u32],
    src: &TensorHandle,
    src_row: usize,
    rows: usize,
    device_base: usize,
    views: &[TensorHandle],
) {
    for run in runs(layout, row_bytes, pages, 0..rows, device_base) {
        rt.copy_tensor_range(
            &views[run.device],
            run.offset,
            src,
            (src_row + run.start) * row_bytes,
            (run.end - run.start) * row_bytes,
        );
    }
}

#[cfg(test)]
mod tests {
    use engine_core::{
        TensorHandle, device_rows::DeviceRegion, kv_manager::LeafId, test_util::FakeBridge,
    };

    use super::*;

    const ROW_BYTES: usize = 8;

    fn layout(rows_per_device: u32, devices: u32) -> KvImageLayout {
        KvImageLayout {
            leaf: LeafId(0),
            stride_bytes: u64::from(rows_per_device) * (ROW_BYTES as u64),
            rows_per_device,
            devices,
        }
    }

    /// `(dst_offset, src_offset, len, region)` of a copy, since its rows'
    /// keep is a fresh no-op each time.
    fn placed(copy: &DeviceRowsCopy) -> (usize, usize, usize, DeviceRegion) {
        (copy.dst_offset, copy.src_offset, copy.len, copy.rows.region)
    }

    #[test]
    fn vision_arena_hold_copies_walk_pages_in_order() {
        let l = layout(128, 1);
        let stride = 128 * ROW_BYTES;
        let copies = hold_copies(&l, ROW_BYTES, &[10, 11, 12], 0..300, 0, 0);
        assert_eq!(
            copies.iter().map(placed).collect::<Vec<_>>(),
            [
                (
                    0,
                    10 * stride,
                    128 * ROW_BYTES,
                    DeviceRegion::Embedding { device: 0 }
                ),
                (
                    128 * ROW_BYTES,
                    11 * stride,
                    128 * ROW_BYTES,
                    DeviceRegion::Embedding { device: 0 }
                ),
                (
                    256 * ROW_BYTES,
                    12 * stride,
                    44 * ROW_BYTES,
                    DeviceRegion::Embedding { device: 0 }
                ),
            ]
        );
    }

    #[test]
    fn vision_arena_hold_copies_alternate_devices() {
        let l = layout(64, 2);
        let stride = 64 * ROW_BYTES;
        let copies = hold_copies(&l, ROW_BYTES, &[5, 6], 0..256, 0, 0);
        assert_eq!(
            copies.iter().map(|c| c.rows.region).collect::<Vec<_>>(),
            [
                DeviceRegion::Embedding { device: 0 },
                DeviceRegion::Embedding { device: 1 },
                DeviceRegion::Embedding { device: 0 },
                DeviceRegion::Embedding { device: 1 },
            ]
        );
        assert_eq!(
            copies.iter().map(placed).collect::<Vec<_>>(),
            [
                (
                    0,
                    5 * stride,
                    64 * ROW_BYTES,
                    DeviceRegion::Embedding { device: 0 }
                ),
                (
                    64 * ROW_BYTES,
                    5 * stride,
                    64 * ROW_BYTES,
                    DeviceRegion::Embedding { device: 1 }
                ),
                (
                    128 * ROW_BYTES,
                    6 * stride,
                    64 * ROW_BYTES,
                    DeviceRegion::Embedding { device: 0 }
                ),
                (
                    192 * ROW_BYTES,
                    6 * stride,
                    64 * ROW_BYTES,
                    DeviceRegion::Embedding { device: 1 }
                ),
            ]
        );
    }

    #[test]
    fn vision_arena_hold_copies_split_a_range_at_a_run_boundary() {
        let l = layout(128, 1);
        let stride = 128 * ROW_BYTES;
        // Row 100 sits on page 3, row 128 on page 4; the range crosses the
        // boundary, and `device_base` shows up in the region as the global
        // device index.
        let copies = hold_copies(&l, ROW_BYTES, &[3, 4], 100..200, 5, 4);
        assert_eq!(
            copies.iter().map(placed).collect::<Vec<_>>(),
            [
                (
                    5 * ROW_BYTES,
                    3 * stride + 100 * ROW_BYTES,
                    28 * ROW_BYTES,
                    DeviceRegion::Embedding { device: 4 }
                ),
                (
                    33 * ROW_BYTES,
                    4 * stride,
                    72 * ROW_BYTES,
                    DeviceRegion::Embedding { device: 4 }
                ),
            ]
        );
    }

    #[test]
    fn vision_arena_write_rows_copies_one_per_run() {
        let mut rt = FakeBridge::new();
        let l = layout(64, 2);
        let stride = 64 * ROW_BYTES;
        // Device 1 is this replica's first, so its rows come from `views[1]`
        // onward and `views[0]`, another replica's, is never a destination.
        let views = [
            TensorHandle::test_sentinel(99),
            TensorHandle::test_sentinel(100),
            TensorHandle::test_sentinel(101),
        ];
        let src = TensorHandle::test_sentinel(200);
        write_rows(&mut rt, &l, ROW_BYTES, &[5, 6], &src, 3, 256, 1, &views);
        let calls = rt.copy_tensor_range_calls();
        assert_eq!(
            calls,
            [
                engine_core::test_util::CopyTensorRangeCall {
                    dst_id: Some(100),
                    dst_offset: 5 * stride,
                    src_id: Some(200),
                    src_offset: 3 * ROW_BYTES,
                    byte_len: 64 * ROW_BYTES,
                },
                engine_core::test_util::CopyTensorRangeCall {
                    dst_id: Some(101),
                    dst_offset: 5 * stride,
                    src_id: Some(200),
                    src_offset: 67 * ROW_BYTES,
                    byte_len: 64 * ROW_BYTES,
                },
                engine_core::test_util::CopyTensorRangeCall {
                    dst_id: Some(100),
                    dst_offset: 6 * stride,
                    src_id: Some(200),
                    src_offset: 131 * ROW_BYTES,
                    byte_len: 64 * ROW_BYTES,
                },
                engine_core::test_util::CopyTensorRangeCall {
                    dst_id: Some(101),
                    dst_offset: 6 * stride,
                    src_id: Some(200),
                    src_offset: 195 * ROW_BYTES,
                    byte_len: 64 * ROW_BYTES,
                },
            ]
        );
    }
}
