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

    /// Run on a GPU box from the repo root, with the release libraries on
    /// `LD_LIBRARY_PATH` and the host-JIT pair set (troubleshooting.md). Any
    /// weightless MEF serves, with a weights directory holding one
    /// `.safetensors` file of any tensor:
    ///
    /// ```text
    /// MACH_TEST_MEF_PATH=bazel-bin/max/mach/tools/test-mefs/qwen3_5_vision_preprocess.mef \
    /// MACH_TEST_WEIGHTS_PATH=/path/to/dir-with-one-safetensors \
    /// cargo test --release -p engine-rt --lib -- --ignored \
    ///     vision_arena::tests::arena_rows_survive_page_reuse_on_the_gpu
    /// ```
    ///
    /// `MACH_TEST_DEVICE_COUNT=2` splits each page across two devices, so the
    /// writes and reads go between peers.
    #[test]
    #[ignore = "requires a CUDA device + a test MEF; run manually with MACH_TEST_MEF_PATH + MACH_TEST_WEIGHTS_PATH"]
    fn arena_rows_survive_page_reuse_on_the_gpu() {
        use engine_core::Dtype;
        const ROWS: usize = 200;
        engine_telemetry::init();
        let devices: usize = std::env::var("MACH_TEST_DEVICE_COUNT").map_or(1, |v| {
            v.parse().expect("MACH_TEST_DEVICE_COUNT is an integer")
        });
        let model = engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-6L")
            .expect("MiniMax-M3-6L is registered");
        let row = model.hidden_size * 2;
        let config = engine_core::Config {
            model_path: std::env::var("MACH_TEST_MEF_PATH").expect("MACH_TEST_MEF_PATH"),
            weights_path: std::env::var("MACH_TEST_WEIGHTS_PATH").expect("MACH_TEST_WEIGHTS_PATH"),
            device_ordinals: (0..devices).collect(),
            device_vision_cache: true,
            vision_mef_path: "vision.mef".to_owned(),
            max_seq_len: 8192,
            max_batch_size: 8,
            ..engine_core::Config::default()
        };
        let mut rt = crate::runtime_bridge::RuntimeBridge::new();
        rt.initialize(&config, &engine_core::ModelParams::default());
        let kv = engine_kv::UnifiedKvCache::new(&config, &model, 6 << 30, rt.gpu_sm_count())
            .expect("the arena plans with the embedding leaf");
        kv.allocate(&mut rt).expect("the arena allocates");
        let layout = kv.image_layout().expect("the embedding leaf is declared");
        let binding = kv.leaf_binding(layout.leaf);
        let views = |rt: &crate::runtime_bridge::RuntimeBridge| -> Vec<TensorHandle> {
            (0..devices)
                .map(|d| {
                    rt.create_view(kv.leaf_view(layout.leaf, d), &binding.shape, binding.dtype)
                })
                .collect()
        };
        crate::vision_landing::publish_embedding_views(views(&rt));
        let write_views = views(&rt);
        let destinations: Vec<_> = (0..devices)
            .map(|device| {
                rt.alloc_gpu_tensor_on(
                    "_arena_test_dst",
                    &[20, i64::try_from(model.hidden_size).unwrap()],
                    Dtype::Bfloat16,
                    device,
                )
            })
            .collect();
        // Little ids past the pinned huge pages; two page sets, so every third
        // image rewrites the pages the one before last held.
        let first = u32::try_from(binding.blocks / 4).expect("block ids fit u32");
        let per_image =
            u32::try_from(ROWS.div_ceil(layout.rows_per_device as usize * devices)).unwrap();
        for key in 0..6u32 {
            let base = first + (key % 2) * per_image;
            let pages: Vec<u32> = (base..base + per_image).collect();
            let bytes: Vec<u8> = (0..ROWS * row)
                .map(|i| u8::try_from((i + key as usize) % 251).unwrap())
                .collect();
            let source = rt.upload_to_gpu(
                "_arena_test_src",
                &bytes,
                &[
                    i64::try_from(ROWS).unwrap(),
                    i64::try_from(model.hidden_size).unwrap(),
                ],
                Dtype::Bfloat16,
            );
            write_rows(
                &mut rt,
                &layout,
                row,
                &pages,
                &source,
                0,
                ROWS,
                0,
                &write_views,
            );
            // The encoder's output is dropped right after its launch is
            // written, so the writes must not read it after the drop.
            drop(source);
            let copies = hold_copies(&layout, row, &pages, 120..140, 0, 0);
            for dst in &destinations {
                crate::vision_landing::copy_rows(&mut rt, dst, &copies);
                let host = rt.copy_tensor_to_host(dst);
                // SAFETY: `host` owns the synchronized 20-row readback.
                let actual = unsafe { std::slice::from_raw_parts(rt.tensor_data(&host), 20 * row) };
                assert_eq!(actual, &bytes[120 * row..140 * row], "image {key}");
            }
        }
    }
}
