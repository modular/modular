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
//! [`fill_batch_vision_in_arena`] over the fake bridge: images the scheduler
//! gave pages in the KV arena's embedding leaf. In-crate, so each test's
//! published views stay on its own thread.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::sync::{Arc, Mutex};

use engine_core::{
    Dtype, EmbeddingSource, ReadyBatch, RequestId, RequestImage, RuntimeBridge, SequenceInfo,
    TensorHandle, VisionBatchInputs, VisionEmbeddingCache,
    device_rows::DeviceRegion,
    kv_manager::{KvImageHold, KvImageLayout, LeafId},
    test_util::{CopyTensorRangeCall, FakeBridge, FakeTensorMeta},
};
use smallvec::smallvec;
use vision_preprocess::PreprocessedImage;

use crate::{
    vision_executor::{
        ArenaImages, EncodedMisses, Gemma4Encoder, VisionEncoder, fill_batch_vision_in_arena,
    },
    vision_landing::publish_embedding_views,
};

const HIDDEN: usize = 4;
const ROW: usize = HIDDEN * 2;
const RPD: u32 = 128;
const STRIDE: usize = RPD as usize * ROW;
/// The encoder output's tensor id in the fake bridge.
const OUTPUT: u32 = 999;
/// The embedding leaf's view on device 0.
const VIEW: u32 = 500;

/// 3 patches pooled to 2 soft tokens.
fn toy_image() -> PreprocessedImage {
    PreprocessedImage {
        patches: vec![0u8; 3 * 4 * 2],
        num_patches: 3,
        patch_dim: 4,
        pixel_position_ids: vec![0i32; 3 * 2],
        cu_seqlens: vec![0, 3],
        pool_gather_index: vec![0i32; 2 * 2],
        num_soft_tokens: 2,
        max_pool_patches: 2,
        max_seq_len: 3,
        merged_grid_w: 2,
        merged_grid_h: 1,
    }
}

/// The encoder output every launch returns, one row per entry of `rows`
/// filled with that entry.
fn install_output(bridge: &FakeBridge, rows: &[u8]) -> Vec<u8> {
    let bytes: Vec<u8> = rows.iter().flat_map(|&value| vec![value; ROW]).collect();
    bridge.set_map_lookup("output0", OUTPUT);
    bridge.set_tensor_meta(
        OUTPUT,
        FakeTensorMeta {
            dtype: Dtype::Bfloat16,
            num_elements: rows.len() * HIDDEN,
            data: bytes.clone(),
        },
    );
    bytes
}

fn gemma() -> (FakeBridge, Gemma4Encoder) {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let compiled = bridge.load_mef("/fake/vision.mef");
    let model = bridge.init_mef(&compiled);
    (bridge, Gemma4Encoder::new(compiled, model))
}

/// A three-row image at prompt positions 3 to 5 under `content_key`.
fn three_row_image(content_key: i64) -> RequestImage {
    let mut pixels = toy_image();
    pixels.num_soft_tokens = 3;
    pixels.merged_grid_w = 3;
    pixels.pool_gather_index = vec![0i32; 3 * 2];
    RequestImage {
        content_key,
        image_token_indices: smallvec![3, 4, 5],
        num_tokens: 3,
        source: EmbeddingSource::Patches(Arc::new(pixels)),
        grid: engine_core::request::MediaGrid::Image { h: 1, w: 3 },
        positions: None,
    }
}

/// A two-row image at prompt positions 3 and 4.
fn image(content_key: i64) -> RequestImage {
    RequestImage {
        content_key,
        image_token_indices: smallvec![3, 4],
        num_tokens: 2,
        source: EmbeddingSource::Patches(Arc::new(toy_image())),
        grid: engine_core::request::MediaGrid::Image { h: 1, w: 2 },
        positions: None,
    }
}

/// One prefilling sequence over prompt tokens `start..end`, its images each
/// with the hold of the same index.
fn sequence(
    id: u64,
    images: Vec<RequestImage>,
    holds: Vec<Option<KvImageHold>>,
    start: usize,
    end: usize,
) -> SequenceInfo {
    SequenceInfo {
        id: RequestId(id),
        is_prefilling: true,
        active_tokens: vec![0; end - start].into_iter().collect(),
        cached_token_count: start,
        images: images.into_iter().collect(),
        device_images: holds,
        ..SequenceInfo::default()
    }
}

/// A batch of `sequences`, its scatter rows counted from their windows.
fn batch(sequences: Vec<SequenceInfo>) -> ReadyBatch {
    let rows: u32 = sequences
        .iter()
        .map(|seq| {
            let window = seq.vision_window();
            seq.images
                .iter()
                .map(|image| image.active_rows(window.start, window.end).len() as u32)
                .sum::<u32>()
        })
        .sum();
    ReadyBatch {
        sequences: sequences.into_iter().collect(),
        vision: Some(VisionBatchInputs {
            rows,
            ..VisionBatchInputs::default()
        }),
        ..ReadyBatch::default()
    }
}

fn hold(pages: &[u32], ready: bool) -> KvImageHold {
    KvImageHold {
        pages: pages.iter().copied().collect(),
        ready,
    }
}

fn layout() -> KvImageLayout {
    KvImageLayout {
        leaf: LeafId(1),
        stride_bytes: STRIDE as u64,
        rows_per_device: RPD,
        devices: 1,
    }
}

/// Fills `batch` against one device's embedding-leaf view and returns the
/// `(request, key)` pairs the fill marked ready.
fn fill(
    bridge: &mut FakeBridge,
    encoder: &mut dyn VisionEncoder,
    host: &Mutex<VisionEmbeddingCache>,
    batch: &mut ReadyBatch,
) -> Vec<(RequestId, i64)> {
    publish_embedding_views(vec![TensorHandle::test_sentinel(VIEW)]);
    let views = [TensorHandle::test_sentinel(VIEW)];
    let mut marked = Vec::new();
    let mut ready = |id: RequestId, key: i64| marked.push((id, key));
    let mut arena = ArenaImages {
        layout: layout(),
        views: &views,
        ready: &mut ready,
    };
    fill_batch_vision_in_arena(bridge, encoder, host, Some(&mut arena), HIDDEN, batch);
    marked
}

/// `(region, src_offset, dst_offset, len)` of each device copy.
fn copies(batch: &ReadyBatch) -> Vec<(DeviceRegion, usize, usize, usize)> {
    batch
        .vision
        .as_ref()
        .unwrap()
        .device_rows
        .iter()
        .map(|c| (c.rows.region, c.src_offset, c.dst_offset, c.len))
        .collect()
}

const DEVICE0: DeviceRegion = DeviceRegion::Embedding { device: 0 };

#[test]
fn a_pending_hold_is_encoded_into_its_pages_with_no_readback() {
    let (mut bridge, mut encoder) = gemma();
    install_output(&bridge, &[17, 18]);
    let host = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut b = batch(vec![sequence(
        1,
        vec![image(77)],
        vec![Some(hold(&[3], false))],
        0,
        5,
    )]);
    let marked = fill(&mut bridge, &mut encoder, &host, &mut b);

    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    assert_eq!(bridge.copy_tensor_to_host_calls(), 0);
    assert_eq!(
        bridge.copy_tensor_range_calls(),
        [CopyTensorRangeCall {
            dst_id: Some(VIEW),
            dst_offset: 3 * STRIDE,
            src_id: Some(OUTPUT),
            src_offset: 0,
            byte_len: 2 * ROW,
        }],
        "the launch is written into the image's page"
    );
    assert_eq!(marked, [(RequestId(1), 77)]);
    assert_eq!(copies(&b), [(DEVICE0, 3 * STRIDE, 0, 2 * ROW)]);
    assert!(
        host.lock().unwrap().is_empty(),
        "nothing enters the host cache"
    );
}

#[test]
fn a_ready_hold_encodes_nothing_and_copies_only_the_chunks_rows() {
    let (mut bridge, mut encoder) = gemma();
    let host = Mutex::new(VisionEmbeddingCache::new(1024));
    // A chunk that holds only the image's second row.
    let mut b = batch(vec![sequence(
        1,
        vec![image(77)],
        vec![Some(hold(&[3], true))],
        4,
        5,
    )]);
    let marked = fill(&mut bridge, &mut encoder, &host, &mut b);

    assert_eq!(bridge.execute_model_with_calls().len(), 0);
    assert!(marked.is_empty());
    assert_eq!(copies(&b), [(DEVICE0, 3 * STRIDE + ROW, 0, ROW)]);
}

#[test]
fn two_requests_sharing_a_pending_image_encode_it_once() {
    let (mut bridge, mut encoder) = gemma();
    install_output(&bridge, &[23, 24]);
    let host = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut b = batch(vec![
        sequence(1, vec![image(77)], vec![Some(hold(&[3], false))], 0, 5),
        sequence(2, vec![image(77)], vec![Some(hold(&[3], false))], 0, 5),
    ]);
    let marked = fill(&mut bridge, &mut encoder, &host, &mut b);

    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    assert_eq!(bridge.copy_tensor_range_calls().len(), 1, "one write");
    assert_eq!(marked, [(RequestId(1), 77)]);
    assert_eq!(
        copies(&b),
        [
            (DEVICE0, 3 * STRIDE, 0, 2 * ROW),
            (DEVICE0, 3 * STRIDE, 2 * ROW, 2 * ROW)
        ]
    );
}

/// Two data-parallel replicas that miss one image in the same step each got
/// their own pages from their own pool. One encode is written into both
/// replicas' pages, and each replica's entry is marked ready.
#[test]
fn replicas_that_miss_one_image_each_get_its_rows() {
    const VIEW1: u32 = 501;
    let (mut bridge, mut encoder) = gemma();
    install_output(&bridge, &[31, 32]);
    let host = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut b = batch(vec![
        sequence(1, vec![image(77)], vec![Some(hold(&[3], false))], 0, 5),
        sequence(2, vec![image(77)], vec![Some(hold(&[5], false))], 0, 5),
    ]);
    b.data_parallel_splits = smallvec![0, 1, 2];
    let views = [
        TensorHandle::test_sentinel(VIEW),
        TensorHandle::test_sentinel(VIEW1),
    ];
    publish_embedding_views(vec![
        TensorHandle::test_sentinel(VIEW),
        TensorHandle::test_sentinel(VIEW1),
    ]);
    let mut marked = Vec::new();
    let mut ready = |id: RequestId, key: i64| marked.push((id, key));
    let mut arena = ArenaImages {
        layout: layout(),
        views: &views,
        ready: &mut ready,
    };
    fill_batch_vision_in_arena(
        &mut bridge,
        &mut encoder,
        &host,
        Some(&mut arena),
        HIDDEN,
        &mut b,
    );

    assert_eq!(bridge.execute_model_with_calls().len(), 1, "one encode");
    let write = |dst_id, page: usize| CopyTensorRangeCall {
        dst_id: Some(dst_id),
        dst_offset: page * STRIDE,
        src_id: Some(OUTPUT),
        src_offset: 0,
        byte_len: 2 * ROW,
    };
    assert_eq!(
        bridge.copy_tensor_range_calls(),
        [write(VIEW, 3), write(VIEW1, 5)],
        "the launch is written into each replica's pages"
    );
    assert_eq!(marked, [(RequestId(1), 77), (RequestId(2), 77)]);
    assert_eq!(
        copies(&b),
        [
            (DEVICE0, 3 * STRIDE, 0, 2 * ROW),
            (
                DeviceRegion::Embedding { device: 1 },
                5 * STRIDE,
                2 * ROW,
                2 * ROW
            ),
        ]
    );
}

/// Two replicas can index one key with different rows. Each such miss is
/// encoded on its own and written only into pages sized for it.
#[test]
fn replicas_with_one_key_of_other_rows_each_get_their_own_encode() {
    const VIEW1: u32 = 501;
    let (mut bridge, mut encoder) = gemma();
    install_output(&bridge, &[41, 42, 43, 44, 45]);
    let host = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut b = batch(vec![
        sequence(1, vec![image(77)], vec![Some(hold(&[3], false))], 0, 5),
        sequence(
            2,
            vec![three_row_image(77)],
            vec![Some(hold(&[5], false))],
            0,
            6,
        ),
    ]);
    b.data_parallel_splits = smallvec![0, 1, 2];
    let views = [
        TensorHandle::test_sentinel(VIEW),
        TensorHandle::test_sentinel(VIEW1),
    ];
    publish_embedding_views(vec![
        TensorHandle::test_sentinel(VIEW),
        TensorHandle::test_sentinel(VIEW1),
    ]);
    let mut marked = Vec::new();
    let mut ready = |id: RequestId, key: i64| marked.push((id, key));
    let mut arena = ArenaImages {
        layout: layout(),
        views: &views,
        ready: &mut ready,
    };
    fill_batch_vision_in_arena(
        &mut bridge,
        &mut encoder,
        &host,
        Some(&mut arena),
        HIDDEN,
        &mut b,
    );

    let writes: Vec<(Option<u32>, usize, usize, usize)> = bridge
        .copy_tensor_range_calls()
        .iter()
        .map(|c| (c.dst_id, c.dst_offset, c.src_offset, c.byte_len))
        .collect();
    assert_eq!(
        writes,
        [
            (Some(VIEW), 3 * STRIDE, 0, 2 * ROW),
            (Some(VIEW1), 5 * STRIDE, 2 * ROW, 3 * ROW),
        ],
        "each miss's own rows, each into its own replica's pages"
    );
    assert_eq!(marked, [(RequestId(1), 77), (RequestId(2), 77)]);
}

/// The plain-overlap chain's image fill goes through the arena too, so an
/// image prefill launched with `--overlap` and no spec writes its pending
/// hold rather than leaving the pages the scheduler gave it unwritten.
#[test]
fn the_overlap_chain_writes_a_pending_hold_into_its_pages() {
    let (mut bridge, mut encoder) = gemma();
    install_output(&bridge, &[17, 18]);
    let host = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut b = batch(vec![sequence(
        1,
        vec![image(77)],
        vec![Some(hold(&[3], false))],
        0,
        5,
    )]);
    publish_embedding_views(vec![TensorHandle::test_sentinel(VIEW)]);
    let views = [TensorHandle::test_sentinel(VIEW)];
    let mut marked = Vec::new();
    let mut ready = |id: RequestId, key: i64| marked.push((id, key));
    crate::step_chain::Images {
        encoder: &mut encoder,
        cache: &host,
        hidden: HIDDEN,
        arena: Some(ArenaImages {
            layout: layout(),
            views: &views,
            ready: &mut ready,
        }),
    }
    .fill(&mut bridge, &mut b);

    assert_eq!(bridge.copy_tensor_to_host_calls(), 0, "no readback");
    assert_eq!(marked, [(RequestId(1), 77)]);
    assert_eq!(copies(&b), [(DEVICE0, 3 * STRIDE, 0, 2 * ROW)]);
}

#[test]
fn a_held_image_and_a_host_hit_assemble_in_batch_order() {
    let (mut bridge, mut encoder) = gemma();
    let host = Mutex::new(VisionEmbeddingCache::new(1024));
    let cached: Arc<[u8]> = Arc::from(vec![9u8; 2 * ROW]);
    host.lock().unwrap().insert(88, Arc::clone(&cached), 2);
    let mut second = image(88);
    second.image_token_indices = smallvec![5, 6];
    let mut b = batch(vec![sequence(
        1,
        vec![image(77), second],
        vec![Some(hold(&[3], true)), None],
        0,
        7,
    )]);
    fill(&mut bridge, &mut encoder, &host, &mut b);

    assert_eq!(bridge.execute_model_with_calls().len(), 0);
    assert_eq!(copies(&b), [(DEVICE0, 3 * STRIDE, 0, 2 * ROW)]);
    let embeddings = &b.vision.as_ref().unwrap().embeddings;
    assert_eq!(&embeddings[2 * ROW..], &cached[..], "the host hit follows");
}

#[test]
#[should_panic(expected = "vision encoder returned 12 elements for 2 rows of 4 bf16")]
fn a_launch_of_the_wrong_shape_panics_before_it_is_written() {
    let (mut bridge, mut encoder) = gemma();
    // Three rows for a two-row image.
    install_output(&bridge, &[1, 2, 3]);
    let host = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut b = batch(vec![sequence(
        1,
        vec![image(5)],
        vec![Some(hold(&[3], false))],
        0,
        5,
    )]);
    fill(&mut bridge, &mut encoder, &host, &mut b);
}

#[test]
fn an_encoder_that_only_reads_back_takes_the_host_path() {
    struct HostOnly;
    impl VisionEncoder for HostOnly {
        fn encode_misses(
            &mut self,
            _rt: &mut dyn RuntimeBridge,
            _batch_id: u64,
            sources: &[&EmbeddingSource],
        ) -> EncodedMisses {
            EncodedMisses {
                per_image: sources.iter().map(|_| vec![7; 2 * ROW].into()).collect(),
                device_output: None,
            }
        }
    }
    let mut bridge = FakeBridge::new();
    let host = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut b = batch(vec![sequence(
        1,
        vec![image(4)],
        vec![Some(hold(&[3], false))],
        0,
        5,
    )]);
    let marked = fill(&mut bridge, &mut HostOnly, &host, &mut b);

    assert!(marked.is_empty(), "nothing was written to the pages");
    assert!(copies(&b).is_empty());
    assert_eq!(b.vision.as_ref().unwrap().embeddings, vec![7; 2 * ROW]);
    assert!(host.lock().unwrap().lookup(4).is_some());
}

#[test]
fn a_hold_on_rows_that_came_with_the_request_is_ignored() {
    let (mut bridge, mut encoder) = gemma();
    let host = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut pulled = image(6);
    pulled.source = EmbeddingSource::HostBytes(Arc::from(vec![5u8; 2 * ROW]));
    let mut b = batch(vec![sequence(
        1,
        vec![pulled],
        vec![Some(hold(&[3], false))],
        0,
        5,
    )]);
    let marked = fill(&mut bridge, &mut encoder, &host, &mut b);

    assert_eq!(bridge.execute_model_with_calls().len(), 0);
    assert!(marked.is_empty());
    assert!(copies(&b).is_empty());
    assert_eq!(b.vision.as_ref().unwrap().host_rows.len(), 1);
}
