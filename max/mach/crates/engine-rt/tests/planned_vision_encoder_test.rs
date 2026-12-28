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
//! [`PlannedVisionEncoder`] / [`fill_batch_vision`] coverage over the shared
//! [`FakeBridge`] (no GPU).
//!
//! Asserts that the encoder, bound from the plan of each model's vision tree as
//! MAX exports it (Gemma 4, Qwen3.5, MiniMax-M3), wires every input in graph
//! order with the expected shapes and dtypes, that encoding executes the vision
//! model handle and D2H-copies `output0`, and that the shared batch assembly
//! serves cache hits without encoding, encodes-and-inserts misses, and
//! concatenates rows in the scheduler's scatter-index order.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::sync::{Arc, Mutex};

use engine_core::{
    Dtype, EmbeddingSource, ReadyBatch, RequestId, RequestImage, RuntimeBridge, SequenceInfo,
    VisionBatchInputs, VisionEmbeddingCache,
    test_util::{FakeBridge, FakeTensorMeta},
    vision_plan::{HostTensor, VisionInputs, test_plans},
};
use engine_rt::{PlannedVisionEncoder, VisionEncoder, fill_batch_vision};
use smallvec::smallvec;
use vision_preprocess::minimax::PATCH_DIM;

/// Language hidden size used by the assembly tests (tiny on purpose).
const HIDDEN: usize = 4;

/// Gemma 4's patch width, `3 * 16 * 16`.
const GEMMA_PATCH_DIM: usize = 768;

/// Toy image: 3 patches, pooled to 2 soft tokens with up to 2 patches per
/// pooling bin.
fn toy_image() -> VisionInputs {
    test_plans::gemma4_item(3, &[0; 2 * 2], 2, 2)
}

/// Sentinel id + bf16 byte payload for the fake vision output.
fn install_output_tokens(bridge: &FakeBridge, fill: u8, tokens: usize) -> Vec<u8> {
    let bytes = vec![fill; tokens * HIDDEN * Dtype::Bfloat16.size_bytes()];
    bridge.set_map_lookup("output0", 999);
    bridge.set_tensor_meta(
        999,
        FakeTensorMeta {
            dtype: Dtype::Bfloat16,
            num_elements: tokens * HIDDEN,
            data: bytes.clone(),
        },
    );
    bridge.write_device_bytes_id(999, 0, &bytes);
    bytes
}

/// Sentinel id + bf16 byte payload for the fake vision output: 2 soft tokens
/// x HIDDEN, every byte `fill`.
fn install_output(bridge: &FakeBridge, fill: u8) -> Vec<u8> {
    install_output_tokens(bridge, fill, 2)
}

/// Build the encoder of `model`'s vision graph with sentinel handles produced
/// through the fake bridge's `load_mef` / `init_mef`.
fn encoder_for(model: &str) -> (FakeBridge, PlannedVisionEncoder) {
    encoder_on(FakeBridge::new().with_execute_recording(), model)
}

/// [`encoder_for`] on a bridge the test configured.
fn encoder_on(mut bridge: FakeBridge, model: &str) -> (FakeBridge, PlannedVisionEncoder) {
    let compiled = bridge.load_mef("/fake/vision.mef");
    let handle = bridge.init_mef(&compiled);
    let plan = Arc::new(test_plans::plan(model, HIDDEN));
    let encoder = PlannedVisionEncoder::new(&mut bridge, compiled, handle, plan);
    (bridge, encoder)
}

/// The tensor wired into `model`'s input at `path`.
fn wired_id(bridge: &FakeBridge, model: &str, path: &str) -> u32 {
    let plan = test_plans::plan(model, HIDDEN);
    let slot = plan.inputs.iter().position(|s| s.path == path).unwrap();
    let wire = bridge
        .wire_slot_calls()
        .into_iter()
        .rev()
        .find(|w| w.slot_idx == slot);
    wire.and_then(|w| w.tensor_id).unwrap()
}

/// The shape and dtype of the staged view wired into `model`'s input at `path`.
fn wired(bridge: &FakeBridge, model: &str, path: &str) -> (Vec<i64>, Dtype) {
    let id = wired_id(bridge, model, path);
    let view = bridge
        .create_view_at_calls()
        .into_iter()
        .find(|v| v.view_id == id)
        .unwrap();
    (view.new_shape, view.dtype)
}

/// The Gemma 4 encoder.
fn setup() -> (FakeBridge, PlannedVisionEncoder) {
    encoder_for("gemma4")
}

/// Encodes `images` as one batch's misses.
fn encode(
    encoder: &mut PlannedVisionEncoder,
    bridge: &mut FakeBridge,
    batch_id: u64,
    images: Vec<VisionInputs>,
) -> Vec<Arc<[u8]>> {
    let sources: Vec<EmbeddingSource> = images
        .into_iter()
        .map(|image| EmbeddingSource::Inputs(Arc::new(image)))
        .collect();
    let refs: Vec<&EmbeddingSource> = sources.iter().collect();
    encoder.encode_misses(bridge, batch_id, &refs).per_image
}

/// One-image [`RequestImage`] over `toy_image()`'s 2 soft tokens.
fn request_image(content_key: i64, source: EmbeddingSource) -> RequestImage {
    RequestImage {
        content_key,
        image_token_indices: smallvec![3, 4],
        num_tokens: 2,
        source,
        grid: engine_core::request::MediaGrid::Image { h: 1, w: 2 },
        positions: None,
    }
}

fn patches_source() -> EmbeddingSource {
    EmbeddingSource::Inputs(Arc::new(toy_image()))
}

/// A one-row prefill batch whose sequence carries `images`, with the
/// scheduler-shaped `vision` stub (indices set, embeddings/hidden left for
/// the executor).
fn vision_batch(images: Vec<RequestImage>) -> ReadyBatch {
    let end = images
        .iter()
        .flat_map(|image| image.image_token_indices.iter())
        .map(|&position| usize::try_from(position).unwrap() + 1)
        .max()
        .unwrap_or(0);
    vision_window(images, 0, end)
}

fn vision_window(images: Vec<RequestImage>, start: usize, end: usize) -> ReadyBatch {
    let indices = images
        .iter()
        .flat_map(|image| {
            image.image_token_indices[image.active_rows(start, end)]
                .iter()
                .map(move |&position| position - start as i32)
        })
        .collect::<smallvec::SmallVec<[i32; 64]>>();
    let mut batch = ReadyBatch::default();
    batch.sequences.push(SequenceInfo {
        id: RequestId(1),
        is_prefilling: true,
        active_tokens: vec![0; end - start].into_iter().collect(),
        cached_token_count: start,
        images: images.into_iter().collect(),
        ..SequenceInfo::default()
    });
    batch.vision = Some(VisionBatchInputs {
        embeddings: Vec::new(),
        rows: indices.len() as u32,
        hidden: 0,
        image_token_indices: indices,
        device_embeddings: None,
        cache_lease: None,
        device_rows: Vec::new(),
        host_rows: Vec::new(),
    });
    batch
}

fn install_distinct_output(bridge: &FakeBridge, rows: &[u8]) -> Vec<u8> {
    let bytes: Vec<u8> = rows
        .iter()
        .flat_map(|&value| vec![value; HIDDEN * Dtype::Bfloat16.size_bytes()])
        .collect();
    bridge.set_map_lookup("output0", 999);
    bridge.set_tensor_meta(
        999,
        FakeTensorMeta {
            dtype: Dtype::Bfloat16,
            num_elements: rows.len() * HIDDEN,
            data: bytes.clone(),
        },
    );
    bridge.write_device_bytes_id(999, 0, &bytes);
    bytes
}

/// The rows the decoder reads: the host rows staged, then the device rows
/// copied over them, as the input map does.
fn staged(bridge: &mut FakeBridge, vision: &VisionBatchInputs) -> Vec<u8> {
    let rows = i64::from(vision.rows);
    let dst = bridge.alloc_gpu_tensor("staged", &[rows, HIDDEN as i64], Dtype::Bfloat16);
    let id = bridge.alloc_calls().last().unwrap().id;
    bridge.write_device_bytes_id(id, 0, &vision.host_embeddings());
    engine_rt::vision_landing::copy_rows(bridge, &dst, &vision.device_rows);
    bridge.device_bytes(&dst)
}

#[test]
fn encode_wires_five_vision_inputs_in_graph_order_with_shapes_and_dtypes() {
    let (mut bridge, mut exec) = setup();
    install_output(&bridge, 0xAB);

    let _bytes = encode(&mut exec, &mut bridge, 7, vec![toy_image()]);

    // The vision map is sized for exactly the five graph inputs.
    let map_calls = bridge.create_input_map_calls();
    assert_eq!(map_calls.len(), 1);
    assert_eq!(map_calls[0].num_slots, 5);

    // Four device tensors staged with the reference shapes + dtypes.
    let by_name = |n: &str| wired(&bridge, "gemma4", n);
    assert_eq!(
        by_name("patches.patches_flat.0"),
        (vec![3, GEMMA_PATCH_DIM as i64], Dtype::Bfloat16)
    );
    assert_eq!(
        by_name("patches.pixel_position_ids.0"),
        (vec![3, 2], Dtype::Int32)
    );
    assert_eq!(by_name("segments.cu_seqlens.0"), (vec![2], Dtype::Uint32));
    assert_eq!(
        by_name("pooling.pool_gather_index.0"),
        (vec![2, 2], Dtype::Int32),
        "[num_soft_tokens, max_pool_patches]"
    );

    // The four device slots wired in graph order 0..=3.
    let device_slots: Vec<usize> = bridge
        .wire_slot_calls()
        .iter()
        .map(|w| w.slot_idx)
        .collect();
    assert_eq!(device_slots, vec![0, 1, 2, 3]);

    // max_seq_len (slot 4) wired as a rank-0 u32 CPU scalar.
    let scalar = bridge
        .wire_scalar_slot_calls()
        .into_iter()
        .find(|c| c.slot_idx == 4)
        .expect("max_seq_len wired into slot 4");
    assert_eq!(scalar.shape, Vec::<i64>::new(), "max_seq_len is rank-0");
    assert_eq!(scalar.dtype, Dtype::Uint32);
}

#[test]
fn a_launch_stages_its_inputs_through_pinned_pads_without_a_pageable_upload() {
    // A pageable host-to-device copy blocks the host.
    let (mut bridge, mut exec) = encoder_on(
        FakeBridge::new().with_execute_recording().with_host_pads(),
        "gemma4",
    );
    install_output(&bridge, 0x5A);
    let mut image = toy_image();
    image.tensors.insert(
        "pixel_position_ids".to_owned(),
        HostTensor::new(vec![3, 2], &[1i32, 2, 3, 4, 5, 6]),
    );

    let _ = encode(&mut exec, &mut bridge, 7, vec![image]);

    assert!(
        bridge.upload_to_gpu_on_calls().is_empty(),
        "a launch must not upload its inputs from pageable memory"
    );
    let copies = bridge.range_copy_calls();
    assert!(!copies.is_empty() && copies.iter().all(|c| c.from_pad));
    let view = wired_id(&bridge, "gemma4", "patches.pixel_position_ids.0");
    let want: Vec<u8> = [1i32, 2, 3, 4, 5, 6]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        bridge.device_bytes_id(view),
        want,
        "the wired view holds the input"
    );
}

#[test]
fn encode_executes_the_vision_model_and_returns_output0_host_bytes() {
    let (mut bridge, mut exec) = setup();
    let expected = install_output(&bridge, 0x5A);

    let bytes = encode(&mut exec, &mut bridge, 42, vec![toy_image()]).remove(0);

    assert_eq!(
        bytes.as_ref(),
        expected.as_slice(),
        "encode must return the D2H'd output0 bytes"
    );
    let executes = bridge.execute_model_with_calls();
    assert_eq!(executes.len(), 1, "exactly one vision forward");
    assert_eq!(executes[0].batch_id, 42);
    assert_eq!(bridge.copy_tensor_to_host_calls(), 1);
    assert_eq!(bridge.get_tensor_from_map_probes(), vec!["output0"]);
}

#[test]
fn encode_batch_packs_two_images_into_one_vision_forward() {
    let (mut bridge, mut exec) = setup();
    let expected = install_output_tokens(&bridge, 0x5A, 4);
    let image_a = toy_image();
    let image_b = toy_image();

    let chunks = encode(&mut exec, &mut bridge, 7, vec![image_a, image_b]);

    assert_eq!(chunks.len(), 2);
    let row_bytes = 2 * HIDDEN * Dtype::Bfloat16.size_bytes();
    assert_eq!(chunks[0].as_ref(), &expected[..row_bytes]);
    assert_eq!(chunks[1].as_ref(), &expected[row_bytes..]);
    assert_eq!(bridge.execute_model_with_calls().len(), 1);

    let by_name = |n: &str| wired(&bridge, "gemma4", n).0;
    assert_eq!(
        by_name("patches.patches_flat.0"),
        vec![6, GEMMA_PATCH_DIM as i64]
    );
    assert_eq!(by_name("patches.pixel_position_ids.0"), vec![6, 2]);
    assert_eq!(by_name("segments.cu_seqlens.0"), vec![3]);
    assert_eq!(by_name("pooling.pool_gather_index.0"), vec![4, 2]);
}

#[test]
fn encode_records_the_vision_encode_phase() {
    // The recorder is process-global and other tests in this binary also
    // encode concurrently, so assert monotonic growth rather than an exact
    // count.
    // mach-test-layout: allow-process-state other tests can only add to the
    // count this test checks grows.
    let count = || {
        engine_core::phase::snapshot()
            .iter()
            .find(|a| a.phase == engine_core::phase::Phase::ExecVisionEncode)
            .map_or(0, |a| a.count)
    };
    let (mut bridge, mut exec) = setup();
    install_output(&bridge, 0x5A);

    let before = count();
    let _ = encode(&mut exec, &mut bridge, 42, vec![toy_image()]);
    assert!(
        count() > before,
        "encode must record exec.vision_encode, or the encoder's share of the \
         vision TTFT add-on stays an unaccounted residual"
    );
}

#[test]
#[should_panic(expected = "unpackable vision item")]
fn encode_rejects_an_item_in_another_form_than_the_graph_takes() {
    // A preprocess/plan disagreement must fail the loud pack check, never
    // launch the graph on misread bytes.
    let (mut bridge, mut exec) = setup();
    install_output(&bridge, 0xAB);
    let mut image = toy_image();
    image.tensors.insert(
        "cu_seqlens".to_owned(),
        HostTensor::new(vec![3], &[0u32, 1, 2]),
    );
    let _ = encode(&mut exec, &mut bridge, 7, vec![image]);
}

#[test]
fn fill_batch_vision_is_a_noop_for_a_text_only_batch() {
    let (mut bridge, mut exec) = setup();
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = ReadyBatch::default();

    fill_batch_vision(&mut bridge, &mut exec, &cache, None, HIDDEN, &mut batch);

    assert!(batch.vision.is_none(), "text batch stays vision-free");
    assert!(bridge.execute_model_with_calls().is_empty());
}

#[test]
fn fill_batch_vision_encodes_a_miss_and_inserts_it_into_the_cache() {
    let (mut bridge, mut exec) = setup();
    let expected = install_output(&bridge, 0x5A);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![request_image(77, patches_source())]);

    fill_batch_vision(&mut bridge, &mut exec, &cache, None, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().expect("vision preserved");
    assert_eq!(staged(&mut bridge, vision), expected);
    assert_eq!(vision.hidden as usize, HIDDEN);
    assert!(
        vision.device_embeddings.is_some(),
        "a fresh miss's rows stay on the device"
    );
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    let mut cache = cache.lock().unwrap();
    let entry = cache.lookup(77).expect("miss must be inserted");
    assert_eq!(entry.rows, 2);
    assert_eq!(entry.bytes.host().unwrap().as_ref(), expected.as_slice());
}

#[test]
fn fill_batch_vision_serves_a_cache_hit_without_encoding() {
    let (mut bridge, mut exec) = setup();
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let cached = vec![0xC4u8; 2 * HIDDEN * Dtype::Bfloat16.size_bytes()];
    cache
        .lock()
        .unwrap()
        .insert(77, Arc::from(cached.clone().into_boxed_slice()), 2);
    let mut batch = vision_batch(vec![request_image(77, patches_source())]);

    fill_batch_vision(&mut bridge, &mut exec, &cache, None, HIDDEN, &mut batch);

    assert_eq!(staged(&mut bridge, batch.vision.as_ref().unwrap()), cached);
    assert!(
        bridge.execute_model_with_calls().is_empty(),
        "a cache hit must never run the encoder"
    );
}

#[test]
fn fill_batch_vision_concatenates_images_in_sequence_then_image_order() {
    // Two images on one row: the first a cache hit, the second an encode.
    // Rows must land hit-then-encode, matching the scatter-index order.
    let (mut bridge, mut exec) = setup();
    let encoded = install_output(&bridge, 0xBB);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let cached = vec![0xAAu8; 2 * HIDDEN * Dtype::Bfloat16.size_bytes()];
    cache
        .lock()
        .unwrap()
        .insert(1, Arc::from(cached.clone().into_boxed_slice()), 2);
    let mut batch = vision_batch(vec![
        request_image(1, patches_source()),
        request_image(2, patches_source()),
    ]);

    fill_batch_vision(&mut bridge, &mut exec, &cache, None, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    let rows = staged(&mut bridge, vision);
    assert_eq!(rows.len(), cached.len() + encoded.len());
    assert_eq!(&rows[..cached.len()], cached.as_slice());
    assert_eq!(&rows[cached.len()..], encoded.as_slice());
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
}

#[test]
fn fill_batch_vision_batches_multiple_cache_misses_into_one_encode() {
    let (mut bridge, mut exec) = setup();
    let encoded = install_output_tokens(&bridge, 0xBB, 4);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![
        request_image(1, patches_source()),
        request_image(2, patches_source()),
    ]);

    fill_batch_vision(&mut bridge, &mut exec, &cache, None, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(staged(&mut bridge, vision), encoded);
    assert_eq!(
        bridge.execute_model_with_calls().len(),
        1,
        "same-batch cache misses should share one vision encoder forward"
    );
    let mut cache = cache.lock().unwrap();
    assert_eq!(cache.lookup(1).unwrap().bytes.len(), encoded.len() / 2);
    assert_eq!(cache.lookup(2).unwrap().bytes.len(), encoded.len() / 2);
}

#[test]
fn fill_batch_vision_dedups_same_key_misses_within_a_batch() {
    let (mut bridge, mut exec) = setup();
    let encoded = install_output(&bridge, 0xCC);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![
        request_image(7, patches_source()),
        request_image(7, patches_source()),
    ]);

    fill_batch_vision(&mut bridge, &mut exec, &cache, None, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    let rows = staged(&mut bridge, vision);
    assert_eq!(rows.len(), encoded.len() * 2);
    assert_eq!(&rows[..encoded.len()], encoded.as_slice());
    assert_eq!(&rows[encoded.len()..], encoded.as_slice());
    assert_eq!(
        bridge.execute_model_with_calls().len(),
        1,
        "same-key misses should share one vision encoder forward"
    );
    assert_eq!(
        wired(&bridge, "gemma4", "patches.patches_flat.0").0,
        vec![3, GEMMA_PATCH_DIM as i64]
    );
}

#[test]
fn fill_batch_vision_reencodes_on_a_rows_mismatched_cache_hit() {
    // content_key arrives verbatim from the wire, so a client can reuse one
    // key for images of different shapes. A resident entry whose rows
    // disagree with this request's placeholder count must NOT abort the
    // process: the request's own bytes are re-encoded and the resident entry
    // stays untouched.
    let (mut bridge, mut exec) = setup();
    let encoded = install_output(&bridge, 0x5A);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    // Poison key 77 with a 3-row entry; the request expects 2 rows.
    let poisoned = vec![0xEEu8; 3 * HIDDEN * Dtype::Bfloat16.size_bytes()];
    cache
        .lock()
        .unwrap()
        .insert(77, Arc::from(poisoned.clone().into_boxed_slice()), 3);
    let mut batch = vision_batch(vec![request_image(77, patches_source())]);

    fill_batch_vision(&mut bridge, &mut exec, &cache, None, HIDDEN, &mut batch);

    assert_eq!(
        staged(&mut bridge, batch.vision.as_ref().unwrap()),
        encoded,
        "the request must get its own encode, not the mismatched entry"
    );
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    let mut cache = cache.lock().unwrap();
    let entry = cache.lookup(77).expect("resident entry survives");
    assert_eq!(entry.rows, 3, "the resident entry is left untouched");
    assert_eq!(entry.bytes.host().unwrap().as_ref(), poisoned.as_slice());
}

/// One key reused in a batch for images of different sizes must not share
/// an encode: the second encodes on its own, uncached, as it would against a
/// resident entry of the other size.
#[test]
fn a_key_reused_for_another_size_in_one_batch_encodes_each_image() {
    let (mut bridge, mut exec) = setup();
    let encoded = install_distinct_output(&bridge, &[1, 2, 3, 4, 5, 6]);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let larger = test_plans::gemma4_item(6, &[0; 4 * 2], 4, 2);
    let mut batch = vision_batch(vec![
        request_image(7, patches_source()),
        RequestImage {
            image_token_indices: smallvec![5, 6, 7, 8],
            num_tokens: 4,
            grid: engine_core::request::MediaGrid::Image { h: 2, w: 2 },
            ..request_image(7, EmbeddingSource::Inputs(Arc::new(larger)))
        },
    ]);

    fill_batch_vision(&mut bridge, &mut exec, &cache, None, HIDDEN, &mut batch);

    assert_eq!(staged(&mut bridge, batch.vision.as_ref().unwrap()), encoded);
    assert_eq!(
        bridge.execute_model_with_calls().len(),
        1,
        "one launch packs both"
    );
    assert_eq!(
        cache.lock().unwrap().lookup(7).unwrap().rows,
        2,
        "the first size is cached"
    );
}

#[test]
fn fill_batch_vision_copies_host_bytes_source_without_caching() {
    let (mut bridge, mut exec) = setup();
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let precomputed = vec![0x11u8; 2 * HIDDEN * Dtype::Bfloat16.size_bytes()];
    let source = EmbeddingSource::HostBytes(Arc::from(precomputed.clone().into_boxed_slice()));
    let mut batch = vision_batch(vec![request_image(9, source)]);

    fill_batch_vision(&mut bridge, &mut exec, &cache, None, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(&*vision.host_embeddings(), precomputed.as_slice());
    // The rows are copied from their source, never staged in the batch buffer.
    assert_eq!(vision.host_rows.len(), 1);
    assert!(vision.embeddings.iter().all(|&b| b == 0));
    assert!(bridge.execute_model_with_calls().is_empty());
    assert!(
        cache.lock().unwrap().lookup(9).is_none(),
        "external-encoder rows are not cached by the in-engine cache"
    );
}

#[test]
fn partial_image_miss_caches_full_output_and_reuses_next_chunk() {
    let (mut bridge, mut encoder) = setup();
    let expected_bytes = install_distinct_output(&bridge, &[0x11, 0x22]);
    let row_bytes = HIDDEN * Dtype::Bfloat16.size_bytes();
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let image = request_image(7, patches_source());
    let mut first = vision_window(vec![image.clone()], 0, 4);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut first);

    let vision = first.vision.as_ref().unwrap();
    assert_eq!(vision.rows, 1);
    assert_eq!(vision.image_token_indices.as_slice(), &[3]);
    assert_eq!(staged(&mut bridge, vision), expected_bytes[..row_bytes]);
    let hit = cache.lock().unwrap().lookup(7).cloned().unwrap();
    assert_eq!(hit.bytes.host().unwrap().as_ref(), expected_bytes);
    let mut second = vision_window(vec![image], 4, 8);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut second);

    let vision = second.vision.as_ref().unwrap();
    assert_eq!(vision.rows, 1);
    assert_eq!(vision.image_token_indices.as_slice(), &[0]);
    assert_eq!(staged(&mut bridge, vision), expected_bytes[row_bytes..]);
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
}

/// Under overlap a fresh miss must not wait for the device, and the image's
/// next chunk, built before the first chunk's copy lands, must hit that copy.
#[test]
fn a_miss_reads_nothing_back_and_its_next_chunk_hits_the_copy_in_flight() {
    let (mut bridge, mut encoder) = encoder_on(
        FakeBridge::new()
            .with_execute_recording()
            .with_host_pad_copies(),
        "gemma4",
    );
    let expected = install_distinct_output(&bridge, &[0x11, 0x22]);
    let row_bytes = HIDDEN * Dtype::Bfloat16.size_bytes();
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let image = request_image(7, patches_source());
    bridge.set_events_not_ready();

    let mut first = vision_window(vec![image.clone()], 0, 4);
    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut first);

    assert_eq!(
        bridge.copy_tensor_to_host_calls(),
        0,
        "a miss must not wait for the device"
    );
    assert_eq!(
        staged(&mut bridge, first.vision.as_ref().unwrap()),
        expected[..row_bytes]
    );
    let pad_copies = |bridge: &FakeBridge| {
        bridge
            .range_copy_calls()
            .iter()
            .filter(|call| call.from_pad)
            .count()
    };
    let before = pad_copies(&bridge);
    let mut second = vision_window(vec![image], 4, 8);
    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut second);

    assert_eq!(
        bridge.execute_model_with_calls().len(),
        1,
        "the next chunk hits the copy in flight instead of encoding again"
    );
    assert_eq!(bridge.copy_tensor_to_host_calls(), 0);
    assert!(
        pad_copies(&bridge) > before,
        "the hit's rows come from the pad, on the stream"
    );
    assert_eq!(
        staged(&mut bridge, second.vision.as_ref().unwrap()),
        expected[row_bytes..]
    );
    // Once the copy has landed, the next step moves the entry to host bytes.
    bridge.set_events_ready();
    fill_batch_vision(
        &mut bridge,
        &mut encoder,
        &cache,
        None,
        HIDDEN,
        &mut ReadyBatch::default(),
    );
    assert!(bridge.held_host_pads().is_empty(), "settling frees the pad");
    let mut cache = cache.lock().unwrap();
    let entry = cache.lookup(7).expect("the encode stays cached");
    assert_eq!(entry.bytes.host().map(|b| b.to_vec()), Some(expected));
}

/// A launch's uncached items are packed out before its copy to the host, so
/// pinned memory stays within the bytes the cache counts.
#[test]
fn a_pad_holds_only_the_rows_the_cache_counts() {
    let (mut bridge, mut encoder) = encoder_on(
        FakeBridge::new()
            .with_execute_recording()
            .with_host_pad_copies(),
        "gemma4",
    );
    let output = install_output_tokens(&bridge, 0xBB, 4);
    let half = output.len() / 2;
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![
        request_image(0, patches_source()),
        request_image(7, patches_source()),
    ]);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    assert_eq!(
        bridge.held_host_pads(),
        vec![half],
        "the unkeyed image is not pinned"
    );
    assert_eq!(cache.lock().unwrap().total_bytes(), half);
    fill_batch_vision(
        &mut bridge,
        &mut encoder,
        &cache,
        None,
        HIDDEN,
        &mut ReadyBatch::default(),
    );
    let hit = cache.lock().unwrap().lookup(7).cloned().unwrap();
    assert_eq!(hit.bytes.host().unwrap().as_ref(), &output[half..]);
}

#[test]
fn oversized_embedding_encodes_once_across_chunks_until_final_unpin() {
    let (mut bridge, mut encoder) = setup();
    let expected_bytes = install_distinct_output(&bridge, &[0x11, 0x22]);
    let row_bytes = HIDDEN * Dtype::Bfloat16.size_bytes();
    let cache = Mutex::new(VisionEmbeddingCache::new(row_bytes));
    cache.lock().unwrap().acquire(1, 7);
    let image = request_image(7, patches_source());
    let mut first = vision_window(vec![image.clone()], 0, 4);
    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut first);
    assert_eq!(
        staged(&mut bridge, first.vision.as_ref().unwrap()),
        expected_bytes[..row_bytes]
    );
    let mut second = vision_window(vec![image], 4, 8);
    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut second);
    assert_eq!(
        staged(&mut bridge, second.vision.as_ref().unwrap()),
        expected_bytes[row_bytes..]
    );
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    cache.lock().unwrap().release_request(1);
    assert!(cache.lock().unwrap().is_empty());
}

#[test]
fn prefix_hit_into_image_copies_only_uncached_rows_on_encoder_miss() {
    let (mut bridge, mut encoder) = setup();
    let expected_bytes = install_distinct_output(&bridge, &[0x11, 0x22]);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_window(vec![request_image(7, patches_source())], 4, 8);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.image_token_indices.as_slice(), &[0]);
    assert_eq!(
        staged(&mut bridge, vision),
        expected_bytes[HIDDEN * Dtype::Bfloat16.size_bytes()..]
    );
    assert_eq!(cache.lock().unwrap().lookup(7).unwrap().rows, 2);
}

#[test]
fn partial_image_misses_deduplicate_across_different_sequence_windows() {
    let (mut bridge, mut encoder) = setup();
    let expected_bytes = install_distinct_output(&bridge, &[0x11, 0x22]);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let image = request_image(7, patches_source());
    let mut batch = vision_window(vec![image.clone()], 0, 4);
    let mut other = vision_window(vec![image], 4, 8);
    other.sequences[0].id = RequestId(2);
    batch.sequences.extend(other.sequences);
    let vision = batch.vision.as_mut().unwrap();
    vision.rows = 2;
    vision.image_token_indices.push(4);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(staged(&mut bridge, vision), expected_bytes);
    assert_eq!(vision.image_token_indices.as_slice(), &[3, 4]);
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    assert_eq!(
        wired(&bridge, "gemma4", "patches.patches_flat.0").0,
        vec![3, GEMMA_PATCH_DIM as i64],
        "only one image encoded"
    );
}

#[test]
fn partial_mixed_sources_assemble_active_rows_in_image_order() {
    let (mut bridge, mut encoder) = setup();
    install_distinct_output(&bridge, &[0x31, 0x32]);
    let row_bytes = HIDDEN * Dtype::Bfloat16.size_bytes();
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let cached: Vec<u8> = [vec![0x11; row_bytes], vec![0x12; row_bytes]].concat();
    cache.lock().unwrap().insert(1, Arc::from(cached), 2);
    let external: Vec<u8> = [vec![0x21; row_bytes], vec![0x22; row_bytes]].concat();
    let mut images = vec![
        request_image(1, patches_source()),
        request_image(2, EmbeddingSource::HostBytes(Arc::from(external))),
        request_image(3, patches_source()),
    ];
    images[0].image_token_indices = smallvec![1, 4];
    images[1].image_token_indices = smallvec![5, 7];
    images[2].image_token_indices = smallvec![8, 12];
    let mut batch = vision_window(images, 4, 10);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.rows, 4);
    assert_eq!(vision.image_token_indices.as_slice(), &[0, 1, 3, 4]);
    assert_eq!(
        staged(&mut bridge, vision),
        [
            vec![0x12; row_bytes],
            vec![0x21; row_bytes],
            vec![0x22; row_bytes],
            vec![0x31; row_bytes],
        ]
        .concat()
    );
    assert_eq!(cache.lock().unwrap().lookup(3).unwrap().rows, 2);
}

#[test]
fn host_bytes_slice_tracks_placeholder_rows_across_text_gaps() {
    let (mut bridge, mut encoder) = setup();
    let row_bytes = HIDDEN * Dtype::Bfloat16.size_bytes();
    let bytes: Vec<u8> = [0x11, 0x22, 0x33, 0x44]
        .into_iter()
        .flat_map(|value| vec![value; row_bytes])
        .collect();
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut image = request_image(7, EmbeddingSource::HostBytes(Arc::from(bytes.clone())));
    image.image_token_indices = smallvec![3, 4, 8, 9];
    image.num_tokens = 4;
    let mut batch = vision_window(vec![image], 4, 9);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.image_token_indices.as_slice(), &[0, 4]);
    assert_eq!(&*vision.host_embeddings(), &bytes[row_bytes..3 * row_bytes]);
    assert!(bridge.execute_model_with_calls().is_empty());
}

// ---- Qwen3.5 encoder ------------------------------------------------------

/// Qwen3.5's patch row width, `3 * 2 * 16 * 16`.
const QWEN_PATCH_DIM: usize = 1536;

/// The Qwen3.5 encoder.
fn setup_qwen() -> (FakeBridge, PlannedVisionEncoder) {
    encoder_for("qwen3_5")
}

/// A launch of `t` temporal patches of a 2x2 raw patch grid, each merging
/// to 1 soft token.
fn qwen_inputs(t: u32) -> VisionInputs {
    let patches = 4 * t as usize;
    let cu_seqlens: Vec<u32> = (0..=t).map(|i| 4 * i).collect();
    let tensors = std::collections::BTreeMap::from([
        (
            "pixel_values".to_owned(),
            HostTensor::new(
                vec![patches, QWEN_PATCH_DIM],
                &vec![0.0f32; patches * QWEN_PATCH_DIM],
            ),
        ),
        // A still image's patch rows (t*h*w) and position rows (h*w)
        // coincide; a clip's position rows stay one patch's.
        (
            "weights".to_owned(),
            HostTensor::new(vec![4, 4, 1], &[0.25f32; 16]),
        ),
        ("idxs".to_owned(), HostTensor::new(vec![4, 4], &[0i64; 16])),
        (
            "rot_pos_ids".to_owned(),
            HostTensor::new(vec![patches, 2], &vec![0i32; patches * 2]),
        ),
        ("max_grid_size".to_owned(), HostTensor::new(vec![], &[2i32])),
        (
            "grid_thw".to_owned(),
            HostTensor::new(vec![1, 3], &[i64::from(t), 2, 2]),
        ),
        (
            "cu_seqlens".to_owned(),
            HostTensor::new(vec![cu_seqlens.len()], &cu_seqlens),
        ),
        ("max_seqlen".to_owned(), HostTensor::new(vec![1], &[4u32])),
    ]);
    VisionInputs {
        tensors,
        rows: t as usize,
    }
}

fn qwen_source() -> EmbeddingSource {
    EmbeddingSource::Inputs(Arc::new(qwen_inputs(1)))
}

/// One-image [`RequestImage`] over `qwen_inputs(1)`'s single soft token,
/// with the grid in MERGED units (2x2 raw / merge 2).
fn qwen_request_image(content_key: i64) -> RequestImage {
    RequestImage {
        content_key,
        image_token_indices: smallvec![3],
        num_tokens: 1,
        source: qwen_source(),
        grid: engine_core::request::MediaGrid::Image { h: 1, w: 1 },
        positions: None,
    }
}

#[test]
fn qwen_encoder_sizes_the_signal_buffer_from_the_plan_on_device_0() {
    let (bridge, _encoder) = setup_qwen();
    let plan = test_plans::plan("qwen3_5", HIDDEN);
    let alloc = bridge
        .alloc_calls()
        .into_iter()
        .find(|c| c.name == "_vision_signal_buffer")
        .expect("signal buffer allocated at construction");
    let bytes = plan.static_bytes(8).expect("a static signal buffer");
    assert_eq!(alloc.shape, vec![i64::try_from(bytes).unwrap()]);
    assert_eq!(alloc.dtype, Dtype::Uint8);
    assert_eq!(alloc.device_index, 0, "encoder is a device-0 submodel");
}

#[test]
fn qwen_encode_wires_nine_inputs_in_graph_order_with_shapes_and_dtypes() {
    let (mut bridge, mut encoder) = setup_qwen();
    let expected = install_output_tokens(&bridge, 0xAB, 1);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![qwen_request_image(11)]);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    // The map is sized for exactly the nine graph inputs.
    let map_calls = bridge.create_input_map_calls();
    assert_eq!(map_calls.len(), 1);
    assert_eq!(map_calls[0].num_slots, 9);

    // Six device tensors staged with the measured shapes + dtypes.
    let by_name = |n: &str| wired(&bridge, "qwen3_5", n);
    assert_eq!(
        by_name("patches.pixel_values.0"),
        (vec![4, QWEN_PATCH_DIM as i64], Dtype::Float32)
    );
    assert_eq!(
        by_name("patches.weights.0"),
        (vec![4, 4, 1], Dtype::Float32)
    );
    assert_eq!(by_name("patches.idxs.0"), (vec![4, 4], Dtype::Int64));
    assert_eq!(by_name("patches.rot_pos_ids.0"), (vec![4, 2], Dtype::Int32));
    assert_eq!(by_name("grids.grid_thw.0"), (vec![1, 3], Dtype::Int64));
    assert_eq!(by_name("segments.cu_seqlens.0"), (vec![2], Dtype::Uint32));

    // Device slots wired in graph order, including the persistent signal
    // buffer at slot 8 (the tensor allocated at construction).
    let device_slots: Vec<usize> = bridge
        .wire_slot_calls()
        .iter()
        .map(|w| w.slot_idx)
        .collect();
    assert_eq!(device_slots, vec![0, 1, 2, 3, 5, 6, 8]);
    let allocs = bridge.alloc_calls();
    let signal = allocs
        .iter()
        .find(|c| c.name == "_vision_signal_buffer")
        .expect("signal buffer allocated");
    let signal_wire = bridge
        .wire_slot_calls()
        .into_iter()
        .find(|w| w.slot_idx == 8)
        .expect("signal buffer wired at slot 8");
    assert_eq!(signal_wire.tensor_id, Some(signal.id));

    // The two CPU inputs: max_grid_size (slot 4, rank-0 i32) and max_seqlen
    // (slot 7, [1] u32).
    let scalars = bridge.wire_scalar_slot_calls();
    let grid_scalar = scalars
        .iter()
        .find(|c| c.slot_idx == 4)
        .expect("max_grid_size wired into slot 4");
    assert_eq!(grid_scalar.shape, Vec::<i64>::new());
    assert_eq!(grid_scalar.dtype, Dtype::Int32);
    let seqlen_scalar = scalars
        .iter()
        .find(|c| c.slot_idx == 7)
        .expect("max_seqlen wired into slot 7");
    assert_eq!(seqlen_scalar.shape, vec![1]);
    assert_eq!(seqlen_scalar.dtype, Dtype::Uint32);

    // One forward; embeddings D2H'd; the single-miss batch keeps the packed
    // device output; the miss lands in the cache.
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    let vision = batch.vision.as_ref().expect("vision preserved");
    assert_eq!(staged(&mut bridge, vision), expected);
    assert_eq!(cache.lock().unwrap().lookup(11).unwrap().rows, 1);
}

#[test]
fn qwen_multi_image_misses_pack_into_one_forward() {
    let (mut bridge, mut encoder) = setup_qwen();
    let expected = install_output_tokens(&bridge, 0xCD, 2);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![qwen_request_image(1), qwen_request_image(2)]);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    let shape = |n: &str| wired(&bridge, "qwen3_5", n).0;
    assert_eq!(shape("patches.weights.0"), vec![4, 8, 1]);
    assert_eq!(shape("grids.grid_thw.0"), vec![2, 3]);
    assert_eq!(shape("segments.cu_seqlens.0"), vec![3]);
    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(staged(&mut bridge, vision), expected);
    assert!(cache.lock().unwrap().lookup(1).is_some());
    assert!(cache.lock().unwrap().lookup(2).is_some());
}

#[test]
fn qwen_fill_batch_vision_serves_a_cache_hit_without_encoding() {
    let (mut bridge, mut encoder) = setup_qwen();
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let cached = vec![0xC4u8; HIDDEN * Dtype::Bfloat16.size_bytes()];
    cache
        .lock()
        .unwrap()
        .insert(11, Arc::from(cached.clone().into_boxed_slice()), 1);
    let mut batch = vision_batch(vec![qwen_request_image(11)]);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    assert_eq!(staged(&mut bridge, batch.vision.as_ref().unwrap()), cached);
    assert!(
        bridge.execute_model_with_calls().is_empty(),
        "a cache hit must never run the encoder"
    );
}

/// Vision stays prefill-only regardless of family: a batch without vision
/// inputs (every decode batch) never touches the encoder.
#[test]
fn qwen_fill_batch_vision_is_a_noop_for_a_batch_without_vision() {
    let (mut bridge, mut encoder) = setup_qwen();
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = ReadyBatch::default();

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    assert!(batch.vision.is_none());
    assert!(bridge.execute_model_with_calls().is_empty());
    assert!(
        bridge
            .alloc_calls()
            .iter()
            .all(|c| c.name == "_vision_signal_buffer"),
        "only the construction-time signal buffer may be allocated"
    );
}

#[test]
fn qwen_clip_partial_window_preserves_full_cache_entry() {
    let (mut bridge, mut encoder) = setup_qwen();
    let expected_bytes = install_distinct_output(&bridge, &[0x11, 0x22]);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut image = request_image(7, EmbeddingSource::Inputs(Arc::new(qwen_inputs(2))));
    image.image_token_indices = smallvec![3, 8];
    image.grid = engine_core::request::MediaGrid::VideoClip { t: 2, h: 1, w: 1 };
    let mut batch = vision_window(vec![image], 6, 10);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.rows, 1);
    assert_eq!(vision.image_token_indices.as_slice(), &[2]);
    assert_eq!(
        staged(&mut bridge, vision),
        expected_bytes[HIDDEN * Dtype::Bfloat16.size_bytes()..]
    );
    assert_eq!(
        cache
            .lock()
            .unwrap()
            .lookup(7)
            .unwrap()
            .bytes
            .host()
            .unwrap()
            .as_ref(),
        expected_bytes
    );
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
}

// ---- MiniMax-M3 ------------------------------------------------------------

/// The MiniMax-M3 encoder.
fn setup_m3() -> (FakeBridge, PlannedVisionEncoder) {
    encoder_for("minimax_m3")
}

fn m3_request_image(content_key: i64, fill: u8, at: i32) -> RequestImage {
    RequestImage {
        content_key,
        image_token_indices: smallvec![at],
        num_tokens: 1,
        // A 2x2-patch item (one embedding row) whose patch rows are all `fill`.
        source: EmbeddingSource::Inputs(Arc::new(test_plans::m3_item(&[4], fill))),
        grid: engine_core::request::MediaGrid::Image { h: 1, w: 1 },
        positions: None,
    }
}

#[test]
fn m3_encode_wires_five_inputs_in_graph_order_with_shapes_and_dtypes() {
    let (mut bridge, mut encoder) = setup_m3();
    let expected = install_output_tokens(&bridge, 0xAB, 1);
    let cache = Mutex::new(VisionEmbeddingCache::new(1 << 20));
    let mut batch = vision_batch(vec![m3_request_image(11, 1, 3)]);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    let map_calls = bridge.create_input_map_calls();
    assert_eq!(map_calls.len(), 1);
    assert_eq!(map_calls[0].num_slots, 5);

    let by_name = |n: &str| wired(&bridge, "minimax_m3", n);
    assert_eq!(
        by_name("patches.pixel_values"),
        (vec![4, PATCH_DIM as i64], Dtype::Bfloat16)
    );
    assert!(
        bridge.alloc_calls().iter().all(|c| c.device_index == 0),
        "the tower runs on device 0"
    );
    assert_eq!(by_name("patches.rope_pos_ids"), (vec![4, 3], Dtype::Int32));
    assert_eq!(
        by_name("segments.cu_seqlens"),
        (vec![2], Dtype::Uint32),
        "one segment: [0, 4]"
    );

    let device_slots: Vec<usize> = bridge
        .wire_slot_calls()
        .iter()
        .map(|w| w.slot_idx)
        .collect();
    assert_eq!(device_slots, vec![0, 1, 3]);
    let scalars = bridge.wire_scalar_slot_calls();
    let grid = scalars
        .iter()
        .find(|c| c.slot_idx == 2)
        .expect("max_grid_size wired into slot 2");
    assert_eq!(grid.shape, Vec::<i64>::new(), "max_grid_size is rank-0");
    assert_eq!(grid.dtype, Dtype::Int32);
    let seqlen = scalars
        .iter()
        .find(|c| c.slot_idx == 4)
        .expect("max_seqlen wired into slot 4");
    assert_eq!(seqlen.shape, vec![1]);
    assert_eq!(seqlen.dtype, Dtype::Uint32);

    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    assert_eq!(bridge.get_tensor_from_map_probes(), vec!["output0"]);
    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(staged(&mut bridge, vision), expected);
    assert_eq!(cache.lock().unwrap().lookup(11).unwrap().rows, 1);
}

/// A batch's misses ride one ragged launch, one attention segment each, and
/// `output0` splits back per item in input order.
#[test]
fn m3_misses_pack_into_one_launch_and_split_in_order() {
    let (mut bridge, mut encoder) = setup_m3();
    let expected = install_output_tokens(&bridge, 0x3C, 3);
    let cache = Mutex::new(VisionEmbeddingCache::new(1 << 20));
    let mut batch = vision_batch(vec![
        m3_request_image(1, 1, 3),
        m3_request_image(2, 2, 7),
        m3_request_image(3, 3, 9),
    ]);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    let shape = |n: &str| wired(&bridge, "minimax_m3", n).0;
    assert_eq!(shape("patches.pixel_values"), vec![12, PATCH_DIM as i64]);
    assert_eq!(shape("patches.rope_pos_ids"), vec![12, 3]);
    assert_eq!(shape("segments.cu_seqlens"), vec![4], "three segments");
    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(staged(&mut bridge, vision), expected);
    let row = HIDDEN * Dtype::Bfloat16.size_bytes();
    for (i, key) in [1, 2, 3].into_iter().enumerate() {
        let mut cache = cache.lock().unwrap();
        let hit = cache.lookup(key).unwrap();
        assert_eq!(
            &hit.bytes.host().unwrap()[..],
            &expected[i * row..(i + 1) * row],
            "item {key}"
        );
    }
}

/// A burst over the patch budget runs as several launches of whole items;
/// none of them is the whole batch, so nothing is wired directly.
#[test]
fn m3_a_burst_over_the_patch_budget_splits_into_launches() {
    let (mut bridge, encoder) = setup_m3();
    let mut encoder = encoder.with_launch_rows(8);
    let expected = install_output_tokens(&bridge, 0x5A, 2);
    let cache = Mutex::new(VisionEmbeddingCache::new(1 << 20));
    let mut batch = vision_batch(vec![
        m3_request_image(1, 1, 3),
        m3_request_image(2, 2, 7),
        m3_request_image(3, 3, 9),
        m3_request_image(4, 4, 11),
    ]);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, None, HIDDEN, &mut batch);

    assert_eq!(
        bridge.execute_model_with_calls().len(),
        2,
        "four 4-patch items under an 8-patch budget"
    );
    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(
        staged(&mut bridge, vision),
        [expected.clone(), expected].concat()
    );
    assert!((1..=4).all(|key| cache.lock().unwrap().lookup(key).is_some()));
}
