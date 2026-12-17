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
//! [`Gemma4Encoder`] / [`Qwen3_5Encoder`] / [`MiniMaxM3Encoder`] /
//! [`fill_batch_vision`] coverage over the shared [`FakeBridge`] (no GPU).
//!
//! Asserts each family's vision-graph wiring order, shapes, and dtypes match
//! its reference signature (Gemma-4: `Gemma4VisionModel.input_types()`, with
//! slot 3 the int32 `pool_gather_index` from MAX #90015; Qwen3.5:
//! `Qwen3_5Model._build_vision_graph`, 9 inputs including the device-0
//! signal buffer sized from the MEF; MiniMax-M3: `MiniMaxM3Model
//! ._build_vision_graph`, 5 inputs with two CPU scalars, checked against the
//! MEF's declared inputs and single output), that encoding executes the vision
//! model handle and D2H-copies `output0`, and that the shared batch assembly
//! serves cache hits without encoding, encodes-and-inserts misses, and
//! concatenates rows in the scheduler's scatter-index order.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::sync::{Arc, Mutex};

use engine_core::{
    DeclaredDevice, DeclaredTensor, Dtype, EmbeddingSource, ReadyBatch, RequestId, RequestImage,
    RuntimeBridge, SequenceInfo, TensorSide, VisionBatchInputs, VisionEmbeddingCache,
    test_util::{FakeBridge, FakeTensorMeta},
};
use engine_rt::{
    Gemma4Encoder, MINIMAX_M3_VISION_SUBMODEL_NAME, MiniMaxM3Encoder, Qwen3_5Encoder,
    fill_batch_vision,
    vision_executor::{
        GEMMA4_VISION_INPUT_SLOTS, MINIMAX_M3_VISION_INPUT_SLOTS, QWEN3_5_VISION_INPUT_SLOTS,
    },
};
use smallvec::smallvec;
use vision_preprocess::{M3VisionInputs, PreprocessedImage, QwenVisionInputs, minimax::PATCH_DIM};

/// A staged input's shape, dtype and device, found by the slot it is wired
/// at: a view into the encode's arena.
struct Staged {
    shape: Vec<i64>,
    dtype: Dtype,
    device_index: usize,
}

fn staged(bridge: &FakeBridge, slot: usize) -> Staged {
    let id = bridge
        .wire_slot_calls()
        .into_iter()
        .rev()
        .find(|w| w.slot_idx == slot)
        .and_then(|w| w.tensor_id)
        .unwrap_or_else(|| panic!("slot {slot} is not wired"));
    let (shape, dtype) = bridge
        .create_view_at_calls()
        .into_iter()
        .find(|v| v.view_id == id)
        .map(|v| (v.new_shape, v.dtype))
        .or_else(|| {
            bridge
                .create_view_calls()
                .into_iter()
                .find(|v| v.view_id == id)
                .map(|v| (v.new_shape, v.dtype))
        })
        .unwrap_or_else(|| panic!("slot {slot} is not a staged view"));
    let (root, _) = bridge.view_root_id(id);
    let device_index = bridge
        .alloc_calls()
        .into_iter()
        .find(|a| a.id == root)
        .unwrap()
        .device_index;
    Staged {
        shape,
        dtype,
        device_index,
    }
}

/// Language hidden size used by the assembly tests (tiny on purpose).
const HIDDEN: usize = 4;

/// Toy image: 3 patches of `patch_dim` 4, pooled to 2 soft tokens with up to 2
/// patches per pooling bin.
fn toy_image() -> PreprocessedImage {
    PreprocessedImage {
        patches: vec![0u8; 3 * 4 * Dtype::Bfloat16.size_bytes()],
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
    bytes
}

/// Sentinel id + bf16 byte payload for the fake vision output: 2 soft tokens
/// x HIDDEN, every byte `fill`.
fn install_output(bridge: &FakeBridge, fill: u8) -> Vec<u8> {
    install_output_tokens(bridge, fill, 2)
}

/// Build a [`Gemma4Encoder`] with sentinel handles produced through the
/// fake bridge's `load_mef` / `init_mef`, mirroring the `--vision-mef-path`
/// load seam.
fn setup() -> (FakeBridge, Gemma4Encoder) {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let compiled = bridge.load_mef("/fake/vision.mef");
    let model = bridge.init_mef(&compiled);
    (bridge, Gemma4Encoder::new(compiled, model))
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
    EmbeddingSource::Patches(Arc::new(toy_image()))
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
        pulls: smallvec![],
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
    bytes
}

#[test]
fn encode_wires_five_vision_inputs_in_graph_order_with_shapes_and_dtypes() {
    let (mut bridge, mut exec) = setup();
    install_output(&bridge, 0xAB);

    let _bytes = exec.encode(&mut bridge, 7, &toy_image());

    // The vision map is sized for exactly the five graph inputs.
    let map_calls = bridge.create_input_map_calls();
    assert_eq!(map_calls.len(), 1);
    assert_eq!(map_calls[0].num_slots, GEMMA4_VISION_INPUT_SLOTS);

    // Four device tensors uploaded with the reference shapes + dtypes.
    let patches = staged(&bridge, 0);
    assert_eq!(patches.shape, vec![3, 4]);
    assert_eq!(patches.dtype, Dtype::Bfloat16);
    let pos = staged(&bridge, 1);
    assert_eq!(pos.shape, vec![3, 2]);
    assert_eq!(pos.dtype, Dtype::Int32);
    let cu = staged(&bridge, 2);
    assert_eq!(cu.shape, vec![2]);
    assert_eq!(cu.dtype, Dtype::Uint32);
    let pool = staged(&bridge, 3);
    assert_eq!(
        pool.shape,
        vec![2, 2],
        "[num_soft_tokens, max_pool_patches]"
    );
    assert_eq!(pool.dtype, Dtype::Int32);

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
fn encode_executes_the_vision_model_and_returns_output0_host_bytes() {
    let (mut bridge, mut exec) = setup();
    let expected = install_output(&bridge, 0x5A);

    let bytes = exec.encode(&mut bridge, 42, &toy_image());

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

    let chunks = exec.encode_batch(&mut bridge, 7, &[&image_a, &image_b]);

    assert_eq!(chunks.len(), 2);
    let row_bytes = 2 * HIDDEN * Dtype::Bfloat16.size_bytes();
    assert_eq!(chunks[0].as_ref(), &expected[..row_bytes]);
    assert_eq!(chunks[1].as_ref(), &expected[row_bytes..]);
    assert_eq!(bridge.execute_model_with_calls().len(), 1);

    assert_eq!(staged(&bridge, 0).shape, vec![6, 4]);
    assert_eq!(staged(&bridge, 1).shape, vec![6, 2]);
    assert_eq!(staged(&bridge, 2).shape, vec![3]);
    assert_eq!(staged(&bridge, 3).shape, vec![4, 2]);
}

#[test]
fn encode_records_the_vision_encode_phase() {
    // The recorder is process-global and other tests in this binary also
    // encode concurrently, so assert monotonic growth rather than an exact
    // count.
    let count = || {
        engine_core::phase::snapshot()
            .iter()
            .find(|a| a.phase == engine_core::phase::Phase::ExecVisionEncode)
            .map_or(0, |a| a.count)
    };
    let (mut bridge, mut exec) = setup();
    install_output(&bridge, 0x5A);

    let before = count();
    let _ = exec.encode(&mut bridge, 42, &toy_image());
    assert!(
        count() > before,
        "encode must record exec.vision_encode, or the encoder's share of the \
         vision TTFT add-on stays an unaccounted residual"
    );
}

#[test]
#[should_panic(expected = "cu_seqlens")]
fn encode_rejects_multi_image_cu_seqlens() {
    // Phase 1 encodes one image per call: a multi-entry cu_seqlens means the
    // preprocess/executor contract broke and must fail the loud shape assert
    // like the sibling geometry checks.
    let (mut bridge, mut exec) = setup();
    install_output(&bridge, 0xAB);
    let mut image = toy_image();
    image.cu_seqlens = vec![0, 1, 3];
    let _ = exec.encode(&mut bridge, 7, &image);
}

#[test]
fn fill_batch_vision_is_a_noop_for_a_text_only_batch() {
    let (mut bridge, mut exec) = setup();
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = ReadyBatch::default();

    fill_batch_vision(&mut bridge, &mut exec, &cache, HIDDEN, &mut batch);

    assert!(batch.vision.is_none(), "text batch stays vision-free");
    assert!(bridge.execute_model_with_calls().is_empty());
}

#[test]
fn fill_batch_vision_encodes_a_miss_and_inserts_it_into_the_cache() {
    let (mut bridge, mut exec) = setup();
    let expected = install_output(&bridge, 0x5A);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![request_image(77, patches_source())]);

    fill_batch_vision(&mut bridge, &mut exec, &cache, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().expect("vision preserved");
    assert_eq!(vision.embeddings, expected);
    assert_eq!(vision.hidden as usize, HIDDEN);
    let device = vision
        .device_embeddings
        .as_ref()
        .expect("all-miss batch should keep packed device output");
    assert_eq!(device.rows, 2);
    assert_eq!(device.hidden as usize, HIDDEN);
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    let mut cache = cache.lock().unwrap();
    let entry = cache.lookup(77).expect("miss must be inserted");
    assert_eq!(entry.rows, 2);
    assert_eq!(entry.bytes.as_ref(), expected.as_slice());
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

    fill_batch_vision(&mut bridge, &mut exec, &cache, HIDDEN, &mut batch);

    assert_eq!(batch.vision.as_ref().unwrap().embeddings, cached);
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

    fill_batch_vision(&mut bridge, &mut exec, &cache, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.embeddings.len(), cached.len() + encoded.len());
    assert_eq!(&vision.embeddings[..cached.len()], cached.as_slice());
    assert_eq!(&vision.embeddings[cached.len()..], encoded.as_slice());
    assert!(
        vision.device_embeddings.is_none(),
        "mixed cache hit/miss batches use host assembly",
    );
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

    fill_batch_vision(&mut bridge, &mut exec, &cache, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.embeddings, encoded);
    assert_eq!(
        bridge.execute_model_with_calls().len(),
        1,
        "same-batch cache misses should share one vision encoder forward"
    );
    assert!(
        vision.device_embeddings.is_some(),
        "all misses in packed order can wire the packed device output",
    );
    let mut cache = cache.lock().unwrap();
    assert_eq!(cache.lookup(1).unwrap().bytes.len(), encoded.len() / 2);
    assert_eq!(cache.lookup(2).unwrap().bytes.len(), encoded.len() / 2);
}

/// A burst of misses over the patch budget runs as several launches of whole
/// images; none of them is the whole batch, so nothing is wired directly.
#[test]
fn fill_batch_vision_splits_a_burst_over_the_patch_budget_into_launches() {
    let (mut bridge, exec) = setup();
    let mut exec = exec.with_launch_patch_budget(3);
    let encoded = install_output(&bridge, 0xBC);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![
        request_image(1, patches_source()),
        request_image(2, patches_source()),
    ]);

    fill_batch_vision(&mut bridge, &mut exec, &cache, HIDDEN, &mut batch);

    assert_eq!(
        bridge.execute_model_with_calls().len(),
        2,
        "two 3-patch images under a 3-patch budget"
    );
    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.embeddings, [encoded.clone(), encoded].concat());
    assert!(vision.device_embeddings.is_none());
    assert!((1..=2).all(|key| cache.lock().unwrap().lookup(key).is_some()));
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

    fill_batch_vision(&mut bridge, &mut exec, &cache, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.embeddings.len(), encoded.len() * 2);
    assert_eq!(&vision.embeddings[..encoded.len()], encoded.as_slice());
    assert_eq!(&vision.embeddings[encoded.len()..], encoded.as_slice());
    assert_eq!(
        bridge.execute_model_with_calls().len(),
        1,
        "same-key misses should share one vision encoder forward"
    );
    assert!(
        vision.device_embeddings.is_none(),
        "deduped misses need host assembly because packed output has fewer rows",
    );
    let patches = staged(&bridge, 0);
    assert_eq!(patches.shape, vec![3, 4]);
}

#[test]
fn fill_batch_vision_reencodes_on_a_rows_mismatched_cache_hit() {
    // content_key arrives verbatim from the wire, so a client can reuse one
    // key for images of different shapes. A resident entry whose rows
    // disagree with this request's placeholder count must NOT abort the
    // process (it used to assert): the request's own bytes are re-encoded and
    // the resident entry stays untouched.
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

    fill_batch_vision(&mut bridge, &mut exec, &cache, HIDDEN, &mut batch);

    assert_eq!(
        batch.vision.as_ref().unwrap().embeddings,
        encoded,
        "the request must get its own encode, not the mismatched entry"
    );
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    let mut cache = cache.lock().unwrap();
    let entry = cache.lookup(77).expect("resident entry survives");
    assert_eq!(entry.rows, 3, "the resident entry is left untouched");
    assert_eq!(entry.bytes.as_ref(), poisoned.as_slice());
}

#[test]
fn fill_batch_vision_copies_host_bytes_source_without_caching() {
    let (mut bridge, mut exec) = setup();
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let precomputed = vec![0x11u8; 2 * HIDDEN * Dtype::Bfloat16.size_bytes()];
    let source = EmbeddingSource::HostBytes(Arc::from(precomputed.clone().into_boxed_slice()));
    let mut batch = vision_batch(vec![request_image(9, source)]);

    fill_batch_vision(&mut bridge, &mut exec, &cache, HIDDEN, &mut batch);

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

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut first);

    let vision = first.vision.as_ref().unwrap();
    assert_eq!(vision.rows, 1);
    assert_eq!(vision.image_token_indices.as_slice(), &[3]);
    assert_eq!(vision.embeddings, expected_bytes[..row_bytes]);
    assert!(
        vision.device_embeddings.is_none(),
        "full output contains an inactive row"
    );
    assert_eq!(
        cache.lock().unwrap().lookup(7).unwrap().bytes.as_ref(),
        expected_bytes
    );
    let mut second = vision_window(vec![image], 4, 8);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut second);

    let vision = second.vision.as_ref().unwrap();
    assert_eq!(vision.rows, 1);
    assert_eq!(vision.image_token_indices.as_slice(), &[0]);
    assert_eq!(vision.embeddings, expected_bytes[row_bytes..]);
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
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
    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut first);
    assert_eq!(
        first.vision.as_ref().unwrap().embeddings,
        expected_bytes[..row_bytes]
    );
    let mut second = vision_window(vec![image], 4, 8);
    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut second);
    assert_eq!(
        second.vision.as_ref().unwrap().embeddings,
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

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.image_token_indices.as_slice(), &[0]);
    assert_eq!(
        vision.embeddings,
        expected_bytes[HIDDEN * Dtype::Bfloat16.size_bytes()..]
    );
    assert!(vision.device_embeddings.is_none());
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

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.embeddings, expected_bytes);
    assert_eq!(vision.image_token_indices.as_slice(), &[3, 4]);
    assert!(vision.device_embeddings.is_none());
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    let patches = staged(&bridge, 0);
    assert_eq!(patches.shape, vec![3, 4], "only one image encoded");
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

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.rows, 4);
    assert_eq!(vision.image_token_indices.as_slice(), &[0, 1, 3, 4]);
    assert_eq!(
        vision.host_embeddings().into_owned(),
        [
            vec![0x12; row_bytes],
            vec![0x21; row_bytes],
            vec![0x22; row_bytes],
            vec![0x31; row_bytes],
        ]
        .concat()
    );
    assert!(vision.device_embeddings.is_none());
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

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.image_token_indices.as_slice(), &[0, 4]);
    assert_eq!(&*vision.host_embeddings(), &bytes[row_bytes..3 * row_bytes]);
    assert!(bridge.execute_model_with_calls().is_empty());
}

// ---- Qwen3.5 encoder ------------------------------------------------------

/// Signal-buffer size the fake MEF "declares"; production reads the real
/// (weights-dependent) value from the MEF the same way.
const QWEN_SIGNAL_BYTES: u64 = 4096;

/// Build a [`Qwen3_5Encoder`] over the fake bridge with a canned
/// `qwen3_5_vision` introspection answer, mirroring the `--vision-mef-path`
/// load seam for the Qwen family.
fn setup_qwen() -> (FakeBridge, Qwen3_5Encoder) {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let compiled = bridge.load_mef("/fake/qwen-vision.mef");
    let model = bridge.init_mef(&compiled);
    bridge.set_named_submodel_input_info(
        "qwen3_5_vision",
        QWEN3_5_VISION_INPUT_SLOTS,
        QWEN_SIGNAL_BYTES,
    );
    let encoder = Qwen3_5Encoder::new(&mut bridge, compiled, model);
    (bridge, encoder)
}

/// Toy single-image launch: a 2x2 raw patch grid (4 patches, `patch_dim` 6),
/// merging to 1 soft token.
fn toy_qwen_inputs() -> QwenVisionInputs {
    QwenVisionInputs {
        pixel_values: vec![0.0; 4 * 6],
        weights: vec![0.25; 4 * 4],
        indices: vec![0; 4 * 4],
        vision_position_ids: vec![0; 4 * 2],
        max_grid_size: 2,
        grid_thw: vec![1, 2, 2],
        cu_seqlens: vec![0, 4],
        max_seqlen: 4,
        num_patches: 4,
        // A still image is t == 1, the one case where patch rows (t*h*w) and
        // position rows (h*w) coincide.
        num_position_rows: 4,
        num_soft_tokens: 1,
    }
}

fn qwen_source() -> EmbeddingSource {
    EmbeddingSource::QwenPatches(Arc::new(toy_qwen_inputs()))
}

/// One-image [`RequestImage`] over `toy_qwen_inputs()`'s single soft token,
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
fn qwen_encoder_sizes_the_signal_buffer_from_the_mef_on_device_0() {
    let (bridge, _encoder) = setup_qwen();
    let alloc = bridge
        .alloc_calls()
        .into_iter()
        .find(|c| c.name == "_vision_signal_buffer")
        .expect("signal buffer allocated at construction");
    assert_eq!(alloc.shape, vec![i64::try_from(QWEN_SIGNAL_BYTES).unwrap()]);
    assert_eq!(alloc.dtype, Dtype::Uint8);
    assert_eq!(alloc.device_index, 0, "encoder is a device-0 submodel");
}

#[test]
#[should_panic(expected = "graph ABI drift")]
fn qwen_encoder_rejects_a_drifted_input_count() {
    let mut bridge = FakeBridge::new();
    let compiled = bridge.load_mef("/fake/qwen-vision.mef");
    let model = bridge.init_mef(&compiled);
    // An 8-input answer is what a pre-signal-buffer (or otherwise drifted)
    // export would declare.
    bridge.set_named_submodel_input_info("qwen3_5_vision", 8, QWEN_SIGNAL_BYTES);
    let _ = Qwen3_5Encoder::new(&mut bridge, compiled, model);
}

#[test]
#[should_panic(expected = "cannot introspect")]
fn qwen_encoder_requires_introspection_to_size_the_signal_buffer() {
    let mut bridge = FakeBridge::new();
    let compiled = bridge.load_mef("/fake/qwen-vision.mef");
    let model = bridge.init_mef(&compiled);
    let _ = Qwen3_5Encoder::new(&mut bridge, compiled, model);
}

#[test]
fn qwen_encode_wires_nine_inputs_in_graph_order_with_shapes_and_dtypes() {
    let (mut bridge, mut encoder) = setup_qwen();
    let expected = install_output_tokens(&bridge, 0xAB, 1);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![qwen_request_image(11)]);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

    // The map is sized for exactly the nine graph inputs.
    let map_calls = bridge.create_input_map_calls();
    assert_eq!(map_calls.len(), 1);
    assert_eq!(map_calls[0].num_slots, QWEN3_5_VISION_INPUT_SLOTS);

    // Six device tensors uploaded with the measured shapes + dtypes.
    let allocs = bridge.alloc_calls();
    let by_name = |n: &str| {
        allocs
            .iter()
            .find(|c| c.name == n)
            .unwrap_or_else(|| panic!("upload for {n} missing; saw {allocs:?}"))
    };
    let pixels = staged(&bridge, 0);
    assert_eq!(pixels.shape, vec![4, 6]);
    assert_eq!(pixels.dtype, Dtype::Float32);
    let weights = staged(&bridge, 1);
    assert_eq!(weights.shape, vec![4, 4, 1]);
    assert_eq!(weights.dtype, Dtype::Float32);
    let indices = staged(&bridge, 2);
    assert_eq!(indices.shape, vec![4, 4]);
    assert_eq!(indices.dtype, Dtype::Int64);
    let pos = staged(&bridge, 3);
    assert_eq!(pos.shape, vec![4, 2]);
    assert_eq!(pos.dtype, Dtype::Int32);
    let grid = staged(&bridge, 5);
    assert_eq!(grid.shape, vec![1, 3]);
    assert_eq!(grid.dtype, Dtype::Int64);
    let cu = staged(&bridge, 6);
    assert_eq!(cu.shape, vec![2]);
    assert_eq!(cu.dtype, Dtype::Uint32);

    // Device slots wired in graph order, including the persistent signal
    // buffer at slot 8 (the tensor allocated at construction).
    let device_slots: Vec<usize> = bridge
        .wire_slot_calls()
        .iter()
        .map(|w| w.slot_idx)
        .collect();
    assert_eq!(device_slots, vec![0, 1, 2, 3, 5, 6, 8]);
    let signal = by_name("_vision_signal_buffer");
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
    assert_eq!(vision.embeddings, expected);
    assert!(vision.device_embeddings.is_some());
    assert_eq!(cache.lock().unwrap().lookup(11).unwrap().rows, 1);
}

#[test]
fn qwen_multi_image_misses_encode_one_forward_per_image() {
    let (mut bridge, mut encoder) = setup_qwen();
    let expected = install_output_tokens(&bridge, 0xCD, 1);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![qwen_request_image(1), qwen_request_image(2)]);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

    assert_eq!(
        bridge.execute_model_with_calls().len(),
        2,
        "qwen encodes one forward per unique miss image"
    );
    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.embeddings.len(), 2 * expected.len());
    assert!(
        vision.device_embeddings.is_none(),
        "a multi-forward encode cannot wire one packed device output",
    );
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

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

    assert_eq!(batch.vision.as_ref().unwrap().embeddings, cached);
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

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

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
#[should_panic(expected = "non-QwenPatches")]
fn qwen_encoder_rejects_a_gemma_source() {
    // Registry family and ingest pipeline disagreeing is a wiring bug that
    // must fail loudly, never a silent wrong-graph launch.
    let (mut bridge, mut encoder) = setup_qwen();
    install_output(&bridge, 0xAB);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![request_image(7, patches_source())]);
    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);
}

#[test]
#[should_panic(expected = "non-Patches")]
fn gemma_encoder_rejects_a_qwen_source() {
    let (mut bridge, mut exec) = setup();
    install_output(&bridge, 0xAB);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![qwen_request_image(7)]);
    fill_batch_vision(&mut bridge, &mut exec, &cache, HIDDEN, &mut batch);
}

#[test]
fn qwen_clip_partial_window_preserves_full_cache_entry() {
    let (mut bridge, mut encoder) = setup_qwen();
    let expected_bytes = install_distinct_output(&bridge, &[0x11, 0x22]);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut inputs = toy_qwen_inputs();
    inputs.pixel_values = vec![0.0; 8 * 6];
    inputs.vision_position_ids = vec![0; 8 * 2];
    inputs.grid_thw = vec![2, 2, 2];
    inputs.cu_seqlens = vec![0, 4, 8];
    inputs.max_seqlen = 4;
    inputs.num_patches = 8;
    inputs.num_soft_tokens = 2;
    let mut image = request_image(7, EmbeddingSource::QwenPatches(Arc::new(inputs)));
    image.image_token_indices = smallvec![3, 8];
    image.grid = engine_core::request::MediaGrid::VideoClip { t: 2, h: 1, w: 1 };
    let mut batch = vision_window(vec![image], 6, 10);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.rows, 1);
    assert_eq!(vision.image_token_indices.as_slice(), &[2]);
    assert_eq!(
        vision.embeddings,
        expected_bytes[HIDDEN * Dtype::Bfloat16.size_bytes()..]
    );
    assert!(vision.device_embeddings.is_none());
    assert_eq!(
        cache.lock().unwrap().lookup(7).unwrap().bytes.as_ref(),
        expected_bytes
    );
    assert_eq!(bridge.execute_model_with_calls().len(), 1);
}

// ---- MiniMax-M3 ------------------------------------------------------------

/// The recorded single-device `minimax_m3_vision` output: bf16 rows of the
/// language hidden size on device 0.
fn m3_output(device: u64, width: u64) -> DeclaredTensor {
    DeclaredTensor {
        dtype: Dtype::Bfloat16,
        shape: Some(vec![None, Some(width)]),
        device: Some(DeclaredDevice::Gpu(device)),
    }
}

/// A fake vision MEF declaring `inputs` inputs (the CPU scalars four bytes
/// each) and `outputs`, and the encoder built over it.
fn m3_encoder_over(
    inputs: usize,
    outputs: Option<Vec<DeclaredTensor>>,
) -> (FakeBridge, Result<MiniMaxM3Encoder, String>) {
    let mut bridge = FakeBridge::new().with_execute_recording();
    let compiled = bridge.load_mef("/fake/m3-vision.mef");
    let model = bridge.init_mef(&compiled);
    bridge.set_named_submodel_input_info(MINIMAX_M3_VISION_SUBMODEL_NAME, inputs, 4);
    if let Some(outputs) = outputs {
        bridge.set_submodel_tensors(
            MINIMAX_M3_VISION_SUBMODEL_NAME,
            TensorSide::Outputs,
            outputs,
        );
    }
    let encoder = MiniMaxM3Encoder::new(&bridge, compiled, model, HIDDEN);
    (bridge, encoder)
}

fn setup_m3() -> (FakeBridge, MiniMaxM3Encoder) {
    let (bridge, encoder) = m3_encoder_over(
        MINIMAX_M3_VISION_INPUT_SLOTS,
        Some(vec![m3_output(0, HIDDEN as u64)]),
    );
    (bridge, encoder.expect("the recorded ABI is accepted"))
}

/// A 2x2-patch item (one embedding row) whose patch rows are all `fill`.
fn toy_m3_inputs(fill: u16) -> M3VisionInputs {
    M3VisionInputs::from_grid(vec![fill; 4 * PATCH_DIM], [1, 2, 2]).unwrap()
}

fn m3_request_image(content_key: i64, fill: u16, at: i32) -> RequestImage {
    RequestImage {
        content_key,
        image_token_indices: smallvec![at],
        num_tokens: 1,
        source: EmbeddingSource::MiniMaxPatches(Arc::new(toy_m3_inputs(fill))),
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

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

    let map_calls = bridge.create_input_map_calls();
    assert_eq!(map_calls.len(), 1);
    assert_eq!(map_calls[0].num_slots, MINIMAX_M3_VISION_INPUT_SLOTS);

    let pixels = staged(&bridge, 0);
    assert_eq!(pixels.shape, vec![4, PATCH_DIM as i64]);
    assert_eq!(pixels.dtype, Dtype::Bfloat16);
    assert_eq!(pixels.device_index, 0, "the tower runs on device 0");
    let pos = staged(&bridge, 1);
    assert_eq!(pos.shape, vec![4, 3]);
    assert_eq!(pos.dtype, Dtype::Int32);
    let cu = staged(&bridge, 3);
    assert_eq!(cu.shape, vec![2], "one segment: [0, 4]");
    assert_eq!(cu.dtype, Dtype::Uint32);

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
    assert_eq!(vision.embeddings, expected);
    assert!(
        vision.device_embeddings.is_some(),
        "a one-launch encode wires its output directly"
    );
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

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

    assert_eq!(bridge.execute_model_with_calls().len(), 1);
    assert_eq!(staged(&bridge, 0).shape, vec![12, PATCH_DIM as i64]);
    assert_eq!(staged(&bridge, 1).shape, vec![12, 3]);
    assert_eq!(staged(&bridge, 3).shape, vec![4], "three segments");
    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.embeddings, expected);
    assert!(vision.device_embeddings.is_some());
    let row = HIDDEN * Dtype::Bfloat16.size_bytes();
    for (i, key) in [1, 2, 3].into_iter().enumerate() {
        let mut cache = cache.lock().unwrap();
        let hit = cache.lookup(key).unwrap();
        assert_eq!(
            &hit.bytes[..],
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
    let mut encoder = encoder.with_launch_patch_budget(8);
    let expected = install_output_tokens(&bridge, 0x5A, 2);
    let cache = Mutex::new(VisionEmbeddingCache::new(1 << 20));
    let mut batch = vision_batch(vec![
        m3_request_image(1, 1, 3),
        m3_request_image(2, 2, 7),
        m3_request_image(3, 3, 9),
        m3_request_image(4, 4, 11),
    ]);

    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

    assert_eq!(
        bridge.execute_model_with_calls().len(),
        2,
        "four 4-patch items under an 8-patch budget"
    );
    let vision = batch.vision.as_ref().unwrap();
    assert_eq!(vision.embeddings, [expected.clone(), expected].concat());
    assert!(vision.device_embeddings.is_none());
    assert!((1..=4).all(|key| cache.lock().unwrap().lookup(key).is_some()));
}

#[test]
fn m3_encoder_refuses_a_two_device_vision_export() {
    let (_, encoder) = m3_encoder_over(
        MINIMAX_M3_VISION_INPUT_SLOTS,
        Some(vec![
            m3_output(0, HIDDEN as u64),
            m3_output(1, HIDDEN as u64),
        ]),
    );
    let err = encoder.err().expect("two outputs are refused");
    assert!(
        err.contains("2 outputs") && err.contains("--device-ids 0"),
        "{err}"
    );
}

#[test]
fn m3_encoder_refuses_a_drifted_abi() {
    let (_, encoder) = m3_encoder_over(4, Some(vec![m3_output(0, HIDDEN as u64)]));
    let err = encoder.err().expect("a 4-input graph is refused");
    assert!(err.contains("graph ABI drift"), "{err}");

    for output in [
        m3_output(0, HIDDEN as u64 + 1),
        m3_output(1, HIDDEN as u64),
        DeclaredTensor {
            dtype: Dtype::Float32,
            ..m3_output(0, HIDDEN as u64)
        },
    ] {
        let (_, encoder) = m3_encoder_over(MINIMAX_M3_VISION_INPUT_SLOTS, Some(vec![output]));
        let err = encoder.err().expect("a mismatched output is refused");
        assert!(err.contains("declares its output"), "{err}");
    }
}

#[test]
fn m3_encoder_requires_introspection() {
    let (_, encoder) = m3_encoder_over(MINIMAX_M3_VISION_INPUT_SLOTS, None);
    let err = encoder.err().expect("an opaque MEF is refused");
    assert!(err.contains("cannot introspect"), "{err}");
}

#[test]
#[should_panic(expected = "non-MiniMaxPatches")]
fn m3_encoder_rejects_a_qwen_source() {
    let (mut bridge, mut encoder) = setup_m3();
    install_output(&bridge, 0xAB);
    let cache = Mutex::new(VisionEmbeddingCache::new(1024));
    let mut batch = vision_batch(vec![qwen_request_image(7)]);
    fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);
}
