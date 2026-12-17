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
//! Vision encoder executors: one planned from a pipeline artifact's vision
//! tree, and one per model family for a bare vision MEF.
//!
//! [`PlannedVisionEncoder`] serves an artifact's vision graph with no
//! per-model code: it packs a batch's misses into launches by each input
//! group's kind (`engine_core::vision_plan`), wires every slot as the plan
//! binds it, and reads the embeddings output. A bare vision MEF records no
//! tree, so it is served by its family's encoder below.
//!
//! [`VisionEncoder`] is the seam: each family owns its compiled vision MEF
//! (`gen_mef --vision-output`) and its graph's input packing, because the
//! families are different graphs, not variations of one — [`Gemma4Encoder`]
//! drives Gemma-4's 5-input pooled-patch tower, [`Qwen3_5Encoder`] drives
//! Qwen3.5's 9-input dynamic-resolution `NaViT` (bilinear position-embedding
//! interpolation plus an unconditional signal-buffer input),
//! [`MiniMaxM3Encoder`] drives MiniMax-M3's 5-input varlen CLIP tower, packing
//! a batch's misses into ragged launches. A new family adds an implementation
//! without touching the others.
//!
//! Each encode hands one launch's output to its consumer (a
//! [`LaunchSink`]) before issuing the next launch, so only one launch's
//! output is ever live on device 0.
//!
//! [`fill_batch_vision`] is the family-agnostic per-batch assembly the
//! executor's prefill path calls: for every image on the batch's prefilling
//! rows it serves the rows from the [`VisionEmbeddingCache`] or encodes on a
//! miss via the bound encoder. Eligible single-device batches whose rows are
//! all fresh encoder misses wire the packed device output directly into the
//! language graph. Cache hits, mixed hit/miss batches, duplicate-key misses,
//! key conflicts, partial-image chunks, [`EmbeddingSource::HostBytes`], and
//! TP fanout concatenate active host rows into [`VisionBatchInputs::embeddings`] in the scheduler's
//! scatter-index order.
//!
//! Phase-1 simplifications, on purpose:
//! - **Host-resident cache.** Fresh misses still D2H-copy host bytes to fill
//!   the embedding cache. The direct device path skips the later embedding H2D
//!   only when the packed output already matches the language forward's rows.
//! - **A bare vision MEF runs on device 0, even at TP.** It is the
//!   single-device export; the encoder runs on device 0 and the
//!   inject path replicates its host-resident output into every rank's
//!   buffers. `Config::validate_for_model` rejects `> 1` device for models
//!   without a verified TP ABI (`tp_servable`). A planned encoder runs on
//!   every device its plan names, as MAX exports it, and is read on device 0.
//!
//! Vision runs prefill-only: decode steps carry `ReadyBatch::vision = None`
//! and never touch these executors. A MAX runtime failure inside the encode
//! panics the process via the bridge's status checks, exactly like a language
//! forward failure; malformed per-image inputs fail the loud shape asserts
//! below rather than being dropped.

use std::{
    borrow::Cow,
    collections::HashMap,
    ops::Range,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, PoisonError},
    time::Instant,
};

use engine_batch::{Binding, Device};
use engine_core::{
    CompiledModelHandle, DeclaredDevice, DeviceVisionEmbeddings, Dtype, EmbeddingSource,
    ModelHandle, ReadyBatch, RequestId, RuntimeBridge, TensorHandle, TensorMapHandle, TensorSide,
    VisionEmbeddingCache,
    device_rows::DeviceRowsCopy,
    kv_manager::KvImageLayout,
    phase,
    phase::Phase,
    ready_batch::HostRowsCopy,
    request::MediaGrid,
    vision_plan::{VISION_LAUNCH_ROW_BUDGET, VisionInputs, VisionLaunch, VisionPlan},
};
use engine_telemetry::metrics::EncodedItems;
use tracing::warn;
use vision_preprocess::{M3VisionInputs, M3VisionLaunch, PreprocessedImage, QwenVisionInputs};

use crate::{
    graph_input_stager::{Input, stage_fresh_into},
    vision_arena,
};

/// Exported name of the Gemma-4 vision submodel inside the vision MEF.
/// `gen_mef --vision-output` writes a single-submodel MEF under this name;
/// the executor initializes it BY NAME (not submodel 0) so a fused MEF
/// bundling additional graphs keeps working.
pub const GEMMA4_VISION_SUBMODEL_NAME: &str = "gemma4_vision";

/// Exported name of the Qwen3.5 vision submodel inside the vision MEF.
pub const QWEN3_5_VISION_SUBMODEL_NAME: &str = "qwen3_5_vision";

/// Exported name of the MiniMax-M3 vision submodel inside the vision MEF.
pub const MINIMAX_M3_VISION_SUBMODEL_NAME: &str = "minimax_m3_vision";

/// Number of inputs the Gemma-4 vision graph declares: four device tensors
/// plus the `max_seq_len` CPU scalar.
pub const GEMMA4_VISION_INPUT_SLOTS: usize = 5;

/// Number of inputs the Qwen3.5 vision graph declares at one device: eight
/// host-packed tensors plus the engine-owned signal buffer, which the graph
/// declares even at a single device (unlike Gemma-4's).
pub const QWEN3_5_VISION_INPUT_SLOTS: usize = 9;

/// One family's cache-miss encode: one host bf16 byte buffer per source
/// image, in input order, plus the packed device output when a SINGLE
/// forward produced the concatenation of `per_image` in order (the fast-path
/// precondition; [`fill_batch_vision`] still applies its own layout checks
/// before wiring it).
#[derive(Default)]
pub struct EncodedMisses {
    /// `[rows_i, hidden]` bf16 bytes per source image, in input order.
    pub per_image: Vec<Arc<[u8]>>,
    /// Device-resident packed output covering exactly the concatenation of
    /// `per_image`, or `None` when the encode ran as multiple forwards.
    pub device_output: Option<TensorHandle>,
}

/// A consumer of one vision launch's output. An encoder hands each launch's
/// device-resident output to [`LaunchSink::take`] before it issues the next
/// launch, so a consumer that parks the rows somewhere else never holds two
/// launches' worth of device memory at once.
pub trait LaunchSink {
    /// Takes one launch's `output`, whose `[rows, hidden]` bf16 rows split
    /// per item by `item_rows`, in launch order. `only` says this launch is
    /// the encode's one and only launch, so `output` covers exactly the
    /// concatenation of every item's rows.
    ///
    /// # Panics
    /// Panics on the same preprocess/MEF contract breaks as
    /// [`VisionEncoder::encode_misses`] when the output cannot be read back
    /// or split.
    fn take(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output: TensorHandle,
        item_rows: &[usize],
        only: bool,
    );
}

impl LaunchSink for EncodedMisses {
    fn take(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output: TensorHandle,
        item_rows: &[usize],
        only: bool,
    ) {
        let host_bytes = {
            phase!(Phase::ExecVisionEncode);
            read_embeddings(rt, &output)
        };
        {
            phase!(Phase::ExecVisionSplit);
            self.per_image.extend(split_rows(&host_bytes, item_rows));
        }
        // Only one launch's output is the concatenation of every item.
        if only {
            self.device_output = Some(output);
        }
    }
}

/// A model family's vision encoder: owns the compiled vision MEF handles and
/// the family's graph input packing. Implementations must accept exactly the
/// [`EmbeddingSource`] variant their family's ingest pipeline produces and
/// panic on any other — a mismatch means the registry's vision family and the
/// media path disagree, a wiring bug, never a client error.
pub trait VisionEncoder: Send {
    /// Encodes the batch's unique cache-miss images.
    ///
    /// # Panics
    /// Panics on an empty source list, a source of the wrong family, or a
    /// preprocess/MEF contract break (shape asserts, missing graph output).
    fn encode_misses(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
    ) -> EncodedMisses;

    /// Whether [`VisionEncoder::launch_misses`] hands its launches to a
    /// sink. The scheduler reserves arena pages for an image only when it
    /// does, so a family whose encode cannot consume a device-resident
    /// output must keep the default.
    fn launches_on_device(&self) -> bool {
        false
    }

    /// Encodes the batch's unique cache-miss images, handing each launch's
    /// output to `sink` before the next launch issues. Returns whether this
    /// encoder launches through a sink at all; `false` leaves `sink`
    /// untouched and the caller falls back to [`Self::encode_misses`].
    ///
    /// # Panics
    /// Panics on the same contract breaks as [`Self::encode_misses`] when it
    /// returns `true`.
    fn launch_misses(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        _batch_id: u64,
        _sources: &[&EmbeddingSource],
        _sink: &mut dyn LaunchSink,
    ) -> bool {
        false
    }
}

/// Vision-graph input slot layout. Order matches `Gemma4VisionModel
/// .input_types()` (MAX #90015 replaced the dense f32 `pool_weights` matrix
/// with the int32 `pool_gather_index`). Centralized as the single guardrail
/// against silent graph-ABI drift, mirroring `GemmaMtpInputSlot`.
#[derive(Clone, Copy)]
enum VisionInputSlot {
    /// `[total_patches, patch_dim]` bf16 — flattened pixel patches.
    PatchesFlat = 0,
    /// `[total_patches, 2]` i32 — per-patch (x, y) grid positions.
    PixelPositionIds = 1,
    /// `[num_images + 1]` u32 — prefix-sum of patches per image.
    CuSeqlens = 2,
    /// `[num_soft_tokens, max_pool_patches]` i32 — pooling gather table.
    PoolGatherIndex = 3,
    /// Rank-0 u32 CPU scalar — vision graph's max sequence length.
    MaxSeqLen = 4,
}

impl VisionInputSlot {
    const fn idx(self) -> usize {
        self as usize
    }
}

const _: () = assert!(GEMMA4_VISION_INPUT_SLOTS == VisionInputSlot::MaxSeqLen.idx() + 1);

/// Qwen3.5 vision-graph input slot layout. Order matches
/// `Qwen3_5Model._build_vision_graph` (`qwen3_5/model.py`): the eight packed
/// inputs in `QwenVisionInputs` field order, then the signal buffer. Slots 4
/// and 7 are CPU-resident (`DeviceRef.CPU()` in the graph); the rest live on
/// device 0.
#[derive(Clone, Copy)]
enum QwenVisionInputSlot {
    /// `[N, patch_dim]` f32 — merge-shuffled pixel patches.
    PixelValues = 0,
    /// `[4, P, 1]` f32 — bilinear position-embedding weights, where `P` is
    /// the SPATIAL row count `sum(h * w)`, shorter than `N` for a clip.
    BilinearWeights = 1,
    /// `[4, P]` i64 — bilinear neighbor indices.
    BilinearIndices = 2,
    /// `[N, 2]` i32 — per-patch `(h, w)` positions, merge-shuffled order.
    VisionPositionIds = 3,
    /// Rank-0 i32 CPU scalar — largest grid side over the launch's images.
    MaxGridSize = 4,
    /// `[n_images, 3]` i64 — raw-patch-unit `(t, h, w)` rows.
    GridThw = 5,
    /// `[n_images + 1]` u32 — zero-prefixed cumulative patch counts.
    CuSeqlens = 6,
    /// `[1]` u32 CPU tensor — largest per-image patch count.
    MaxSeqlen = 7,
    /// `[signal_bytes]` u8 device-0 buffer, sized from the MEF (the size is
    /// weights-dependent); declared even at a single device.
    SignalBuffer = 8,
}

impl QwenVisionInputSlot {
    const fn idx(self) -> usize {
        self as usize
    }
}

const _: () = assert!(QWEN3_5_VISION_INPUT_SLOTS == QwenVisionInputSlot::SignalBuffer.idx() + 1);

/// Number of inputs the MiniMax-M3 vision graph declares, at any export
/// device count: three device tensors and two CPU scalars.
pub const MINIMAX_M3_VISION_INPUT_SLOTS: usize = 5;

/// The most patch rows one MiniMax-M3 launch packs: the largest single item
/// (16,384 embedding rows at the 3584 tier, one attention segment of 65,536
/// patches), so every item fits a launch whole. A burst of misses past it
/// runs as several launches.
pub const MINIMAX_M3_LAUNCH_PATCH_BUDGET: usize = 65_536;

const _: () =
    assert!(MINIMAX_M3_LAUNCH_PATCH_BUDGET >= 16_384 * vision_preprocess::minimax::PATCHES_PER_ROW);

/// MiniMax-M3 vision-graph input slot layout, `MiniMaxM3Model
/// ._build_vision_graph` order (`max_private/minimax_m3/model.py`), pinned by
/// `engine-core/tests/testdata/m3_vision_contract.json`. Slots 2 and 4 are
/// CPU-resident; the rest live on device 0.
#[derive(Clone, Copy)]
enum MiniMaxVisionInputSlot {
    /// `[N, 1176]` bf16 — patch rows in merge-block order.
    PixelValues = 0,
    /// `[N, 3]` i32 — `(t, h, w)` rotary positions.
    PosIds = 1,
    /// Rank-0 i32 CPU scalar — largest position plus one.
    MaxGridSize = 2,
    /// `[segments + 1]` u32 — zero-prefixed attention segment ends.
    CuSeqlens = 3,
    /// `[1]` u32 CPU tensor — longest attention segment.
    MaxSeqlen = 4,
}

impl MiniMaxVisionInputSlot {
    const fn idx(self) -> usize {
        self as usize
    }
}

const _: () = assert!(MINIMAX_M3_VISION_INPUT_SLOTS == MiniMaxVisionInputSlot::MaxSeqlen.idx() + 1);

/// The output tensor name the vision graph publishes its embeddings under.
const OUTPUT_IMAGE_EMBEDDINGS: &str = "output0";

#[derive(Default)]
struct VisionBatchStats {
    total_items: u64,
    encoded: EncodedItems,
    cached_items: u64,
    passthrough_items: u64,
    encoded_tokens: u64,
    encoding_time_ms: f64,
}

impl VisionBatchStats {
    fn record(self) {
        engine_telemetry::metrics::record_vision_encoder_batch(
            self.total_items,
            self.encoded,
            self.cached_items,
            self.passthrough_items,
            self.encoded_tokens,
            self.encoding_time_ms,
        );
    }
}

/// MAX-backed Gemma-4 vision encoder. The compiled handle must outlive the
/// model handle (the MAX runtime requires the compiled program to stay alive
/// while the initialized model is in use); field declaration order matches
/// Rust drop order, so `model_handle` drops first.
pub struct Gemma4Encoder {
    /// Initialized [`GEMMA4_VISION_SUBMODEL_NAME`] model handle. Drops before
    /// `compiled_handle`.
    model_handle: ModelHandle,
    /// Compiled vision MEF. Drops last.
    compiled_handle: CompiledModelHandle,
    /// Most patch rows one launch packs; see [`GEMMA4_LAUNCH_PATCH_BUDGET`].
    launch_patch_budget: usize,
}

/// The most patch rows one Gemma-4 launch packs: 26 images at the family's
/// 2,520-patch ceiling. The encoder's activations scale with the launch and
/// Gemma-4 reserves no device memory for them, so a burst of misses runs as
/// several launches rather than one sized by the burst.
pub const GEMMA4_LAUNCH_PATCH_BUDGET: usize = 65_536;

struct PackedVisionInputs {
    patches: Vec<u8>,
    num_patches: usize,
    patch_dim: usize,
    pixel_position_ids: Vec<i32>,
    cu_seqlens: Vec<u32>,
    pool_gather_index: Vec<i32>,
    num_soft_tokens: usize,
    max_pool_patches: usize,
    max_seq_len: u32,
    per_image_tokens: Vec<usize>,
}

impl PackedVisionInputs {
    fn from_images(images: &[&PreprocessedImage]) -> Self {
        assert!(
            !images.is_empty(),
            "encode_batch requires at least one image"
        );
        let patch_dim = images[0].patch_dim;
        let max_pool_patches = images
            .iter()
            .map(|image| image.max_pool_patches)
            .max()
            .unwrap_or(1);
        let total_patches = images.iter().map(|image| image.num_patches).sum();
        let total_soft_tokens = images.iter().map(|image| image.num_soft_tokens).sum();

        let mut patches =
            Vec::with_capacity(total_patches * patch_dim * Dtype::Bfloat16.size_bytes());
        let mut pixel_position_ids = Vec::with_capacity(total_patches * 2);
        let mut cu_seqlens = Vec::with_capacity(images.len() + 1);
        let sentinel =
            i32::try_from(total_patches).expect("batched vision patch count fits in i32");
        let mut pool_gather_index = vec![sentinel; total_soft_tokens * max_pool_patches];
        let mut per_image_tokens = Vec::with_capacity(images.len());

        cu_seqlens.push(0);
        let mut patch_offset = 0usize;
        let mut token_offset = 0usize;
        let mut max_seq_len = 0u32;
        for image in images {
            validate_image_input(image);
            assert_eq!(
                image.patch_dim, patch_dim,
                "batched vision encode requires a uniform patch_dim"
            );
            patches.extend_from_slice(&image.patches);
            pixel_position_ids.extend_from_slice(&image.pixel_position_ids);
            patch_offset += image.num_patches;
            cu_seqlens
                .push(u32::try_from(patch_offset).expect("batched vision patch count fits in u32"));
            max_seq_len = max_seq_len.max(image.max_seq_len);
            per_image_tokens.push(image.num_soft_tokens);

            let image_sentinel =
                i32::try_from(image.num_patches).expect("image patch count fits in i32");
            let image_patch_offset = i32::try_from(patch_offset - image.num_patches)
                .expect("batched vision patch offset fits in i32");
            for row in 0..image.num_soft_tokens {
                for col in 0..image.max_pool_patches {
                    let src = image.pool_gather_index[row * image.max_pool_patches + col];
                    if src != image_sentinel {
                        pool_gather_index[(token_offset + row) * max_pool_patches + col] =
                            src + image_patch_offset;
                    }
                }
            }
            token_offset += image.num_soft_tokens;
        }

        Self {
            patches,
            num_patches: total_patches,
            patch_dim,
            pixel_position_ids,
            cu_seqlens,
            pool_gather_index,
            num_soft_tokens: total_soft_tokens,
            max_pool_patches,
            max_seq_len,
            per_image_tokens,
        }
    }
}

fn validate_image_input(image: &PreprocessedImage) {
    assert_eq!(
        image.patches.len(),
        image.num_patches * image.patch_dim * Dtype::Bfloat16.size_bytes(),
        "patches byte length must be num_patches * patch_dim * 2 (bf16)",
    );
    assert_eq!(
        image.pixel_position_ids.len(),
        image.num_patches * 2,
        "pixel_position_ids must hold (x, y) per patch",
    );
    assert_eq!(
        image.pool_gather_index.len(),
        image.num_soft_tokens * image.max_pool_patches,
        "pool_gather_index must be [num_soft_tokens, max_pool_patches]",
    );
    assert_eq!(
        image.cu_seqlens.as_slice(),
        &[
            0,
            u32::try_from(image.num_patches).expect("image patch count fits in u32"),
        ],
        "each preprocessed image must carry single-image cu_seqlens [0, num_patches]",
    );
}

fn shape_dim(value: usize, name: &str) -> i64 {
    i64::try_from(value).unwrap_or_else(|_| panic!("{name} fits in i64"))
}

impl Gemma4Encoder {
    /// Wire an already-loaded compiled vision MEF and its initialized model
    /// handle. The executor's init path (`--vision-mef-path`) calls
    /// `rt.load_mef` +
    /// `rt.init_mef_with_weights_named(GEMMA4_VISION_SUBMODEL_NAME, ...)`
    /// and hands the resulting handles here, mirroring how the fused
    /// spec adapter is wired in `Executor::initialize`.
    #[must_use]
    pub fn new(compiled: CompiledModelHandle, model: ModelHandle) -> Self {
        Self {
            model_handle: model,
            compiled_handle: compiled,
            launch_patch_budget: GEMMA4_LAUNCH_PATCH_BUDGET,
        }
    }

    /// Caps launches at `patches` patch rows instead of
    /// [`GEMMA4_LAUNCH_PATCH_BUDGET`], so tests can split a burst without
    /// megabytes of rows.
    #[must_use]
    pub fn with_launch_patch_budget(mut self, patches: usize) -> Self {
        assert!(patches > 0, "a launch must hold at least one patch");
        self.launch_patch_budget = patches;
        self
    }

    /// Runs the vision encoder over one preprocessed image and returns the
    /// `image_embeddings` output as host bf16 bytes
    /// (`[num_soft_tokens, hidden]` row-major).
    ///
    /// # Panics
    /// Panics on a `PreprocessedImage` whose buffer lengths disagree with its
    /// declared geometry, or when the graph output cannot be read back —
    /// both indicate a preprocess/MEF contract break, never a client error.
    // Patch/token counts are bounded by the model's patch budget; the i64
    // casts for the MAX C ABI cannot wrap.
    #[allow(clippy::cast_possible_wrap)]
    pub fn encode(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        image: &PreprocessedImage,
    ) -> Arc<[u8]> {
        self.encode_batch(rt, batch_id, &[image])
            .pop()
            .expect("single-image batch returns one embedding")
    }

    /// Runs the vision encoder over the cache-miss images in one packed call.
    ///
    /// Returns one host bf16 byte buffer per input image, preserving input order.
    ///
    /// # Panics
    /// Panics on an empty image list, inconsistent image geometry, or when the
    /// graph output cannot be split evenly by the packed soft-token count.
    #[allow(clippy::cast_possible_wrap)]
    pub fn encode_batch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        images: &[&PreprocessedImage],
    ) -> Vec<Arc<[u8]>> {
        let packed = PackedVisionInputs::from_images(images);
        let output = self.execute_packed(rt, batch_id, &packed);
        let host_bytes = {
            phase!(Phase::ExecVisionEncode);
            read_embeddings(rt, &output)
        };
        split_packed_embeddings(&host_bytes, &packed)
    }

    fn execute_packed(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        packed: &PackedVisionInputs,
    ) -> TensorHandle {
        // Times the launch (uploads, execute); the caller times the readback
        // under the same phase, so a profile can split vision TTFT into
        // encoder time vs demux/decode/preprocess.
        phase!(Phase::ExecVisionEncode);
        // Keep the compiled program alive across the execute below.
        let _ = &self.compiled_handle;

        let total_patches = shape_dim(packed.num_patches, "total_patches");
        let patch_dim = shape_dim(packed.patch_dim, "patch_dim");

        let mut max_seq_len = packed.max_seq_len;

        let mut map = rt.create_input_map(GEMMA4_VISION_INPUT_SLOTS);
        // One send for every input (a copy per wide input, one for the small
        // ones); the buffers live until the blocking readback below has
        // returned.
        let _staged = stage_fresh_into(
            rt,
            "_vision",
            &mut map,
            &[
                Input::new(VisionInputSlot::PatchesFlat.idx(), &[0], &packed.patches)
                    .typed(Dtype::Bfloat16)
                    .shaped(&[total_patches, patch_dim]),
                Input::new(
                    VisionInputSlot::PixelPositionIds.idx(),
                    &[0],
                    &packed.pixel_position_ids,
                )
                .shaped(&[total_patches, 2]),
                Input::new(VisionInputSlot::CuSeqlens.idx(), &[0], &packed.cu_seqlens),
                Input::new(
                    VisionInputSlot::PoolGatherIndex.idx(),
                    &[0],
                    &packed.pool_gather_index,
                )
                .shaped(&[
                    shape_dim(packed.num_soft_tokens, "num_soft_tokens"),
                    shape_dim(packed.max_pool_patches, "max_pool_patches"),
                ]),
            ],
        );
        // SAFETY: `max_seq_len` outlives `map` (both drop at end of scope,
        // locals drop in reverse declaration order, so `map` drops first).
        unsafe {
            rt.wire_scalar_slot(
                &mut map,
                VisionInputSlot::MaxSeqLen.idx(),
                std::ptr::from_mut::<u32>(&mut max_seq_len).cast::<u8>(),
                &[],
                Dtype::Uint32,
            );
        }

        let mut output_map = rt.execute_model_with(batch_id, &self.model_handle, &mut map);
        embeddings_output(rt, &mut output_map)
    }

    /// Runs the batch's misses as packed launches, handing each launch's
    /// output to `sink` before the next launch packs, so only one launch's
    /// output is live on device 0.
    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
        sink: &mut dyn LaunchSink,
    ) {
        assert!(!sources.is_empty(), "encode_misses requires sources");
        let images: Vec<&PreprocessedImage> = sources
            .iter()
            .map(|source| match source {
                EmbeddingSource::Patches(pre) => pre.as_ref(),
                other => panic!(
                    "Gemma-4 vision encoder received a non-Patches source \
                     ({other:?}); the registry's vision family and the media \
                     ingest pipeline disagree"
                ),
            })
            .collect();
        let launches = launch_ranges(
            images.iter().map(|image| image.num_patches),
            self.launch_patch_budget,
        );
        let only = launches.len() == 1;
        for range in launches {
            let packed = PackedVisionInputs::from_images(&images[range]);
            let output = self.execute_packed(rt, batch_id, &packed);
            sink.take(rt, output, &packed.per_image_tokens, only);
        }
    }
}

/// The vision encoder, bound from the artifact's plan of its graph. One
/// launch packs as many of a batch's misses as fit its row budget, each item
/// its own attention segment, so items never attend to each other and a
/// launch is the same computation as one launch per item.
pub struct PlannedVisionEncoder {
    /// Initialized vision model handle. Drops before `compiled_handle`.
    model_handle: ModelHandle,
    /// Compiled vision MEF. Drops last.
    compiled_handle: CompiledModelHandle,
    plan: Arc<VisionPlan>,
    /// The engine-owned allreduce signal buffers, by input slot, which the
    /// graph declares even at one device.
    signals: Vec<(usize, TensorHandle)>,
    /// Rows of the packing anchor one launch may hold; an item larger than
    /// this still runs, alone.
    launch_rows: usize,
}

impl PlannedVisionEncoder {
    /// Wires an already-loaded vision MEF and its initialized model handle,
    /// allocating each signal buffer its plan declares on its own device.
    ///
    /// # Panics
    /// When a signal buffer's declared size is not static.
    #[must_use]
    pub fn new(
        rt: &mut dyn RuntimeBridge,
        compiled: CompiledModelHandle,
        model: ModelHandle,
        plan: Arc<VisionPlan>,
    ) -> Self {
        let signals = plan
            .inputs
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.binding == Binding::Persistent)
            .map(|(i, slot)| {
                let bytes = plan.static_bytes(i).unwrap_or_else(|| {
                    panic!("{}: a signal buffer's size must be static", slot.path)
                });
                let bytes = i64::try_from(bytes).expect("signal buffer size fits in i64");
                (
                    i,
                    rt.alloc_signal_buffer_on("_vision_signal_buffer", bytes, gpu(slot.device)),
                )
            })
            .collect();
        Self {
            model_handle: model,
            compiled_handle: compiled,
            plan,
            signals,
            launch_rows: VISION_LAUNCH_ROW_BUDGET,
        }
    }

    /// Caps launches at `rows` anchor rows instead of
    /// [`VISION_LAUNCH_ROW_BUDGET`], so tests can split a burst without
    /// megabytes of rows.
    #[must_use]
    pub fn with_launch_rows(mut self, rows: usize) -> Self {
        assert!(rows > 0, "a launch must hold at least one row");
        self.launch_rows = rows;
        self
    }

    /// Runs one packed launch and returns its output tensor.
    fn execute_launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        launch: &mut VisionLaunch,
    ) -> TensorHandle {
        phase!(Phase::ExecVisionEncode);
        // Keep the compiled program alive across the execute below.
        let _ = &self.compiled_handle;
        // Uploads drop after `map`, which borrows them.
        let mut uploads = Vec::with_capacity(self.plan.inputs.len());
        let mut map = rt.create_input_map(self.plan.inputs.len());
        for (i, slot) in self.plan.inputs.iter().enumerate() {
            match slot.binding {
                Binding::Persistent => {
                    let (_, signal) = self
                        .signals
                        .iter()
                        .find(|(s, _)| *s == i)
                        .expect("every persistent slot has a signal buffer");
                    rt.wire_slot(&mut map, i, signal);
                }
                Binding::DeviceView => {
                    let tensor = &launch.tensors[&slot.name];
                    let shape: Vec<i64> = tensor
                        .shape
                        .iter()
                        .map(|&d| i64::try_from(d).expect("dim fits in i64"))
                        .collect();
                    let upload = rt.upload_to_gpu_on(
                        &slot.path,
                        &tensor.bytes,
                        &shape,
                        tensor.dtype,
                        gpu(slot.device),
                    );
                    rt.wire_slot(&mut map, i, &upload);
                    uploads.push(upload);
                }
                Binding::HostScalar => {
                    let tensor = launch
                        .tensors
                        .get_mut(&slot.name)
                        .expect("the plan packs every field");
                    let shape: Vec<i64> = tensor
                        .shape
                        .iter()
                        .map(|&d| i64::try_from(d).expect("dim fits in i64"))
                        .collect();
                    // SAFETY: `launch` outlives `map`, which drops at the end
                    // of this function.
                    unsafe {
                        rt.wire_scalar_slot(
                            &mut map,
                            i,
                            tensor.bytes.as_mut_ptr(),
                            &shape,
                            tensor.dtype,
                        );
                    }
                }
                Binding::Read => unreachable!("an input slot is never read"),
            }
        }
        let mut output_map = rt.execute_model_with(batch_id, &self.model_handle, &mut map);
        embeddings_output(rt, &mut output_map)
    }

    /// Runs the batch's misses as planned launches, handing each launch's
    /// output to `sink` before the next launch packs, so only one launch's
    /// output is live on device 0.
    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
        sink: &mut dyn LaunchSink,
    ) {
        assert!(!sources.is_empty(), "encode_misses requires sources");
        // A bare-MEF ingest's family-typed inputs convert to the named tensors
        // the plan packs.
        let owned: Vec<Cow<'_, VisionInputs>> = sources
            .iter()
            .map(|source| match source {
                EmbeddingSource::Inputs(inputs) => Cow::Borrowed(inputs.as_ref()),
                EmbeddingSource::Patches(image) => {
                    Cow::Owned(VisionInputs::from(PreprocessedImage::clone(image)))
                }
                EmbeddingSource::QwenPatches(inputs) => {
                    Cow::Owned(VisionInputs::from(inputs.as_ref()))
                }
                EmbeddingSource::MiniMaxPatches(inputs) => {
                    Cow::Owned(VisionInputs::from(inputs.as_ref()))
                }
                other => panic!("the vision encoder received a source it cannot encode: {other:?}"),
            })
            .collect();
        let items: Vec<&VisionInputs> = owned.iter().map(AsRef::as_ref).collect();
        let launches = self.plan.launches(&items, self.launch_rows);
        let only = launches.len() == 1;
        for range in launches {
            let mut launch = {
                phase!(Phase::ExecVisionPack);
                self.plan
                    .pack(&items[range])
                    .unwrap_or_else(|err| panic!("ingest built an unpackable vision item: {err}"))
            };
            let output = self.execute_launch(rt, batch_id, &mut launch);
            sink.take(rt, output, &launch.item_rows, only);
        }
    }
}

impl VisionEncoder for PlannedVisionEncoder {
    fn encode_misses(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
    ) -> EncodedMisses {
        let mut misses = EncodedMisses::default();
        self.launch(rt, batch_id, sources, &mut misses);
        misses
    }

    fn launch_misses(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
        sink: &mut dyn LaunchSink,
    ) -> bool {
        self.launch(rt, batch_id, sources, sink);
        true
    }

    fn launches_on_device(&self) -> bool {
        true
    }
}

/// The accelerator a slot's tensor lives on.
fn gpu(device: Device) -> usize {
    match device {
        Device::Gpu(d) => d as usize,
        Device::Cpu => 0,
    }
}

/// Pulls the vision graph's [`OUTPUT_IMAGE_EMBEDDINGS`] tensor out of an
/// execute's output map: the device-resident `[rows, hidden]` bf16 output.
/// Shared by every family: whatever the graphs' inputs look like, the output
/// contract is the same `output0`.
fn embeddings_output(rt: &mut dyn RuntimeBridge, output_map: &mut TensorMapHandle) -> TensorHandle {
    let output = rt.get_tensor_from_map(output_map, OUTPUT_IMAGE_EMBEDDINGS);
    assert!(
        !output.is_null(),
        "vision graph output {OUTPUT_IMAGE_EMBEDDINGS:?} missing from the execute output map",
    );
    output
}

/// Reads the embeddings tensor back to the host as its bf16 bytes, for cache
/// fill. The D2H copy synchronizes on the forward, so the caller's per-run
/// inputs may drop once this returns.
fn read_embeddings(rt: &mut dyn RuntimeBridge, output: &TensorHandle) -> Vec<u8> {
    let host = rt.copy_tensor_to_host(output);
    assert!(!host.is_null(), "vision embeddings D2H copy failed");
    let num_elements = rt.tensor_num_elements(&host);
    let dtype = rt.tensor_dtype(&host);
    assert_eq!(
        dtype,
        Dtype::Bfloat16,
        "vision embeddings must be bf16, got {dtype:?}",
    );
    // SAFETY: `raw` points at `num_elements * 2` bytes owned by `host`,
    // which stays alive until after the copy below.
    let raw = unsafe { rt.tensor_data(&host) };
    assert!(!raw.is_null(), "vision embeddings tensor data is null");
    let byte_len = num_elements * dtype.size_bytes();
    // SAFETY: see above; the slice is copied out before `host` drops.
    unsafe { std::slice::from_raw_parts(raw, byte_len) }.to_vec()
}

impl VisionEncoder for Gemma4Encoder {
    fn encode_misses(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
    ) -> EncodedMisses {
        let mut misses = EncodedMisses::default();
        self.launch(rt, batch_id, sources, &mut misses);
        misses
    }

    fn launch_misses(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
        sink: &mut dyn LaunchSink,
    ) -> bool {
        self.launch(rt, batch_id, sources, sink);
        true
    }

    fn launches_on_device(&self) -> bool {
        true
    }
}

/// MAX-backed Qwen3.5 vision encoder. Same handle-lifetime contract as
/// [`Gemma4Encoder`]: `model_handle` drops before `compiled_handle`.
pub struct Qwen3_5Encoder {
    /// Initialized [`QWEN3_5_VISION_SUBMODEL_NAME`] model handle.
    model_handle: ModelHandle,
    /// Compiled vision MEF. Drops last.
    compiled_handle: CompiledModelHandle,
    /// Device-0 comm buffer wired at [`QwenVisionInputSlot::SignalBuffer`] on
    /// every launch. Allocated once at construction, sized from the MEF's own
    /// declaration — the size is weights-dependent, so hardcoding it would
    /// silently break on the next checkpoint.
    signal_buffer: TensorHandle,
}

impl Qwen3_5Encoder {
    /// Wires an already-loaded compiled vision MEF and its initialized model
    /// handle, then sizes and allocates the persistent signal buffer from the
    /// MEF's declared input specs.
    ///
    /// # Panics
    /// Panics when the submodel's input specs cannot be introspected (the
    /// signal buffer cannot be sized without them) or when the declared input
    /// count disagrees with [`QWEN3_5_VISION_INPUT_SLOTS`] (graph ABI drift —
    /// running anyway would wire tensors into the wrong slots).
    #[must_use]
    pub fn new(
        rt: &mut dyn RuntimeBridge,
        compiled: CompiledModelHandle,
        model: ModelHandle,
    ) -> Self {
        let (num_inputs, signal_bytes) = rt
            .named_submodel_input_info(
                &compiled,
                QWEN3_5_VISION_SUBMODEL_NAME,
                QwenVisionInputSlot::SignalBuffer.idx(),
            )
            .unwrap_or_else(|| {
                panic!(
                    "cannot introspect the {QWEN3_5_VISION_SUBMODEL_NAME:?} submodel's \
                     input specs, so its signal buffer cannot be sized; is \
                     --vision-mef-path a Qwen3.5 vision export from this commit?"
                )
            });
        assert_eq!(
            num_inputs, QWEN3_5_VISION_INPUT_SLOTS,
            "{QWEN3_5_VISION_SUBMODEL_NAME:?} declares {num_inputs} inputs; this \
             executor wires {QWEN3_5_VISION_INPUT_SLOTS} (graph ABI drift, or a \
             multi-device vision export — the engine needs the --device-ids 0 one)",
        );
        assert!(
            signal_bytes > 0,
            "{QWEN3_5_VISION_SUBMODEL_NAME:?} reports a 0-byte signal input; a \
             real signal buffer is never empty",
        );
        let signal_buffer = rt.alloc_signal_buffer_on(
            "_vision_signal_buffer",
            i64::try_from(signal_bytes).expect("vision signal-buffer size fits in i64"),
            0,
        );
        Self {
            model_handle: model,
            compiled_handle: compiled,
            signal_buffer,
        }
    }

    /// Runs the vision graph over one image's packed inputs, returning the
    /// device-resident output tensor.
    // Patch counts are bounded by the profile's pixel budget; the i64 casts
    // for the MAX C ABI cannot wrap.
    #[allow(clippy::cast_possible_wrap)]
    #[allow(clippy::too_many_lines)] // A flat upload/wire list, one slot each.
    fn encode_one(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        inputs: &QwenVisionInputs,
    ) -> TensorHandle {
        phase!(Phase::ExecVisionEncode);
        // Keep the compiled program alive across the execute below.
        let _ = &self.compiled_handle;
        validate_qwen_inputs(inputs);

        // Two distinct row counts, and uploading either buffer under the other
        // reads past its end: `n` is the PATCH rows (sum t*h*w), `n_pos` the
        // SPATIAL rows (sum h*w). They coincide only when every t is 1, so a
        // single `n` here declared a clip's 4x16 bilinear buffers as 4x32 and
        // the tower gathered on whatever followed them in memory.
        let n = shape_dim(inputs.num_patches, "num_patches");
        let n_pos = shape_dim(inputs.num_position_rows, "num_position_rows");
        let n_images = shape_dim(inputs.grid_thw.len() / 3, "grid_thw rows");
        let patch_dim = shape_dim(inputs.pixel_values.len() / inputs.num_patches, "patch_dim");

        let mut max_grid_size = inputs.max_grid_size;
        let mut max_seqlen = inputs.max_seqlen;

        let mut map = rt.create_input_map(QWEN3_5_VISION_INPUT_SLOTS);
        let _staged = stage_fresh_into(
            rt,
            "_vision",
            &mut map,
            &[
                Input::new(
                    QwenVisionInputSlot::PixelValues.idx(),
                    &[0],
                    &inputs.pixel_values,
                )
                .shaped(&[n, patch_dim]),
                Input::new(
                    QwenVisionInputSlot::BilinearWeights.idx(),
                    &[0],
                    &inputs.weights,
                )
                .shaped(&[4, n_pos, 1]),
                Input::new(
                    QwenVisionInputSlot::BilinearIndices.idx(),
                    &[0],
                    &inputs.indices,
                )
                .shaped(&[4, n_pos]),
                Input::new(
                    QwenVisionInputSlot::VisionPositionIds.idx(),
                    &[0],
                    &inputs.vision_position_ids,
                )
                .shaped(&[n, 2]),
                Input::new(QwenVisionInputSlot::GridThw.idx(), &[0], &inputs.grid_thw)
                    .shaped(&[n_images, 3]),
                Input::new(
                    QwenVisionInputSlot::CuSeqlens.idx(),
                    &[0],
                    &inputs.cu_seqlens,
                ),
            ],
        );
        // SAFETY (both): the scalars outlive `map` (locals drop in reverse
        // declaration order, so `map` drops first).
        unsafe {
            rt.wire_scalar_slot(
                &mut map,
                QwenVisionInputSlot::MaxGridSize.idx(),
                std::ptr::from_mut::<i32>(&mut max_grid_size).cast::<u8>(),
                &[],
                Dtype::Int32,
            );
        }
        unsafe {
            rt.wire_scalar_slot(
                &mut map,
                QwenVisionInputSlot::MaxSeqlen.idx(),
                std::ptr::from_mut::<u32>(&mut max_seqlen).cast::<u8>(),
                &[1],
                Dtype::Uint32,
            );
        }
        rt.wire_slot(
            &mut map,
            QwenVisionInputSlot::SignalBuffer.idx(),
            &self.signal_buffer,
        );

        let mut output_map = rt.execute_model_with(batch_id, &self.model_handle, &mut map);
        embeddings_output(rt, &mut output_map)
    }

    /// Runs the batch's misses one forward per image, handing each launch's
    /// output to `sink` before the next image launches, so only one launch's
    /// output is live on device 0.
    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
        sink: &mut dyn LaunchSink,
    ) {
        assert!(!sources.is_empty(), "encode_misses requires sources");
        // One forward per image. Ingest packs each image as its own launch,
        // and re-packing several images into one launch means re-deriving
        // the quadrant-major bilinear-table interleave here.
        // TODO(qwen-vision-bringup): pack a batch's misses into one launch
        // once multi-image miss batches show up in profiles; the embedding
        // cache already bounds the cost to one launch per first-seen image.
        let only = sources.len() == 1;
        for source in sources {
            let EmbeddingSource::QwenPatches(inputs) = source else {
                panic!(
                    "Qwen3.5 vision encoder received a non-QwenPatches source \
                     ({source:?}); the registry's vision family and the media \
                     ingest pipeline disagree"
                )
            };
            let output = self.encode_one(rt, batch_id, inputs);
            sink.take(
                rt,
                output,
                std::slice::from_ref(&inputs.num_soft_tokens),
                only,
            );
        }
    }
}

/// Loud shape asserts on one image's packed inputs; a disagreement here is a
/// preprocess/ingest contract break, never a client error (ingest already
/// rejected malformed payloads).
fn validate_qwen_inputs(inputs: &QwenVisionInputs) {
    assert!(
        inputs.num_patches > 0,
        "qwen vision inputs carry no patches"
    );
    assert_eq!(
        inputs.pixel_values.len() % inputs.num_patches,
        0,
        "pixel_values must be [num_patches, patch_dim]",
    );
    // Against the SPATIAL row count, not the patch count: the bilinear tables
    // interpolate the position grid once per frame, so a clip's are shorter
    // than its patch rows and `vision.spatial_merge` replicates them across the
    // temporal slices. Asserting against `num_patches` here would panic on
    // every video request while being right for every image.
    assert_eq!(
        inputs.weights.len(),
        4 * inputs.num_position_rows,
        "bilinear weights must be [4, num_position_rows, 1]",
    );
    assert_eq!(
        inputs.indices.len(),
        4 * inputs.num_position_rows,
        "bilinear indices must be [4, num_position_rows]",
    );
    assert_eq!(
        inputs.vision_position_ids.len(),
        2 * inputs.num_patches,
        "vision_position_ids must be [num_patches, 2]",
    );
    assert!(
        inputs.grid_thw.len().is_multiple_of(3) && !inputs.grid_thw.is_empty(),
        "grid_thw must be [n_images, 3]",
    );
    // One entry per TEMPORAL PATCH, not per item: the reference's
    // `get_seqlens` repeats each grid's `h * w` by its `t`, so a clip
    // contributes `t` attention windows rather than one. Equal to the item
    // count only when every `t` is 1, which is why an image-only assertion
    // held here for so long.
    let temporal_windows: usize = inputs
        .grid_thw
        .as_chunks::<3>()
        .0
        .iter()
        .map(|g| usize::try_from(g[0]).expect("grid t is non-negative"))
        .sum();
    assert_eq!(
        inputs.cu_seqlens.len(),
        temporal_windows + 1,
        "cu_seqlens must be zero-prefixed with one entry per temporal patch",
    );
    assert_eq!(
        inputs.cu_seqlens.last().copied(),
        Some(u32::try_from(inputs.num_patches).expect("patch count fits in u32")),
        "cu_seqlens must sum to num_patches",
    );
}

impl VisionEncoder for Qwen3_5Encoder {
    fn encode_misses(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
    ) -> EncodedMisses {
        let mut misses = EncodedMisses::default();
        self.launch(rt, batch_id, sources, &mut misses);
        misses
    }

    fn launch_misses(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
        sink: &mut dyn LaunchSink,
    ) -> bool {
        self.launch(rt, batch_id, sources, sink);
        true
    }

    fn launches_on_device(&self) -> bool {
        true
    }
}

/// MAX-backed MiniMax-M3 vision encoder. Same handle-lifetime contract as
/// [`Gemma4Encoder`]: `model_handle` drops before `compiled_handle`.
///
/// One launch packs as many of a batch's misses as fit its patch budget, each
/// item its own attention segment (`cu_seqlens`), so items never attend to
/// each other and a launch is numerically the same computation as one launch
/// per item.
pub struct MiniMaxM3Encoder {
    /// Initialized [`MINIMAX_M3_VISION_SUBMODEL_NAME`] model handle.
    model_handle: ModelHandle,
    /// Compiled vision MEF. Drops last.
    compiled_handle: CompiledModelHandle,
    /// Patch rows one launch may hold; an item larger than this still runs,
    /// alone.
    launch_patch_budget: usize,
}

impl MiniMaxM3Encoder {
    /// Wires an already-loaded vision MEF after checking its declared ABI
    /// against what this encoder wires: five inputs whose two CPU scalars
    /// (`max_grid_size`, `max_seqlen`) are four bytes each, and exactly one
    /// bf16 `[rows, hidden_size]` output on device 0.
    ///
    /// # Errors
    ///
    /// Describes the disagreement when the submodel cannot be introspected or
    /// declares another ABI. That includes a vision MEF exported at more than
    /// one device: it takes the same inputs but copies its output to every
    /// device, and the engine needs the single-device export (it fans the
    /// rows out to every rank itself).
    pub fn new(
        rt: &dyn RuntimeBridge,
        compiled: CompiledModelHandle,
        model: ModelHandle,
        hidden_size: usize,
    ) -> Result<Self, String> {
        check_minimax_m3_vision_abi(rt, &compiled, hidden_size)?;
        Ok(Self {
            model_handle: model,
            compiled_handle: compiled,
            launch_patch_budget: MINIMAX_M3_LAUNCH_PATCH_BUDGET,
        })
    }

    /// Caps launches at `patches` patch rows instead of
    /// [`MINIMAX_M3_LAUNCH_PATCH_BUDGET`], so tests can split a burst
    /// without megabytes of rows. Serving keeps the default: below it, the
    /// largest item would run alone in every launch.
    #[must_use]
    pub fn with_launch_patch_budget(mut self, patches: usize) -> Self {
        assert!(patches > 0, "a launch must hold at least one patch");
        self.launch_patch_budget = patches;
        self
    }

    /// Runs one packed launch and returns its `output0` tensor.
    fn execute_launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        launch: &M3VisionLaunch,
    ) -> TensorHandle {
        phase!(Phase::ExecVisionEncode);
        // Keep the compiled program alive across the execute below.
        let _ = &self.compiled_handle;
        let n = shape_dim(launch.num_patches, "num_patches");
        let patch_dim = shape_dim(vision_preprocess::minimax::PATCH_DIM, "patch_dim");

        let mut max_grid_size = launch.max_grid_size;
        let mut max_seqlen = launch.max_seqlen;

        let mut map = rt.create_input_map(MINIMAX_M3_VISION_INPUT_SLOTS);
        // The lengths were checked by `M3VisionLaunch::pack`.
        let _staged = stage_fresh_into(
            rt,
            "_vision",
            &mut map,
            &[
                Input::new(
                    MiniMaxVisionInputSlot::PixelValues.idx(),
                    &[0],
                    &launch.pixel_values,
                )
                .typed(Dtype::Bfloat16)
                .shaped(&[n, patch_dim]),
                Input::new(MiniMaxVisionInputSlot::PosIds.idx(), &[0], &launch.pos_ids)
                    .shaped(&[n, 3]),
                Input::new(
                    MiniMaxVisionInputSlot::CuSeqlens.idx(),
                    &[0],
                    &launch.cu_seqlens,
                ),
            ],
        );
        // SAFETY (both): the scalars outlive `map` (locals drop in reverse
        // declaration order, so `map` drops first).
        unsafe {
            rt.wire_scalar_slot(
                &mut map,
                MiniMaxVisionInputSlot::MaxGridSize.idx(),
                std::ptr::from_mut::<i32>(&mut max_grid_size).cast::<u8>(),
                &[],
                Dtype::Int32,
            );
        }
        unsafe {
            rt.wire_scalar_slot(
                &mut map,
                MiniMaxVisionInputSlot::MaxSeqlen.idx(),
                std::ptr::from_mut::<u32>(&mut max_seqlen).cast::<u8>(),
                &[1],
                Dtype::Uint32,
            );
        }

        let mut output_map = rt.execute_model_with(batch_id, &self.model_handle, &mut map);
        embeddings_output(rt, &mut output_map)
    }

    /// Runs the batch's misses as packed launches, handing each launch's
    /// output to `sink` before the next launch packs, so only one launch's
    /// output is live on device 0.
    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
        sink: &mut dyn LaunchSink,
    ) {
        assert!(!sources.is_empty(), "encode_misses requires sources");
        let items: Vec<&M3VisionInputs> = sources
            .iter()
            .map(|source| match source {
                EmbeddingSource::MiniMaxPatches(inputs) => inputs.as_ref(),
                other => panic!(
                    "MiniMax-M3 vision encoder received a non-MiniMaxPatches source \
                     ({other:?}); the registry's vision family and the media ingest \
                     pipeline disagree"
                ),
            })
            .collect();
        let launches = launch_ranges(
            items.iter().map(|item| item.num_patches),
            self.launch_patch_budget,
        );
        let only = launches.len() == 1;
        for range in launches {
            let launch = {
                phase!(Phase::ExecVisionPack);
                M3VisionLaunch::pack(&items[range]).unwrap_or_else(|err| {
                    panic!("ingest built an unpackable M3 vision item: {err}")
                })
            };
            let output = self.execute_launch(rt, batch_id, &launch);
            sink.take(rt, output, &launch.item_rows, only);
        }
    }
}

/// The `minimax_m3_vision` checks [`MiniMaxM3Encoder::new`] documents.
fn check_minimax_m3_vision_abi(
    rt: &dyn RuntimeBridge,
    compiled: &CompiledModelHandle,
    hidden_size: usize,
) -> Result<(), String> {
    let name = MINIMAX_M3_VISION_SUBMODEL_NAME;
    let not_introspectable = || {
        format!(
            "cannot introspect the {name:?} submodel; is --vision-mef-path a MiniMax-M3 \
             vision export from this commit?"
        )
    };
    for (slot, what) in [
        (
            MiniMaxVisionInputSlot::MaxGridSize,
            "max_grid_size (a rank-0 int32)",
        ),
        (
            MiniMaxVisionInputSlot::MaxSeqlen,
            "max_seqlen (a [1] uint32)",
        ),
    ] {
        let (num_inputs, bytes) = rt
            .named_submodel_input_info(compiled, name, slot.idx())
            .ok_or_else(not_introspectable)?;
        if num_inputs != MINIMAX_M3_VISION_INPUT_SLOTS {
            return Err(format!(
                "{name:?} declares {num_inputs} inputs; this encoder wires \
                 {MINIMAX_M3_VISION_INPUT_SLOTS} (graph ABI drift)"
            ));
        }
        if bytes != 4 {
            return Err(format!(
                "{name:?} input {} is {bytes} bytes, but this encoder wires {what} there \
                 (graph ABI drift)",
                slot.idx(),
            ));
        }
    }
    check_single_device_embeddings_output(rt, compiled, name, hidden_size, not_introspectable)
}

/// Checks that submodel `name` declares exactly one output, a bf16
/// `[rows, hidden_size]` tensor on device 0: the embeddings
/// [`embeddings_output`] returns. `not_introspectable` words the family's
/// own hint for a submodel whose outputs cannot be read.
fn check_single_device_embeddings_output(
    rt: &dyn RuntimeBridge,
    compiled: &CompiledModelHandle,
    name: &str,
    hidden_size: usize,
    not_introspectable: impl FnOnce() -> String,
) -> Result<(), String> {
    let outputs = rt
        .submodel_tensors(compiled, Some(name), TensorSide::Outputs)
        .ok_or_else(not_introspectable)?;
    let [output] = outputs.as_slice() else {
        return Err(format!(
            "{name:?} declares {} outputs: a vision MEF exported at that many devices. The \
             engine runs the encoder on device 0 and copies its rows to every rank itself, \
             so it needs the single-device export (`gen_mef --device-ids 0`)",
            outputs.len(),
        ));
    };
    let hidden = u64::try_from(hidden_size).expect("hidden size fits in u64");
    let rows_by_hidden = matches!(
        output.shape.as_deref(),
        Some([_, Some(width)]) if *width == hidden
    );
    if output.dtype != Dtype::Bfloat16
        || !rows_by_hidden
        || output.device != Some(DeclaredDevice::Gpu(0))
    {
        return Err(format!(
            "{name:?} declares its output as {output:?}; this encoder reads a bf16 \
             [rows, {hidden_size}] tensor on device 0"
        ));
    }
    Ok(())
}

impl VisionEncoder for MiniMaxM3Encoder {
    // No `launch_misses`/`launches_on_device`: this family's ingest skips
    // pixel preprocessing only on a host-cache hit, so a launch handed to a
    // device-resident consumer cannot save the preprocessing a miss still
    // pays for.
    fn encode_misses(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
    ) -> EncodedMisses {
        let mut misses = EncodedMisses::default();
        self.launch(rt, batch_id, sources, &mut misses);
        misses
    }
}

/// Splits items with these patch counts into launches of whole items holding
/// at most `budget` patches each, in order; an item over the budget runs
/// alone. The greedy grouping of MAX's `_chunk_image_indices_by_token_budget`.
fn launch_ranges(
    item_patches: impl IntoIterator<Item = usize>,
    budget: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::new();
    let (mut start, mut patches, mut len) = (0, 0, 0);
    for (i, item) in item_patches.into_iter().enumerate() {
        if i > start && patches + item > budget {
            ranges.push(start..i);
            start = i;
            patches = 0;
        }
        patches += item;
        len = i + 1;
    }
    if start < len {
        ranges.push(start..len);
    }
    ranges
}

fn split_packed_embeddings(bytes: &[u8], packed: &PackedVisionInputs) -> Vec<Arc<[u8]>> {
    split_rows(bytes, &packed.per_image_tokens)
}

/// Splits a launch's `[sum(rows), hidden]` output into one buffer per item.
fn split_rows(bytes: &[u8], item_rows: &[usize]) -> Vec<Arc<[u8]>> {
    let total_rows: usize = item_rows.iter().sum();
    assert!(
        total_rows > 0,
        "batched vision encode requires at least one soft token"
    );
    assert_eq!(
        bytes.len() % total_rows,
        0,
        "vision embeddings byte length must divide by total soft-token rows"
    );
    let row_bytes = bytes.len() / total_rows;
    let mut offset = 0usize;
    item_rows
        .iter()
        .map(|&rows| {
            let len = rows * row_bytes;
            let out = Arc::from(&bytes[offset..offset + len]);
            offset += len;
            out
        })
        .collect()
}

/// Whether an item came from a video, as a sampled frame or a whole clip.
fn is_video(grid: MediaGrid) -> bool {
    matches!(grid, MediaGrid::VideoFrame | MediaGrid::VideoClip { .. })
}

struct MissedImage {
    dst_start: usize,
    full_len: usize,
    src_bytes: Range<usize>,
    rows: u32,
    content_key: i64,
    key_conflict: bool,
    source: EmbeddingSource,
    video: bool,
}

/// Where a fill serves the images the scheduler gave rows in the KV arena's
/// embedding leaf (`SequenceInfo::device_images`).
pub struct ArenaImages<'a> {
    pub layout: KvImageLayout,
    /// The leaf's view on every device, in registration order.
    pub views: &'a [TensorHandle],
    /// Marks an image's rows written, once its encode has been copied into
    /// its pages, so a later request's claim serves them.
    pub ready: &'a mut dyn FnMut(RequestId, i64),
}

/// A miss whose rows go into the pages the scheduler allocated for it.
struct ArenaMiss {
    request: RequestId,
    content_key: i64,
    rows: u32,
    active_rows: Range<usize>,
    dst_start: usize,
    src_bytes: Range<usize>,
    full_len: usize,
    pages: smallvec::SmallVec<[u32; 4]>,
    device_base: usize,
    source: EmbeddingSource,
    video: bool,
}

impl ArenaMiss {
    /// The same miss on the host path, for an encoder that cannot write it to
    /// the device. Its pages stay unwritten and free when its holds release.
    fn into_host(self) -> MissedImage {
        MissedImage {
            dst_start: self.dst_start,
            full_len: self.full_len,
            src_bytes: self.src_bytes,
            rows: self.rows,
            content_key: self.content_key,
            key_conflict: false,
            source: self.source,
            video: self.video,
        }
    }
}

/// The data-parallel replica of the batch's row `row`. `splits` holds each
/// replica's first row and then the batch size, and is empty on one replica.
fn replica_of_row(splits: &[usize], row: usize) -> usize {
    splits
        .windows(2)
        .position(|w| (w[0]..w[1]).contains(&row))
        .unwrap_or(0)
}

/// Writes each launch of the arena misses' encode into their pages as it
/// arrives, so at most one launch's output is live and nothing is read back.
struct ArenaSink<'a> {
    layout: &'a KvImageLayout,
    views: &'a [TensorHandle],
    row_bytes: usize,
    /// Per key and row count, in source order, one miss per data-parallel
    /// replica that misses it: each replica's pool gave that key its own
    /// pages.
    targets: Vec<Vec<&'a ArenaMiss>>,
    written: usize,
    stats: &'a mut VisionBatchStats,
}

impl LaunchSink for ArenaSink<'_> {
    fn take(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output: TensorHandle,
        item_rows: &[usize],
        _only: bool,
    ) {
        // Nothing reads the launch back, so check its shape here, as a
        // readback would.
        let dtype = rt.tensor_dtype(&output);
        assert_eq!(
            dtype,
            Dtype::Bfloat16,
            "vision embeddings must be bf16, got {dtype:?}",
        );
        let hidden = self.row_bytes / Dtype::Bfloat16.size_bytes();
        let rows: usize = item_rows.iter().sum();
        let elements = rt.tensor_num_elements(&output);
        assert_eq!(
            elements,
            rows * hidden,
            "vision encoder returned {elements} elements for {rows} rows of {hidden} bf16",
        );
        let mut host: Option<Vec<u8>> = None;
        let mut row_start = 0;
        for &count in item_rows {
            let targets = self
                .targets
                .get(self.written)
                .expect("batched vision encode must return one output per unique cache miss");
            let miss = targets[0];
            assert_eq!(
                count, miss.rows as usize,
                "vision encoder emitted {count} rows for content_key {} but the placeholder \
                 run expects {}",
                miss.content_key, miss.rows,
            );
            if miss.video {
                self.stats.encoded.video += 1;
            } else {
                self.stats.encoded.images += 1;
            }
            self.stats.encoded_tokens += u64::from(miss.rows);
            if let Some(dir) = embedding_dump_dir() {
                let bytes = host.get_or_insert_with(|| {
                    phase!(Phase::ExecVisionEncode);
                    read_embeddings(rt, &output)
                });
                let span = row_start * self.row_bytes..(row_start + count) * self.row_bytes;
                dump_embeddings(dir, miss.content_key, miss.rows, "", &bytes[span]);
            }
            for target in targets {
                vision_arena::write_rows(
                    rt,
                    self.layout,
                    self.row_bytes,
                    &target.pages,
                    &output,
                    row_start,
                    count,
                    target.device_base,
                    self.views,
                );
            }
            self.written += 1;
            row_start += count;
        }
    }
}

/// Encodes the arena misses once per key, straight into their pages on every
/// data-parallel replica that misses the key, marks each replica's image
/// ready, and places every miss's active rows with device copies.
/// Returns the misses for the host path when the encoder cannot write to the
/// device, which the scheduler avoids by allocating pages only for an encoder
/// that launches on the device.
#[allow(clippy::too_many_arguments)]
fn encode_into_arena(
    rt: &mut dyn RuntimeBridge,
    encoder: &mut dyn VisionEncoder,
    arena: &mut ArenaImages<'_>,
    stats: &mut VisionBatchStats,
    batch_id: u64,
    row_bytes: usize,
    device_rows: &mut Vec<DeviceRowsCopy>,
    misses: Vec<ArenaMiss>,
) -> Vec<MissedImage> {
    if misses.is_empty() {
        return Vec::new();
    }
    // One encode serves every miss of a key. Misses of a key on one replica
    // share its pages, but each data-parallel replica has its own pool and
    // pages, so the launch is written once per replica. Replicas can index
    // one key with different rows, so the rows are part of the group: a
    // launch is written only into pages sized for it.
    let mut group_of_key: HashMap<(i64, u32), usize> = HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, miss) in misses.iter().enumerate() {
        let key = (miss.content_key, miss.rows);
        let g = *group_of_key.entry(key).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        if groups[g]
            .iter()
            .all(|&j| misses[j].device_base != miss.device_base)
        {
            groups[g].push(i);
        }
    }
    let sources: Vec<&EmbeddingSource> = groups.iter().map(|g| &misses[g[0]].source).collect();
    let start = Instant::now();
    let mut sink = ArenaSink {
        layout: &arena.layout,
        views: arena.views,
        row_bytes,
        targets: groups
            .iter()
            .map(|g| g.iter().map(|&i| &misses[i]).collect())
            .collect(),
        written: 0,
        stats: &mut *stats,
    };
    if !encoder.launch_misses(rt, batch_id, &sources, &mut sink) {
        static WARNED: OnceLock<()> = OnceLock::new();
        WARNED.get_or_init(|| {
            warn!(
                "the vision encoder cannot write misses on the device; images given arena \
                 pages take the host path"
            );
        });
        return misses.into_iter().map(ArenaMiss::into_host).collect();
    }
    let written = sink.written;
    stats.encoding_time_ms += start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        written,
        groups.len(),
        "batched vision encode must return one output per unique cache miss"
    );
    for &i in groups.iter().flatten() {
        (arena.ready)(misses[i].request, misses[i].content_key);
    }
    for miss in &misses {
        phase!(Phase::ExecVisionCommit);
        device_rows.extend(vision_arena::hold_copies(
            &arena.layout,
            row_bytes,
            &miss.pages,
            miss.active_rows.clone(),
            miss.dst_start / row_bytes,
            miss.device_base,
        ));
    }
    Vec::new()
}

fn encode_missed_images(
    rt: &mut dyn RuntimeBridge,
    encoder: &mut dyn VisionEncoder,
    cache: &Mutex<VisionEmbeddingCache>,
    stats: &mut VisionBatchStats,
    batch_id: u64,
    embeddings: &mut [u8],
    misses: Vec<MissedImage>,
) -> Option<DeviceVisionEmbeddings> {
    if misses.is_empty() {
        return None;
    }
    let mut rep_by_key: HashMap<i64, usize> = HashMap::new();
    let mut rep_indices = Vec::new();
    let mut miss_reps = Vec::with_capacity(misses.len());
    for (i, miss) in misses.iter().enumerate() {
        let rep = if !miss.key_conflict && miss.content_key != 0 {
            *rep_by_key.entry(miss.content_key).or_insert_with(|| {
                rep_indices.push(i);
                rep_indices.len() - 1
            })
        } else {
            rep_indices.push(i);
            rep_indices.len() - 1
        };
        miss_reps.push(rep);
    }
    let sources: Vec<&EmbeddingSource> = rep_indices.iter().map(|&i| &misses[i].source).collect();
    let start = Instant::now();
    let EncodedMisses {
        per_image,
        device_output,
    } = encoder.encode_misses(rt, batch_id, &sources);
    stats.encoding_time_ms += start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        rep_indices.len(),
        per_image.len(),
        "batched vision encode must return one output per unique cache miss"
    );
    for (rep, &i) in rep_indices.iter().enumerate() {
        if misses[i].video {
            stats.encoded.video += 1;
        } else {
            stats.encoded.images += 1;
        }
        stats.encoded_tokens += u64::from(misses[i].rows);
        if let Some(dir) = embedding_dump_dir() {
            dump_embeddings(
                dir,
                misses[i].content_key,
                misses[i].rows,
                "",
                &per_image[rep],
            );
        }
    }
    let can_wire_packed_device_output = device_output.is_some()
        && rep_indices.len() == miss_reps.len()
        && misses.first().is_some_and(|miss| miss.dst_start == 0)
        && misses.iter().try_fold(0usize, |expected_start, miss| {
            (miss.dst_start == expected_start
                && !miss.key_conflict
                && miss.src_bytes == (0..miss.full_len))
                .then_some(expected_start + miss.src_bytes.len())
        }) == Some(embeddings.len());
    let miss_rows: usize = misses.iter().map(|miss| miss.rows as usize).sum();

    for (miss, rep) in misses.into_iter().zip(miss_reps) {
        phase!(Phase::ExecVisionCommit);
        let bytes = &per_image[rep];
        assert_eq!(
            bytes.len(),
            miss.full_len,
            "vision encoder emitted {} bytes for content_key {} but the \
             placeholder run expects {} bytes for {} rows",
            bytes.len(),
            miss.content_key,
            miss.full_len,
            miss.rows,
        );
        embeddings[miss.dst_start..miss.dst_start + miss.src_bytes.len()]
            .copy_from_slice(&bytes[miss.src_bytes]);
        if !miss.key_conflict {
            cache.lock().unwrap_or_else(PoisonError::into_inner).insert(
                miss.content_key,
                Arc::clone(bytes),
                miss.rows,
            );
        }
    }
    if can_wire_packed_device_output {
        // No dedup under `can_wire` (reps == misses), so the miss rows are
        // exactly the packed forward's output rows.
        let rows_usize = miss_rows;
        assert!(rows_usize > 0, "vision miss batch must contain rows");
        assert_eq!(
            embeddings.len() % (rows_usize * Dtype::Bfloat16.size_bytes()),
            0,
            "vision embedding bytes must divide evenly by rows",
        );
        let hidden = embeddings.len() / (rows_usize * Dtype::Bfloat16.size_bytes());
        Some(DeviceVisionEmbeddings {
            tensor: device_output.expect("checked by can_wire_packed_device_output"),
            rows: u32::try_from(rows_usize).expect("vision embedding rows fit in u32"),
            hidden: u32::try_from(hidden).expect("hidden size fits in u32"),
        })
    } else {
        None
    }
}

/// `MACH_VISION_EMBEDDING_DUMP_DIR`, read once: where freshly encoded rows,
/// and host rows a request brought, are written for parity checks.
fn embedding_dump_dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("MACH_VISION_EMBEDDING_DUMP_DIR").map(PathBuf::from))
        .as_deref()
}

/// Writes one item's raw `[rows, hidden]` bf16 bytes as
/// `<content_key>-<rows>rows<kind>.bf16`, where `kind` is empty for rows
/// encoded here and `.host` for host rows that came in with the request,
/// pulled from an encoder or sent inline. A failure is logged,
/// never fatal: this is a debug tap on the serving path.
fn dump_embeddings(dir: &Path, content_key: i64, rows: u32, kind: &str, bytes: &[u8]) {
    let path = dir.join(format!("{content_key}-{rows}rows{kind}.bf16"));
    if let Err(err) = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&path, bytes)) {
        warn!(%err, path = %path.display(), "could not dump vision embeddings");
    }
}

/// Fills `batch.vision.embeddings` for a vision-carrying batch: every image
/// on the batch's rows is served from `cache` or encoded via `encoder` on a
/// miss (then inserted in full). Only the rows in each sequence's
/// [`vision_window`](engine_core::SequenceInfo::vision_window) are
/// concatenated, in sequence-major, image-minor order to match the scheduler's
/// scatter indices.
/// Sets `VisionBatchInputs::hidden` from `hidden` (the language model's hidden
/// size). No-op for a text-only
/// batch (`batch.vision == None`).
///
/// A cache hit whose row count disagrees with the image's placeholder count
/// is NOT trusted: that case falls back to encoding this request's own bytes
/// (leaving the resident entry untouched) instead of asserting. Media ingest
/// verifies every wire `content_key` against the item's own bytes, so for
/// wire-ingested requests key and pixels agree by construction; this fallback
/// is defense-in-depth for an in-process submit that bypasses ingest, an
/// xxh3 collision, and the insert race with an in-flight batch (the scheduler
/// rejects a resident mismatch at prefill admission).
///
/// # Panics
/// Panics when the assembled rows disagree with the scheduler's
/// `VisionBatchInputs::rows`, when the encoder emits a row count disagreeing
/// with the placeholder run (media ingest already cross-checked the prompt
/// against this request's own pixels), or on an [`EmbeddingSource::Pull`]
/// source — each a contract break between scheduler, ingest, and encoder
/// that must fail loudly rather than let a media-blind prefill through. The
/// `Pull` arm is a backstop only: the scheduler already rejects `Pull` at
/// prefill admission (`EmbeddingPullUnsupported`), so a batch can only reach
/// it past a broken admission check.
pub fn fill_batch_vision(
    rt: &mut dyn RuntimeBridge,
    encoder: &mut dyn VisionEncoder,
    cache: &Mutex<VisionEmbeddingCache>,
    hidden: usize,
    batch: &mut ReadyBatch,
) {
    fill_batch_vision_in_arena(rt, encoder, cache, None, hidden, batch);
}

/// [`fill_batch_vision`] for an engine whose KV arena holds image rows. An
/// image the scheduler gave pages to is served from them: written rows become
/// [`DeviceRowsCopy`]s of its active rows, and unwritten ones are encoded
/// straight into the pages ([`encode_into_arena`]). Every other image takes
/// the host path.
#[allow(clippy::too_many_lines)]
pub fn fill_batch_vision_in_arena(
    rt: &mut dyn RuntimeBridge,
    encoder: &mut dyn VisionEncoder,
    cache: &Mutex<VisionEmbeddingCache>,
    arena: Option<&mut ArenaImages<'_>>,
    hidden: usize,
    batch: &mut ReadyBatch,
) {
    let Some(vision) = batch.vision.as_mut() else {
        return;
    };
    let row_bytes = hidden * Dtype::Bfloat16.size_bytes();
    let total_bytes = vision.rows as usize * row_bytes;
    let mut embeddings = vec![0u8; total_bytes];
    let mut offset = 0;
    let mut misses = Vec::new();
    let mut arena_misses = Vec::new();
    let mut device_rows = Vec::new();
    let mut host_rows = Vec::new();
    let mut stats = VisionBatchStats::default();
    for (row, seq) in batch.sequences.iter().enumerate() {
        let window = seq.vision_window();
        for (image, img) in seq.images.iter().enumerate() {
            let active_rows = img.active_rows(window.start, window.end);
            if active_rows.is_empty() {
                continue;
            }
            stats.total_items += 1;
            let rows = img.num_tokens as usize;
            let full_len = rows * row_bytes;
            let src_bytes = active_rows.start * row_bytes..active_rows.end * row_bytes;
            let len = src_bytes.len();
            assert!(
                offset + len <= total_bytes,
                "batch vision rows overflow VisionBatchInputs::rows ({}); \
                 scheduler scatter indices and sequence images diverged",
                vision.rows,
            );
            // The scheduler allocates pages only for images this engine
            // encodes, so rows that came with the request keep their own path.
            if let Some(arena) = arena.as_deref()
                && let Some(hold) = seq.device_images.get(image).and_then(Option::as_ref)
                && img.source.needs_encoder()
            {
                let device_base = replica_of_row(&batch.data_parallel_splits, row)
                    * arena.layout.devices as usize;
                if hold.ready {
                    stats.cached_items += 1;
                    device_rows.extend(vision_arena::hold_copies(
                        &arena.layout,
                        row_bytes,
                        &hold.pages,
                        active_rows,
                        offset / row_bytes,
                        device_base,
                    ));
                } else {
                    arena_misses.push(ArenaMiss {
                        request: seq.id,
                        content_key: img.content_key,
                        rows: img.num_tokens,
                        active_rows,
                        dst_start: offset,
                        src_bytes,
                        full_len,
                        pages: hold.pages.clone(),
                        device_base,
                        source: img.source.clone(),
                        video: is_video(img.grid),
                    });
                }
                offset += len;
                continue;
            }
            let dst = &mut embeddings[offset..offset + len];
            // A hit with mismatched rows means the key names different
            // pixels than this request's (see the function docs for how that
            // can still happen): fall through to encode this request's own
            // bytes and leave the resident entry alone. `insert` never
            // replaces a resident key, so skipping it below only avoids
            // refreshing the wrong entry's recency.
            let mut key_conflict = false;
            // The cache mutex is taken per lookup and per insert, NEVER
            // across an encode: the scheduler contends on it from its async
            // task (acquire at admission, release at request exit), and an
            // encode is a GPU forward ending in a D2H sync — holding the
            // lock across it would park an async worker (and every unrelated
            // future on it) for the whole round trip. `insert` reconciles
            // ref counts from the scheduler's registered refs under the
            // cache's own lock, so nothing here depends on lookup and insert
            // sharing one critical section. The executor runs on a single
            // thread, so a key still encodes at most once at a time; if a
            // second executor thread ever appears, two concurrent misses on
            // one key may both encode, and `insert` (which never replaces a
            // resident entry) keeps the first result — an acceptable
            // duplicate encode, not a correctness hazard.
            let cached: Option<Arc<[u8]>> = {
                let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
                match cache.lookup(img.content_key) {
                    Some(hit) if hit.rows as usize == rows => Some(Arc::clone(&hit.bytes)),
                    Some(hit) => {
                        warn!(
                            content_key = img.content_key,
                            cached_rows = hit.rows,
                            expected_rows = rows,
                            "vision cache hit has mismatched rows (content_key \
                             reused across different images); re-encoding this \
                             request's own image"
                        );
                        key_conflict = true;
                        None
                    }
                    None => None,
                }
            };
            if let Some(bytes) = cached {
                stats.cached_items += 1;
                assert_eq!(bytes.len(), full_len, "cached vision embedding byte count");
                dst.copy_from_slice(&bytes[src_bytes.clone()]);
            } else {
                match &img.source {
                    // Family-typed encoder inputs: whether the bound encoder
                    // accepts the variant is its own loud check, so a
                    // family/ingest mismatch cannot slip through as a silent
                    // wrong-graph launch.
                    source @ (EmbeddingSource::Patches(_)
                    | EmbeddingSource::QwenPatches(_)
                    | EmbeddingSource::MiniMaxPatches(_)
                    | EmbeddingSource::Inputs(_)) => {
                        misses.push(MissedImage {
                            dst_start: offset,
                            full_len,
                            src_bytes,
                            rows: img.num_tokens,
                            content_key: img.content_key,
                            key_conflict,
                            source: source.clone(),
                            video: is_video(img.grid),
                        });
                    }
                    // Precomputed rows from an external encoder: copy through
                    // without caching (the cache stores in-engine encoder
                    // outputs; the external-encoder path owns its own reuse).
                    source @ EmbeddingSource::HostBytes(_) => {
                        let bytes = source.host_rows().expect("a host-resident source");
                        stats.passthrough_items += 1;
                        assert_eq!(
                            bytes.len(),
                            full_len,
                            "host embedding for content_key {} carries {} \
                             bytes but the placeholder run expects {rows} rows \
                             x {hidden} bf16",
                            img.content_key,
                            bytes.len(),
                        );
                        // Once per image: by the chunk its first row lands in.
                        if src_bytes.start == 0
                            && let Some(dir) = embedding_dump_dir()
                        {
                            dump_embeddings(dir, img.content_key, img.num_tokens, ".host", bytes);
                        }
                        // Copied from the source by the input map, so the
                        // batch never stages them through `embeddings`.
                        host_rows.push(HostRowsCopy {
                            dst_offset: offset,
                            src_offset: src_bytes.start,
                            len,
                            source: source.clone(),
                        });
                    }
                    // Rows a pull landed in GPU memory: left zeroed here and
                    // copied in device to device by the input map.
                    EmbeddingSource::DeviceRows(landed) => {
                        stats.passthrough_items += 1;
                        assert_eq!(
                            landed.len, full_len,
                            "GPU embedding rows for content_key {} span {} bytes \
                             but the placeholder run expects {rows} rows x \
                             {hidden} bf16",
                            img.content_key, landed.len,
                        );
                        device_rows.push(DeviceRowsCopy {
                            dst_offset: offset,
                            src_offset: landed.offset + src_bytes.start,
                            len,
                            rows: landed.clone(),
                        });
                    }
                    EmbeddingSource::Pull(handle) => panic!(
                        "EmbeddingSource::Pull reached the executor (content_key \
                         {}); the scheduler must reject it at prefill admission",
                        handle.content_key,
                    ),
                }
            }
            offset += len;
        }
    }
    if let Some(arena) = arena {
        misses.extend(encode_into_arena(
            rt,
            encoder,
            arena,
            &mut stats,
            batch.batch_id,
            row_bytes,
            &mut device_rows,
            arena_misses,
        ));
    }
    let device_embeddings = encode_missed_images(
        rt,
        encoder,
        cache,
        &mut stats,
        batch.batch_id,
        &mut embeddings,
        misses,
    );
    stats.record();
    assert_eq!(
        offset, total_bytes,
        "batch vision rows ({}) do not match the sequences' image token counts",
        vision.rows,
    );
    vision.embeddings = embeddings;
    vision.hidden = u32::try_from(hidden).expect("hidden size fits in u32");
    vision.device_embeddings = device_embeddings;
    vision.device_rows = device_rows;
    vision.host_rows = host_rows;
}

#[cfg(test)]
mod tests {
    use engine_core::{
        DeclaredTensor, RequestId, RequestImage, SequenceInfo, VisionBatchInputs,
        test_util::{FakeBridge, FakeTensorMeta},
    };
    use smallvec::smallvec;

    use super::*;

    struct StubEncoder {
        bytes: Arc<[u8]>,
    }

    impl VisionEncoder for StubEncoder {
        fn encode_misses(
            &mut self,
            _rt: &mut dyn RuntimeBridge,
            _batch_id: u64,
            sources: &[&EmbeddingSource],
        ) -> EncodedMisses {
            assert_eq!(sources.len(), 1);
            EncodedMisses {
                per_image: vec![Arc::clone(&self.bytes)],
                device_output: None,
            }
        }
    }

    #[test]
    fn cache_miss_shares_encoder_allocation() {
        let bytes: Arc<[u8]> = Arc::from([1, 2, 3, 4]);
        let mut encoder = StubEncoder {
            bytes: Arc::clone(&bytes),
        };
        let mut rt = engine_core::test_util::FakeBridge::new();
        let cache = Mutex::new(VisionEmbeddingCache::new(64));
        let mut embeddings = [0; 8];
        let misses = vec![MissedImage {
            dst_start: 2,
            full_len: bytes.len(),
            src_bytes: 0..bytes.len(),
            rows: 1,
            content_key: 7,
            key_conflict: false,
            source: EmbeddingSource::HostBytes(Arc::clone(&bytes)),
            video: false,
        }];

        encode_missed_images(
            &mut rt,
            &mut encoder,
            &cache,
            &mut VisionBatchStats::default(),
            1,
            &mut embeddings,
            misses,
        );

        assert_eq!(embeddings, [0, 0, 1, 2, 3, 4, 0, 0]);
        let mut cache = cache.lock().unwrap();
        let cached = cache.lookup(7).expect("encoded miss must be cached");
        assert_eq!(cached.rows, 1);
        assert!(Arc::ptr_eq(&bytes, &cached.bytes));
    }

    #[test]
    fn video_frames_and_clips_count_as_video() {
        assert!(is_video(MediaGrid::VideoFrame));
        assert!(is_video(MediaGrid::VideoClip { t: 2, h: 1, w: 1 }));
        assert!(!is_video(MediaGrid::Image { h: 1, w: 1 }));
        assert!(!is_video(MediaGrid::Unknown));
    }

    #[test]
    fn vision_slot_layout_matches_reference_graph_order() {
        assert_eq!(VisionInputSlot::PatchesFlat.idx(), 0);
        assert_eq!(VisionInputSlot::PixelPositionIds.idx(), 1);
        assert_eq!(VisionInputSlot::CuSeqlens.idx(), 2);
        assert_eq!(VisionInputSlot::PoolGatherIndex.idx(), 3);
        assert_eq!(VisionInputSlot::MaxSeqLen.idx(), 4);
        assert_eq!(GEMMA4_VISION_INPUT_SLOTS, 5);
        assert_eq!(OUTPUT_IMAGE_EMBEDDINGS, "output0");
        assert_eq!(GEMMA4_VISION_SUBMODEL_NAME, "gemma4_vision");
    }

    #[test]
    fn qwen_vision_slot_layout_matches_reference_graph_order() {
        // Pins the measured `qwen3_5_vision` submodel ABI (9 inputs at one
        // device; `Qwen3_5Model._build_vision_graph` input order).
        assert_eq!(QwenVisionInputSlot::PixelValues.idx(), 0);
        assert_eq!(QwenVisionInputSlot::BilinearWeights.idx(), 1);
        assert_eq!(QwenVisionInputSlot::BilinearIndices.idx(), 2);
        assert_eq!(QwenVisionInputSlot::VisionPositionIds.idx(), 3);
        assert_eq!(QwenVisionInputSlot::MaxGridSize.idx(), 4);
        assert_eq!(QwenVisionInputSlot::GridThw.idx(), 5);
        assert_eq!(QwenVisionInputSlot::CuSeqlens.idx(), 6);
        assert_eq!(QwenVisionInputSlot::MaxSeqlen.idx(), 7);
        assert_eq!(QwenVisionInputSlot::SignalBuffer.idx(), 8);
        assert_eq!(QWEN3_5_VISION_INPUT_SLOTS, 9);
        assert_eq!(QWEN3_5_VISION_SUBMODEL_NAME, "qwen3_5_vision");
    }

    /// Pins the `minimax_m3_vision` slots, and the ABI the constructor
    /// checks, to the recorded graph contract.
    #[test]
    fn minimax_m3_slot_layout_matches_the_recorded_contract() {
        let contract: serde_json::Value = serde_json::from_str(include_str!(
            "../../engine-core/tests/testdata/m3_vision_contract.json"
        ))
        .unwrap();
        assert_eq!(contract["submodel"], MINIMAX_M3_VISION_SUBMODEL_NAME);
        let tp1 = &contract["layouts"]["tp1"];
        let inputs = tp1["inputs"].as_array().unwrap();
        assert_eq!(inputs.len(), MINIMAX_M3_VISION_INPUT_SLOTS);
        let patch_dim = i64::try_from(vision_preprocess::minimax::PATCH_DIM).unwrap();
        for (slot, name, dtype, shape, device) in [
            (
                MiniMaxVisionInputSlot::PixelValues,
                "pixel_values",
                "DType.bfloat16",
                serde_json::json!(["seq", patch_dim]),
                "gpu:0",
            ),
            (
                MiniMaxVisionInputSlot::PosIds,
                "pos_ids",
                "DType.int32",
                serde_json::json!(["seq", 3]),
                "gpu:0",
            ),
            (
                MiniMaxVisionInputSlot::MaxGridSize,
                "max_grid_size",
                "DType.int32",
                serde_json::json!([]),
                "cpu",
            ),
            (
                MiniMaxVisionInputSlot::CuSeqlens,
                "cu_seqlens",
                "DType.uint32",
                serde_json::json!(["n_offsets"]),
                "gpu:0",
            ),
            (
                MiniMaxVisionInputSlot::MaxSeqlen,
                "max_seqlen",
                "DType.uint32",
                serde_json::json!([1]),
                "cpu",
            ),
        ] {
            let input = &inputs[slot.idx()];
            assert_eq!(input["index"], slot.idx(), "{name}");
            assert_eq!(input["name"], name);
            assert_eq!(input["dtype"], dtype, "{name}");
            assert_eq!(input["shape"], shape, "{name}");
            assert_eq!(input["device"], device, "{name}");
        }
        // One output at one device, so `output0` is the whole result; a
        // two-device export adds an output with identical inputs, which is
        // why the constructor counts outputs.
        let outputs = tp1["outputs"].as_array().unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0]["dtype"], "DType.bfloat16");
        assert_eq!(outputs[0]["shape"], serde_json::json!(["seq // 4", 6144]));
        assert_eq!(outputs[0]["device"], "gpu:0");
        let tp2 = &contract["layouts"]["tp2"];
        assert_eq!(tp2["inputs"], tp1["inputs"]);
        assert_eq!(tp2["outputs"].as_array().unwrap().len(), 2);
        assert_eq!(OUTPUT_IMAGE_EMBEDDINGS, "output0");
    }

    #[test]
    fn launches_group_whole_items_under_the_patch_budget() {
        assert_eq!(launch_ranges([4, 4, 8], 16), vec![0..3]);
        assert_eq!(launch_ranges([4, 4, 8], 8), vec![0..2, 2..3]);
        // An item over the budget still runs, alone.
        assert_eq!(launch_ranges([4, 32, 4], 8), vec![0..1, 1..2, 2..3]);
        assert_eq!(launch_ranges([32], 8), vec![0..1]);
        assert!(launch_ranges([], 8).is_empty());
    }

    #[test]
    fn packed_inputs_remap_pool_gather_indices_and_sentinels() {
        let image_a = PreprocessedImage {
            patches: vec![0; 3 * Dtype::Bfloat16.size_bytes()],
            num_patches: 3,
            patch_dim: 1,
            pixel_position_ids: vec![0; 3 * 2],
            cu_seqlens: vec![0, 3],
            pool_gather_index: vec![0, 3, 2, 3],
            num_soft_tokens: 2,
            max_pool_patches: 2,
            max_seq_len: 3,
            merged_grid_w: 2,
            merged_grid_h: 1,
        };
        let image_b = PreprocessedImage {
            patches: vec![0; 2 * Dtype::Bfloat16.size_bytes()],
            num_patches: 2,
            patch_dim: 1,
            pixel_position_ids: vec![0; 2 * 2],
            cu_seqlens: vec![0, 2],
            pool_gather_index: vec![0, 1, 2],
            num_soft_tokens: 1,
            max_pool_patches: 3,
            max_seq_len: 2,
            merged_grid_w: 1,
            merged_grid_h: 1,
        };

        let packed = PackedVisionInputs::from_images(&[&image_a, &image_b]);

        assert_eq!(packed.cu_seqlens, vec![0, 3, 5]);
        assert_eq!(packed.max_seq_len, 3);
        assert_eq!(packed.per_image_tokens, vec![2, 1]);
        assert_eq!(
            packed.pool_gather_index,
            vec![
                0, 5, 5, // image A row 0: sentinel remapped to total patches
                2, 5, 5, // image A row 1, padded to batch max width
                3, 4, 5, // image B indices offset by image A's patch count
            ]
        );
    }

    /// Language hidden size for the assembly tests (tiny on purpose).
    const HIDDEN: usize = 4;

    /// Toy image: 3 patches of `patch_dim` 4, pooled to 2 soft tokens with up
    /// to 2 patches per pooling bin.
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

    /// Sentinel id + bf16 byte payload for the fake vision output: 2 soft
    /// tokens x HIDDEN, every byte `fill`.
    fn install_output(bridge: &FakeBridge, fill: u8) -> Vec<u8> {
        let bytes = vec![fill; 2 * HIDDEN * Dtype::Bfloat16.size_bytes()];
        bridge.set_map_lookup("output0", 999);
        bridge.set_tensor_meta(
            999,
            FakeTensorMeta {
                dtype: Dtype::Bfloat16,
                num_elements: 2 * HIDDEN,
                data: bytes.clone(),
            },
        );
        bytes
    }

    /// One-image [`engine_core::RequestImage`] over `toy_image()`'s 2 soft
    /// tokens.
    fn request_image(content_key: i64, source: EmbeddingSource) -> RequestImage {
        RequestImage {
            content_key,
            image_token_indices: smallvec![3, 4],
            num_tokens: 2,
            source,
            grid: MediaGrid::Image { h: 1, w: 2 },
            positions: None,
        }
    }

    fn patches_source() -> EmbeddingSource {
        EmbeddingSource::Patches(Arc::new(toy_image()))
    }

    /// A one-sequence prefill batch carrying `images`, with the
    /// scheduler-shaped `vision` stub (indices set, embeddings/hidden left for
    /// the executor).
    fn vision_batch(images: Vec<RequestImage>) -> ReadyBatch {
        let indices = images
            .iter()
            .flat_map(|image| image.image_token_indices.iter().copied())
            .collect::<smallvec::SmallVec<[i32; 64]>>();
        let end = indices
            .iter()
            .map(|&at| usize::try_from(at).expect("placeholder positions are non-negative") + 1)
            .max()
            .unwrap_or(0);
        let mut batch = ReadyBatch::default();
        batch.sequences.push(SequenceInfo {
            id: RequestId(1),
            is_prefilling: true,
            active_tokens: vec![0; end].into_iter().collect(),
            cached_token_count: 0,
            images: images.into_iter().collect(),
            ..SequenceInfo::default()
        });
        batch.vision = Some(VisionBatchInputs {
            embeddings: Vec::new(),
            rows: u32::try_from(indices.len()).expect("row count fits in u32"),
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

    /// A multi-launch encode keeps only host rows: no launch's output covers
    /// the whole batch, so nothing wires a device tensor.
    #[test]
    fn a_host_encode_over_several_launches_wires_no_device_output() {
        let mut bridge = FakeBridge::new().with_execute_recording();
        let compiled = bridge.load_mef("/fake/vision.mef");
        let model = bridge.init_mef(&compiled);
        let mut encoder = Gemma4Encoder::new(compiled, model).with_launch_patch_budget(3);
        let expected = install_output(&bridge, 0xBC);
        let cache = Mutex::new(VisionEmbeddingCache::new(1024));
        let mut batch = vision_batch(vec![
            request_image(1, patches_source()),
            request_image(2, patches_source()),
        ]);

        fill_batch_vision(&mut bridge, &mut encoder, &cache, HIDDEN, &mut batch);

        assert_eq!(
            bridge.execute_model_with_calls().len(),
            2,
            "two 3-patch images under a 3-patch budget"
        );
        let vision = batch.vision.as_ref().unwrap();
        assert_eq!(vision.embeddings, [expected.clone(), expected].concat());
        assert!(
            vision.device_embeddings.is_none(),
            "no launch's output is the whole batch, so the host rows serve",
        );
    }

    /// `launches_on_device` gates the scheduler's arena reservation for an
    /// image, so it is true only for a family that hands launches to a sink.
    #[test]
    fn launches_on_device_is_true_for_gemma4_and_false_for_minimax_m3() {
        let mut bridge = FakeBridge::new();
        let compiled = bridge.load_mef("/fake/vision.mef");
        let model = bridge.init_mef(&compiled);
        assert!(Gemma4Encoder::new(compiled, model).launches_on_device());

        let mut bridge = FakeBridge::new();
        let compiled = bridge.load_mef("/fake/m3-vision.mef");
        let model = bridge.init_mef(&compiled);
        bridge.set_named_submodel_input_info(
            MINIMAX_M3_VISION_SUBMODEL_NAME,
            MINIMAX_M3_VISION_INPUT_SLOTS,
            4,
        );
        bridge.set_submodel_tensors(
            MINIMAX_M3_VISION_SUBMODEL_NAME,
            TensorSide::Outputs,
            vec![DeclaredTensor {
                dtype: Dtype::Bfloat16,
                shape: Some(vec![None, Some(HIDDEN as u64)]),
                device: Some(DeclaredDevice::Gpu(0)),
            }],
        );
        let encoder = MiniMaxM3Encoder::new(&bridge, compiled, model, HIDDEN)
            .expect("the recorded ABI is accepted");
        assert!(!encoder.launches_on_device());
    }
}
