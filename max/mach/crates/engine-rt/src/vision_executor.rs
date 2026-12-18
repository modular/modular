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
//! The vision encoder, planned from a pipeline artifact's vision tree, and
//! the per-batch image assembly around it.
//!
//! [`PlannedVisionEncoder`] serves an artifact's vision graph with no
//! per-model code: it packs a batch's misses into launches by each input
//! group's kind (`engine_core::vision_plan`), wires every slot as the plan
//! binds it, and reads the embeddings output. [`VisionEncoder`] is the seam
//! the executor and the encoder service call it through, so tests can bind a
//! fake.
//!
//! Each encode hands one launch's output to its consumer (a
//! [`LaunchSink`]) before issuing the next launch, so only one launch's
//! output is ever live on device 0.
//!
//! [`fill_batch_vision`] is the family-agnostic per-batch assembly the
//! executor's prefill path calls: for every image on the batch's prefilling
//! rows it serves the rows from the [`VisionEmbeddingCache`] or encodes on a
//! miss via the bound encoder. Host hits land in
//! [`VisionBatchInputs::embeddings`] in scatter-index order. A fresh miss's
//! rows are copied on the device into a tensor the step owns
//! ([`VisionBatchInputs::device_embeddings`]), never read back for its step.
//!
//! - **Host-resident cache, filled asynchronously.** A launch's output is
//!   copied into a pinned pad and cached at once as
//!   [`EmbeddingBytes::Pinned`], so the image's next chunk hits it before the
//!   copy lands. Later fills move finished copies to host bytes. A bridge
//!   without pads reads the output back.
//! - **Read on device 0.** The encoder runs on every device its plan names,
//!   as MAX exports it, and its output is read on device 0.
//!
//! [`VisionBatchInputs::embeddings`]: engine_core::VisionBatchInputs::embeddings
//! [`VisionBatchInputs::device_embeddings`]: engine_core::VisionBatchInputs::device_embeddings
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
    sync::{Arc, Mutex, OnceLock, PoisonError},
    time::Instant,
};

use engine_batch::{Binding, Device};
use engine_core::{
    CompiledModelHandle, DeviceVisionEmbeddings, Dtype, EmbeddingBytes, EmbeddingSource,
    ModelHandle, PinnedOutput, PinnedRows, ReadyBatch, RequestId, RuntimeBridge, TensorHandle,
    TensorMapHandle, VisionEmbeddingCache,
    device_rows::{DeviceRows, DeviceRowsCopy, OwnedRows},
    kv_manager::KvImageLayout,
    phase,
    phase::Phase,
    ready_batch::HostRowsCopy,
    request::MediaGrid,
    vision_plan::{VISION_LAUNCH_ROW_BUDGET, VisionInputs, VisionLaunch, VisionPlan},
};
use engine_telemetry::metrics::EncodedItems;
use tracing::warn;

use crate::{
    graph_input_stager::{DeviceBacking, GraphInputStager, Input},
    vision_arena,
};

/// One cache-miss encode: one host bf16 byte buffer per source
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

/// A vision encoder: encodes a batch's cache-miss items.
/// [`PlannedVisionEncoder`] is the one that serves; the others are test
/// fakes. An implementation panics on a source it cannot encode: ingest and
/// the bound graph disagreeing is a wiring bug, never a client error.
pub trait VisionEncoder: Send {
    /// Encodes the batch's unique cache-miss images.
    ///
    /// # Panics
    /// Panics on an empty source list, a source it cannot encode, or a
    /// preprocess/MEF contract break (shape asserts, missing graph output).
    fn encode_misses(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        sources: &[&EmbeddingSource],
    ) -> EncodedMisses;

    /// Whether [`VisionEncoder::launch_misses`] hands its launches to a
    /// sink. The scheduler reserves arena pages for an image only when it
    /// does, so an encoder whose launches never reach a sink must keep the
    /// default.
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
    fn count_encoded(&mut self, video: bool, rows: u32) {
        if video {
            self.encoded.video += 1;
        } else {
            self.encoded.images += 1;
        }
        self.encoded_tokens += u64::from(rows);
    }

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

    /// Runs one packed launch and returns its output tensor. Its device
    /// inputs go up from fresh pinned pads, whose release waits for their
    /// copies: a pageable upload would block the host.
    fn execute_launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch_id: u64,
        launch: &mut VisionLaunch,
    ) -> TensorHandle {
        phase!(Phase::ExecVisionEncode);
        // Keep the compiled program alive across the execute below.
        let _ = &self.compiled_handle;
        let device_inputs: Vec<Input<'_, usize>> = (self.plan.inputs.iter().enumerate())
            .filter(|(_, slot)| slot.binding == Binding::DeviceView)
            .map(|(i, slot)| {
                let tensor = &launch.tensors[&slot.name];
                assert!(
                    !tensor.shape.is_empty(),
                    "{}: a device input has a rank",
                    slot.path
                );
                Input {
                    id: i,
                    dtype: tensor.dtype,
                    shape: tensor.shape.iter().map(|&d| dim(d)).collect(),
                    devices: smallvec::smallvec![gpu(slot.device)],
                    bytes: Cow::Borrowed(&tensor.bytes),
                }
            })
            .collect();
        // The views and arenas drop after `map`, which borrows them.
        let mut stager = GraphInputStager::for_inputs(
            rt,
            "_vision_inputs",
            &device_inputs,
            DeviceBacking::Fresh,
        );
        let _sent = stager.send(rt, &device_inputs);
        for input in &device_inputs {
            let _ = stager.view(rt, input.id, input.devices[0]);
        }
        drop(device_inputs);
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
                    let view = stager.staged_view(i, gpu(slot.device));
                    rt.wire_slot(&mut map, i, view.expect("every device input was staged"));
                }
                Binding::HostScalar => {
                    let tensor = launch
                        .tensors
                        .get_mut(&slot.name)
                        .expect("the plan packs every field");
                    let shape: Vec<i64> = tensor.shape.iter().map(|&d| dim(d)).collect();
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
        let items: Vec<&VisionInputs> = sources
            .iter()
            .map(|source| match source {
                EmbeddingSource::Inputs(inputs) => inputs.as_ref(),
                other => panic!("the vision encoder received a source it cannot encode: {other:?}"),
            })
            .collect();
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

/// A tensor dimension as the bridge takes it.
fn dim(d: usize) -> i64 {
    i64::try_from(d).expect("dim fits in i64")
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
fn embeddings_output(rt: &mut dyn RuntimeBridge, output_map: &mut TensorMapHandle) -> TensorHandle {
    let output = rt.get_tensor_from_map(output_map, OUTPUT_IMAGE_EMBEDDINGS);
    assert!(
        !output.is_null(),
        "vision graph output {OUTPUT_IMAGE_EMBEDDINGS:?} missing from the execute output map",
    );
    output
}

/// Reads the embeddings tensor back to the host as its bf16 bytes, waiting
/// for the forward, so the caller's per-run inputs may drop once this
/// returns.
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
        check_launch(rt, &output, item_rows, self.row_bytes);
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
            self.stats.count_encoded(miss.video, miss.rows);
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

/// Checks a launch's output against its items' rows.
fn check_launch(
    rt: &mut dyn RuntimeBridge,
    output: &TensorHandle,
    item_rows: &[usize],
    row_bytes: usize,
) {
    let dtype = rt.tensor_dtype(output);
    assert_eq!(
        dtype,
        Dtype::Bfloat16,
        "vision embeddings must be bf16, got {dtype:?}",
    );
    let hidden = row_bytes / Dtype::Bfloat16.size_bytes();
    let rows: usize = item_rows.iter().sum();
    let elements = rt.tensor_num_elements(output);
    assert_eq!(
        elements,
        rows * hidden,
        "vision encoder returned {elements} elements for {rows} rows of {hidden} bf16",
    );
}

/// The misses one encode serves, per encoded item in source order: misses of
/// one key share an encode, unless the key conflicts with the cache or is the
/// unkeyed sentinel. A key reused in the batch for an image of another size
/// is marked a conflict, so that image encodes on its own, uncached, as one
/// whose resident entry has another size does.
fn miss_groups(misses: &mut [MissedImage]) -> Vec<Vec<usize>> {
    let mut group_of_key: HashMap<i64, usize> = HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in 0..misses.len() {
        let (key, full_len) = (misses[i].content_key, misses[i].full_len);
        if !misses[i].key_conflict && key != 0 {
            match group_of_key.get(&key) {
                Some(&g) if misses[groups[g][0]].full_len == full_len => {
                    groups[g].push(i);
                    continue;
                }
                Some(_) => misses[i].key_conflict = true,
                None => {
                    group_of_key.insert(key, groups.len());
                }
            }
        }
        groups.push(vec![i]);
    }
    groups
}

/// The device rows a step owns: its fresh encodes' and pinned hits' rows.
struct StepRows {
    owner: Arc<OwnedRows>,
    used: usize,
    len: usize,
}

impl StepRows {
    /// A fresh tensor of `len` bytes on device 0, where the encoder and the
    /// cache's copies run; fresh per step, so no step in flight is overwritten.
    fn new(rt: &mut dyn RuntimeBridge, len: usize, row_bytes: usize) -> Self {
        let tensor = rt.alloc_gpu_tensor_uninitialized_on(
            "vision_step_rows",
            &[
                dim(len / row_bytes),
                dim(row_bytes / Dtype::Bfloat16.size_bytes()),
            ],
            Dtype::Bfloat16,
            0,
        );
        Self {
            owner: OwnedRows::new(tensor),
            used: 0,
            len,
        }
    }

    /// Reserves `len` bytes, returning their offset.
    fn reserve(&mut self, len: usize) -> usize {
        let at = self.used;
        self.used += len;
        assert!(self.used <= self.len, "a step's own vision rows overflow");
        at
    }

    /// The copy of `len` bytes at `at` into the step's embeddings at
    /// `dst_offset`.
    fn copy(&self, dst_offset: usize, at: usize, len: usize) -> DeviceRowsCopy {
        DeviceRowsCopy {
            dst_offset,
            src_offset: at,
            len,
            rows: DeviceRows::owned(at, len, &self.owner),
        }
    }
}

/// A cache hit whose bytes are still copying from the device.
struct PinnedHit {
    dst_start: usize,
    src_bytes: Range<usize>,
    rows: PinnedRows,
}

/// Copies a pinned hit's active rows from its pad into the step's own rows,
/// on device 0's stream behind the copy that fills the pad.
fn place_pinned(
    rt: &mut dyn RuntimeBridge,
    own: &mut StepRows,
    hit: PinnedHit,
    device_rows: &mut Vec<DeviceRowsCopy>,
) {
    let len = hit.src_bytes.len();
    let at = own.reserve(len);
    let copied = hit
        .rows
        .copy_to_device(rt, &own.owner.tensor(), at, hit.src_bytes);
    assert!(copied, "the bridge refused a vision pad copy");
    device_rows.push(own.copy(hit.dst_start, at, len));
}

/// Copies each launch's miss rows into the step's own rows and starts its
/// copy into the cache, so only one launch's output is live.
struct StepSink<'a> {
    cache: &'a Mutex<VisionEmbeddingCache>,
    misses: &'a [MissedImage],
    groups: &'a [Vec<usize>],
    /// Each miss's offset in `owner`'s tensor.
    at: &'a [usize],
    owner: &'a OwnedRows,
    row_bytes: usize,
    written: usize,
    stats: &'a mut VisionBatchStats,
}

impl LaunchSink for StepSink<'_> {
    fn take(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output: TensorHandle,
        item_rows: &[usize],
        _only: bool,
    ) {
        check_launch(rt, &output, item_rows, self.row_bytes);
        let groups = self
            .groups
            .get(self.written..self.written + item_rows.len())
            .expect("batched vision encode must return one output per unique cache miss");
        {
            phase!(Phase::ExecVisionCommit);
            let own = self.owner.tensor();
            let mut start = 0;
            for (&count, group) in item_rows.iter().zip(groups) {
                let first = &self.misses[group[0]];
                assert_eq!(
                    count, first.rows as usize,
                    "vision encoder emitted {count} rows for content_key {} but the placeholder \
                     run expects {}",
                    first.content_key, first.rows,
                );
                self.stats.count_encoded(first.video, first.rows);
                for &m in group {
                    let miss = &self.misses[m];
                    rt.copy_tensor_range(
                        &own,
                        self.at[m],
                        &output,
                        start + miss.src_bytes.start,
                        miss.src_bytes.len(),
                    );
                }
                start += count * self.row_bytes;
            }
        }
        self.cache_launch(rt, &output, item_rows, groups);
        self.written += item_rows.len();
    }
}

impl StepSink<'_> {
    /// Caches the launch's keyed items as pinned rows, or reads them back on
    /// a bridge without pads. The pad holds only the cached items' bytes, so
    /// pinned memory stays within what the cache counts.
    fn cache_launch(
        &self,
        rt: &mut dyn RuntimeBridge,
        output: &TensorHandle,
        item_rows: &[usize],
        groups: &[Vec<usize>],
    ) {
        if !self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .enabled()
        {
            return;
        }
        let mut start = 0;
        let items: Vec<(&MissedImage, Range<usize>)> = (item_rows.iter().zip(groups))
            .filter_map(|(&rows, group)| {
                let range = start..start + rows * self.row_bytes;
                start = range.end;
                let miss = &self.misses[group[0]];
                (!miss.key_conflict && miss.content_key != 0).then_some((miss, range))
            })
            .collect();
        let len: usize = items.iter().map(|(_, range)| range.len()).sum();
        if len == 0 {
            return;
        }
        // A launch with uncached items packs its cached ones first.
        let packed = (len < start).then(|| {
            let rows = [
                dim(len / self.row_bytes),
                dim(self.row_bytes / Dtype::Bfloat16.size_bytes()),
            ];
            let packed = rt.alloc_gpu_tensor_uninitialized_on(
                "vision_cache_rows",
                &rows,
                Dtype::Bfloat16,
                0,
            );
            let mut at = 0;
            for (_, range) in &items {
                rt.copy_tensor_range(&packed, at, output, range.start, range.len());
                at += range.len();
            }
            packed
        });
        let src = packed.as_ref().unwrap_or(output);
        let mut at = 0;
        let ranges = items.iter().map(|(_, range)| {
            let packed = at..at + range.len();
            at = packed.end;
            packed
        });
        let bytes: Vec<EmbeddingBytes> = if let Some(pinned) = PinnedOutput::copy(rt, src) {
            ranges
                .map(|range| EmbeddingBytes::Pinned(PinnedRows::new(&pinned, range)))
                .collect()
        } else {
            let host = {
                phase!(Phase::ExecVisionEncode);
                read_embeddings(rt, src)
            };
            ranges
                .map(|range| EmbeddingBytes::Host(Arc::from(&host[range])))
                .collect()
        };
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        for ((miss, _), bytes) in items.iter().zip(bytes) {
            match bytes {
                EmbeddingBytes::Host(bytes) => cache.insert(miss.content_key, bytes, miss.rows),
                EmbeddingBytes::Pinned(bytes) => {
                    cache.insert_pinned(miss.content_key, bytes, miss.rows);
                }
            }
        }
    }
}

/// Encodes `misses` into the step's own rows. Returns them for the host path
/// when the encoder has no sink launches.
#[allow(clippy::too_many_arguments)]
fn encode_on_device(
    rt: &mut dyn RuntimeBridge,
    encoder: &mut dyn VisionEncoder,
    cache: &Mutex<VisionEmbeddingCache>,
    stats: &mut VisionBatchStats,
    batch_id: u64,
    row_bytes: usize,
    own: &mut StepRows,
    device_rows: &mut Vec<DeviceRowsCopy>,
    mut misses: Vec<MissedImage>,
) -> Vec<MissedImage> {
    if misses.is_empty() {
        return misses;
    }
    let groups = miss_groups(&mut misses);
    let sources: Vec<&EmbeddingSource> = groups.iter().map(|g| &misses[g[0]].source).collect();
    let at: Vec<usize> = misses
        .iter()
        .map(|miss| own.reserve(miss.src_bytes.len()))
        .collect();
    let start = Instant::now();
    let mut sink = StepSink {
        cache,
        misses: &misses,
        groups: &groups,
        at: &at,
        owner: &own.owner,
        row_bytes,
        written: 0,
        stats: &mut *stats,
    };
    if !encoder.launch_misses(rt, batch_id, &sources, &mut sink) {
        return misses;
    }
    let written = sink.written;
    stats.encoding_time_ms += start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        written,
        groups.len(),
        "batched vision encode must return one output per unique cache miss"
    );
    for (miss, &at) in misses.iter().zip(&at) {
        device_rows.push(own.copy(miss.dst_start, at, miss.src_bytes.len()));
    }
    Vec::new()
}

/// Encodes `misses` with an encoder that reads its output back, placing each
/// miss's active rows in `embeddings` and inserting each encode in the cache.
fn encode_missed_images(
    rt: &mut dyn RuntimeBridge,
    encoder: &mut dyn VisionEncoder,
    cache: &Mutex<VisionEmbeddingCache>,
    stats: &mut VisionBatchStats,
    batch_id: u64,
    embeddings: &mut [u8],
    misses: &mut [MissedImage],
) {
    if misses.is_empty() {
        return;
    }
    let groups = miss_groups(misses);
    let sources: Vec<&EmbeddingSource> = groups.iter().map(|g| &misses[g[0]].source).collect();
    let start = Instant::now();
    let per_image = encoder.encode_misses(rt, batch_id, &sources).per_image;
    stats.encoding_time_ms += start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        groups.len(),
        per_image.len(),
        "batched vision encode must return one output per unique cache miss"
    );
    for (group, bytes) in groups.iter().zip(&per_image) {
        phase!(Phase::ExecVisionCommit);
        let first = &misses[group[0]];
        stats.count_encoded(first.video, first.rows);
        assert_eq!(
            bytes.len(),
            first.full_len,
            "vision encoder emitted {} bytes for content_key {} but the \
             placeholder run expects {} bytes for {} rows",
            bytes.len(),
            first.content_key,
            first.full_len,
            first.rows,
        );
        for &m in group {
            let miss = &misses[m];
            embeddings[miss.dst_start..miss.dst_start + miss.src_bytes.len()]
                .copy_from_slice(&bytes[miss.src_bytes.clone()]);
        }
        if !first.key_conflict {
            cache.lock().unwrap_or_else(PoisonError::into_inner).insert(
                first.content_key,
                Arc::clone(bytes),
                first.rows,
            );
        }
    }
}

/// Moves finished pinned entries to host bytes, without waiting, freeing
/// their pads.
pub fn settle_pinned(rt: &mut dyn RuntimeBridge, cache: &Mutex<VisionEmbeddingCache>) {
    let pinned = cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .pinned();
    if pinned.is_empty() {
        return;
    }
    for (key, rows) in pinned {
        if let Some(bytes) = rows.try_host(rt) {
            cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .settle(key, &rows, bytes);
        }
    }
}

/// Fills `batch.vision` for a vision-carrying batch: every image on the
/// batch's rows is served from `cache` or encoded via `encoder` on a miss
/// (then inserted in full); see the module docs for where rows land. Only
/// the rows in each sequence's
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
///
/// With `arena`, an engine whose KV arena holds image rows: an image the
/// scheduler gave pages to is served from them, written rows becoming
/// [`DeviceRowsCopy`]s of its active rows and unwritten ones encoded straight
/// into the pages ([`encode_into_arena`]). Every other image takes the host
/// path.
#[allow(clippy::too_many_lines)]
pub fn fill_batch_vision(
    rt: &mut dyn RuntimeBridge,
    encoder: &mut dyn VisionEncoder,
    cache: &Mutex<VisionEmbeddingCache>,
    arena: Option<&mut ArenaImages<'_>>,
    hidden: usize,
    batch: &mut ReadyBatch,
) {
    settle_pinned(rt, cache);
    let Some(vision) = batch.vision.as_mut() else {
        return;
    };
    let row_bytes = hidden * Dtype::Bfloat16.size_bytes();
    let total_bytes = vision.rows as usize * row_bytes;
    let mut embeddings = vec![0u8; total_bytes];
    let mut offset = 0;
    let mut misses = Vec::new();
    let mut pinned_hits = Vec::new();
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
            let cached: Option<EmbeddingBytes> = {
                let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
                match cache.lookup(img.content_key) {
                    Some(hit) if hit.rows as usize == rows => Some(hit.bytes.clone()),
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
                match bytes {
                    EmbeddingBytes::Host(bytes) => {
                        embeddings[offset..offset + len].copy_from_slice(&bytes[src_bytes]);
                    }
                    // An earlier chunk's encode still copying to the host.
                    EmbeddingBytes::Pinned(rows) => pinned_hits.push(PinnedHit {
                        dst_start: offset,
                        src_bytes,
                        rows,
                    }),
                }
            } else {
                match &img.source {
                    // Encoder inputs: whether the bound encoder accepts the
                    // variant is its own loud check, so an ingest/graph
                    // mismatch cannot slip through as a silent wrong-graph
                    // launch.
                    source @ EmbeddingSource::Inputs(_) => {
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
    let on_device = encoder.launches_on_device();
    let own_len = pinned_hits
        .iter()
        .map(|hit| hit.src_bytes.len())
        .chain(
            (misses.iter())
                .filter(|_| on_device)
                .map(|miss| miss.src_bytes.len()),
        )
        .sum::<usize>();
    let mut own = (own_len > 0).then(|| StepRows::new(rt, own_len, row_bytes));
    for hit in pinned_hits {
        let own = own.as_mut().expect("sized for every pinned hit");
        place_pinned(rt, own, hit, &mut device_rows);
    }
    if on_device && let Some(own) = own.as_mut() {
        misses = encode_on_device(
            rt,
            encoder,
            cache,
            &mut stats,
            batch.batch_id,
            row_bytes,
            own,
            &mut device_rows,
            misses,
        );
    }
    encode_missed_images(
        rt,
        encoder,
        cache,
        &mut stats,
        batch.batch_id,
        &mut embeddings,
        &mut misses,
    );
    stats.record();
    assert_eq!(
        offset, total_bytes,
        "batch vision rows ({}) do not match the sequences' image token counts",
        vision.rows,
    );
    vision.embeddings = embeddings;
    vision.hidden = u32::try_from(hidden).expect("hidden size fits in u32");
    vision.device_embeddings = own.map(|own| DeviceVisionEmbeddings { rows: own.owner });
    vision.device_rows = device_rows;
    vision.host_rows = host_rows;
}

#[cfg(test)]
mod tests {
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
        let mut misses = vec![MissedImage {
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
            &mut misses,
        );

        assert_eq!(embeddings, [0, 0, 1, 2, 3, 4, 0, 0]);
        let mut cache = cache.lock().unwrap();
        let cached = cache.lookup(7).expect("encoded miss must be cached");
        assert_eq!(cached.rows, 1);
        assert!(Arc::ptr_eq(&bytes, cached.bytes.host().unwrap()));
    }

    #[test]
    fn video_frames_and_clips_count_as_video() {
        assert!(is_video(MediaGrid::VideoFrame));
        assert!(is_video(MediaGrid::VideoClip { t: 2, h: 1, w: 1 }));
        assert!(!is_video(MediaGrid::Image { h: 1, w: 1 }));
        assert!(!is_video(MediaGrid::Unknown));
    }
}
