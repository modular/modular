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
//! One set of decoder inputs bound from the artifact's plan
//! (`max/mach/docs/batch-processor.md`).
//!
//! Each planned slot becomes one [`Input`] at load: a persistent buffer wired
//! once, a device input the set's [`GraphInputStager`] owns (a max-sized
//! buffer viewed per step), or a host buffer written per step.
//! [`PlannedInputSet::update`] walks the inputs in slot order and asks
//! [`stage`] for each one's bytes, with no branching on architecture. The
//! device inputs go out in one send, fused into arenas, and each is then wired
//! at its staged shape. The KV cache, laid out from the artifact's KV layout,
//! feeds the decoder's KV inputs itself
//! ([`engine_kv::KvInput`]): its inputs take the KV slots in order.

use std::{borrow::Cow, ops::Range, sync::Arc};

use engine_batch::{
    Binding, Device, Field, Kind, Slot,
    derived_fields::{self, ReplayPlan, ReplicaReplay, StepRow},
};
use engine_core::{
    AsyncExecToken, Dtype, GRAMMAR_MASK_GATE_TIMEOUT, GrammarMaskGate, LeafGraph, LeafId,
    ModelHandle, ReadyBatch, RequestId, RuntimeBridge, SamplerConfig, SequenceInfo, TensorHandle,
    TensorMapHandle,
    kv_manager::DispatchFields,
    mixed_step_split::MIXED_STEP_SPLIT_SIZE,
    phase,
    phase::Phase,
    pipeline_artifact::{CaptureConfig, HostInputMode},
    ready_batch::{LogitRowsBuffer, SpecStepPlan, StagedRows},
    watermark::{StepInput, WatermarkBinding, WatermarkLayout},
};
use engine_kv::{InputSource, KvInput};
use engine_rt::{
    capture_target::CaptureTarget,
    collective_init::{CollectiveRegions, Region},
    ep_init::{EP_NUM_POINTER_TABLES, EpHandshake},
    graph_staging::{DeviceBacking, GraphInputStager, InputDescriptor, Scalar, as_bytes, elements},
    hisparse::HiSparseMirror,
    kv_leaves::UnifiedKv,
    pinned_host::BITMASK_FLAG_VALUE,
    sampler::RowSamplingParams,
    step_chain::OverlapForward,
    vision_landing::copy_rows,
};
use smallvec::SmallVec;

use crate::artifact::{
    capture::ShapeTarget,
    decoder_plan::{DecoderPlan, staged_dtype},
    static_buffers::SharedStaticBuffers,
};

/// One set of decoder inputs, bound from a [`DecoderPlan`].
pub struct PlannedInputSet {
    /// Declared first so it drops first: it holds pointers into the buffers
    /// below.
    map: TensorMapHandle,
    /// Every device input of the plan, keyed by slot index and backed by
    /// buffers this set owns. Dropped after the map, which borrows its views.
    stager: GraphInputStager<usize>,
    inputs: Vec<Input>,
    /// Reads each recurrent leaf's row ids from the step.
    unified: UnifiedKv,
    /// The flag a speculative graph waits on before it reads the bitmask,
    /// signaled once when the set is built and then only by the gated fill
    /// that writes a step's bitmask ([`BitmaskFill`]). A raw address, so the
    /// set stays `Send`; the runtime owns the flag for the process's life.
    bitmask_flag: Option<usize>,
    /// The bytes of one element of each input the export pins while
    /// capture is on, by slot ([`Self::pin_host_inputs`]).
    pins: Vec<(usize, SmallVec<[u8; 8]>)>,
    /// The `static_init` graph's buffers the map points into, held until the
    /// map drops.
    static_buffers: Option<SharedStaticBuffers>,
    /// The Hybrid `HiSparse` host mirror the map points into, held until the
    /// map drops ([`Self::with_hisparse_mirror`]).
    hisparse: Option<HiSparseMirror>,
    /// The collective group's regions the map points into, held until the
    /// map drops ([`Self::with_collective_regions`]).
    collective_regions: Option<CollectiveRegions>,
    /// The records of the captured shape the next steps stage at, whose
    /// summed context bounds the shape fixes too ([`Self::stage_at_shape`]).
    at_shape: Option<ShapeRecords>,
    /// The window every windowed cache shares, which [`Field::WindowRows`]
    /// reads; `None` without one ([`Self::with_cache_window`]).
    cache_window: Option<usize>,
    /// The predecessors per row the plan's lookback inputs declare
    /// ([`DecoderPlan::lookback_depth`]).
    lookback_depth: usize,
    /// The next step's rows whose previous step is still in flight, so only
    /// the device knows their accepted tokens, each with its row in that step
    /// ([`Self::set_rows_in_flight`]).
    in_flight: Vec<(RequestId, usize)>,
    /// The static width a per-row verify graph's score inputs declare — the
    /// export's proposal width K — or `None` on a plan that declares none.
    /// A per-row graph binds its `num_steps` at K on every step, whatever
    /// the width the step verifies, so its drafts, bitmask and distributions
    /// stage K wide.
    per_row_width: Option<usize>,
    /// The rows the artifact declares its head gathers, `None` when the
    /// graph gathers none.
    row_kind: Option<StagedRows>,
    /// The rows gathered for the next step, sized at load from the slot's
    /// bound so the fill never allocates.
    logit_rows: LogitRowsBuffer,
}

/// The records a step aligned to a captured shape stages on every replica,
/// in place of its own: the shape's host lengths and dispatch records. They are
/// held beside the batch, not written into its steps, which step reuse
/// shares with the scheduler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeRecords {
    /// `[q_max_seq_len, max_cache_valid_len]` of the shape.
    pub max_lengths: [u32; 2],
    /// Each KV group's dispatch record, by group.
    pub dispatch: SmallVec<[DispatchFields; 2]>,
    /// Each KV group's record at the draft's query width, by group; empty
    /// without speculative decoding.
    pub draft_dispatch: SmallVec<[DispatchFields; 2]>,
}

struct Input {
    slot: usize,
    /// The leader slot whose staging also feeds this slot's device.
    staged_slot: usize,
    field: Field,
    /// The KV group of a `paged_kv` slot.
    kv: Option<usize>,
    /// The recurrent leaf a `recurrent_state` slot reads or indexes.
    row_leaf: Option<LeafId>,
    /// The attention replica whose rows a per-step slot takes.
    replica: usize,
    /// The exported width of the draft scores or their coefficients.
    static_width: usize,
    watermark: Option<StepInput>,
    dtype: Dtype,
    store: Store,
}

enum Store {
    /// Wired once at load. `Some` when this set owns the buffer (a signal
    /// buffer); the EP counters belong to the EP handshake.
    Fixed(Option<TensorHandle>),
    /// A view of the unified KV arena, wired at load and again when the
    /// arena moves ([`PlannedInputSet::rewire_kv`]).
    Kv(KvView),
    /// A stager input at the slot's maximum shape, viewed at the step's
    /// shape. `empty` is the zero-row placeholder a vision slot takes on a
    /// text step.
    Staged {
        device: usize,
        empty: Option<TensorHandle>,
    },
    /// A vision slot of a set that never carries vision rows (or of a
    /// serve with no image rows): always the zero-row placeholder.
    TextOnly(#[allow(dead_code)] TensorHandle),
    /// A host buffer the map points into. `u64` words keep every element
    /// aligned; the wired pointer is stable because the box never grows.
    Host {
        buf: Box<[u64]>,
        max_shape: Vec<i64>,
        /// The shape last wired, `None` before the first; a change rewires
        /// the slot.
        wired: Option<SmallVec<[i64; 2]>>,
    },
    /// The packed bitmask a speculative step's acceptance reads: each
    /// position `baseline` but where a step's grammar rows clear bits, so a
    /// step without grammar rows after one without writes nothing.
    Bitmask {
        buf: PinnedWords,
        max_shape: Vec<i64>,
        wired: SmallVec<[i64; 3]>,
        /// One position's allowed ids when no grammar constrains it.
        baseline: Box<[u32]>,
        /// The last step left grammar rows to reset.
        dirty: bool,
    },
    /// A device buffer allocated at its maximum and wired as a view of the
    /// step's shape: the bitmask scratch the graph writes, the draft
    /// distributions the executor restores before the forward, or the
    /// tensors a pipeline stage copies in from the stage before it. A
    /// captured graph reads it in place.
    Scratch {
        tensor: TensorHandle,
        view: TensorHandle,
        max_shape: Vec<i64>,
        wired: SmallVec<[i64; 3]>,
    },
}

/// Which view of the unified KV arena a slot reads.
#[derive(Clone, Copy)]
enum KvView {
    /// KV group `group`'s paged blocks on `device`.
    Blocks { group: usize, device: usize },
    /// Leaf `leaf`'s whole view on `device` (a recurrent pool).
    Leaf { leaf: LeafId, device: usize },
}

impl KvView {
    /// Wires `slot` of `map` to this view of `kv`'s current arena.
    fn wire(
        self,
        rt: &mut dyn RuntimeBridge,
        map: &mut TensorMapHandle,
        slot: usize,
        kv: &UnifiedKv,
    ) {
        let view = match self {
            Self::Blocks { group, device } => kv.kv_blocks(group, device),
            Self::Leaf { leaf, device } => kv.cache().leaf_view(leaf, device),
        };
        rt.wire_slot(map, slot, view);
    }

    /// Wires `slot` and keeps the view for [`PlannedInputSet::rewire_kv`].
    fn wired(
        self,
        rt: &mut dyn RuntimeBridge,
        map: &mut TensorMapHandle,
        slot: usize,
        kv: &UnifiedKv,
    ) -> Store {
        self.wire(rt, map, slot, kv);
        Store::Kv(self)
    }
}

/// The bytes a slot takes this step, and their shape.
struct Staged<'a> {
    shape: SmallVec<[i64; 2]>,
    bytes: Bytes<'a>,
}

enum Bytes<'a> {
    Borrowed(&'a [u8]),
    Owned(SmallVec<[u8; 32]>),
    /// Image rows, with any pulled host rows laid in.
    Embeddings(Cow<'a, [u8]>),
    /// A text step's vision slot: wire the zero-row placeholder.
    Empty,
}

impl Bytes<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
            Self::Embeddings(b) => b,
            Self::Empty => &[],
        }
    }
}

impl PlannedInputSet {
    /// Allocates this set's buffers and wires every persistent slot.
    ///
    /// `vision_capable` is false for a set that never carries vision rows: its
    /// vision slots wire a zero-row placeholder, and
    /// [`Self::update`] panics on a batch that carries vision.
    ///
    /// # Errors
    /// A slot whose persistent resource the engine does not hold.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn new(
        max_batch_size: usize,
        max_image_rows: usize,
        plan: &DecoderPlan,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        ep: Option<&EpHandshake>,
        vision_capable: bool,
    ) -> Result<Self, String> {
        Self::new_sharing(
            max_batch_size,
            max_image_rows,
            plan,
            rt,
            kv,
            ep,
            vision_capable,
            None,
        )
    }

    /// Captured replays serialize with eager forwards and reuse exactly the
    /// workspaces eager decode would use, including its stream ordering with
    /// overlapping context forwards.
    /// Per-shape host records and staged inputs remain owned by this set.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn new_sharing(
        max_batch_size: usize,
        max_image_rows: usize,
        plan: &DecoderPlan,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        ep: Option<&EpHandshake>,
        vision_capable: bool,
        shared: Option<&Self>,
    ) -> Result<Self, String> {
        let lookback_depth = plan.lookback_depth()?;
        let mut map = rt.create_input_map(plan.inputs.len());
        let mut inputs = Vec::with_capacity(plan.inputs.len());
        let mut described = Vec::new();
        let bounds = EngineBounds::new(max_batch_size, max_image_rows, kv);
        let mut fed = kv_inputs_in_order(
            &plan.inputs,
            kv.cache().inputs(),
            kv.cache().input_sources(),
        )?
        .into_iter();
        let mut bitmask_flag = None;
        let derived = kv.cache().derived();
        let replica_devices = (derived.n_devices / derived.replicas.max(1)).max(1);
        let carried = (plan.watermark.as_ref()).map_or_else(Vec::new, WatermarkLayout::carried);
        for (i, (slot, shape)) in plan.inputs.iter().zip(&plan.shapes).enumerate() {
            if is_kv(slot.kind) {
                let input = fed.next().expect("the cache feeds every KV slot");
                let mut fed = fed_input(
                    i,
                    slot.device == Device::Cpu,
                    input,
                    replica_devices,
                    &mut map,
                    rt,
                    kv,
                    &bounds,
                    &mut described,
                );
                if slot.field == Field::MaxCacheLength {
                    // A graph cache ordinal skips the scales groups that the
                    // runtime layout inserts for quantized caches.
                    fed.kv = kv
                        .cache()
                        .inputs()
                        .iter()
                        .zip(kv.cache().input_sources())
                        .find_map(|(input, source)| match input {
                            KvInput::Blocks { group, .. } if source.cache == kv_cache(slot) => {
                                Some(*group)
                            }
                            _ => None,
                        });
                    assert!(fed.kv.is_some(), "a cache bound belongs to a blocks group");
                }
                inputs.push(fed);
                continue;
            }
            let fail = |why: String| format!("{}: {why}", slot.path);
            let dtype = Dtype::from_max_name(&slot.dtype).expect("checked by DecoderPlan");
            let device = DecoderPlan::device_of(slot);
            let replica = device / replica_devices;
            let static_shape: Option<Vec<i64>> = shape
                .iter()
                .map(|d| match d {
                    engine_batch::Dim::Static(n) => Some(*n),
                    engine_batch::Dim::Symbolic(_) => None,
                })
                .collect();
            // The score inputs carry the static width the export
            // fixed, which every step stages at; a symbolic width refuses.
            let static_width = match slot.field {
                Field::DraftScores => static_score_width(shape, 2).ok_or_else(|| {
                    fail(
                        "declares draft_scores at no static width: a per-row verify's scores \
                         sit at [rows, width], the width its export fixed"
                            .into(),
                    )
                })?,
                Field::DraftScoreCoeffs => static_score_width(shape, 1).ok_or_else(|| {
                    fail(
                        "declares draft_score_coeffs at no static width: a per-row verify's \
                         coefficients sit at [width + 1] beside its scores"
                            .into(),
                    )
                })?,
                _ => 0,
            };
            let store = match slot.binding {
                Binding::Persistent => {
                    if matches!(slot.field, Field::Signal | Field::ScratchBuffer)
                        && let Some(Store::Fixed(Some(tensor))) = shared
                            .and_then(|set| set.inputs.iter().find(|input| input.slot == i))
                            .map(|input| &input.store)
                    {
                        let shape = static_shape.as_ref().expect("persistent workspace shape");
                        let tensor = rt.create_view(tensor, shape, dtype);
                        rt.wire_slot(&mut map, i, &tensor);
                        inputs.push(Input {
                            slot: i,
                            staged_slot: i,
                            field: slot.field,
                            kv: None,
                            row_leaf: None,
                            replica,
                            static_width: 0,
                            watermark: None,
                            dtype,
                            store: Store::Fixed(Some(tensor)),
                        });
                        continue;
                    }

                    let owned = match slot.field {
                        Field::Signal => {
                            let shape = static_shape.ok_or_else(|| {
                                fail("a signal buffer needs a static size".into())
                            })?;
                            let bytes = elements(&shape) * dtype.size_bytes();
                            let t = rt.alloc_signal_buffer_on(
                                &format!("_plan_signal_d{device}"),
                                i64::try_from(bytes).expect("signal size fits i64"),
                                device,
                            );
                            rt.wire_slot(&mut map, i, &t);
                            Some(t)
                        }
                        Field::ScratchBuffer => {
                            let shape = static_shape.ok_or_else(|| {
                                fail("a workspace buffer needs a static size".into())
                            })?;
                            let t = rt.alloc_gpu_tensor_on(
                                &format!("_plan_scratch_{i}"),
                                &shape,
                                dtype,
                                device,
                            );
                            rt.wire_slot(&mut map, i, &t);
                            Some(t)
                        }
                        // Boot binds these fields once their buffers exist.
                        Field::StaticBuffer
                        | Field::HiSparseHostMirror
                        | Field::WatermarkInput
                        | Field::CollectiveRegionData
                        | Field::CollectiveRegionSignal
                        | Field::CollectiveRegionTcm => None,
                        Field::AtomicCounters => {
                            let ep = ep.ok_or_else(|| {
                                fail("needs the ep-init handshake; serve with --ep".into())
                            })?;
                            let ordinal =
                                *slot.index.last().expect("a counter is a positional leaf");
                            let counter = ep.atomic_counters.get(ordinal).ok_or_else(|| {
                                fail(format!(
                                    "the handshake made {} counters",
                                    ep.atomic_counters.len()
                                ))
                            })?;
                            rt.wire_slot(&mut map, i, counter);
                            None
                        }
                        Field::EplbExpertLoad => {
                            return Err(fail(
                                "counts EPLB expert load, which Mach does not serve".into(),
                            ));
                        }
                        Field::SendBufPtrs | Field::RecvBufPtrs | Field::RecvCountPtrs => {
                            let ep = ep.ok_or_else(|| {
                                fail("needs the ep-init handshake; serve with --ep".into())
                            })?;
                            let groups = EP_NUM_POINTER_TABLES / 3;
                            let ordinal = *slot
                                .index
                                .last()
                                .expect("a pointer table is a positional leaf");
                            let base = match slot.field {
                                Field::SendBufPtrs => 0,
                                Field::RecvBufPtrs => groups,
                                _ => 2 * groups,
                            };
                            let table = ep.pointer_tables.get(base + ordinal).ok_or_else(|| {
                                fail("the handshake has no such pointer table".into())
                            })?;
                            let shape = static_shape.ok_or_else(|| {
                                fail("a pointer table needs a static size".into())
                            })?;
                            if elements(&shape) != table.len() {
                                return Err(fail(format!(
                                    "declares {shape:?}, the handshake holds {} pointers",
                                    table.len()
                                )));
                            }
                            let mut buf = vec![0u64; table.len()].into_boxed_slice();
                            buf.copy_from_slice(table);
                            // SAFETY: `buf` is boxed and owned by this set, so
                            // the address stays valid as long as the map.
                            unsafe {
                                rt.wire_scalar_slot(
                                    &mut map,
                                    i,
                                    buf.as_mut_ptr().cast(),
                                    &shape,
                                    dtype,
                                );
                            }
                            inputs.push(Input {
                                slot: i,
                                staged_slot: i,
                                field: slot.field,
                                kv: None,
                                row_leaf: None,
                                replica,
                                static_width: 0,
                                watermark: None,
                                dtype,
                                store: Store::Host {
                                    buf,
                                    wired: Some(SmallVec::from_slice(&shape)),
                                    max_shape: shape,
                                },
                            });
                            continue;
                        }
                        Field::WaitPayload => {
                            let flag = rt.alloc_completion_flag();
                            if flag.is_null() {
                                return Err(fail("the runtime has no completion flag".into()));
                            }
                            bitmask_flag = Some(flag as usize);
                            // Open until a fill writes the bitmask: a step
                            // that writes none reads the baseline, and only a
                            // fill, ordered on the stream, closes the gate.
                            rt.signal_completion_flag(flag, BITMASK_FLAG_VALUE);
                            let mut buf = vec![flag as u64, BITMASK_FLAG_VALUE].into_boxed_slice();
                            // SAFETY: `buf` is boxed and owned by this set, so
                            // the address stays valid as long as the map.
                            unsafe {
                                rt.wire_scalar_slot(
                                    &mut map,
                                    i,
                                    buf.as_mut_ptr().cast(),
                                    &[2],
                                    dtype,
                                );
                            }
                            inputs.push(Input {
                                slot: i,
                                staged_slot: i,
                                field: slot.field,
                                kv: None,
                                row_leaf: None,
                                replica,
                                static_width: 0,
                                watermark: None,
                                dtype,
                                store: Store::Host {
                                    buf,
                                    wired: Some(SmallVec::from_slice(&[2])),
                                    max_shape: vec![2],
                                },
                            });
                            continue;
                        }
                        other => {
                            return Err(fail(format!("the engine owns no persistent {other}")));
                        }
                    };
                    Store::Fixed(owned)
                }
                Binding::DeviceView if is_scratch(slot) || carried.contains(&i) => {
                    let max_shape = slot.max_shape.clone().expect("a device view has a maximum");
                    let tensor = if let Some(Store::Scratch {
                        tensor,
                        max_shape: shared_shape,
                        ..
                    }) = shared
                        .and_then(|set| set.inputs.iter().find(|input| input.slot == i))
                        .map(|input| &input.store)
                    {
                        assert_eq!(&max_shape, shared_shape, "shared scratch maximum shape");
                        rt.create_view(tensor, &max_shape, dtype)
                    } else if carried.contains(&i) {
                        // Filled before each forward from what the rows'
                        // requests' last steps returned, as the draft
                        // distributions are.
                        rt.alloc_zeroed_gpu_tensor_on(
                            "_plan_watermark_state",
                            &max_shape,
                            dtype,
                            device,
                        )
                    } else {
                        rt.alloc_gpu_tensor_on(&format!("_plan_{i}"), &max_shape, dtype, device)
                    };
                    Store::Scratch {
                        tensor,
                        view: TensorHandle::default(),
                        max_shape,
                        wired: SmallVec::new(),
                    }
                }
                Binding::HostScalar if slot.field == Field::PinnedBitmask => {
                    let mut max_shape = slot.max_shape.clone().expect("a host input has a maximum");
                    max_shape[0] = bounds.max_batch;
                    let words = usize::try_from(max_shape[2]).expect("a packed vocabulary");
                    Store::Bitmask {
                        buf: PinnedWords::new(rt, elements(&max_shape), u32::MAX).map_err(fail)?,
                        max_shape,
                        wired: SmallVec::new(),
                        baseline: vec![u32::MAX; words].into_boxed_slice(),
                        dirty: false,
                    }
                }
                Binding::DeviceView => {
                    let mut max_shape =
                        slot.max_shape.clone().expect("a device view has a maximum");
                    bounds.widen(slot, &mut max_shape);
                    let is_vision = matches!(
                        slot.field,
                        Field::ImageEmbeddings | Field::ImageTokenIndices
                    );
                    let empty = is_vision.then(|| {
                        let mut zero = max_shape.clone();
                        zero[0] = 0;
                        let t = rt.alloc_gpu_tensor_on(
                            &format!("_plan_{i}_empty"),
                            &zero,
                            dtype,
                            device,
                        );
                        rt.wire_slot(&mut map, i, &t);
                        t
                    });
                    match empty {
                        Some(empty) if !vision_capable || max_shape[0] == 0 => {
                            Store::TextOnly(empty)
                        }
                        empty => {
                            described.push(InputDescriptor::new(
                                i,
                                dtype,
                                &max_shape,
                                &[device],
                                &format!("_plan_{i}"),
                            ));
                            Store::Staged { device, empty }
                        }
                    }
                }
                Binding::HostScalar => {
                    let mut max_shape =
                        slot.max_shape.clone().expect("a host scalar has a maximum");
                    bounds.widen(slot, &mut max_shape);
                    let words = (elements(&max_shape) * dtype.size_bytes())
                        .div_ceil(8)
                        .max(1);
                    Store::Host {
                        buf: vec![0u64; words].into_boxed_slice(),
                        max_shape,
                        wired: None,
                    }
                }
                Binding::Read => unreachable!("an input plan has no output slots"),
            };
            inputs.push(Input {
                slot: i,
                staged_slot: i,
                field: slot.field,
                kv: None,
                row_leaf: None,
                replica,
                static_width,
                watermark: None,
                dtype,
                store,
            });
        }
        group_replica_inputs(&mut inputs, &mut described);
        let stager =
            GraphInputStager::new(rt, "_plan", described, DeviceBacking::Stable).with_peer_fanout();
        let per_row_width = (inputs.iter())
            .find(|input| input.field == Field::DraftScores)
            .map(|input| input.static_width);
        // Sized once here: a step's row fill reuses this allocation.
        // `all` is refused at boot; the conversion keeps staging unable to meet it.
        let row_kind = plan
            .row_kind
            .map(StagedRows::try_from)
            .transpose()
            .map_err(String::from)?;
        let logit_rows_bound = (plan.inputs.iter())
            .find(|slot| slot.field == Field::LogitRows)
            .and_then(|slot| slot.max_shape.as_deref())
            .map_or(0, elements);
        Ok(Self {
            map,
            stager,
            inputs,
            unified: kv.clone(),
            bitmask_flag,
            pins: Vec::new(),
            at_shape: None,
            static_buffers: None,
            hisparse: None,
            collective_regions: None,
            cache_window: None,
            lookback_depth,
            in_flight: Vec::new(),
            per_row_width,
            row_kind,
            logit_rows: LogitRowsBuffer::with_capacity(logit_rows_bound),
        })
    }

    /// Sets the window every windowed cache shares, which
    /// [`Field::WindowRows`] reads.
    ///
    /// # Errors
    /// The plan declares a field that reads the window and there is none.
    pub(crate) fn with_cache_window(mut self, window: Option<usize>) -> Result<Self, String> {
        if window.is_none()
            && let Some(input) = (self.inputs.iter()).find(|input| input.field == Field::WindowRows)
        {
            return Err(format!(
                "slot {} ({}) reads the cache window, but no window is shared by every \
                 windowed cache",
                input.slot, input.field
            ));
        }
        self.cache_window = window;
        Ok(self)
    }

    /// Names the next step's rows whose previous step is still in flight on
    /// the device, each with the row it sat at in that step: their history is
    /// staged from the graph's own record at that row
    /// ([`derived_fields::lookback_source`]). Every other launch stages with
    /// none.
    pub(crate) fn set_rows_in_flight(&mut self, rows: Vec<(RequestId, usize)>) {
        self.in_flight = rows;
    }

    /// Wires `plan`'s static buffers to `buffers`, which the artifact's
    /// `static_init` graph filled, and holds them for the map's life.
    ///
    /// # Errors
    /// A buffer the initializer did not write, or one it wrote at another
    /// shape or dtype.
    pub(crate) fn with_static_buffers(
        mut self,
        rt: &mut dyn RuntimeBridge,
        plan: &DecoderPlan,
        buffers: SharedStaticBuffers,
    ) -> Result<Self, String> {
        {
            let owner = buffers.lock().expect("static buffers lock");
            for (at, (slot, shape)) in plan.inputs.iter().zip(&plan.shapes).enumerate() {
                if slot.field == Field::StaticBuffer {
                    owner.wire(rt, &mut self.map, at, slot, shape)?;
                }
            }
        }
        self.static_buffers = Some(buffers);
        Ok(self)
    }

    /// Binds the profile's inputs before measuring KV capacity.
    pub(crate) fn with_watermark(
        mut self,
        rt: &mut dyn RuntimeBridge,
        plan: &DecoderPlan,
        bindings: Vec<(usize, WatermarkBinding<'_>)>,
    ) -> Self {
        for (at, binding) in bindings {
            let input = &mut self.inputs[at];
            let device = DecoderPlan::device_of(&plan.inputs[at]);
            let tensor = match binding {
                WatermarkBinding::Constant { shape, bytes } => rt.upload_to_gpu_on(
                    "_plan_watermark_constant",
                    bytes,
                    &shape,
                    input.dtype,
                    device,
                ),
                // The set made it a scratch when it was built.
                WatermarkBinding::Carried => {
                    assert!(
                        matches!(input.store, Store::Scratch { .. }),
                        "a carried watermark input is a scratch"
                    );
                    continue;
                }
                WatermarkBinding::PerStep(step) => {
                    input.watermark = Some(step);
                    continue;
                }
            };
            rt.wire_slot(&mut self.map, at, &tensor);
            input.store = Store::Fixed(Some(tensor));
        }
        self
    }

    /// Wires `plan`'s Hybrid `HiSparse` host mirror slot to `mirror`, which
    /// the boot installed on the KV pool, and holds it for the map's life.
    /// The set installs it again on each pool [`Self::rewire_kv`] wires.
    ///
    /// # Errors
    /// The plan declares no mirror slot, or one that is not `uint8`.
    pub(crate) fn with_hisparse_mirror(
        mut self,
        rt: &mut dyn RuntimeBridge,
        plan: &DecoderPlan,
        mirror: HiSparseMirror,
    ) -> Result<Self, String> {
        let mut wired = 0;
        for (at, slot) in plan.inputs.iter().enumerate() {
            if slot.field != Field::HiSparseHostMirror {
                continue;
            }
            if slot.dtype != "uint8" {
                return Err(format!(
                    "{}: the host mirror is uint8 bytes, not {}",
                    slot.path, slot.dtype
                ));
            }
            let (addr, bytes) = mirror.mirror();
            // SAFETY: `mirror` owns the registered region and this set holds
            // it until the map drops, so the pointer outlives every forward
            // the slot feeds.
            unsafe {
                rt.wire_scalar_slot(
                    &mut self.map,
                    at,
                    addr as *mut u8,
                    &[i64::try_from(bytes).expect("host bytes fit i64")],
                    Dtype::Uint8,
                );
            }
            wired += 1;
        }
        if wired == 0 {
            return Err("the decoder declares no HiSparse host mirror".to_owned());
        }
        self.hisparse = Some(mirror);
        Ok(self)
    }

    /// Wires `plan`'s `collective_regions` slots to `regions`, the device
    /// tensors the boot wrapped over the group the `collective_init` graph set
    /// up, and holds them for the map's life.
    ///
    /// # Errors
    /// The plan declares no region slot, or a field whose devices are not the
    /// group's.
    pub(crate) fn with_collective_regions(
        mut self,
        rt: &mut dyn RuntimeBridge,
        plan: &DecoderPlan,
        regions: CollectiveRegions,
    ) -> Result<Self, String> {
        let mut wired = [0usize; 3];
        for (at, slot) in plan.inputs.iter().enumerate() {
            let region = match slot.field {
                Field::CollectiveRegionData => Region::Data,
                Field::CollectiveRegionSignal => Region::Signal,
                Field::CollectiveRegionTcm => Region::Tcm,
                _ => continue,
            };
            let device = DecoderPlan::device_of(slot);
            let tensor = regions.tensor(region, device).ok_or_else(|| {
                format!(
                    "{}: reads device {device}'s region, but the group spans {} devices",
                    slot.path,
                    regions.devices()
                )
            })?;
            rt.wire_slot(&mut self.map, at, tensor);
            wired[region as usize] += 1;
        }
        if wired == [0; 3] {
            return Err("the decoder declares no collective regions".to_owned());
        }
        if let Some((region, n)) =
            (Region::ALL.iter().zip(wired)).find(|(_, n)| *n != regions.devices())
        {
            return Err(format!(
                "the decoder reads {n} {} regions, but the group spans {} devices",
                region.as_str(),
                regions.devices()
            ));
        }
        self.collective_regions = Some(regions);
        Ok(self)
    }

    /// Installs the `HiSparse` mirror again on the pool this set reads, which
    /// sizing replaced; a no-op without one.
    pub(crate) fn install_hisparse(&self, rt: &mut dyn RuntimeBridge) {
        if let Some(mirror) = &self.hisparse {
            mirror.install(rt, &self.unified);
        }
    }

    /// Stages the next steps at a captured shape's `records` while set: its
    /// host lengths and dispatch records on every replica, and the summed
    /// context bounds (`length`, `total_length`) with every row at its
    /// aligned cache bound, which a captured graph keeps across the steps
    /// that replay it. MAX's runner stages them from the aligned batch
    /// characteristics too. `None` stages each step's own.
    pub fn stage_at_shape(&mut self, records: Option<ShapeRecords>) {
        self.at_shape = records;
    }

    /// The shape records the next staging stages, if any.
    #[cfg(test)]
    pub(crate) fn shape_records(&self) -> Option<&ShapeRecords> {
        self.at_shape.as_ref()
    }

    /// The bytes the host slot of `field` holds, as last staged.
    #[cfg(test)]
    pub(crate) fn host_bytes(&self, field: Field) -> Option<&[u8]> {
        (self.inputs.iter().find(|input| input.field == field)).and_then(|input| {
            match &input.store {
                Store::Host { buf, .. } => Some(as_bytes(buf)),
                _ => None,
            }
        })
    }

    /// The sentinel id of the device view of the `n`th score input of
    /// `field` — `draft_scores` or `draft_score_coeffs` — as the step's
    /// staging left it, `None` when the graph declares none.
    #[cfg(test)]
    pub(crate) fn score_input_id(
        &mut self,
        rt: &mut engine_core::test_util::FakeBridge,
        field: Field,
        n: usize,
    ) -> Option<u32> {
        let (slot, device) = {
            let input = (self.inputs.iter())
                .filter(|input| input.field == field)
                .nth(n)?;
            let Store::Staged { device, .. } = &input.store else {
                return None;
            };
            (input.staged_slot, *device)
        };
        let view = self.stager.view(rt, slot, device);
        rt.sentinel_id_of(view)
    }

    /// Stages every input `capture` records in the `pinned` mode at its
    /// recorded value from here on, in place of the step's own: a bound
    /// every row keeps, which a captured graph may bake. Each row's own
    /// values stay exact in the inputs the graph reads on the device.
    ///
    /// # Errors
    /// A pinned value the input's dtype cannot hold.
    pub fn pin_host_inputs(
        &mut self,
        plan: &DecoderPlan,
        capture: &CaptureConfig,
    ) -> Result<(), String> {
        self.pins.clear();
        for input in &self.inputs {
            let slot = &plan.inputs[input.slot];
            let Some(how) = capture.host_input(slot.kind.as_str(), &slot.name) else {
                continue;
            };
            let pinned = how.mode == HostInputMode::Pinned;
            let Some(value) = how.value.as_ref().filter(|_| pinned) else {
                continue;
            };
            let bytes = pinned_bytes(value, input.dtype).ok_or_else(|| {
                format!(
                    "capture.host_inputs pins {} at {value}, which its {:?} cannot hold",
                    slot.path, input.dtype
                )
            })?;
            self.pins.push((input.slot, bytes));
        }
        Ok(())
    }

    /// Keeps a speculative step's bitmask from allowing token ids at or past
    /// `bound`, which `lm_head` padding rows hold.
    #[must_use]
    pub fn with_token_bound(mut self, bound: usize) -> Self {
        for input in &mut self.inputs {
            if let Store::Bitmask { buf, baseline, .. } = &mut input.store {
                let (full, rem) = (bound / 32, bound % 32);
                for (word, allowed) in baseline.iter_mut().enumerate() {
                    *allowed = match word.cmp(&full) {
                        std::cmp::Ordering::Less => u32::MAX,
                        std::cmp::Ordering::Equal if rem > 0 => (1 << rem) - 1,
                        _ => 0,
                    };
                }
                for row in buf.as_mut_slice().chunks_exact_mut(baseline.len()) {
                    row.copy_from_slice(baseline);
                }
            }
        }
        self
    }

    /// Wires every KV slot again from the unified cache's current views (the
    /// sized cache's once a stand-in was sized).
    pub fn rewire_kv(&mut self, rt: &mut dyn RuntimeBridge) {
        for input in &self.inputs {
            if let Store::Kv(view) = input.store {
                view.wire(rt, &mut self.map, input.slot, &self.unified);
            }
        }
        // The sized cache is a new pool, without the stand-in's mirror.
        self.install_hisparse(rt);
    }

    pub fn map(&mut self) -> &mut TensorMapHandle {
        &mut self.map
    }

    /// Each boundary input's buffer at its maximum shape, in the order the
    /// decoder declares them: where a pipeline stage copies the tensors the
    /// stage before it handed on, from the start, before the forward.
    pub(crate) fn stage_boundary_buffers(&self) -> Vec<&TensorHandle> {
        (self.inputs.iter())
            .filter(|input| input.field == Field::StageBoundaryInputs)
            .map(|input| match &input.store {
                Store::Scratch { tensor, .. } => tensor,
                _ => unreachable!("a boundary input is a device scratch"),
            })
            .collect()
    }

    /// This step's view of the input at `slot` that the executor fills from
    /// an earlier step's outputs: a sampled proposal's draft distributions,
    /// or a watermark's state. `None` when the step reads none of it, as a
    /// step that verifies no drafts reads no distributions.
    #[must_use]
    pub fn carried_at(&self, slot: usize) -> Option<&TensorHandle> {
        let input = self.inputs.iter().find(|input| input.slot == slot)?;
        match &input.store {
            Store::Scratch { view, wired, .. }
                if !wired.is_empty() && wired.iter().all(|&dim| dim > 0) =>
            {
                Some(view)
            }
            _ => None,
        }
    }

    /// Wires this step's input at `slot` to `output`, the kept output of the
    /// step that wrote exactly this step's rows, in place of its own buffer,
    /// which the next staging wires back. The caller keeps `output` alive
    /// until then.
    pub fn point_carried_at(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        slot: usize,
        output: &TensorHandle,
    ) {
        let input = (self.inputs.iter_mut())
            .find(|input| input.slot == slot)
            .expect("a carried input");
        let Store::Scratch { wired, .. } = &mut input.store else {
            unreachable!("a carried input is a device scratch");
        };
        rt.wire_slot(&mut self.map, input.slot, output);
        wired.clear();
    }

    /// The decoder's signal buffers in slot order, which is device order:
    /// the ones a broadcasting overlap feed takes after its replica bounds.
    pub(crate) fn feed_signals(&self) -> Vec<&TensorHandle> {
        (self.inputs.iter())
            .filter(|input| input.field == Field::Signal)
            .filter_map(|input| match &input.store {
                Store::Fixed(tensor) => tensor.as_ref(),
                _ => None,
            })
            .collect()
    }

    /// The staged buffers the overlap feed writes through: the token input
    /// and a fused graph's draft input on device 0, then the draft scores a
    /// per-row verify's plan declares, then each cache-length input
    /// group-major and device-minor, then the 3-axis positions on device 0
    /// when the decoder takes them, the order `overlap_feed`
    /// declares. `None` when the plan lacks one of them or stages it
    /// elsewhere.
    pub(crate) fn feed_destinations(&self) -> Option<Vec<&TensorHandle>> {
        let staged = |input: &Input| match input.store {
            Store::Staged { device, .. } => self
                .stager
                .staged_view(input.staged_slot, device)
                .map(|view| (device, view)),
            _ => None,
        };
        let only = |field: Field| {
            let mut found = self.inputs.iter().filter(|input| input.field == field);
            let input = found.next()?;
            found.next().is_none().then_some(input)
        };
        let declares = |field: Field| self.inputs.iter().any(|i| i.field == field);
        let mut dests = Vec::new();
        for field in [Field::Tokens, Field::DraftTokens] {
            if field == Field::DraftTokens && !declares(field) {
                continue;
            }
            let (device, view) = staged(only(field)?)?;
            (device == 0).then_some(())?;
            dests.push(view);
        }
        // The scores destination sits right after the drafts; a plan that
        // declares no scores input has none.
        if self.inputs.iter().any(|i| i.field == Field::DraftScores) {
            let (device, view) = staged(only(Field::DraftScores)?)?;
            (device == 0).then_some(())?;
            dests.push(view);
        }
        let mut lengths: Vec<(usize, usize, &TensorHandle)> = Vec::new();
        for input in self
            .inputs
            .iter()
            .filter(|i| i.field == Field::CacheLengths)
        {
            let (device, view) = staged(input)?;
            lengths.push((input.kv?, device, view));
        }
        lengths.sort_by_key(|&(group, device, _)| (group, device));
        dests.extend(lengths.into_iter().map(|(.., view)| view));
        if self.inputs.iter().any(|i| i.field == Field::PositionIds) {
            let (device, view) = staged(only(Field::PositionIds)?)?;
            (device == 0).then_some(())?;
            dests.push(view);
        }
        Some(dests)
    }

    /// How many destinations [`Self::feed_destinations`] will return once
    /// a step has staged, counted from the plan alone plus the per-row
    /// flag's scores view: views exist only after the first step. `None` on
    /// the same conditions.
    #[must_use]
    pub fn feed_destination_count(&self, per_row_verify: bool) -> Option<usize> {
        let staged = |input: &Input| match input.store {
            Store::Staged { device, .. } => self.stager.has(input.staged_slot).then_some(device),
            _ => None,
        };
        let only = |field: Field| {
            let mut found = self.inputs.iter().filter(|input| input.field == field);
            let input = found.next()?;
            found.next().is_none().then_some(input)
        };
        let drafts = self.inputs.iter().any(|i| i.field == Field::DraftTokens);
        for field in [Field::Tokens, Field::DraftTokens] {
            if field == Field::DraftTokens && !drafts {
                continue;
            }
            (staged(only(field)?)? == 0).then_some(())?;
        }
        let mut lengths = 0;
        for input in self
            .inputs
            .iter()
            .filter(|i| i.field == Field::CacheLengths)
        {
            staged(input)?;
            input.kv?;
            lengths += 1;
        }
        let positions = if self.inputs.iter().any(|i| i.field == Field::PositionIds) {
            (staged(only(Field::PositionIds)?)? == 0).then_some(())?;
            1
        } else {
            0
        };
        Some(feed_destination_count(
            drafts,
            lengths,
            positions,
            per_row_verify,
        ))
    }

    /// Stages `batch` into every per-step slot, in slot order: host buffers
    /// and placeholders first, then every device input in one send, then each
    /// device input's view wired at its staged shape.
    pub fn update(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch) {
        self.stage_batch(rt, batch, None);
    }

    /// Stages a boundary-replayed forward, whose moved row widths need the
    /// records rebuilt from the forward's own rows.
    pub fn update_replayed(&mut self, rt: &mut dyn RuntimeBridge, forward: &ReadyBatch) {
        let k = forward.spec_plan.verify_width();
        let decode_width = u32::try_from(1 + k).expect("verify width fits u32");
        let splits = &forward.data_parallel_splits;
        let records: Vec<engine_kv::RowRecords> = if splits.is_empty() {
            vec![
                self.unified
                    .cache()
                    .row_records(&row_dims(forward, 0..forward.batch_size()), decode_width),
            ]
        } else {
            (0..splits.len() - 1)
                .map(|replica| {
                    self.unified.cache().row_records(
                        &row_dims(forward, splits[replica]..splits[replica + 1]),
                        decode_width,
                    )
                })
                .collect()
        };
        self.stage_batch(rt, forward, Some(&records));
    }

    #[allow(clippy::too_many_lines)]
    fn stage_batch<'a>(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &'a ReadyBatch,
        records: Option<&'a [engine_kv::RowRecords]>,
    ) {
        let Self {
            map,
            stager,
            inputs,
            unified,
            bitmask_flag,
            pins,
            at_shape,
            cache_window,
            lookback_depth,
            in_flight,
            per_row_width,
            row_kind,
            logit_rows,
            ..
        } = self;
        let trims = (inputs.iter()).any(|input| input.field == Field::ReplaySkip);
        // A per-row graph binds `num_steps` at K on every step, so its
        // drafts, bitmask and distributions stage K wide; the budget stays w.
        let drafts_width = per_row_width.unwrap_or_else(|| batch.spec_plan.verify_width());
        let derived = (inputs.iter())
            .any(|input| is_derived(input.field))
            .then(|| DerivedStep::new(batch, *cache_window, *lookback_depth, in_flight, trims));
        if let Some(derived) = derived.as_ref().filter(|derived| derived.plan.trimmed()) {
            derived.declare_skipped_window_writes(batch, unified);
        }
        let derived = derived.as_ref();
        let per_replica_probs = (inputs.iter())
            .filter(|input| input.field == Field::DraftProbs)
            .count()
            > 1;
        let mut staged_now: SmallVec<[usize; 16]> = SmallVec::new();
        let mut fill = None;
        let sampling = row_sampling(inputs, batch);
        let step = StepStaging {
            records,
            at_shape: at_shape.as_ref(),
            derived,
            drafts_width,
            per_row_graph: per_row_width.is_some(),
        };
        {
            let mut st = stager.begin(rt);
            for (n, input) in inputs.iter().enumerate() {
                if let Store::TextOnly(_) = input.store {
                    assert!(
                        batch.vision.is_none(),
                        "slot {} ({}) is text-only in this input set, but the batch carries vision rows",
                        input.slot,
                        input.field,
                    );
                }
                if !matches!(input.store, Store::Staged { .. }) {
                    continue;
                }
                if input.staged_slot != input.slot {
                    // A replica follower reads the bytes its leader stages.
                    // Grouping is limited to fields that stage every step, so
                    // the leader always has bytes for it; checked below.
                    staged_now.push(n);
                    continue;
                }
                let _phase = phase_of(input.field);
                let staged = if input.field == Field::LogitRows {
                    Some(stage_logit_rows(batch, *row_kind, logit_rows))
                } else {
                    stage(input, batch, unified, sampling.as_ref(), &step)
                };
                if let Some(Staged { shape, bytes }) =
                    staged.map(|staged| pinned(pins, input.slot, staged))
                    && !matches!(bytes, Bytes::Empty)
                {
                    st.put_bytes(input.slot, &shape, bytes.as_slice());
                    staged_now.push(n);
                }
            }
            debug_assert!(
                staged_now.iter().all(|&n| {
                    let leader = inputs[n].staged_slot;
                    leader == inputs[n].slot || staged_now.iter().any(|&m| inputs[m].slot == leader)
                }),
                "a replica follower is wired to a leader that staged nothing this step"
            );
            let _send = phase::PhaseScope::new(Phase::ExecH2dSend);
            let _sent = st.send();
        }
        for (n, input) in inputs.iter_mut().enumerate() {
            match &mut input.store {
                Store::Staged { device, empty } => {
                    if staged_now.contains(&n) {
                        let view = stager.view(rt, input.staged_slot, *device);
                        if input.field == Field::ImageEmbeddings
                            && let Some(vision) = &batch.vision
                        {
                            // Rows already on the GPU copy in after the staged
                            // host rows, on the same stream.
                            copy_rows(rt, view, &vision.device_rows);
                        }
                        rt.wire_slot(map, input.slot, view);
                    } else {
                        let empty = empty.as_ref().expect("only a vision slot stages nothing");
                        rt.wire_slot(map, input.slot, empty);
                    }
                }
                Store::Host { .. } => {
                    let _phase = phase_of(input.field);
                    let staged = if input.field == Field::LogitRows {
                        Some(stage_logit_rows(batch, *row_kind, logit_rows))
                    } else {
                        stage(input, batch, unified, sampling.as_ref(), &step)
                    };
                    if let Some(staged) = staged {
                        input.write_host(rt, map, pinned(pins, input.slot, staged));
                    }
                }
                Store::Bitmask { .. } | Store::Scratch { .. } => {
                    fill =
                        fill.or(input.stage_spec(rt, map, batch, per_replica_probs, drafts_width));
                }
                Store::TextOnly(_) | Store::Fixed(_) | Store::Kv(_) => {}
            }
        }
        match (*bitmask_flag, fill) {
            // The fill writes the bitmask once the stream has run the step in
            // flight, which reads the same buffer, then signals the gate the
            // step's graph waits on, so the loop never waits for that step.
            (Some(flag), Some(fill)) => {
                let flag = flag as *mut core::ffi::c_void;
                let task = Box::new(move || fill.write());
                // Staging runs before any capture begins, and every backend
                // that allocates the flag (CUDA, HIP) runs stream host
                // functions, so a refusal is a driver failure. Writing the
                // fill here instead would race the step in flight's read of
                // the same buffer, so the step fails rather than waits.
                if rt
                    .enqueue_gated_host_task(flag, BITMASK_FLAG_VALUE, task)
                    .is_err()
                {
                    panic!(
                        "the runtime refused the gated grammar bitmask fill; the step in \
                         flight may still read the bitmask, so it cannot be written from \
                         the host",
                    );
                }
            }
            // No step reads the bitmask behind a graph without the wait, so
            // the synchronous step writes it now; its masks are published.
            (None, Some(fill)) => fill.write(),
            // Nothing to write: the gate stays as the last fill left it.
            (_, None) => {}
        }
    }
}

/// The masks the scheduler publishes for a step once the step before
/// commits, with the launched row of each of the scheduler's rows in order:
/// a padded replay's pad rows take none of the published masks.
struct GatedMasks {
    masks: Arc<GrammarMaskGate>,
    rows: Vec<usize>,
    /// The step, named in the error a timeout raises.
    batch_id: u64,
    plan: engine_core::ready_batch::SpecStepPlan,
    mixed: bool,
}

/// A step's grammar bitmask write: its masks, or the reset of the masks the
/// step before left. The runtime runs it on a host worker once the stream has
/// run the step in flight, which reads the same buffer, and holds the step's
/// wait on the bitmask until it returns.
struct BitmaskFill {
    words: *mut u32,
    len: usize,
    baseline: Box<[u32]>,
    shape: SmallVec<[i64; 3]>,
    /// The step before left grammar rows to reset.
    dirty: bool,
    /// `None` when the step carries no grammar row and only resets.
    masks: Option<GatedMasks>,
}

// SAFETY: `words` is the set's page-locked bitmask, which lives as long as
// the executor. Every write to it is a fill the stream orders: the step it is
// for waits on the fill's gate before it reads the buffer, and the step
// before it finished reading it before the stream reached the fill.
unsafe impl Send for BitmaskFill {}

impl BitmaskFill {
    /// Writes the masks over the bitmask, or only the reset when the step
    /// carries none or its masks were abandoned; the scheduler then discards
    /// the step's grammar rows. Masks that have not come at
    /// [`GRAMMAR_MASK_GATE_TIMEOUT`] are abandoned the same way.
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    fn write(self) {
        let Self {
            words,
            len,
            baseline,
            shape,
            dirty,
            masks,
        } = self;
        // SAFETY: see `Send`.
        let buf = unsafe { std::slice::from_raw_parts_mut(words, len) };
        let wrote = masks.is_some_and(
            |GatedMasks {
                 masks,
                 rows,
                 batch_id,
                 plan,
                 mixed,
             }| {
                let started = std::time::Instant::now();
                // The gate lends the masks, so the device's wait holds no copy.
                let wrote = (masks.with_published(GRAMMAR_MASK_GATE_TIMEOUT, |published| {
                    let rows = rows.iter().copied();
                    write_bitmask(buf, &baseline, &shape, rows.zip(published), dirty);
                }))
                .is_some();
                if !wrote && started.elapsed() >= GRAMMAR_MASK_GATE_TIMEOUT {
                    tracing::warn!(
                        batch_id,
                        ?plan,
                        mixed,
                        timeouts = engine_core::mask_gate_timeouts(),
                        "a step's gate gave up waiting for its grammar masks; its \
                         grammar rows run unmasked and are discarded"
                    );
                }
                wrote
            },
        );
        if !wrote {
            write_bitmask(buf, &baseline, &shape, std::iter::empty(), dirty);
        }
    }
}

/// KV metadata depends on the group, leaf and replica, never the TP rank.
/// Keep each graph slot's device view, but stage its bytes through one id.
fn group_replica_inputs(inputs: &mut [Input], described: &mut Vec<InputDescriptor<usize>>) {
    let mut grouped: Vec<InputDescriptor<usize>> = Vec::with_capacity(described.len());
    for descriptor in described.drain(..) {
        let input = &inputs[descriptor.id];
        let shared = matches!(
            input.field,
            Field::CacheLengths
                | Field::LookupTable
                | Field::ScalesLookupTable
                | Field::HiSparseHostTable
                | Field::HiSparseHotTable
                | Field::LiveRowIds
                | Field::CheckpointRowIds
                | Field::CheckpointTokens
                | Field::AttentionDispatchMetadata
                | Field::DraftAttentionDispatchMetadata
        );
        let leader = shared
            .then(|| {
                grouped.iter_mut().find(|candidate| {
                    let other = &inputs[candidate.id];
                    input.field == other.field
                        && input.kv == other.kv
                        && input.row_leaf == other.row_leaf
                        && input.replica == other.replica
                        && descriptor.dtype == candidate.dtype
                        && descriptor.max_shape == candidate.max_shape
                        && !candidate.destinations.contains(&descriptor.destinations[0])
                })
            })
            .flatten();
        if let Some(leader) = leader {
            inputs[descriptor.id].staged_slot = leader.id;
            leader
                .destinations
                .extend_from_slice(&descriptor.destinations);
        } else {
            grouped.push(descriptor);
        }
    }
    *described = grouped
        .into_iter()
        .map(|mut descriptor| {
            descriptor.destinations.sort_unstable();
            if matches!(
                inputs[descriptor.id].field,
                Field::ImageEmbeddings | Field::ImageTokenIndices
            ) {
                descriptor
            } else {
                descriptor.packed()
            }
        })
        .collect();
}

/// The `(query_len, cache_len)` of `batch`'s rows in `rows`, the dims the
/// KV manager builds its row records from.
fn row_dims(batch: &ReadyBatch, rows: Range<usize>) -> Vec<(u32, u32)> {
    rows.map(|row| batch.sequences[row].verify_row_dims(batch.spec_plan))
        .collect()
}

/// The rows a stage's boundary tensors hold for `batch`: its tokens, and on a
/// speculating last stage each verify row's drafts, which the stages before
/// it computed as tokens.
pub(crate) fn boundary_rows(batch: &ReadyBatch) -> usize {
    let drafts = (batch.spec_draft_tokens.as_ref())
        .map_or(0, |drafts| drafts.iter().map(SmallVec::len).sum());
    batch.tokens.len() + drafts
}

/// The `[rows, positions, words]` a step's bitmask takes: each row's
/// verified positions and the one after them, over `max_shape`'s packed
/// vocabulary.
#[allow(clippy::cast_possible_wrap)]
fn bitmask_shape(batch: &ReadyBatch, max_shape: &[i64], positions: usize) -> SmallVec<[i64; 3]> {
    SmallVec::from_slice(&[batch.batch_size() as i64, positions as i64, max_shape[2]])
}

/// The `[rows, drafts, vocab]` a step's draft distributions take: one per
/// staged draft of each row.
#[allow(clippy::cast_possible_wrap)]
fn draft_probs_shape(rows: usize, width: usize, max_shape: &[i64]) -> SmallVec<[i64; 3]> {
    SmallVec::from_slice(&[rows as i64, width as i64, max_shape[2]])
}

/// Words a graph copies to the device at every launch and replay, kept at
/// one address in a page-locked pad: a captured copy reads its source from
/// the address the capture recorded and needs it pinned.
struct PinnedWords {
    pad: engine_core::HostPadToken,
    len: usize,
}

impl PinnedWords {
    /// `len` words of `fill` in a page-locked pad.
    ///
    /// # Errors
    /// The bridge has no aligned page-locked pad of `len` words. Pageable
    /// memory would fail a captured copy or turn it synchronous, so there is
    /// no heap fallback.
    fn new(rt: &mut dyn RuntimeBridge, len: usize, fill: u32) -> Result<Self, String> {
        let pad = rt
            .alloc_host_pad(len * std::mem::size_of::<u32>(), 0)
            .filter(|pad| {
                pad.host_ptr()
                    .addr()
                    .is_multiple_of(std::mem::align_of::<u32>())
            })
            .ok_or_else(|| {
                format!("no aligned page-locked buffer of {len} words for the grammar bitmask")
            })?;
        let mut words = Self { pad, len };
        words.as_mut_slice().fill(fill);
        Ok(words)
    }

    #[cfg(test)]
    #[allow(clippy::cast_ptr_alignment)] // `new` keeps only an aligned pad.
    fn as_slice(&self) -> &[u32] {
        // SAFETY: the pad holds at least `len` aligned words while it lives,
        // and only this set writes them.
        unsafe { std::slice::from_raw_parts(self.pad.host_ptr().cast(), self.len) }
    }

    #[allow(clippy::cast_ptr_alignment)] // `new` keeps only an aligned pad.
    fn as_mut_slice(&mut self) -> &mut [u32] {
        // SAFETY: as `as_slice`; `&mut self` makes the borrow unique.
        unsafe { std::slice::from_raw_parts_mut(self.pad.host_ptr().cast(), self.len) }
    }
}

/// Writes each `(row, masks)` over the bitmask `buf` at `shape`, every
/// position of which holds `baseline`, first resetting all of it after a
/// `dirty` step, whose rows lay at another shape. A row's mask clears the
/// words past the ones it carries and never allows an id the baseline denies.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn write_bitmask<'m>(
    buf: &mut [u32],
    baseline: &[u32],
    shape: &[i64],
    masks: impl IntoIterator<Item = (usize, &'m Vec<Option<Vec<u32>>>)>,
    dirty: bool,
) {
    if dirty {
        for position in buf.chunks_exact_mut(baseline.len()) {
            position.copy_from_slice(baseline);
        }
    }
    let (rows, positions, words) = (shape[0] as usize, shape[1] as usize, shape[2] as usize);
    for (row, row_masks) in masks.into_iter().filter(|&(row, _)| row < rows) {
        for (position, mask) in row_masks.iter().enumerate().take(positions) {
            let Some(allowed) = mask else { continue };
            let at = (row * positions + position) * words;
            let words = &mut buf[at..at + words];
            let n = allowed.len().min(words.len());
            words[..n].copy_from_slice(&allowed[..n]);
            words[n..].fill(0);
            for (word, bound) in words.iter_mut().zip(baseline) {
                *word &= *bound;
            }
        }
    }
}

/// The artifact boot's forward: its one planned input set feeding a decoder
/// the bridge holds beside, not as, its main model.
pub struct PlannedForward<'a> {
    pub inputs: &'a mut PlannedInputSet,
    pub decoder: &'a ModelHandle,
}

impl CaptureTarget for PlannedForward<'_> {
    fn stage(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch) {
        self.inputs.update(rt, batch);
    }

    fn capture(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) -> TensorMapHandle {
        rt.capture_graph_with(batch_id, self.decoder, key, self.inputs.map())
    }

    fn replay(&mut self, rt: &mut dyn RuntimeBridge, batch_id: u64, key: u64) {
        rt.replay_graph_with(batch_id, self.decoder, key, self.inputs.map());
    }
}

impl ShapeTarget for PlannedForward<'_> {
    fn stage_at_shape(&mut self, records: Option<ShapeRecords>) {
        self.inputs.stage_at_shape(records);
    }
}

impl OverlapForward for PlannedForward<'_> {
    fn feed_destinations(&self) -> Option<Vec<&TensorHandle>> {
        self.inputs.feed_destinations()
    }

    fn feed_signals(&self) -> Vec<&TensorHandle> {
        self.inputs.feed_signals()
    }

    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        fed: Option<AsyncExecToken>,
    ) -> AsyncExecToken {
        match fed {
            Some(fed) => rt.execute_model_async_after(self.decoder, self.inputs.map(), fed),
            None => rt.execute_model_async_with(self.decoder, self.inputs.map()),
        }
    }
}

impl Input {
    /// Writes this step's bitmask into a bitmask input, or views a device
    /// buffer the step reads or writes at the step's shape.
    /// `per_replica_probs` when the graph takes a draft distributions input
    /// per data-parallel replica, each sized to its replica's rows. Writes no
    /// bitmask here: it returns the fill that writes this step's masks, or
    /// resets the ones the step before left, `None` when nothing changes.
    fn stage_spec(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        map: &mut TensorMapHandle,
        batch: &ReadyBatch,
        per_replica_probs: bool,
        drafts_width: usize,
    ) -> Option<BitmaskFill> {
        let mut fill = None;
        match &mut self.store {
            Store::Bitmask {
                buf,
                max_shape,
                wired,
                baseline,
                dirty,
            } => {
                let shape = bitmask_shape(batch, max_shape, drafts_width + 1);
                assert_fits(self.slot, self.field, &shape, max_shape);
                let masks = (batch.grammar_mask_gate.as_ref()).map(|masks| GatedMasks {
                    masks: Arc::clone(masks),
                    rows: (batch.sequences.iter().enumerate())
                        .filter(|(_, seq)| !seq.is_padding)
                        .map(|(row, _)| row)
                        .collect(),
                    batch_id: batch.batch_id,
                    plan: batch.spec_plan,
                    mixed: batch.is_mixed(),
                });
                if masks.is_some() || *dirty {
                    let words = buf.as_mut_slice();
                    // A fill with masks may write them.
                    let next_dirty = masks.is_some();
                    fill = Some(BitmaskFill {
                        words: words.as_mut_ptr(),
                        len: words.len(),
                        baseline: baseline.clone(),
                        shape: shape.clone(),
                        dirty: *dirty,
                        masks,
                    });
                    *dirty = next_dirty;
                }
                if wired.as_slice() != shape.as_slice() {
                    // SAFETY: `buf` is owned by this set and never
                    // reallocates, so the pointer outlives the map.
                    unsafe {
                        rt.wire_scalar_slot(
                            map,
                            self.slot,
                            buf.as_mut_slice().as_mut_ptr().cast(),
                            &shape,
                            self.dtype,
                        );
                    }
                    *wired = shape;
                }
            }
            Store::Scratch {
                tensor,
                view,
                max_shape,
                wired,
            } => {
                let shape = match self.field {
                    Field::DraftProbs => {
                        let splits = &batch.data_parallel_splits;
                        let rows = if per_replica_probs && splits.len() > self.replica + 1 {
                            splits[self.replica + 1] - splits[self.replica]
                        } else if per_replica_probs && self.replica > 0 {
                            0
                        } else {
                            batch.batch_size()
                        };
                        draft_probs_shape(rows, drafts_width, max_shape)
                    }
                    Field::StageBoundaryInputs => {
                        let rows = i64::try_from(boundary_rows(batch)).expect("rows fit i64");
                        SmallVec::from_slice(&[rows, max_shape[1]])
                    }
                    // The only watermark input kept in a device scratch is
                    // its carried state, over the replica's rows.
                    Field::WatermarkInput => {
                        let splits = &batch.data_parallel_splits;
                        let rows = if splits.len() > self.replica + 1 {
                            splits[self.replica + 1] - splits[self.replica]
                        } else if self.replica > 0 {
                            0
                        } else {
                            batch.batch_size()
                        };
                        let rows = i64::try_from(rows).expect("rows fit i64");
                        SmallVec::from_slice(&[rows, max_shape[1]])
                    }
                    _ => bitmask_shape(batch, max_shape, drafts_width + 1),
                };
                assert_fits(self.slot, self.field, &shape, max_shape);
                if wired.as_slice() != shape.as_slice() {
                    *view = rt.create_view(tensor, &shape, self.dtype);
                    rt.wire_slot(map, self.slot, view);
                    *wired = shape;
                }
            }
            _ => unreachable!("a speculative input is a bitmask or a device buffer"),
        }
        fill
    }

    /// Copies `staged` into this host input's buffer and wires it, rewiring
    /// only when the shape changed.
    fn write_host(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        map: &mut TensorMapHandle,
        staged: Staged<'_>,
    ) {
        let bytes = staged.bytes.as_slice();
        assert_eq!(
            bytes.len(),
            elements(&staged.shape) * self.dtype.size_bytes(),
            "slot {} ({}) staged {} bytes for shape {:?}",
            self.slot,
            self.field,
            bytes.len(),
            staged.shape,
        );
        let Store::Host {
            buf,
            max_shape,
            wired,
        } = &mut self.store
        else {
            unreachable!("only a host slot writes host bytes");
        };
        assert_fits(self.slot, self.field, &staged.shape, max_shape);
        // SAFETY: `buf` holds at least `max_shape`'s bytes, which bound
        // `bytes` (asserted above), and `u64` alignment covers every element
        // type.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buf.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        if wired.as_deref() != Some(staged.shape.as_slice()) {
            // SAFETY: `buf` is boxed and owned by this set; it never
            // reallocates, so the pointer outlives the map.
            unsafe {
                rt.wire_scalar_slot(
                    map,
                    self.slot,
                    buf.as_mut_ptr().cast(),
                    &staged.shape,
                    self.dtype,
                );
            }
            *wired = Some(staged.shape);
        }
    }
}

/// The sampling of `batch`'s rows, when `inputs` take it.
fn row_sampling(inputs: &[Input], batch: &ReadyBatch) -> Option<RowSamplingParams> {
    inputs
        .iter()
        .any(|input| {
            matches!(
                input.field,
                Field::Seed
                    | Field::Temperature
                    | Field::TopK
                    | Field::TopP
                    | Field::MaxK
                    | Field::MinTopP
            )
        })
        .then(|| RowSamplingParams::from_sequences(&batch.sequences, &SamplerConfig::default()))
}

/// The static width a score input declares — the last dim of its shape —
/// or `None` when its rank or its width dim is not the static one a per-row
/// verify binds at export.
pub(crate) fn static_score_width(shape: &[engine_batch::Dim], rank: usize) -> Option<usize> {
    if shape.len() != rank {
        return None;
    }
    match shape.last()? {
        engine_batch::Dim::Static(width) => usize::try_from(*width).ok(),
        engine_batch::Dim::Symbolic(_) => None,
    }
}

/// The overlap feed's destination count, shared by the input set and the boot's geometry so the
/// two cannot drift: the tokens, a fused graph's drafts, the lengths and positions. The sidecar's
/// flag, not the plan's declaration, adds the scores view.
pub(crate) fn feed_destination_count(
    drafts: bool,
    lengths: usize,
    positions: usize,
    per_row_verify: bool,
) -> usize {
    1 + usize::from(drafts) + lengths + positions + usize::from(per_row_verify)
}

/// Whether the set allocates `slot` a device scratch of its own at its
/// largest, which each step views at its own size.
fn is_scratch(slot: &Slot) -> bool {
    slot.binding == Binding::DeviceView
        && matches!(
            slot.field,
            Field::DeviceBitmaskScratch | Field::DraftProbs | Field::StageBoundaryInputs
        )
}

fn is_kv(kind: Kind) -> bool {
    matches!(kind, Kind::PagedKv | Kind::RecurrentState)
}

/// The input each KV slot of `slots` takes, in the order the graph declares
/// them: the `i`-th KV slot takes the `i`-th input the cache feeds, since the
/// graph declares its KV inputs and the cache feeds them both in the order of
/// MAX's KV tree.
///
/// # Errors
/// A KV slot count other than the cache's input count, or a slot whose input
/// is another field, device, cache or region than the slot declares.
pub fn kv_inputs_in_order(
    slots: &[Slot],
    fed: &[KvInput],
    sources: &[InputSource],
) -> Result<Vec<KvInput>, String> {
    let kv: Vec<&Slot> = slots.iter().filter(|slot| is_kv(slot.kind)).collect();
    if kv.len() != fed.len() {
        return Err(format!(
            "the decoder takes {} KV inputs, but the KV cache feeds {}",
            kv.len(),
            fed.len()
        ));
    }
    (kv.into_iter().zip(fed.iter().zip(sources)))
        .map(|(slot, (&input, source))| {
            let (field, .., fed_device) = fed_slot(input);
            let device = DecoderPlan::device_of(slot);
            let cache = kv_cache(slot);
            // A recurrent slot's index is its device, then its region.
            let region = (slot.kind == Kind::RecurrentState)
                .then(|| slot.index.get(1).copied())
                .flatten();
            if field == slot.field
                && fed_device == device
                && source.cache == cache
                && source.region == region
            {
                return Ok(input);
            }
            Err(format!(
                "{}: the graph declares {} of cache {cache:?}, region {region:?}, on \
                 gpu:{device} where the KV cache feeds {field} of cache {:?}, region \
                 {:?}, on gpu:{fed_device}",
                slot.path, slot.field, source.cache, source.region
            ))
        })
        .collect()
}

/// The cache a KV slot reads: its group's path below the graph's `kv` group,
/// which is the cache's path in MAX's KV tree.
fn kv_cache(slot: &Slot) -> &str {
    match slot.group_path.strip_prefix("kv") {
        Some("") => "",
        Some(rest) => rest.strip_prefix('.').unwrap_or(&slot.group_path),
        None => &slot.group_path,
    }
}

/// The field the KV cache feeds as `fed`, the KV group or recurrent leaf it
/// reads, and the device it feeds.
fn fed_slot(fed: KvInput) -> (Field, Option<usize>, Option<LeafId>, usize) {
    match fed {
        KvInput::Blocks { group, device } => (Field::KvBlocks, Some(group), None, device),
        KvInput::CacheLengths { group, device } => (Field::CacheLengths, Some(group), None, device),
        KvInput::LookupTable { group, device } => (Field::LookupTable, Some(group), None, device),
        KvInput::MaxPromptLength { device } => (Field::MaxPromptLength, None, None, device),
        KvInput::MaxCacheLength { device } => (Field::MaxCacheLength, None, None, device),
        KvInput::PageStride { group, device } => (Field::PageStride, Some(group), None, device),
        KvInput::Scales { group, device } => (Field::KvScales, Some(group), None, device),
        KvInput::ScalesPageStride { group, device } => {
            (Field::ScalesPageStride, Some(group), None, device)
        }
        KvInput::ScalesLookupTable { group, device } => {
            (Field::ScalesLookupTable, Some(group), None, device)
        }
        KvInput::DispatchMetadata { group, device } => {
            (Field::AttentionDispatchMetadata, Some(group), None, device)
        }
        KvInput::DraftDispatchMetadata { group, device } => (
            Field::DraftAttentionDispatchMetadata,
            Some(group),
            None,
            device,
        ),
        KvInput::MlaNumPartitions { group, device } => {
            (Field::MlaNumPartitions, Some(group), None, device)
        }
        KvInput::DraftMlaNumPartitions { group, device } => {
            (Field::DraftMlaNumPartitions, Some(group), None, device)
        }
        KvInput::MixedStepSplit { group, device } => {
            (Field::MixedStepSplit, Some(group), None, device)
        }
        KvInput::Pool { leaf, device } => (Field::Pool, None, Some(leaf), device),
        KvInput::LiveRowIds { leaf, device } => (Field::LiveRowIds, None, Some(leaf), device),
        KvInput::CheckpointRowIds { leaf, device } => {
            (Field::CheckpointRowIds, None, Some(leaf), device)
        }
        KvInput::CheckpointTokens { device } => (Field::CheckpointTokens, None, None, device),
    }
}

/// Input `slot`, which the KV cache feeds as `fed`: a leaf's pages wired once,
/// a step table staged on its device, or a host scalar. `on_host` is where the
/// graph takes the slot, and a replica spans `replica_devices` devices.
#[allow(clippy::too_many_arguments)]
fn fed_input(
    slot: usize,
    on_host: bool,
    fed: KvInput,
    replica_devices: usize,
    map: &mut TensorMapHandle,
    rt: &mut dyn RuntimeBridge,
    kv: &UnifiedKv,
    bounds: &EngineBounds,
    described: &mut Vec<InputDescriptor<usize>>,
) -> Input {
    let (field, group, row_leaf, device) = fed_slot(fed);
    let dtype = staged_dtype(field).unwrap_or_else(|| {
        let leaf = row_leaf.unwrap_or_else(|| kv.group_leaf(group.expect("blocks of a group")));
        kv.cache().leaf_binding(leaf).dtype
    });
    let store = match fed {
        KvInput::Blocks { group, device } | KvInput::Scales { group, device } => {
            KvView::Blocks { group, device }.wired(rt, map, slot, kv)
        }
        KvInput::Pool { leaf, device } => KvView::Leaf { leaf, device }.wired(rt, map, slot, kv),
        // An MLA cache's dispatch record is device resident.
        KvInput::CacheLengths { .. }
        | KvInput::LookupTable { .. }
        | KvInput::ScalesLookupTable { .. }
        | KvInput::LiveRowIds { .. }
        | KvInput::CheckpointRowIds { .. }
        | KvInput::CheckpointTokens { .. }
        | KvInput::DispatchMetadata { .. }
        | KvInput::DraftDispatchMetadata { .. }
            if !on_host =>
        {
            described.push(InputDescriptor::new(
                slot,
                dtype,
                &bounds.fed(fed, kv),
                &[device],
                &format!("_plan_{slot}"),
            ));
            Store::Staged {
                device,
                empty: None,
            }
        }
        _ => {
            let max_shape = bounds.fed(fed, kv);
            let words = (elements(&max_shape) * dtype.size_bytes())
                .div_ceil(8)
                .max(1);
            Store::Host {
                buf: vec![0u64; words].into_boxed_slice(),
                max_shape,
                wired: None,
            }
        }
    };
    Input {
        slot,
        staged_slot: slot,
        field,
        kv: group,
        row_leaf,
        replica: device / replica_devices,
        static_width: 0,
        watermark: None,
        dtype,
        store,
    }
}

/// The per-step context every `stage` arm shares: the replay records a
/// boundary-replayed forward stages, the captured shape's records, the
/// derived step's fields, and the width the step's drafts stage at.
struct StepStaging<'a> {
    records: Option<&'a [engine_kv::RowRecords]>,
    at_shape: Option<&'a ShapeRecords>,
    derived: Option<&'a DerivedStep>,
    drafts_width: usize,
    /// The graph merges each row's own draft count, picked on the device.
    per_row_graph: bool,
}

/// The rows `batch`'s head gathers, filled into the set's reused buffer.
fn stage_logit_rows<'a>(
    batch: &ReadyBatch,
    kind: Option<StagedRows>,
    rows: &'a mut LogitRowsBuffer,
) -> Staged<'a> {
    let kind = kind.expect("a plan with a logit_rows input records its kind");
    let rows = rows.fill(batch, kind, batch.spec_plan.verify_width() + 1);
    Staged {
        shape: SmallVec::from_slice(&[i64::try_from(rows.len()).expect("row count fits i64")]),
        bytes: Bytes::Borrowed(as_bytes(rows)),
    }
}

/// The bytes `input` takes for `batch`, or `None` for a slot wired once.
/// `sampling` holds the batch's rows' sampling, for a plan that takes it.
// One arm per field of the table; splitting it would scatter the table.
#[allow(clippy::cast_possible_wrap, clippy::too_many_lines)]
fn stage<'a>(
    input: &Input,
    batch: &'a ReadyBatch,
    unified: &UnifiedKv,
    sampling: Option<&'a RowSamplingParams>,
    step: &StepStaging<'a>,
) -> Option<Staged<'a>> {
    let StepStaging {
        records,
        at_shape,
        derived,
        drafts_width,
        per_row_graph,
    } = step;
    let derived = || derived.expect("a plan with batch-context fields derives its step");
    // The records of the slot's replica, when the forward's rows differ from
    // the step's (a boundary replay).
    let replayed = || -> &engine_kv::RowRecords {
        &records.expect("a replayed forward stages its own row records")[input.replica]
    };
    let sampling = || sampling.expect("a plan that takes sampling inputs gets its rows' sampling");
    let kv = &batch.kv_inputs;
    let rows = batch.batch_size() as i64;
    let one = |bytes: SmallVec<[u8; 32]>, n: usize| Staged {
        shape: SmallVec::from_slice(&[n as i64]),
        bytes: Bytes::Owned(bytes),
    };
    // The unified cache has no allocation classes: each KV group's step
    // inputs are its own.
    let group = || {
        let g = input.kv.expect("a KV field is in a paged_kv group");
        &kv.classes[g]
    };
    // A data-parallel batch orders its rows by replica; a slot of replica
    // `r` takes only `r`'s rows and reads `r`'s own step.
    let splits = &batch.data_parallel_splits;
    let replica_rows = || {
        if splits.is_empty() {
            0..batch.batch_size()
        } else {
            splits[input.replica]..splits[input.replica + 1]
        }
    };
    // The slot's group's dispatch record.
    let record = || -> &'a [i64] {
        let g = input.kv.expect("dispatch metadata is in a paged_kv group");
        if records.is_some() {
            let leaf = unified.group_leaf(g);
            return &replayed()
                .per_group_dispatch
                .iter()
                .find(|record| record.leaf == leaf)
                .expect("a replica's records hold each group's dispatch record")
                .fields;
        }
        if let Some(shape) = at_shape {
            return &shape.dispatch[g];
        }
        if splits.is_empty() {
            return &kv.per_group_dispatch_metadata[g];
        }
        let leaf = unified.group_leaf(g);
        &(batch.kv_steps[input.replica].per_group_dispatch.iter())
            .find(|record| record.leaf == leaf)
            .expect("a replica's step holds each group's dispatch record")
            .fields
    };
    // The slot's group's record for a draft forward, from its replica's step.
    let draft_record = || -> &'a [i64] {
        let g = input.kv.expect("dispatch metadata is in a paged_kv group");
        if let Some(shape) = at_shape {
            return &shape.draft_dispatch[g];
        }
        let leaf = unified.group_leaf(g);
        &(batch.kv_steps[input.replica]
            .per_group_draft_dispatch
            .iter())
        .find(|record| record.leaf == leaf)
        .expect("a speculative step holds each group's draft dispatch record")
        .fields
    };
    // `[q_max_seq_len, max_cache_valid_len]` of the slot's replica.
    let max_lengths = || -> [u32; 2] {
        if records.is_some() {
            return replayed().max_lengths;
        }
        if let Some(shape) = at_shape {
            return shape.max_lengths;
        }
        if splits.is_empty() {
            let lengths = &kv.class0().max_lengths;
            [lengths[0], lengths[1]]
        } else {
            batch.kv_steps[input.replica].max_lengths
        }
    };
    Some(match input.field {
        Field::KvBlocks
        | Field::KvScales
        | Field::Signal
        | Field::Pool
        | Field::ScratchBuffer
        | Field::StaticBuffer
        | Field::HiSparseHostMirror
        | Field::CollectiveRegionData
        | Field::CollectiveRegionSignal
        | Field::CollectiveRegionTcm
        | Field::AtomicCounters
        | Field::EplbExpertLoad
        | Field::SendBufPtrs
        | Field::RecvBufPtrs
        | Field::RecvCountPtrs
        | Field::PinnedBitmask
        | Field::WaitPayload
        | Field::DeviceBitmaskScratch
        | Field::DraftProbs
        | Field::StageBoundaryInputs => return None,
        Field::WatermarkInput => {
            let (shape, bytes) = input.watermark?.stage(&batch.sequences[replica_rows()]);
            Staged {
                shape: SmallVec::from_slice(&shape),
                bytes: Bytes::Owned(bytes),
            }
        }
        Field::WindowStart => device_values(&derived().window_start),
        Field::WriteFloor => device_values(&derived().write_floor),
        Field::WindowRows => extent(derived().window_rows),
        Field::LookbackTokens => {
            let step = derived();
            Staged {
                shape: SmallVec::from_slice(&[step.rows.len() as i64, step.lookback_depth as i64]),
                bytes: Bytes::Borrowed(as_bytes(&step.lookback.0)),
            }
        }
        Field::LookbackMask => {
            let step = derived();
            Staged {
                shape: SmallVec::from_slice(&[step.rows.len() as i64, step.lookback_depth as i64]),
                bytes: Bytes::Borrowed(as_bytes(&step.lookback.1)),
            }
        }
        Field::LookbackSource => device_values(&derived_fields::lookback_source(&derived().rows)),
        Field::ImageTokenMask => {
            let step = derived();
            Staged {
                shape: SmallVec::from_slice(&[step.image_mask.len() as i64]),
                bytes: Bytes::Borrowed(as_bytes(&step.image_mask)),
            }
        }
        // The per-row width read parses this extent: active tokens plus
        // verify drafts per row, matching the image mask length.
        Field::MergedRows => extent(derived().image_mask.len()),
        Field::ReplaySkip => row_values(&derived().plan.skip),
        Field::ReplayRowIndices => row_values(&derived().replica(input.replica).row_indices),
        Field::ReplayOffsets => row_values(&derived().replica(input.replica).offsets),
        Field::ReplayLongest => extent(derived().replica(input.replica).longest),
        Field::Tokens => Staged {
            shape: SmallVec::from_slice(&[batch.tokens.len() as i64]),
            bytes: token_bytes(input, &batch.tokens),
        },
        Field::RowOffsets | Field::HostRowOffsets => Staged {
            shape: SmallVec::from_slice(&[batch.row_offsets.len() as i64]),
            bytes: Bytes::Borrowed(as_bytes(&batch.row_offsets)),
        },
        // A speculative step's logits: each verified position's and the one
        // after them.
        Field::ReturnNLogits if batch.spec_plan != SpecStepPlan::Plain => {
            one(le(&[batch.spec_plan.verify_width() as i64 + 1]), 1)
        }
        Field::ReturnNLogits => one(le(&[batch.return_n_logits()]), 1),
        // The row gather fills the set's reused buffer outside this table.
        Field::LogitRows => unreachable!("the row gather fills the set's reused buffer"),
        Field::DataParallelSplits if splits.is_empty() => one(le(&[0i64, rows]), 2),
        Field::DataParallelSplits => {
            let bounds: SmallVec<[i64; 9]> = splits.iter().map(|&s| s as i64).collect();
            one(le(&bounds), bounds.len())
        }
        Field::CacheLengths => {
            let rows = replica_rows();
            Staged {
                shape: SmallVec::from_slice(&[rows.len() as i64]),
                bytes: Bytes::Borrowed(as_bytes(&group().cache_lengths[rows])),
            }
        }
        // A replica's step holds only its own rows, from row 0 and in its
        // lookup rows' order.
        Field::HiSparseHostTable | Field::HiSparseHotTable => {
            let sparse = (batch.kv_steps[input.replica].sparse.as_ref())
                .expect("a step of a cache with a sparse leaf carries its HiSparse tables");
            let (table, width, len) = if input.field == Field::HiSparseHostTable {
                (as_bytes(&sparse.host), sparse.host_width, sparse.host.len())
            } else {
                (as_bytes(&sparse.hot), sparse.hot_width, sparse.hot.len())
            };
            let rows = len / width.max(1);
            Staged {
                shape: SmallVec::from_slice(&[rows as i64, width as i64]),
                bytes: Bytes::Borrowed(table),
            }
        }
        Field::LookupTable | Field::ScalesLookupTable => {
            let class = group();
            let (rows, width) = (replica_rows(), class.lut_width);
            Staged {
                shape: SmallVec::from_slice(&[rows.len() as i64, width as i64]),
                bytes: Bytes::Borrowed(as_bytes(
                    &class.lookup_table[rows.start * width..rows.end * width],
                )),
            }
        }
        // Per sequence, so the same in every class.
        Field::MaxPromptLength => one(le(&[max_lengths()[0]]), 1),
        Field::MaxCacheLength => one(le(&[max_lengths()[1]]), 1),
        Field::MixedStepSplit => {
            let record = if records.is_some() {
                replayed().mixed_step_split
            } else if splits.is_empty() {
                batch.sole_step_mixed_step_split_record()
            } else {
                batch.mixed_step_split_record(input.replica)
            };
            one(le(&record), MIXED_STEP_SPLIT_SIZE)
        }
        Field::PageStride | Field::ScalesPageStride => {
            let g = input.kv.expect("page_stride is in a paged_kv group");
            one(le(&[unified.group_page_stride(g)]), 1)
        }
        Field::AttentionDispatchMetadata => {
            let g = input.kv.expect("dispatch metadata is in a paged_kv group");
            let len = unified
                .cache()
                .attention()
                .expect("a cache staging dispatch metadata sizes it from its attention geometry")
                .groups[g]
                .dispatch_metadata
                .len();
            Staged {
                shape: SmallVec::from_slice(&[len as i64]),
                bytes: Bytes::Borrowed(as_bytes(&record()[..len])),
            }
        }
        Field::DraftAttentionDispatchMetadata => {
            let record = draft_record();
            Staged {
                shape: SmallVec::from_slice(&[record.len() as i64]),
                bytes: Bytes::Borrowed(as_bytes(record)),
            }
        }
        Field::MlaNumPartitions | Field::DraftMlaNumPartitions => {
            let g = input.kv.expect("MLA partitions are in a paged_kv group");
            let target = input.field == Field::MlaNumPartitions;
            let record = if target { record() } else { draft_record() };
            let attention = (unified.cache().attention())
                .expect("a cache staging MLA partitions sizes them from its attention geometry");
            let partitions = attention
                .num_partitions(g, record)
                .expect("an MLA dispatch record holds its partition count");
            let schema = &attention.groups[g].dispatch_metadata;
            // A draft forward never splits, so its decode view is empty.
            let decode = (schema.fields.iter())
                .position(|f| *f == engine_core::DispatchMetadataField::DecodeNumPartitions)
                .filter(|_| target)
                .and_then(|at| record.get(at).copied())
                .unwrap_or(0);
            let width = schema.host_num_partitions_len();
            one(
                le(engine_kv::dispatch::mla_partition_scalar(width, partitions, decode).as_slice()),
                width,
            )
        }
        Field::DraftTokens => {
            let k = *drafts_width;
            let verify = batch.spec_plan.verify_width();
            let drafts: Vec<i64> = match (&batch.spec_draft_tokens, verify) {
                (Some(carried), _) if k > 0 => carried
                    .iter()
                    .flat_map(|row| {
                        // A probe or warmup that carries fewer than K
                        // zero-pads to K, as the token route's carrier does.
                        row.iter()
                            .take(k)
                            .copied()
                            .chain(std::iter::repeat_n(0, k.saturating_sub(row.len())))
                    })
                    .collect(),
                // A per-row context step carries no drafts: zeroed K-wide
                // rows, as the token route's `per_row_context_inputs` stages.
                (None, 0) if k > 0 => vec![0; batch.batch_size() * k],
                _ => {
                    assert_eq!(verify, 0, "a verify step carries every row's drafts");
                    Vec::new()
                }
            };
            Staged {
                shape: SmallVec::from_slice(&[rows, k as i64]),
                bytes: Bytes::Owned(SmallVec::from_slice(token_bytes(input, &drafts).as_slice())),
            }
        }
        Field::Seed => row_values(&sampling().seed),
        Field::Temperature => row_values(&sampling().temperature),
        Field::TopK => row_values(&sampling().top_k),
        Field::TopP => row_values(&sampling().top_p),
        // Rows decode under the strict acceptance rule.
        Field::InThinkingPhase => per_row(batch, |_| 0u8),
        Field::MaxK => scalar(le(&[sampling().max_k])),
        Field::MinTopP => scalar(le(&[sampling().min_top_p])),
        Field::ImageEmbeddings => match &batch.vision {
            None => Staged {
                shape: SmallVec::new(),
                bytes: Bytes::Empty,
            },
            Some(vision) => Staged {
                shape: SmallVec::from_slice(&[i64::from(vision.rows), i64::from(vision.hidden)]),
                bytes: Bytes::Embeddings(vision.host_embeddings()),
            },
        },
        Field::ImageTokenIndices => match &batch.vision {
            None => Staged {
                shape: SmallVec::new(),
                bytes: Bytes::Empty,
            },
            Some(vision) => {
                let indices = &vision.image_token_indices;
                let k = batch.spec_plan.verify_width();
                // A per-row graph merges each row's own draft count, which it
                // picks on the device: the scheduler keeps images off its
                // verify steps.
                assert!(
                    k == 0 || !per_row_graph,
                    "a per-row verify step carries image rows"
                );
                Staged {
                    shape: SmallVec::from_slice(&[indices.len() as i64]),
                    bytes: if k == 0 {
                        Bytes::Borrowed(as_bytes(indices))
                    } else {
                        Bytes::Owned(le(&merged_image_indices(indices, &batch.row_offsets, k)))
                    },
                }
            }
        },
        Field::PositionIds => {
            let tokens = batch.tokens.len();
            assert_eq!(
                batch.decoder_position_ids.len(),
                3 * tokens,
                "the decoder reads M-RoPE positions; the batch producer must fill \
                 decoder_position_ids ([3, n_tokens])",
            );
            let k = batch.spec_plan.verify_width();
            if k == 0 {
                return Some(Staged {
                    shape: SmallVec::from_slice(&[3, tokens as i64]),
                    bytes: Bytes::Borrowed(as_bytes(&batch.decoder_position_ids)),
                });
            }
            // A verify step's window merges each row's drafts in after its
            // tokens, and a draft is text: it advances every axis by one.
            let merged = tokens + batch.batch_size() * k;
            let mut positions = Vec::with_capacity(3 * merged);
            for axis in batch.decoder_position_ids.chunks_exact(tokens) {
                let mut at = 0;
                for seq in &batch.sequences {
                    let row = &axis[at..at + seq.active_tokens.len()];
                    let last = *row.last().expect("a verified row holds a token");
                    positions.extend_from_slice(row);
                    positions.extend((1..=k as i64).map(|d| last + d));
                    at += row.len();
                }
            }
            Staged {
                shape: SmallVec::from_slice(&[3, merged as i64]),
                bytes: Bytes::Owned(le(&positions)),
            }
        }
        Field::LiveRowIds => {
            let leaf = input
                .row_leaf
                .expect("live row ids are in a recurrent_state group");
            let table = batch.kv_steps[input.replica]
                .rows_of(leaf)
                .unwrap_or_else(|| panic!("the step has no {leaf:?} row table"));
            Staged {
                shape: SmallVec::from_slice(&[
                    i64::from(table.layers),
                    (table.rows.len() / table.layers as usize) as i64,
                ]),
                bytes: Bytes::Borrowed(as_bytes(&table.rows)),
            }
        }
        Field::CheckpointRowIds => {
            let leaf = input
                .row_leaf
                .expect("checkpoint row ids are in a recurrent_state group");
            let step = &batch.kv_steps[input.replica];
            let table = step
                .checkpoint_rows_of(leaf)
                .unwrap_or_else(|| panic!("the step has no {leaf:?} checkpoint row table"));
            Staged {
                shape: SmallVec::from_slice(&[
                    i64::from(table.layers),
                    step.checkpoint_batch() as i64,
                    step.checkpoint_slots as i64,
                ]),
                bytes: Bytes::Borrowed(as_bytes(&table.rows)),
            }
        }
        Field::CheckpointTokens => {
            let step = &batch.kv_steps[input.replica];
            Staged {
                shape: SmallVec::from_slice(&[
                    step.checkpoint_batch() as i64,
                    step.checkpoint_slots as i64,
                ]),
                bytes: Bytes::Borrowed(as_bytes(&step.checkpoint_tokens)),
            }
        }
        // Both are bounds sized from host lengths, which a fed step's rows
        // run ahead of by up to the fed margin.
        // At a captured shape, every row at the aligned bound.
        Field::Length if at_shape.is_some() => {
            let page = unified.cache().page_size();
            let row = (max_lengths()[1] as usize + unified.cache().fed_margin() as usize)
                .next_multiple_of(page);
            let total = i32::try_from(replica_rows().len() * row)
                .expect("summed page-aligned context fits the graph's int32");
            one(le(&[total]), 1)
        }
        Field::TotalLength if at_shape.is_some() => {
            let reach = (unified.cache().attention())
                .and_then(|attention| attention.drafts)
                .map_or(0, |drafts| drafts.num_draft_tokens)
                + unified.cache().fed_margin();
            let rows = u32::try_from(replica_rows().len()).expect("rows fit u32");
            let total = (max_lengths()[1].checked_add(reach))
                .and_then(|row| row.checked_mul(rows))
                .expect("summed context length fits in u32");
            one(le(&[total]), 1)
        }
        Field::Length => one(
            le(&[batch.summed_page_aligned_context_length(
                replica_rows(),
                unified.cache().page_size(),
                unified.cache().fed_margin() as usize,
            )]),
            1,
        ),
        Field::TotalLength => {
            // MAX's `cache_valid_length_for_context` also counts, on every
            // row, the drafts a speculative step writes past what it verifies.
            let rows = replica_rows();
            let reach = (unified.cache().attention())
                .and_then(|attention| attention.drafts)
                .map_or(0, |drafts| drafts.num_draft_tokens)
                + unified.cache().fed_margin();
            let total = u32::try_from(rows.len())
                .ok()
                .and_then(|n| n.checked_mul(reach))
                .and_then(|drafts| batch.total_context_length(rows).checked_add(drafts))
                .expect("summed context length fits in u32");
            one(le(&[total]), 1)
        }
        Field::NextTokenLogits
        | Field::Logits
        | Field::LogitOffsets
        | Field::LastHiddenState
        | Field::LastHiddenStatePerDevice
        | Field::AllHiddenStates
        | Field::AllNormalizedHiddenStates
        | Field::SelectedLayerHiddenStates
        | Field::HiddenStateTap
        | Field::StageBoundaryOutputs
        | Field::ConvStates
        | Field::SparseIndexRows
        | Field::VisionEmbeddings
        | Field::NumAccepted
        | Field::NextTokens
        | Field::NextDraftTokens
        | Field::NextDraftScores
        | Field::VerifyLengths
        | Field::NextDraftProbs
        | Field::NextWatermarkState
        | Field::DebugOutput => unreachable!("an output field in an input plan"),
        // The previous step's draft scores, staged at the width the export
        // fixed; a step without a carrier stages zeros at that width.
        Field::DraftScores => {
            let width = input.static_width;
            let rows = batch.batch_size();
            let scores: SmallVec<[u8; 32]> = match &batch.spec_per_row {
                Some(carrier) => {
                    let flat: Vec<f32> = (carrier.draft_scores.iter())
                        .flat_map(|row| row.iter().copied())
                        .collect();
                    assert_eq!(
                        flat.len(),
                        rows * width,
                        "the score carrier's rows must hold the graph's declared width"
                    );
                    le(&flat)
                }
                None => le(&vec![0.0; rows * width]),
            };
            Staged {
                shape: SmallVec::from_slice(&[rows as i64, width as i64]),
                bytes: Bytes::Owned(scores),
            }
        }
        // The calibrator's coefficients over the draft positions, one past
        // the scores' width, which the same carrier holds.
        Field::DraftScoreCoeffs => {
            let width = input.static_width;
            let coeffs: SmallVec<[u8; 32]> = match &batch.spec_per_row {
                Some(carrier) => {
                    assert_eq!(
                        carrier.score_coeffs.len(),
                        width,
                        "the score carrier's coefficients must hold the graph's declared width"
                    );
                    le(carrier.score_coeffs.as_slice())
                }
                None => le(&vec![0.0; width]),
            };
            Staged {
                shape: SmallVec::from_slice(&[width as i64]),
                bytes: Bytes::Owned(coeffs),
            }
        }
        Field::VisionRow
        | Field::VisionSegment
        | Field::VisionRowIndex
        | Field::VisionSelfIndex
        | Field::VisionHostMax => {
            unreachable!("a vision encoder field in a decoder plan")
        }
        Field::ItemPositionIds | Field::PositionAdvance => {
            unreachable!("a preprocessing graph output in a decoder plan")
        }
        Field::BlockDiffusionTokens
        | Field::BlockDiffusionRowOffsets
        | Field::BlockDiffusionScLogits
        | Field::BlockDiffusionScEnabled
        | Field::BlockDiffusionTemperature => {
            unreachable!("a block-diffusion canvas field in a decoder plan")
        }
    })
}

/// One value per row of `batch`, staged on the device.
#[allow(clippy::cast_possible_wrap)]
fn per_row<T: Scalar>(batch: &ReadyBatch, value: impl Fn(&SequenceInfo) -> T) -> Staged<'static> {
    let values: Vec<T> = batch.sequences.iter().map(value).collect();
    Staged {
        shape: SmallVec::from_slice(&[values.len() as i64]),
        bytes: Bytes::Owned(le(&values)),
    }
}

/// `values` staged on the device, owned.
#[allow(clippy::cast_possible_wrap)]
fn device_values<T: Scalar>(values: &[T]) -> Staged<'static> {
    Staged {
        shape: SmallVec::from_slice(&[values.len() as i64]),
        bytes: Bytes::Owned(le(values)),
    }
}

/// A shape-only input: `n` zero bytes, whose length the graph reads.
#[allow(clippy::cast_possible_wrap)]
fn extent(n: usize) -> Staged<'static> {
    Staged {
        shape: SmallVec::from_slice(&[n as i64]),
        bytes: Bytes::Owned(SmallVec::from_elem(0, n)),
    }
}

/// Whether `field` is a batch-context field [`derived_fields`] computes.
fn is_derived(field: Field) -> bool {
    matches!(
        field,
        Field::WindowStart
            | Field::WriteFloor
            | Field::WindowRows
            | Field::LookbackTokens
            | Field::LookbackMask
            | Field::LookbackSource
            | Field::ImageTokenMask
            | Field::MergedRows
            | Field::ReplaySkip
            | Field::ReplayRowIndices
            | Field::ReplayOffsets
            | Field::ReplayLongest
    )
}

/// One step's rows as [`derived_fields`] reads them (replicas in order, pad
/// rows included), and what the step's batch-context fields derive from
/// them, computed once for every slot that reads them.
struct DerivedStep {
    rows: Vec<StepRow>,
    /// The extent of [`Field::WindowRows`]; 0 without a cache window.
    window_rows: usize,
    /// The declared lookback depth.
    lookback_depth: usize,
    /// Each row's replay bounds: where its window reads start and the
    /// position below which it writes no shared page. Nonzero only on a
    /// prefill row rebuilding a request-private window below its prefix hit.
    window_start: Vec<i32>,
    write_floor: Vec<i32>,
    /// `[rows, lookback_depth]` tokens and their mask.
    lookback: (Vec<i64>, Vec<u8>),
    /// One byte per merged row.
    image_mask: Vec<u8>,
    plan: ReplayPlan,
}

impl DerivedStep {
    /// `trims` when the decoder takes the replay plan: a step with a long
    /// prompt chunk then runs the layers past the last KV source on each
    /// row's final window only ([`ReplayPlan::trim`]).
    fn new(
        batch: &ReadyBatch,
        window: Option<usize>,
        lookback_depth: usize,
        in_flight: &[(RequestId, usize)],
        trims: bool,
    ) -> Self {
        let rows: Vec<StepRow> = (batch.sequences.iter())
            .map(|seq| StepRow {
                cached: seq.cached_token_count,
                active: seq.active_tokens.len(),
                prefill: seq.is_prefilling,
                padding: seq.is_padding,
                in_flight_row: (in_flight.iter())
                    .find(|(id, _)| *id == seq.id)
                    .map(|&(_, at)| at),
            })
            .collect();
        let seqs = &batch.sequences;
        // The scheduler keeps a row's newest predecessors, newest first:
        // position `cached - 1 - j` is slot `j`.
        let slot = |row: usize, position: usize| {
            let seq = &seqs[row];
            seq.cached_token_count
                .checked_sub(position + 1)
                .filter(|&j| j < lookback_depth)
        };
        let lookback = derived_fields::lookback(
            &rows,
            lookback_depth,
            |row, position| {
                let token = seqs[row].lookback[slot(row, position)?];
                (token >= 0).then_some(i64::from(token))
            },
            |row, position| slot(row, position).is_some_and(|j| seqs[row].lookback_dead[j] != 0),
        );
        let verify_width = batch.spec_plan.verify_width();
        let image_mask = derived_fields::image_token_mask(&rows, verify_width, |row, position| {
            let Ok(position) = i32::try_from(position) else {
                return false;
            };
            (seqs[row].images.iter())
                .any(|image| image.image_token_indices.binary_search(&position).is_ok())
        });
        let splits: SmallVec<[usize; 9]> = if batch.data_parallel_splits.is_empty() {
            smallvec::smallvec![0, rows.len()]
        } else {
            batch.data_parallel_splits.iter().copied().collect()
        };
        let plan = match window.filter(|_| trims) {
            Some(window) => {
                ReplayPlan::for_step(&rows, verify_width, &splits, window, ReplayPlan::MIN_TOKENS)
            }
            None => ReplayPlan::keep_all(&rows, verify_width, &splits),
        };
        Self {
            window_rows: window.map_or(0, |window| derived_fields::window_rows(&rows, window)),
            rows,
            lookback_depth,
            window_start: seqs.iter().map(|seq| seq.swa_begin).collect(),
            write_floor: seqs.iter().map(|seq| seq.global_write_floor).collect(),
            lookback,
            image_mask,
            plan,
        }
    }

    /// Tells the pool which window-leaf tokens the trim leaves unwritten, so
    /// the pages they touch are never published as prefix-cache hits.
    fn declare_skipped_window_writes(&self, batch: &ReadyBatch, unified: &UnifiedKv) {
        for (seq, &skip) in batch.sequences.iter().zip(&self.plan.skip) {
            if skip > 0 {
                let from = u32::try_from(seq.cached_token_count).expect("a cache length fits u32");
                unified
                    .cache()
                    .skip_window_writes(seq.id, from..from + skip.unsigned_abs());
            }
        }
    }

    /// Replica `r`'s kept rows.
    fn replica(&self, r: usize) -> &ReplicaReplay {
        self.plan
            .replicas
            .get(r)
            .unwrap_or_else(|| panic!("the step's replay plan has no replica {r}"))
    }
}

/// `indices`, packed token positions, moved into a verify step's merged
/// window: each row's tokens then its `k` drafts, the layout the decoder
/// scatters image embeddings into. A position in row `r` moves `r * k` on;
/// an out-of-bounds index ([`engine_core::MM_OOB_INDEX`]) stays dropped.
fn merged_image_indices(indices: &[i32], row_offsets: &[u32], k: usize) -> Vec<i32> {
    let tokens = row_offsets.last().map_or(0, |&end| end as usize);
    indices
        .iter()
        .map(|&index| {
            let Some(at) = usize::try_from(index).ok().filter(|&at| at < tokens) else {
                return index;
            };
            // Rows before `at`'s: offsets past the first that end at or before it.
            let row = row_offsets[1..].partition_point(|&end| end as usize <= at);
            i32::try_from(at + row * k).expect("a merged position fits i32")
        })
        .collect()
}

/// `values`, one per row, staged on the device.
#[allow(clippy::cast_possible_wrap)]
fn row_values<T: Scalar>(values: &[T]) -> Staged<'_> {
    Staged {
        shape: SmallVec::from_slice(&[values.len() as i64]),
        bytes: Bytes::Borrowed(as_bytes(values)),
    }
}

/// A rank-0 host value.
/// `staged` with every element at the slot's pinned value, for a slot
/// [`PlannedInputSet::pin_host_inputs`] pinned.
fn pinned<'a>(pins: &[(usize, SmallVec<[u8; 8]>)], slot: usize, staged: Staged<'a>) -> Staged<'a> {
    let Some((_, element)) = pins.iter().find(|(pinned, _)| *pinned == slot) else {
        return staged;
    };
    let elements: usize = (staged.shape.iter())
        .map(|&dim| usize::try_from(dim).unwrap_or(0))
        .product();
    Staged {
        bytes: Bytes::Owned(SmallVec::from_vec(element.repeat(elements))),
        shape: staged.shape,
    }
}

/// One element of `dtype` holding `value` exactly, little-endian; `None`
/// when it cannot.
fn pinned_bytes(value: &serde_json::Number, dtype: Dtype) -> Option<SmallVec<[u8; 8]>> {
    let bytes: SmallVec<[u8; 8]> = match dtype {
        Dtype::Int64 => SmallVec::from_slice(&value.as_i64()?.to_le_bytes()),
        Dtype::Int32 => SmallVec::from_slice(&i32::try_from(value.as_i64()?).ok()?.to_le_bytes()),
        Dtype::Uint64 => SmallVec::from_slice(&value.as_u64()?.to_le_bytes()),
        Dtype::Uint32 => SmallVec::from_slice(&u32::try_from(value.as_u64()?).ok()?.to_le_bytes()),
        #[allow(clippy::cast_possible_truncation)] // a float32 input takes the nearest float
        Dtype::Float32 => SmallVec::from_slice(&(value.as_f64()? as f32).to_le_bytes()),
        _ => return None,
    };
    Some(bytes)
}

fn scalar(bytes: SmallVec<[u8; 32]>) -> Staged<'static> {
    Staged {
        shape: SmallVec::new(),
        bytes: Bytes::Owned(bytes),
    }
}

/// What the engine can put in a slot at most. The artifact bounds each
/// per-step input by its export's settings; Mach's own can exceed them (its
/// page table is wider, for one), and the bound only sizes a staging buffer,
/// so each buffer takes the larger of the two. Image rows are the exception:
/// KV sizing reserves exactly the configured rows and the scheduler admits no
/// more, so the image buffers take that many, zero on a text-only serve. The
/// token count per step depends on scheduling flags, so `engine-cli` widens
/// it in the plan.
struct EngineBounds {
    max_batch: i64,
    replica_rows: i64,
    lut_width: i64,
    max_image_rows: i64,
}

impl EngineBounds {
    #[allow(clippy::cast_possible_wrap)]
    fn new(max_batch_size: usize, max_image_rows: usize, kv: &UnifiedKv) -> Self {
        Self {
            max_batch: max_batch_size as i64,
            replica_rows: max_batch_size.div_ceil(kv.cache().derived().replicas.max(1)) as i64,
            lut_width: kv.lut_width() as i64,
            max_image_rows: max_image_rows as i64,
        }
    }

    /// The most the KV cache stages into `fed`.
    fn fed(&self, fed: KvInput, kv: &UnifiedKv) -> Vec<i64> {
        match fed {
            // stage() slices these records by replica_rows(); recurrent row
            // tables already belong to one replica's KvStep.
            KvInput::CacheLengths { .. } => vec![self.replica_rows],
            KvInput::LookupTable { .. } | KvInput::ScalesLookupTable { .. } => {
                vec![self.replica_rows, self.lut_width]
            }
            KvInput::LiveRowIds { leaf, .. } => {
                let LeafGraph::Rows { layers } = kv.cache().leaf_binding(leaf).graph else {
                    unreachable!("row ids index a leaf read by rows");
                };
                vec![i64::from(layers), self.replica_rows]
            }
            KvInput::CheckpointRowIds { leaf, .. } => {
                let LeafGraph::Rows { layers } = kv.cache().leaf_binding(leaf).graph else {
                    unreachable!("row ids index a leaf read by rows");
                };
                vec![
                    i64::from(layers),
                    self.replica_rows,
                    i64::from(kv.cache().plan().checkpoint_slots()),
                ]
            }
            KvInput::CheckpointTokens { .. } => vec![
                self.replica_rows,
                i64::from(kv.cache().plan().checkpoint_slots()),
            ],
            KvInput::DispatchMetadata { group, .. }
            | KvInput::DraftDispatchMetadata { group, .. } => {
                let attention = (kv.cache().attention()).expect(
                    "a cache feeding dispatch metadata sizes it from its attention geometry",
                );
                vec![
                    i64::try_from(attention.groups[group].dispatch_metadata.len())
                        .expect("fits i64"),
                ]
            }
            KvInput::MaxPromptLength { .. }
            | KvInput::MaxCacheLength { .. }
            | KvInput::PageStride { .. }
            | KvInput::ScalesPageStride { .. } => vec![1],
            KvInput::MlaNumPartitions { group, .. }
            | KvInput::DraftMlaNumPartitions { group, .. } => {
                let attention = (kv.cache().attention()).expect(
                    "a cache feeding MLA partitions sizes them from its attention geometry",
                );
                vec![
                    i64::try_from(
                        attention.groups[group]
                            .dispatch_metadata
                            .host_num_partitions_len(),
                    )
                    .expect("fits i64"),
                ]
            }
            KvInput::MixedStepSplit { .. } => {
                vec![i64::try_from(MIXED_STEP_SPLIT_SIZE).expect("fits i64")]
            }
            KvInput::Blocks { .. } | KvInput::Scales { .. } | KvInput::Pool { .. } => {
                unreachable!("a leaf's pages are wired, not staged")
            }
        }
    }

    /// `max_shape` raised to what the engine can stage into `slot`.
    fn widen(&self, slot: &Slot, max_shape: &mut [i64]) {
        let need: SmallVec<[i64; 2]> = match slot.field {
            Field::RowOffsets | Field::HostRowOffsets => {
                SmallVec::from_slice(&[self.max_batch + 1])
            }
            Field::ImageEmbeddings | Field::ImageTokenIndices => {
                max_shape[0] = self.max_image_rows;
                return;
            }
            // Staged like the lookup table its host table shadows; the hot
            // table's width is static.
            Field::HiSparseHostTable => SmallVec::from_slice(&[self.replica_rows, self.lut_width]),
            Field::HiSparseHotTable => SmallVec::from_slice(&[self.replica_rows]),
            _ => return,
        };
        for (bound, need) in max_shape.iter_mut().zip(need) {
            *bound = (*bound).max(need);
        }
    }
}

fn assert_fits(slot: usize, field: Field, shape: &[i64], max_shape: &[i64]) {
    assert!(
        shape.len() == max_shape.len() && shape.iter().zip(max_shape).all(|(s, m)| s <= m),
        "slot {slot} ({field}) stages {shape:?}, past its maximum {max_shape:?}",
    );
}

fn phase_of(field: Field) -> Option<phase::PhaseScope> {
    let p = match field {
        Field::Tokens | Field::PositionIds => Phase::ExecH2dTokens,
        Field::RowOffsets => Phase::ExecH2dRowOffsets,
        Field::CacheLengths => Phase::ExecH2dCacheLengths,
        Field::LookupTable => Phase::ExecH2dLookupTable,
        Field::ImageEmbeddings | Field::ImageTokenIndices => Phase::ExecH2dImageEmbeds,
        _ => return None,
    };
    Some(phase::PhaseScope::new(p))
}

/// The little-endian bytes of `values`, the host layout every graph reads.
fn le<T: Scalar>(values: &[T]) -> SmallVec<[u8; 32]> {
    SmallVec::from_slice(as_bytes(values))
}

/// Token ids in the dtype `input` declares: borrowed as int64, or narrowed
/// to int32.
///
/// # Panics
/// An id past int32, which an int32 graph cannot embed.
fn token_bytes<'a>(input: &Input, ids: &'a [i64]) -> Bytes<'a> {
    match input.dtype {
        Dtype::Int32 => Bytes::Owned(le(&narrow_ids(input.field, ids))),
        _ => Bytes::Borrowed(as_bytes(ids)),
    }
}

fn narrow_ids(field: Field, ids: &[i64]) -> Vec<i32> {
    ids.iter()
        .map(|&id| {
            i32::try_from(id)
                .unwrap_or_else(|_| panic!("{field} id {id} does not fit the graph's int32"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use engine_batch::Node;
    use engine_core::{
        pipeline_artifact::{
            PipelineArtifact,
            test_support::{graphs, temp_artifact, write_artifact},
        },
        ready_batch::{LogitRows, SpecStepPlan},
        test_util::FakeBridge,
    };
    use engine_kv::{LayoutBounds, UnifiedKvCache};

    use super::*;

    /// A pinned host input stages its recorded value in the input's own
    /// dtype, in every element of the step's shape, and refuses a value the
    /// dtype cannot hold exactly.
    #[test]
    fn a_pinned_host_input_stages_its_recorded_value() {
        let number = |v: serde_json::Value| -> serde_json::Number {
            serde_json::from_value(v).expect("a number")
        };
        let max_k = pinned_bytes(&number((-1).into()), Dtype::Int64).expect("int64 holds -1");
        assert_eq!(max_k.as_slice(), (-1i64).to_le_bytes());
        let top_p = pinned_bytes(&number(0.0.into()), Dtype::Float32).expect("float32 holds 0");
        assert_eq!(top_p.as_slice(), 0f32.to_le_bytes());
        assert_eq!(pinned_bytes(&number((-1).into()), Dtype::Uint32), None);
        assert_eq!(pinned_bytes(&number(0.5.into()), Dtype::Int64), None);
        assert_eq!(pinned_bytes(&number((-1).into()), Dtype::Bfloat16), None);
        let pins = vec![(3, max_k)];
        let step = |shape: &[i64]| Staged {
            shape: SmallVec::from_slice(shape),
            bytes: Bytes::Owned(SmallVec::from_slice(&[7; 16])),
        };
        let staged = pinned(&pins, 3, step(&[2]));
        assert_eq!(staged.bytes.as_slice(), [(-1i64).to_le_bytes(); 2].concat());
        assert_eq!(staged.shape.as_slice(), [2]);
        let scalar = pinned(&pins, 3, step(&[]));
        assert_eq!(scalar.bytes.as_slice(), (-1i64).to_le_bytes());
        assert_eq!(pinned(&pins, 4, step(&[2])).bytes.as_slice(), [7; 16]);
    }
    use crate::artifact::decoder_plan::Resources;

    fn ungrouped_kv_inputs(
        max_batch: usize,
        plan: &DecoderPlan,
        rt: &mut FakeBridge,
        kv: &UnifiedKv,
    ) -> PlannedInputSet {
        let mut reference = PlannedInputSet::new(max_batch, 0, plan, rt, kv, None, false).unwrap();
        let bounds = EngineBounds::new(max_batch, 0, kv);
        let fed = kv_inputs_in_order(
            &plan.inputs,
            kv.cache().inputs(),
            kv.cache().input_sources(),
        )
        .unwrap();
        let described = reference
            .inputs
            .iter_mut()
            .zip(fed)
            .filter_map(|(input, fed)| {
                let Store::Staged { device, .. } = input.store else {
                    return None;
                };
                input.staged_slot = input.slot;
                Some(InputDescriptor::new(
                    input.slot,
                    input.dtype,
                    &bounds.fed(fed, kv),
                    &[device],
                    "reference",
                ))
            })
            .collect();
        reference.stager = GraphInputStager::new(rt, "reference", described, DeviceBacking::Stable);
        reference
    }

    #[test]
    fn replica_bounds_cover_capture_and_main_rows_without_global_capacity() {
        use crate::artifact::test_fixtures as fixture;

        let artifact = fixture::artifact_with_quantization(2, 128, 4096, true);
        let mut rt = FakeBridge::new();
        let kv = fixture::cache(&artifact, &mut rt);
        for (global_rows, replica_rows) in [(2, 1), (128, 64)] {
            let bounds = EngineBounds::new(global_rows, 0, &kv);
            assert_eq!(bounds.max_batch, i64::try_from(global_rows).unwrap());
            for &fed in kv.cache().inputs() {
                let expected = match fed {
                    KvInput::CacheLengths { .. } => vec![replica_rows],
                    KvInput::LookupTable { .. } | KvInput::ScalesLookupTable { .. } => {
                        vec![replica_rows, 48]
                    }
                    _ => continue,
                };
                let shape = bounds.fed(fed, &kv);
                assert_eq!(shape, expected);
                let mut stager = GraphInputStager::new(
                    &mut rt,
                    "replica-bound",
                    vec![InputDescriptor::new(0, Dtype::Uint32, &shape, &[0], "rows")],
                    DeviceBacking::Stable,
                );
                let mut staging = stager.begin(&mut rt);
                staging.put_bytes(0, &shape, &vec![0; elements(&shape) * 4]);
                let _ = staging.send();
                let mut overflow = shape;
                overflow[0] += 1;
                assert!(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        stager.begin(&mut rt).put_bytes(
                            0,
                            &overflow,
                            &vec![0; elements(&overflow) * 4],
                        );
                    }))
                    .is_err()
                );
            }
        }
    }

    /// Replica-shared KV traffic only: three cache lengths, two 96-byte
    /// dispatch records, and five tables at the 1M context bound. Device-0
    /// token/sampling inputs are covered by the destination-parity test.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn packed_replica_copy_volume_is_bounded_by_merged_gaps() {
        use crate::artifact::test_fixtures as fixture;

        let artifact = fixture::artifact_with_quantization(2, 128, 4096, true);
        for pinned in [false, true] {
            let mut rt = FakeBridge::new().with_devices(8);
            if pinned {
                rt = rt.with_host_pads().with_host_pad_copies();
            }
            let kv = fixture::cache(&artifact, &mut rt);
            for global_capacity in [2, 128] {
                // Only staging geometry needs the 1M context width; the
                // fake KV pool can stay small.
                let bounds = EngineBounds {
                    lut_width: 8208,
                    ..EngineBounds::new(global_capacity, 0, &kv)
                };
                let descriptors = |rows, packed| {
                    (0..2)
                        .flat_map(|replica| {
                            (0..10).map(move |field| {
                                let shape = match field {
                                    0..3 => vec![rows],
                                    3..5 => vec![24],
                                    _ => vec![rows, bounds.lut_width],
                                };
                                let d = InputDescriptor::new(
                                    replica * 10 + field,
                                    Dtype::Uint32,
                                    &shape,
                                    &(replica * 4..replica * 4 + 4).collect::<Vec<_>>(),
                                    "volume",
                                );
                                if packed { d.packed() } else { d }
                            })
                        })
                        .collect()
                };
                let mut old = GraphInputStager::new(
                    &mut rt,
                    "step6",
                    descriptors(bounds.max_batch, false),
                    DeviceBacking::Stable,
                )
                .with_peer_fanout();
                let mut packed = GraphInputStager::new(
                    &mut rt,
                    "packed",
                    descriptors(bounds.replica_rows, true),
                    DeviceBacking::Stable,
                )
                .with_peer_fanout();
                let mut addresses = Vec::new();
                for rows in if global_capacity == 2 {
                    vec![1, 1]
                } else {
                    vec![64, 1]
                } {
                    let expected_old = match (global_capacity, rows) {
                        (2, _) => vec![1120, 32_832, 32_832, 32_832, 32_832, 32_832],
                        (_, 64) => {
                            vec![1792, 2_101_248, 2_101_248, 2_101_248, 2_101_248, 2_101_248]
                        }
                        _ => vec![1540, 32_832, 32_832, 32_832, 32_832, 32_832],
                    };
                    let expected_new = match (global_capacity, rows) {
                        (2, _) => vec![166_208],
                        (_, 64) => vec![10_507_520],
                        _ => vec![32_832, 32_832, 32_832, 32_832, 34_112],
                    };
                    // Sum the gaps in layout order independently of submit_ranges.
                    let mut regions: Vec<_> = (0..10)
                        .map(|field| match field {
                            0..3 => (usize::try_from(bounds.replica_rows).unwrap() * 4, rows * 4),
                            3..5 => (96, 96),
                            _ => (
                                usize::try_from(bounds.replica_rows).unwrap() * 32_832,
                                rows * 32_832,
                            ),
                        })
                        .collect();
                    regions.sort_by_key(|&(capacity, _)| capacity);
                    let gaps: usize = regions[..regions.len() - 1]
                        .iter()
                        .map(|&(capacity, staged)| capacity.next_multiple_of(256) - staged)
                        .filter(|&gap| gap <= 64 * 1024)
                        .sum();
                    let staged: usize = regions.iter().map(|&(_, staged)| staged).sum();
                    assert_eq!(expected_new.iter().sum::<usize>(), staged + gaps);
                    assert!(
                        expected_new.iter().sum::<usize>()
                            <= expected_old.iter().sum::<usize>() + gaps
                    );
                    for (stager, expected) in
                        [(&mut old, &expected_old), (&mut packed, &expected_new)]
                    {
                        let host_start = rt.range_copy_calls().len();
                        let peer_start = rt.copy_tensor_range_calls().len();
                        let batch_start = rt.copy_tensor_ranges_batches().len();
                        let mut staging = stager.begin(&mut rt);
                        for replica in 0..2 {
                            for field in 0..10 {
                                let shape = match field {
                                    0..3 => vec![i64::try_from(rows).unwrap()],
                                    3..5 => vec![24],
                                    _ => vec![i64::try_from(rows).unwrap(), bounds.lut_width],
                                };
                                let id = replica * 10 + field;
                                staging.put_bytes(
                                    id,
                                    &shape,
                                    &vec![u8::try_from(id + rows).unwrap(); elements(&shape) * 4],
                                );
                            }
                        }
                        let _ = staging.send();
                        let hosts = rt.range_copy_calls();
                        assert_eq!(hosts.len() - host_start, 2 * expected.len());
                        for leader in [0, 4] {
                            let mut sizes: Vec<_> = hosts[host_start..]
                                .iter()
                                .filter(|c| c.device == leader)
                                .map(|c| c.byte_len)
                                .collect();
                            sizes.sort_unstable();
                            assert_eq!(sizes, *expected);
                        }
                        assert_eq!(
                            &rt.copy_tensor_ranges_batches()[batch_start..],
                            &[expected.len(); 6]
                        );
                        let peers = rt.copy_tensor_range_calls();
                        let batches = peers[peer_start..].chunks_exact(expected.len());
                        assert_eq!(batches.len(), 6);
                        for batch in batches {
                            let mut sizes: Vec<_> = batch.iter().map(|c| c.byte_len).collect();
                            sizes.sort_unstable();
                            assert_eq!(sizes, *expected);
                            for copy in batch {
                                assert!(
                                    hosts[host_start..]
                                        .iter()
                                        .any(|host| host.dst_id == copy.src_id
                                            && host.dst_offset == copy.src_offset
                                            && host.byte_len == copy.byte_len)
                                );
                            }
                        }
                    }
                    let mut current = Vec::new();
                    for replica in 0..2 {
                        for field in 0..10 {
                            for device in replica * 4..replica * 4 + 4 {
                                let id = replica * 10 + field;
                                let view = packed.view(&mut rt, id, device);
                                let reference = old.view(&mut rt, id, device);
                                assert_eq!(rt.device_bytes(view), rt.device_bytes(reference));
                                assert!(
                                    rt.device_bytes(view)
                                        .iter()
                                        .all(|&b| b == u8::try_from(id + rows).unwrap())
                                );
                                current.push(rt.view_root(view).unwrap());
                            }
                        }
                    }
                    if addresses.is_empty() {
                        addresses = current;
                    } else {
                        assert_eq!(current, addresses);
                    }
                }
            }
        }
    }

    /// M3.1 `DSpark`'s five page tables (target blocks/scales, index
    /// blocks/scales, draft), three cache-length records, and device-0 inputs.
    /// Two rows at the 1M context bound exceed the old 64 KiB fusion limit.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn packed_dspark_replica_runs_preserve_every_destination() {
        for pinned in [false, true] {
            let mut rt = FakeBridge::new().with_devices(8);
            if pinned {
                rt = rt.with_host_pads().with_host_pad_copies();
            }
            let mut inputs = Vec::new();
            let mut descriptors = Vec::new();
            let mut add = |field, group, device, capacity| {
                let slot = inputs.len();
                let dtype = match field {
                    Field::Tokens | Field::DraftTokens | Field::TopK => Dtype::Int64,
                    Field::Seed => Dtype::Uint64,
                    Field::Temperature | Field::TopP => Dtype::Float32,
                    Field::InThinkingPhase => Dtype::Bool,
                    Field::ImageTokenIndices => Dtype::Int32,
                    _ => Dtype::Uint32,
                };
                inputs.push(Input {
                    slot,
                    staged_slot: slot,
                    field,
                    kv: group,
                    row_leaf: None,
                    replica: device / 4,
                    static_width: 0,
                    watermark: None,
                    dtype,
                    store: Store::Staged {
                        device,
                        empty: None,
                    },
                });
                descriptors.push(InputDescriptor::new(
                    slot,
                    dtype,
                    &[capacity],
                    &[device],
                    "dspark",
                ));
            };
            for group in 0..3 {
                for device in 0..8 {
                    add(Field::CacheLengths, Some(group), device, 2);
                    add(Field::LookupTable, Some(group), device, 16_386);
                    if group < 2 {
                        add(Field::ScalesLookupTable, Some(group), device, 16_386);
                    }
                }
            }
            for (field, capacity) in [
                (Field::Tokens, 8472),
                (Field::RowOffsets, 3),
                (Field::Seed, 4),
                (Field::Temperature, 2),
                (Field::TopK, 4),
                (Field::TopP, 2),
                (Field::InThinkingPhase, 2),
                (Field::ImageTokenIndices, 256),
                (Field::DraftTokens, 28),
            ] {
                add(field, None, 0, capacity);
            }
            group_replica_inputs(&mut inputs, &mut descriptors);
            // Rebuild descriptors with the default layout to retain the old
            // size ordering and large-field arenas as a byte/count oracle.
            let original = descriptors
                .iter()
                .map(|d| {
                    InputDescriptor::new(d.id, d.dtype, &d.max_shape, &d.destinations, &d.name)
                })
                .collect();
            let mut old = GraphInputStager::new(&mut rt, "old", original, DeviceBacking::Stable)
                .with_peer_fanout();
            let mut packed = GraphInputStager::new(
                &mut rt,
                "packed",
                descriptors.clone(),
                DeviceBacking::Stable,
            )
            .with_peer_fanout();
            let allocations = rt.alloc_calls().len();
            let mut addresses = Vec::new();
            for step in 1..=3_u32 {
                let mut counts = Vec::new();
                for (layout, stager) in [&mut old, &mut packed].into_iter().enumerate() {
                    let copies = rt.range_copy_calls().len();
                    let batches = rt.copy_tensor_ranges_batches().len();
                    let mut staging = stager.begin(&mut rt);
                    for d in &descriptors {
                        if inputs[d.id].field == Field::ImageTokenIndices && step > 1 {
                            continue;
                        }
                        let value = u8::try_from(d.id).unwrap() + u8::try_from(step).unwrap();
                        staging.put_bytes(d.id, &[2], &vec![value; 2 * d.dtype.size_bytes()]);
                    }
                    let _ = staging.send();
                    counts.push(
                        rt.range_copy_calls()[copies..]
                            .iter()
                            .map(|c| c.device)
                            .collect::<Vec<_>>(),
                    );
                    assert_eq!(
                        &rt.copy_tensor_ranges_batches()[batches..],
                        &[if layout == 0 { 6 } else { 5 }; 6],
                    );
                }
                assert_eq!(counts[0], [vec![0; 8], vec![4; 6]].concat());
                // The tiny writes leave more than 64 KiB at each table's
                // fixed offset, so packing cannot merge those copies.
                let leader_zero = if step == 1 { 7 } else { 6 };
                assert_eq!(counts[1], [vec![0; leader_zero], vec![4; 5]].concat());
                let mut current = Vec::new();
                for input in &inputs {
                    let Store::Staged { device, .. } = input.store else {
                        unreachable!()
                    };
                    let view = packed.view(&mut rt, input.staged_slot, device);
                    let reference = old.view(&mut rt, input.staged_slot, device);
                    assert_eq!(rt.device_bytes(view), rt.device_bytes(reference));
                    let written_step = if input.field == Field::ImageTokenIndices {
                        1
                    } else {
                        step
                    };
                    let value = u8::try_from(input.staged_slot).unwrap()
                        + u8::try_from(written_step).unwrap();
                    assert_eq!(
                        rt.device_bytes(view),
                        vec![value; 2 * input.dtype.size_bytes()]
                    );
                    current.push(rt.view_root(view).unwrap());
                }
                if step == 1 {
                    addresses = current;
                } else {
                    assert_eq!(current, addresses);
                }
                assert_eq!(rt.alloc_calls().len(), allocations);
                assert_eq!(rt.synchronize_devices_calls(), 0);
            }
        }
    }

    #[test]
    fn replica_destination_order_does_not_split_uploads() {
        let mut inputs = Vec::new();
        let mut descriptors = Vec::new();
        for (field, devices) in [
            (Field::CacheLengths, [0, 1, 2, 3]),
            (Field::AttentionDispatchMetadata, [3, 2, 1, 0]),
            (Field::DraftAttentionDispatchMetadata, [2, 0, 3, 1]),
        ] {
            for device in devices {
                let slot = inputs.len();
                inputs.push(Input {
                    slot,
                    staged_slot: slot,
                    field,
                    kv: Some(0),
                    row_leaf: None,
                    replica: 0,
                    static_width: 0,
                    watermark: None,
                    dtype: Dtype::Int64,
                    store: Store::Staged {
                        device,
                        empty: None,
                    },
                });
                descriptors.push(InputDescriptor::new(
                    slot,
                    Dtype::Int64,
                    &[1],
                    &[device],
                    "order",
                ));
            }
        }
        group_replica_inputs(&mut inputs, &mut descriptors);
        assert!(
            descriptors
                .iter()
                .all(|d| d.destinations.as_slice() == [0, 1, 2, 3])
        );
        let mut rt = FakeBridge::new().with_devices(4);
        let mut stager =
            GraphInputStager::new(&mut rt, "order", descriptors.clone(), DeviceBacking::Stable)
                .with_peer_fanout();
        let mut staging = stager.begin(&mut rt);
        for d in &descriptors {
            staging.put_bytes(d.id, &[1], as_bytes(&[i64::try_from(d.id).unwrap()]));
        }
        let _ = staging.send();
        assert_eq!(rt.range_copy_calls().len(), 1);
        assert_eq!(rt.range_copy_calls()[0].device, 0);
        assert_eq!(rt.copy_tensor_ranges_batches(), [1; 3]);
        for input in &inputs {
            let Store::Staged { device, .. } = input.store else {
                unreachable!()
            };
            let view = stager.view(&mut rt, input.staged_slot, device);
            assert_eq!(
                rt.device_bytes(view),
                as_bytes(&[i64::try_from(input.staged_slot).unwrap()])
            );
        }
    }

    fn check_replica_staging(dp: usize) {
        use crate::artifact::test_fixtures as fixture;
        let artifact = fixture::artifact_with_quantization(dp, 8, 4096, true);
        let mut rt = FakeBridge::new().with_host_pads().with_host_pad_copies();
        let kv = fixture::cache(&artifact, &mut rt);
        let mut plan = fixture::capture_plan_with(&artifact, false);
        for (slot, &fed) in plan.inputs.iter_mut().zip(kv.cache().inputs()) {
            if matches!(
                slot.field,
                Field::AttentionDispatchMetadata | Field::DraftAttentionDispatchMetadata
            ) {
                slot.device = Device::Gpu(u32::try_from(fed_slot(fed).3).unwrap());
                slot.binding = Binding::DeviceView;
            }
        }
        let mut batches = Vec::new();
        assert!(engine_rt::unified_warmup::verify(
            &mut rt,
            &kv,
            if dp == 1 { &[2] } else { &[1, 2] },
            32,
            7,
            |_, batch| {
                batches.push(batch.clone());
                batches.push(crate::artifact::capture::pad_replicas(batch, &kv, 2).0);
                true
            }
        ));
        for batch in batches {
            let mut grouped =
                PlannedInputSet::new(batch.batch_size(), 0, &plan, &mut rt, &kv, None, false)
                    .unwrap();
            let mut reference = ungrouped_kv_inputs(batch.batch_size(), &plan, &mut rt, &kv);
            reference.update(&mut rt, &batch);
            let mut addresses = Vec::new();
            for repeat in 0..2 {
                let allocations = rt.alloc_calls().len();
                let syncs = rt.synchronize_devices_calls();
                let host = rt.range_copy_calls().len();
                let peers = rt.copy_tensor_range_calls().len();
                grouped.update(&mut rt, &batch);
                assert_eq!(rt.alloc_calls().len(), allocations);
                assert_eq!(rt.synchronize_devices_calls(), syncs);
                let copies = rt.range_copy_calls();
                assert_eq!(
                    copies[host..].iter().map(|c| c.device).collect::<Vec<_>>(),
                    (0..8).step_by(8 / dp).collect::<Vec<_>>()
                );
                let peer_copies = rt.copy_tensor_range_calls();
                assert_eq!(peer_copies.len() - peers, 8 - dp);
                for copy in &peer_copies[peers..] {
                    let leader = copies[host..]
                        .iter()
                        .find(|c| c.dst_id == copy.src_id)
                        .unwrap();
                    assert_eq!(copy.src_offset, leader.dst_offset);
                    assert_eq!(copy.byte_len, leader.byte_len);
                }
                let mut current = Vec::new();
                for (input, old) in grouped.inputs.iter().zip(&reference.inputs) {
                    let Store::Staged { device, .. } = input.store else {
                        continue;
                    };
                    let view = grouped
                        .stager
                        .staged_view(input.staged_slot, device)
                        .unwrap();
                    let old = reference
                        .stager
                        .staged_view(old.staged_slot, device)
                        .unwrap();
                    assert_eq!(
                        rt.device_bytes(view),
                        rt.device_bytes(old),
                        "slot {} device {device}",
                        input.slot
                    );
                    current.push(rt.view_root(view).unwrap());
                }
                if repeat == 0 {
                    addresses = current;
                } else {
                    assert_eq!(current, addresses);
                }
            }
        }
    }

    /// Every batch-context field `derived_fields` computes is staged from the
    /// step's rows, the per-replica replay fields on each replica's device,
    /// and the extent-only fields as that many bytes.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn batch_context_fields_stage_what_derived_fields_computes() {
        use crate::artifact::test_fixtures as fixture;
        const W: usize = 128;
        let artifact = fixture::artifact(2, 8, 4096);
        let mut rt = FakeBridge::new().with_host_pads().with_host_pad_copies();
        let kv = fixture::cache(&artifact, &mut rt);
        let leaf = |name: &str, dtype: &str, shape: serde_json::Value| serde_json::json!({"name": name, "dtype": dtype, "shape": shape, "device": "gpu:0"});
        let per_replica = |name: &str, dtype: &str, dim: &str| {
            serde_json::json!({"name": name, "children": [
                {"dtype": dtype, "shape": [format!("{dim}_0")], "device": "gpu:0"},
                {"dtype": dtype, "shape": [format!("{dim}_1")], "device": "gpu:4"}
            ]})
        };
        let context = serde_json::json!({"name": "context", "kind": "batch_context", "children": [
            leaf("window_start", "int32", serde_json::json!(["batch_size"])),
            leaf("write_floor", "int32", serde_json::json!(["batch_size"])),
            leaf("image_token_mask", "uint8", serde_json::json!(["merged_seq_len"])),
            // A depth under the three the scheduler keeps: the plan's, not the
            // engine's, sets what is staged.
            leaf("lookback_tokens", "int64", serde_json::json!(["batch_size", 2])),
            leaf("lookback_source", "int64", serde_json::json!(["batch_size"])),
            leaf("lookback_mask", "uint8", serde_json::json!(["batch_size", 2])),
            leaf("window_rows", "uint8", serde_json::json!(["decoder_rows"])),
            leaf("replay_skip", "int32", serde_json::json!(["batch_size"])),
            per_replica("replay_row_indices", "int32", "replay_kept_rows"),
            per_replica("replay_offsets", "uint32", "replay_kept_bounds"),
            per_replica("replay_longest", "uint8", "replay_longest"),
        ]});
        let plan = fixture::capture_plan_with_groups(&artifact, false, vec![context]);
        let mut batch = None;
        assert!(engine_rt::unified_warmup::verify(
            &mut rt,
            &kv,
            &[1, 2],
            32,
            7,
            |_, step| {
                batch = Some(step.clone());
                true
            }
        ));
        let mut batch = batch.expect("a verify step");
        let k = batch.spec_plan.verify_width();
        // Replica 0: a prompt chunk past 172 cached tokens, with an image
        // placeholder, rebuilding its private window from 172 below a
        // 300-token prefix hit. Replica 1: two decode rows whose step is in
        // flight, the first with its host lookback, each recorded at another
        // row of that step.
        let restart = 172;
        let prompt = &mut batch.sequences[0];
        prompt.is_prefilling = true;
        prompt.cached_token_count = restart;
        prompt.swa_begin = 172;
        prompt.global_write_floor = 300;
        prompt.active_tokens = smallvec::smallvec![1; 300];
        prompt.images = smallvec::smallvec![engine_core::RequestImage {
            content_key: 1,
            image_token_indices: smallvec::smallvec![173],
            num_tokens: 1,
            source: engine_core::EmbeddingSource::HostBytes(std::sync::Arc::from([0_u8; 4])),
            grid: engine_core::request::MediaGrid::Image { h: 1, w: 1 },
            positions: None,
        }];
        let decode = &mut batch.sequences[1];
        decode.cached_token_count = 40;
        decode.lookback = [5, 6, 7];
        decode.lookback_dead = [0, 1, 0];
        batch.sequences[2].cached_token_count = 41;
        let in_flight = vec![(batch.sequences[1].id, 2), (batch.sequences[2].id, 0)];

        let mut inputs =
            PlannedInputSet::new(batch.batch_size(), 0, &plan, &mut rt, &kv, None, false)
                .unwrap()
                .with_cache_window(Some(W))
                .unwrap();
        inputs.set_rows_in_flight(in_flight);
        inputs.update(&mut rt, &batch);

        let rows = [
            StepRow {
                cached: restart,
                active: 300,
                prefill: true,
                ..StepRow::default()
            },
            StepRow {
                cached: 40,
                active: 1,
                in_flight_row: Some(2),
                ..StepRow::default()
            },
            StepRow {
                cached: 41,
                active: 1,
                in_flight_row: Some(0),
                ..StepRow::default()
            },
        ];
        let plan = ReplayPlan::for_step(&rows, k, &[0, 1, 3], W, ReplayPlan::MIN_TOKENS);
        assert_eq!(
            plan.skip,
            [84, 0, 0],
            "the prompt chunk keeps its final window and its end's remainder; \
             the decode rows in flight stay whole"
        );
        let staged = |rt: &mut FakeBridge, field: Field, replica: usize| -> Vec<u8> {
            let input = (inputs.inputs.iter())
                .find(|input| input.field == field && input.replica == replica)
                .unwrap_or_else(|| panic!("{field} on replica {replica}"));
            let Store::Staged { device, .. } = input.store else {
                panic!("{field} is a device input");
            };
            let view = inputs
                .stager
                .staged_view(input.staged_slot, device)
                .unwrap();
            rt.device_bytes(view)
        };
        let image = |row: usize, position: usize| row == 0 && position == 173;
        let (tokens, mask) = derived_fields::lookback(
            &rows,
            2,
            |row, position| {
                (row == 1)
                    .then(|| [5, 6, 7][39 - position])
                    .filter(|_| position >= 38)
            },
            |row, position| row == 1 && position == 38,
        );
        assert_eq!(&tokens[2..4], &[5, 6]);
        for (field, want) in [
            (Field::WindowStart, as_bytes(&[172i32, 0, 0]).to_vec()),
            (Field::WriteFloor, as_bytes(&[300i32, 0, 0]).to_vec()),
            (Field::LookbackSource, as_bytes(&[-1i64, 2, 0]).to_vec()),
            (Field::LookbackTokens, as_bytes(&tokens).to_vec()),
            (Field::LookbackMask, mask),
            (
                Field::ImageTokenMask,
                derived_fields::image_token_mask(&rows, k, image),
            ),
            (Field::WindowRows, vec![0; W + 2]),
            (Field::ReplaySkip, as_bytes(&plan.skip).to_vec()),
        ] {
            assert_eq!(staged(&mut rt, field, 0), want, "{field}");
        }
        for (r, replica) in plan.replicas.iter().enumerate() {
            assert_eq!(
                staged(&mut rt, Field::ReplayRowIndices, r),
                as_bytes(&replica.row_indices),
                "replica {r}"
            );
            assert_eq!(
                staged(&mut rt, Field::ReplayOffsets, r),
                as_bytes(&replica.offsets),
                "replica {r}"
            );
            assert_eq!(
                staged(&mut rt, Field::ReplayLongest, r).len(),
                replica.longest,
                "replica {r}"
            );
        }
        assert_eq!(
            plan.replicas[1].longest,
            1 + k,
            "a decode row keeps its window"
        );
    }

    /// A verify step's decoder scatters image rows into the merged window,
    /// each row's tokens then its drafts, so an image index in a later row
    /// stages past the drafts of the rows ahead of it. A dropped row's
    /// out-of-bounds index stays dropped.
    #[test]
    fn a_verify_step_stages_image_indices_in_the_merged_window() {
        use crate::artifact::test_fixtures as fixture;
        let artifact = fixture::artifact(2, 8, 4096);
        let mut rt = FakeBridge::new().with_host_pads().with_host_pad_copies();
        let kv = fixture::cache(&artifact, &mut rt);
        let plan = fixture::capture_plan_with(&artifact, true);
        let mut batch = None;
        assert!(engine_rt::unified_warmup::verify(
            &mut rt,
            &kv,
            &[1, 2],
            32,
            7,
            |_, step| {
                batch = Some(step.clone());
                true
            }
        ));
        let mut batch = batch.expect("a verify step");
        let k = batch.spec_plan.verify_width();
        assert!(k > 0 && batch.batch_size() > 1);
        let second = i32::try_from(batch.row_offsets[1]).unwrap();
        let last = i32::try_from(*batch.row_offsets.last().unwrap()).unwrap() - 1;
        let rows = batch.batch_size() - 1;
        let indices = [0, second, last, engine_core::MM_OOB_INDEX];
        batch.vision = Some(engine_core::VisionBatchInputs {
            embeddings: vec![0; indices.len() * 64 * 2],
            rows: 4,
            hidden: 64,
            image_token_indices: indices.iter().copied().collect(),
            ..engine_core::VisionBatchInputs::default()
        });

        let mut inputs =
            PlannedInputSet::new(batch.batch_size(), 16, &plan, &mut rt, &kv, None, true).unwrap();
        inputs.update(&mut rt, &batch);
        let input = (inputs.inputs.iter())
            .find(|input| input.field == Field::ImageTokenIndices)
            .expect("the vision plan takes image indices");
        let Store::Staged { device, .. } = input.store else {
            panic!("image indices stage");
        };
        let view = inputs
            .stager
            .staged_view(input.staged_slot, device)
            .unwrap();
        let k = i32::try_from(k).unwrap();
        let want = [
            0,
            second + k,
            last + i32::try_from(rows).unwrap() * k,
            engine_core::MM_OOB_INDEX,
        ];
        assert_eq!(rt.device_bytes(view), as_bytes(&want));
    }

    /// The host `length` and `total_length` leaves are listed per device, so
    /// on DP2 the second replica's devices take that replica's context, not
    /// the first's.
    #[test]
    fn host_context_bounds_stage_each_replicas_own_rows() {
        use crate::artifact::test_fixtures as fixture;
        let artifact = fixture::artifact(2, 8, 4096);
        let mut rt = FakeBridge::new().with_host_pads().with_host_pad_copies();
        let kv = fixture::cache(&artifact, &mut rt);
        let per_device = |name: &str, dtype: &str| {
            let leaf = serde_json::json!({"dtype": dtype, "shape": [1], "device": "cpu:0"});
            serde_json::json!({"name": name, "children": vec![leaf; 8]})
        };
        let context = serde_json::json!({"name": "context", "kind": "batch_context", "children": [
            per_device("length", "int32"),
            per_device("total_length", "uint32"),
        ]});
        let plan = fixture::capture_plan_with_groups(&artifact, false, vec![context]);
        let mut batch = None;
        assert!(engine_rt::unified_warmup::verify(
            &mut rt,
            &kv,
            &[1, 2],
            32,
            7,
            |_, step| {
                batch = Some(step.clone());
                true
            }
        ));
        let mut batch = batch.expect("a verify step");
        // Replica 0 holds one short row; replica 1 two long ones.
        batch.sequences[0].cached_token_count = 10;
        batch.sequences[1].cached_token_count = 900;
        batch.sequences[2].cached_token_count = 1500;
        let mut inputs =
            PlannedInputSet::new(batch.batch_size(), 0, &plan, &mut rt, &kv, None, false).unwrap();
        inputs.update(&mut rt, &batch);
        let page = kv.cache().page_size();
        let margin = kv.cache().fed_margin();
        let reach = (kv.cache().attention())
            .and_then(|attention| attention.drafts)
            .map_or(0, |drafts| drafts.num_draft_tokens)
            + margin;
        let bounds = |rows: std::ops::Range<usize>| {
            let n = u32::try_from(rows.len()).expect("rows fit u32");
            (
                batch.summed_page_aligned_context_length(rows.clone(), page, margin as usize),
                batch.total_context_length(rows) + n * reach,
            )
        };
        assert_ne!(bounds(0..1), bounds(1..3), "the replicas' contexts differ");
        for (r, rows) in [(0, 0..1), (1, 1..3)] {
            let (length, total) = bounds(rows);
            for (field, want) in [
                (Field::Length, length.to_le_bytes()),
                (Field::TotalLength, total.to_le_bytes()),
            ] {
                let staged: Vec<_> = (inputs.inputs.iter())
                    .filter(|input| input.field == field && input.replica == r)
                    .map(|input| match &input.store {
                        Store::Host { buf, .. } => as_bytes(buf)[..4].to_vec(),
                        _ => panic!("{field} is a host input"),
                    })
                    .collect();
                assert_eq!(staged, vec![want.to_vec(); 4], "{field} on replica {r}");
            }
        }
    }

    #[test]
    fn a_window_field_needs_a_cache_window() {
        use crate::artifact::test_fixtures as fixture;
        let artifact = fixture::artifact(1, 8, 4096);
        let mut rt = FakeBridge::new().with_host_pads();
        let kv = fixture::cache(&artifact, &mut rt);
        let rows = serde_json::json!({"name": "context", "kind": "batch_context", "children": [
            {"name": "window_rows", "dtype": "uint8", "shape": ["decoder_rows"], "device": "gpu:0"}
        ]});
        let plan = fixture::capture_plan_with_groups(&artifact, false, vec![rows]);
        let inputs = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).unwrap();
        let err = inputs
            .with_cache_window(None)
            .err()
            .expect("no window to read");
        assert!(err.contains("reads the cache window"), "{err}");
    }

    #[test]
    fn replica_staging_copies_once_then_fans_out_without_changing_bytes_or_views() {
        check_replica_staging(2);
    }

    #[test]
    fn tp_only_staging_preserves_bytes_and_views() {
        check_replica_staging(1);
    }

    fn slot(kind: Kind, group_path: &str, field: Field, index: &[usize], gpu: u32) -> Slot {
        Slot {
            path: String::new(),
            kind,
            group: String::new(),
            group_path: group_path.into(),
            field,
            name: String::new(),
            index: index.to_vec(),
            device: Device::Gpu(gpu),
            dtype: "uint32".into(),
            binding: Binding::DeviceView,
            max_shape: None,
        }
    }

    /// The cache feeds its caches in MAX's KV tree order, each device's inputs
    /// in turn, and a graph declares its KV inputs in that order too, so the
    /// `i`-th KV slot takes the `i`-th input. A graph that declares them in
    /// another order is refused, naming both caches.
    #[test]
    fn kv_slots_take_the_inputs_the_cache_feeds_in_order() {
        let pool = |leaf, device| KvInput::Pool {
            leaf: LeafId(leaf),
            device,
        };
        let rows = |leaf, device| KvInput::LiveRowIds {
            leaf: LeafId(leaf),
            device,
        };
        let blocks = |group, device| KvInput::Blocks { group, device };
        let source = |cache: &str, region| InputSource {
            cache: cache.into(),
            region,
        };
        let fed = [
            (blocks(0, 0), source("target.attn", None)),
            (blocks(0, 1), source("target.attn", None)),
            (pool(1, 0), source("target.state", Some(0))),
            (rows(1, 0), source("target.state", Some(0))),
            (pool(2, 0), source("target.state", Some(1))),
            (rows(2, 0), source("target.state", Some(1))),
            (pool(1, 1), source("target.state", Some(0))),
            (rows(1, 1), source("target.state", Some(0))),
            (pool(2, 1), source("target.state", Some(1))),
            (rows(2, 1), source("target.state", Some(1))),
            (blocks(1, 0), source("draft", None)),
            (blocks(1, 1), source("draft", None)),
        ];
        let (fed, sources): (Vec<_>, Vec<_>) = fed.into_iter().unzip();
        let paged = |cache: &str, device: u32| {
            slot(
                Kind::PagedKv,
                &format!("kv.{cache}"),
                Field::KvBlocks,
                &[device as usize],
                device,
            )
        };
        let state = |field, region: usize, device: u32| {
            slot(
                Kind::RecurrentState,
                "kv.target.state",
                field,
                &[device as usize, region],
                device,
            )
        };
        let mut graph = vec![
            paged("target.attn", 0),
            paged("target.attn", 1),
            state(Field::Pool, 0, 0),
            state(Field::LiveRowIds, 0, 0),
            state(Field::Pool, 1, 0),
            state(Field::LiveRowIds, 1, 0),
            state(Field::Pool, 0, 1),
            state(Field::LiveRowIds, 0, 1),
            state(Field::Pool, 1, 1),
            state(Field::LiveRowIds, 1, 1),
            paged("draft", 0),
            paged("draft", 1),
        ];
        assert_eq!(kv_inputs_in_order(&graph, &fed, &sources), Ok(fed.clone()));
        graph.swap(0, 10);
        let refusal = kv_inputs_in_order(&graph, &fed, &sources).unwrap_err();
        assert!(
            refusal.contains("\"draft\"") && refusal.contains("\"target.attn\""),
            "{refusal}"
        );
    }

    fn staging_fixture(
        tree: &Node,
        caches: &serde_json::Value,
    ) -> (DecoderPlan, FakeBridge, UnifiedKv) {
        staging_fixture_on(tree, caches, 1, 1)
    }

    /// [`staging_fixture`] over `n_devices` devices in `data_parallel_degree`
    /// replicas.
    fn staging_fixture_on(
        tree: &Node,
        caches: &serde_json::Value,
        n_devices: usize,
        data_parallel_degree: usize,
    ) -> (DecoderPlan, FakeBridge, UnifiedKv) {
        // Offsets carry one more entry than the batch; a plain decoder's LAST
        // rows are bounded by the batch.
        let bound = |name: &str| {
            if name == "input_row_offsets_len" {
                17
            } else {
                16
            }
        };
        let dims = engine_batch::tree::leaves(tree)
            .into_iter()
            .flat_map(|(_, tensor)| tensor.shape.iter())
            .filter_map(|dim| match dim {
                engine_batch::Dim::Symbolic(name) => Some((name.clone(), bound(name))),
                engine_batch::Dim::Static(_) => None,
            })
            .collect();
        staging_fixture_bounded(tree, &dims, caches, n_devices, data_parallel_degree, None)
    }

    /// [`staging_fixture_on`] with the per-step dim bounds an export
    /// declares, and the logit rows it declares if the graph gathers any.
    fn staging_fixture_bounded(
        tree: &Node,
        dims: &std::collections::BTreeMap<String, i64>,
        caches: &serde_json::Value,
        n_devices: usize,
        data_parallel_degree: usize,
        logit_rows: Option<LogitRows>,
    ) -> (DecoderPlan, FakeBridge, UnifiedKv) {
        let plan = DecoderPlan::gathering(
            tree,
            None,
            dims,
            &Resources {
                data_parallel_degree,
                n_devices,
                compute: engine_batch::Compute::Gpus,
            },
            logit_rows,
        )
        .expect("plan");
        let dir = write_artifact(
            &temp_artifact("shared-staging"),
            &graphs(),
            &serde_json::json!({"kv_cache": {"page_size": 128, "caches": caches}}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("artifact");
        let cache = UnifiedKvCache::from_layout(
            &artifact.kv_cache,
            &LayoutBounds {
                n_devices,
                data_parallel_degree,
                max_seq_len: 512,
                max_batch_size: 16,
                prefix_caching: false,
                image_row_bytes: None,
                draft_query_len: 0,
            },
            256 << 20,
        )
        .expect("cache");
        let mut rt = FakeBridge::new().with_completion_flags().with_host_pads();
        cache.allocate(&mut rt).expect("allocate");
        (plan, rt, UnifiedKv::new(cache))
    }

    /// The grammar bitmask lives in a page-locked pad, which a captured
    /// graph's copy reads from: a bridge that cannot pin it refuses the set,
    /// naming why, rather than staging it from pageable memory.
    #[test]
    fn a_bitmask_without_a_pinned_pad_refuses_the_set() {
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "mask", "kind": "token_bitmask", "children": [
                {"name": "pinned_bitmask", "dtype": "int32", "shape": ["batch_size", 8, 1], "device": "cpu:0"},
                {"name": "wait_payload", "dtype": "int64", "shape": [1], "device": "cpu:0", "buffer": true},
                {"name": "device_bitmask_scratch", "dtype": "int32", "shape": ["batch_size", 8, 1], "device": "gpu:0"}
            ]}
        ]))
        .expect("tree");
        let (plan, mut rt, kv) = staging_fixture(&tree, &serde_json::json!([]));
        PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false)
            .expect("a pinned pad serves the bitmask");
        rt.refuse_host_pads(1);
        let Err(why) = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false) else {
            panic!("an unpinned bitmask refuses the set");
        };
        assert!(why.contains("page-locked"), "{why}");
    }

    /// A step waiting for gated masks stages no bitmask: a gated host task,
    /// which runs once the stream has run the step before, writes each
    /// scheduler row's K+1 published positions at the row it launched at (a
    /// pad row keeps the baseline), then releases the graph's wait. A fill
    /// whose masks never came only resets what the step before left.
    #[test]
    #[allow(clippy::cast_possible_wrap)]
    fn a_late_fill_writes_each_rows_window_at_its_launched_row() {
        const K: usize = 3;
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "mask", "kind": "token_bitmask", "children": [
                {"name": "pinned_bitmask", "dtype": "int32", "shape": ["batch_size", 8, 1], "device": "cpu:0"},
                {"name": "wait_payload", "dtype": "int64", "shape": [1], "device": "cpu:0", "buffer": true},
                {"name": "device_bitmask_scratch", "dtype": "int32", "shape": ["batch_size", 8, 1], "device": "gpu:0"}
            ]}
        ]))
        .expect("tree");
        let (plan, rt, kv) = staging_fixture(&tree, &serde_json::json!([]));
        let mut rt = rt.with_gated_host_tasks();
        let mut set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        let step = |padding: &[bool]| ReadyBatch {
            spec_plan: SpecStepPlan::Verify { k: K },
            sequences: (padding.iter().enumerate())
                .map(|(id, &is_padding)| engine_core::SequenceInfo {
                    id: engine_core::RequestId(id as u64),
                    is_padding,
                    ..Default::default()
                })
                .collect(),
            ..ReadyBatch::default()
        };
        let words = |set: &PlannedInputSet| {
            let mask = (set.inputs.iter())
                .find(|input| input.field == Field::PinnedBitmask)
                .expect("a bitmask input");
            let Store::Bitmask { buf, .. } = &mask.store else {
                panic!("a page-locked bitmask")
            };
            buf.as_slice()[..3 * (K + 1)].to_vec()
        };
        // The set opens the gate once; a step that writes no bitmask leaves
        // it as it is.
        assert_eq!(rt.execution_order(), ["signal"]);
        set.update(&mut rt, &step(&[false, false]));
        assert_eq!(rt.execution_order(), ["signal"]);

        let mut late_step = step(&[false, true, false]);
        let late = Arc::new(GrammarMaskGate::default());
        late_step.grammar_mask_gate = Some(Arc::clone(&late));
        set.update(&mut rt, &late_step);
        assert_eq!(rt.execution_order(), ["signal", "gated_task"]);
        assert_eq!(words(&set), [u32::MAX; 3 * (K + 1)], "nothing written yet");

        let window = |first: u32| (first..).take(K + 1).map(|w| Some(vec![w])).collect();
        assert!(late.publish(vec![window(1), window(5)]));
        assert_eq!(rt.run_host_tasks(), 1);
        let open = u32::MAX;
        assert_eq!(
            words(&set),
            [1, 2, 3, 4, open, open, open, open, 5, 6, 7, 8],
            "row 0 at row 0, the pad row unmasked, row 1 at row 2"
        );

        // The next gated step's masks never come: its fill resets the rows.
        let mut lost = step(&[false, true, false]);
        let late = Arc::new(GrammarMaskGate::default());
        lost.grammar_mask_gate = Some(Arc::clone(&late));
        set.update(&mut rt, &lost);
        late.abandon();
        assert_eq!(rt.run_host_tasks(), 1);
        assert_eq!(words(&set), [u32::MAX; 3 * (K + 1)]);
    }

    /// Masks published before the step stages, as a synchronous step's are,
    /// and the reset of a step's masks after it, are written by gated host
    /// tasks too, never as the step stages: the step in flight may still
    /// read the bitmask, and the stream reaches each task only once that step
    /// has read it. Each task writes its own step's masks, in launch order; a
    /// step that writes nothing queues nothing.
    #[test]
    fn published_masks_and_their_reset_are_written_behind_the_step_in_flight() {
        const K: usize = 3;
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "mask", "kind": "token_bitmask", "children": [
                {"name": "pinned_bitmask", "dtype": "int32", "shape": ["batch_size", 8, 1], "device": "cpu:0"},
                {"name": "wait_payload", "dtype": "int64", "shape": [1], "device": "cpu:0", "buffer": true},
                {"name": "device_bitmask_scratch", "dtype": "int32", "shape": ["batch_size", 8, 1], "device": "gpu:0"}
            ]}
        ]))
        .expect("tree");
        let (plan, rt, kv) = staging_fixture(&tree, &serde_json::json!([]));
        let mut rt = rt.with_gated_host_tasks();
        let mut set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        let step = |rows: u64| ReadyBatch {
            spec_plan: SpecStepPlan::Verify { k: K },
            sequences: (0..rows)
                .map(|id| engine_core::SequenceInfo {
                    id: engine_core::RequestId(id),
                    ..Default::default()
                })
                .collect(),
            ..ReadyBatch::default()
        };
        let words = |set: &PlannedInputSet| {
            let mask = (set.inputs.iter())
                .find(|input| input.field == Field::PinnedBitmask)
                .expect("a bitmask input");
            let Store::Bitmask { buf, .. } = &mask.store else {
                panic!("a page-locked bitmask")
            };
            buf.as_slice()[..2 * (K + 1)].to_vec()
        };
        let open = u32::MAX;
        let window = |first: u32| (first..).take(K + 1).map(|w| Some(vec![w])).collect();

        let mut grammar = step(2);
        let masks = Arc::new(GrammarMaskGate::default());
        assert!(masks.publish(vec![window(1), vec![None; K + 1]]));
        grammar.grammar_mask_gate = Some(masks);
        set.update(&mut rt, &grammar);
        assert_eq!(rt.execution_order(), ["signal", "gated_task"]);
        assert_eq!(
            words(&set),
            [open; 2 * (K + 1)],
            "nothing written as it stages"
        );

        // The next step has no grammar row: its reset queues behind the fill.
        set.update(&mut rt, &step(2));
        assert_eq!(rt.execution_order(), ["signal", "gated_task", "gated_task"]);
        assert_eq!(words(&set), [open; 2 * (K + 1)]);

        // The stream reaches the first fill: the grammar step's masks land.
        let signal = rt
            .run_host_task_until_signal()
            .expect("the first fill runs");
        assert_eq!(words(&set), [1, 2, 3, 4, open, open, open, open]);
        // The second waits until the grammar step's graph has passed its gate.
        assert!(rt.run_host_task_until_signal().is_none());
        signal();
        assert_eq!(rt.run_host_tasks(), 1);
        assert_eq!(words(&set), [open; 2 * (K + 1)], "the reset");

        // Nothing is left to reset: a plain step queues nothing.
        set.update(&mut rt, &step(2));
        assert_eq!(
            rt.execution_order()
                .iter()
                .filter(|&&t| t == "gated_task")
                .count(),
            2
        );
    }

    /// A bitmask fill the runtime refuses to order behind the step in
    /// flight fails the step: writing the published masks from the host now
    /// would race that step's read of the same buffer.
    #[test]
    #[should_panic(expected = "refused the gated grammar bitmask fill")]
    fn a_refused_mask_fill_fails_rather_than_racing_the_step_in_flight() {
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "mask", "kind": "token_bitmask", "children": [
                {"name": "pinned_bitmask", "dtype": "int32", "shape": ["batch_size", 8, 1], "device": "cpu:0"},
                {"name": "wait_payload", "dtype": "int64", "shape": [1], "device": "cpu:0", "buffer": true},
                {"name": "device_bitmask_scratch", "dtype": "int32", "shape": ["batch_size", 8, 1], "device": "gpu:0"}
            ]}
        ]))
        .expect("tree");
        // Flags, but no gated host tasks: the bridge refuses each one.
        let (plan, mut rt, kv) = staging_fixture(&tree, &serde_json::json!([]));
        let mut set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        let masks = Arc::new(GrammarMaskGate::default());
        assert!(masks.publish(vec![vec![Some(vec![1]), Some(vec![2])]]));
        let grammar = ReadyBatch {
            spec_plan: SpecStepPlan::Verify { k: 1 },
            sequences: smallvec::smallvec![engine_core::SequenceInfo::default()],
            grammar_mask_gate: Some(masks),
            ..ReadyBatch::default()
        };
        set.update(&mut rt, &grammar);
    }

    /// On DP2/TP4 each replica's draft distributions live on the device
    /// they declare, its first, and a step views them at that replica's rows.
    #[test]
    fn a_replicas_draft_distributions_stage_its_rows_on_its_device() {
        let probs = |device: &str| serde_json::json!({"dtype": "float32", "shape": ["batch_size", 3, 32], "device": device});
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "spec", "kind": "spec_decode", "children": [
                {"name": "draft_tokens", "dtype": "int64", "shape": ["batch_size", 3], "device": "gpu:0"},
                {"name": "draft_probs_full", "children": [probs("gpu:0"), probs("gpu:4")]},
                {"name": "seed", "dtype": "uint64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "temperature", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "top_k", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "max_k", "dtype": "int64", "shape": [], "device": "cpu:0"},
                {"name": "top_p", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "min_top_p", "dtype": "float32", "shape": [], "device": "cpu:0"}
            ]}
        ]))
        .expect("tree");
        let (plan, mut rt, kv) = staging_fixture_on(&tree, &serde_json::json!([]), 8, 2);
        let mut set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        let slots: Vec<usize> = (plan.inputs.iter().enumerate())
            .filter(|(_, slot)| slot.field == Field::DraftProbs)
            .map(|(i, _)| i)
            .collect();
        let allocs = rt.alloc_calls();
        let device_of = |slot: usize| {
            (allocs.iter())
                .find(|a| a.name == format!("_plan_{slot}"))
                .map(|a| a.device_index)
        };
        assert_eq!(
            slots.iter().map(|&s| device_of(s)).collect::<Vec<_>>(),
            [Some(0), Some(4)]
        );
        let mut batch = ReadyBatch {
            spec_plan: SpecStepPlan::Verify { k: 3 },
            data_parallel_splits: [0, 1, 3].into_iter().collect(),
            spec_draft_tokens: Some((0..3).map(|_| SmallVec::from_slice(&[7, 8, 9])).collect()),
            ..ReadyBatch::default()
        };
        for id in 1..=3 {
            batch.sequences.push(engine_core::SequenceInfo {
                id: engine_core::RequestId(id),
                ..Default::default()
            });
        }
        set.update(&mut rt, &batch);
        let views = rt.create_view_calls();
        let view_of = |n: usize| {
            let view = set.carried_at(slots[n]).expect("a verify step's view");
            (views.iter())
                .find(|v| Some(v.view_id) == rt.sentinel_id_of(view))
                .map(|v| v.new_shape.clone())
        };
        assert_eq!(view_of(0), Some(vec![1, 3, 32]));
        assert_eq!(view_of(1), Some(vec![2, 3, 32]));
    }

    /// A verify step's ids and flags staged into a decoder that declares
    /// `tokens` and `draft_tokens` as `ids` and `in_thinking_phase` as
    /// `flags`, by field.
    fn staged_ids(ids: &str, flags: &str, tokens: &[i64]) -> Vec<(Field, Vec<u8>)> {
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": ids, "shape": ["total_seq_len"], "device": "gpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "return_n_logits", "dtype": "int64", "shape": ["return_n_logits"], "device": "cpu:0"}
            ]},
            {"name": "spec", "kind": "spec_decode", "children": [
                {"name": "draft_tokens", "dtype": ids, "shape": ["batch_size", 2], "device": "gpu:0"},
                {"name": "seed", "dtype": "uint64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "temperature", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "top_k", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "max_k", "dtype": "int64", "shape": [], "device": "cpu:0"},
                {"name": "top_p", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "min_top_p", "dtype": "float32", "shape": [], "device": "cpu:0"},
                {"name": "in_thinking_phase", "dtype": flags, "shape": ["batch_size"], "device": "gpu:0"}
            ]}
        ]))
        .expect("tree");
        let (plan, mut rt, kv) = staging_fixture(&tree, &serde_json::json!([]));
        let mut set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        let mut batch = ReadyBatch {
            spec_plan: SpecStepPlan::Verify { k: 2 },
            tokens: SmallVec::from_slice(tokens),
            row_offsets: [0, 3, 6].into_iter().collect(),
            spec_draft_tokens: Some(
                [[7, 8], [9, i64::from(i32::MAX)]]
                    .iter()
                    .map(|row| SmallVec::from_slice(row))
                    .collect(),
            ),
            ..ReadyBatch::default()
        };
        for id in 1..=2 {
            batch.sequences.push(engine_core::SequenceInfo {
                id: engine_core::RequestId(id),
                ..Default::default()
            });
        }
        set.update(&mut rt, &batch);
        [
            Field::Tokens,
            Field::DraftTokens,
            Field::Seed,
            Field::InThinkingPhase,
        ]
        .into_iter()
        .map(|field| {
            let input = (set.inputs.iter())
                .find(|input| input.field == field)
                .unwrap_or_else(|| panic!("a {field} input"));
            let Store::Staged { device, .. } = input.store else {
                panic!("{field} is a device input");
            };
            let view = set.stager.staged_view(input.staged_slot, device).unwrap();
            (field, rt.device_bytes(view))
        })
        .collect()
    }

    /// A decoder that declares int64 ids and bool flags stages them as the
    /// batch holds them. One that declares int32 ids and uint8 flags stages
    /// the same values narrowed, and the same flag bytes.
    #[test]
    fn ids_and_flags_stage_in_the_dtype_the_leaf_declares() {
        let tokens = [1, 2, 3, 4, 5, i64::from(i32::MAX)];
        let wide = staged_ids("int64", "bool", &tokens);
        let narrow = staged_ids("int32", "uint8", &tokens);
        let drafts = [7i64, 8, 9, i64::from(i32::MAX)];
        let narrowed = |ids: &[i64]| {
            ids.iter()
                .map(|&id| i32::try_from(id).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(wide[0], (Field::Tokens, as_bytes(&tokens).to_vec()));
        assert_eq!(wide[1], (Field::DraftTokens, as_bytes(&drafts).to_vec()));
        assert_eq!(
            narrow[0],
            (Field::Tokens, as_bytes(&narrowed(&tokens)).to_vec())
        );
        assert_eq!(
            narrow[1],
            (Field::DraftTokens, as_bytes(&narrowed(&drafts)).to_vec())
        );
        assert_eq!(
            wide[2..],
            narrow[2..],
            "seeds and flags stage the same bytes"
        );
        assert_eq!(wide[3], (Field::InThinkingPhase, vec![0; 2]));
    }

    #[test]
    #[should_panic(expected = "tokens id 2147483648 does not fit the graph's int32")]
    fn a_token_id_past_int32_fails_loudly() {
        staged_ids("int32", "uint8", &[1, 2, 3, 4, 5, i64::from(i32::MAX) + 1]);
    }

    #[test]
    fn captured_sets_share_proposal_and_bitmask_scratch() {
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "spec", "kind": "spec_decode", "children": [
                {"name": "draft_probs_full", "dtype": "float32", "shape": ["batch_size", 7, 32], "device": "gpu:0"},
                {"name": "draft_tokens", "dtype": "int64", "shape": ["batch_size", 7], "device": "gpu:0"},
                {"name": "seed", "dtype": "uint64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "temperature", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "top_k", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "max_k", "dtype": "int64", "shape": [1], "device": "cpu:0"},
                {"name": "top_p", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "min_top_p", "dtype": "float32", "shape": [1], "device": "cpu:0"}
            ]},
            {"name": "mask", "kind": "token_bitmask", "children": [
                {"name": "pinned_bitmask", "dtype": "int32", "shape": ["batch_size", 8, 1], "device": "cpu:0"},
                {"name": "wait_payload", "dtype": "int64", "shape": [1], "device": "cpu:0", "buffer": true},
                {"name": "device_bitmask_scratch", "dtype": "int32", "shape": ["batch_size", 8, 1], "device": "gpu:0"}
            ]}
        ])).expect("tree");
        let (plan, mut rt, kv) = staging_fixture(&tree, &serde_json::json!([]));
        let eager = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).unwrap();
        let before = rt.alloc_calls();
        let captured =
            PlannedInputSet::new_sharing(2, 0, &plan, &mut rt, &kv, None, false, Some(&eager))
                .unwrap();
        let mask = captured
            .inputs
            .iter()
            .find(|i| i.field == Field::PinnedBitmask)
            .unwrap();
        let Store::Bitmask { buf, max_shape, .. } = &mask.store else {
            panic!("host mask")
        };
        assert_eq!(max_shape, &[2, 8, 1]);
        assert_eq!(buf.as_slice().len(), 16);
        let after = rt.alloc_calls();
        let views = rt.create_view_calls();
        for field in [
            engine_batch::Field::DraftProbs,
            engine_batch::Field::DeviceBitmaskScratch,
        ] {
            let slot = plan.input(field).unwrap();
            assert_eq!(
                after
                    .iter()
                    .filter(|a| a.name == format!("_plan_{slot}"))
                    .count(),
                1
            );
            let allocation = before
                .iter()
                .find(|a| a.name == format!("_plan_{slot}"))
                .unwrap();
            assert!(views.iter().any(|v| v.src_id == Some(allocation.id)));
        }
    }

    /// A per-row verify graph's staging fixture: the drafts and the score
    /// pair at the export's static width K, and the host budget input the
    /// graph reads its verify width from.
    fn per_row_staging_fixture() -> (DecoderPlan, FakeBridge, UnifiedKv) {
        const K: usize = 4;
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "return_n_logits", "dtype": "int64", "shape": ["return_n_logits"], "device": "cpu:0"}
            ]},
            {"name": "spec", "kind": "spec_decode", "children": [
                {"name": "draft_tokens", "dtype": "int64", "shape": ["batch_size", K], "device": "gpu:0"},
                {"name": "seed", "dtype": "uint64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "temperature", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "top_k", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "max_k", "dtype": "int64", "shape": [], "device": "cpu:0"},
                {"name": "top_p", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "min_top_p", "dtype": "float32", "shape": [], "device": "cpu:0"},
                {"name": "draft_scores", "dtype": "float32", "shape": ["batch_size", K], "device": "gpu:0"},
                {"name": "draft_score_coeffs", "dtype": "float32", "shape": [K + 1], "device": "gpu:0"}
            ]}
        ]))
        .expect("tree");
        staging_fixture(&tree, &serde_json::json!([]))
    }

    /// The staged bytes of the drafts input, as the step's staging left
    /// them.
    fn staged_drafts(set: &mut PlannedInputSet, rt: &mut FakeBridge) -> (Vec<i64>, Vec<i64>) {
        let (slot, device) = {
            let input = (set.inputs.iter())
                .find(|input| input.field == Field::DraftTokens)
                .expect("the graph declares the drafts");
            let Store::Staged { device, .. } = &input.store else {
                panic!("the drafts are a device input");
            };
            (input.staged_slot, *device)
        };
        let view = set
            .stager
            .staged_view(slot, device)
            .expect("the drafts staged a view");
        let shape = (rt.create_view_calls().iter())
            .find(|v| Some(v.view_id) == rt.sentinel_id_of(view))
            .map(|v| v.new_shape.clone())
            .or_else(|| {
                (rt.create_view_at_calls().iter())
                    .find(|v| Some(v.view_id) == rt.sentinel_id_of(view))
                    .map(|v| v.new_shape.clone())
            })
            .expect("the drafts view");
        let bytes = rt.device_bytes(view);
        let ids: Vec<i64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| i64::from_le_bytes(*word))
            .collect();
        (ids, shape)
    }

    /// A fixture whose only input of interest is a VERIFY export's
    /// `logit_rows` leaf on `device`, bounded at 9 rows.
    fn logit_rows_fixture(device: &str) -> (PlannedInputSet, FakeBridge) {
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "cpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["input_row_offsets_len"], "device": "cpu:0"},
                {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": device}
            ]}
        ]))
        .expect("tree");
        let dims = std::collections::BTreeMap::from([
            ("total_seq_len".to_string(), 64),
            ("input_row_offsets_len".to_string(), 4),
            ("logit_rows".to_string(), 9),
        ]);
        let (plan, mut rt, kv) = staging_fixture_bounded(
            &tree,
            &dims,
            &serde_json::json!([]),
            1,
            1,
            Some(LogitRows::Verify),
        );
        let set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        (set, rt)
    }

    /// Updates the set with a verify step of width `k` over a batch of one
    /// request per row offset and returns the staged `logit_rows`.
    fn staged_logit_rows(
        set: &mut PlannedInputSet,
        rt: &mut FakeBridge,
        row_offsets: &[u32],
        k: usize,
    ) -> Vec<u8> {
        update_with_verify_step(set, rt, row_offsets, k);
        set.host_bytes(Field::LogitRows)
            .expect("the graph declares the rows")
            .to_vec()
    }

    fn update_with_verify_step(
        set: &mut PlannedInputSet,
        rt: &mut FakeBridge,
        row_offsets: &[u32],
        k: usize,
    ) {
        let mut batch = ReadyBatch {
            row_offsets: row_offsets.iter().copied().collect(),
            spec_plan: SpecStepPlan::Verify { k },
            ..ReadyBatch::default()
        };
        for id in 1..row_offsets.len() as u64 {
            batch.sequences.push(engine_core::SequenceInfo {
                id: engine_core::RequestId(id),
                ..Default::default()
            });
        }
        set.update(rt, &batch);
    }

    /// The recorded kind, not the `logit_rows` bound, picks the rows staged,
    /// laid out as MAX's `build_logit_rows` does, into one buffer the set
    /// sized at load: a narrower step rewrites the front and keeps the
    /// allocation.
    #[test]
    fn the_recorded_kind_fills_one_set_owned_buffer() {
        let (mut set, mut rt) = logit_rows_fixture("cpu:0");
        assert_eq!(set.logit_rows.capacity(), 9, "sized from the slot's bound");
        let rows = staged_logit_rows(&mut set, &mut rt, &[0, 2, 5, 6], 2);
        assert_eq!(&rows[..36], le(&[1i32, 0, 1, 2, 3, 4, 5, 5, 5]).as_slice());
        let rows = staged_logit_rows(&mut set, &mut rt, &[0, 1, 2], 1);
        assert_eq!(&rows[..16], le(&[0i32, 0, 1, 1]).as_slice());
        assert_eq!(set.logit_rows.capacity(), 9, "the fill kept the allocation");
    }

    /// The production layout, a device input, stages the same rows into the
    /// stager and sizes the buffer from the slot's bound at load.
    #[test]
    fn a_device_logit_rows_input_stages_the_rows_into_the_stager() {
        let (mut set, mut rt) = logit_rows_fixture("gpu:0");
        update_with_verify_step(&mut set, &mut rt, &[0, 2, 5, 6], 2);
        let (slot, device) = {
            let input = (set.inputs.iter())
                .find(|input| input.field == Field::LogitRows)
                .expect("the graph declares the rows");
            let Store::Staged { device, .. } = &input.store else {
                panic!("the rows are a device input");
            };
            (input.staged_slot, *device)
        };
        let view = set
            .stager
            .staged_view(slot, device)
            .expect("the rows staged a view");
        assert_eq!(
            &rt.device_bytes(view)[..36],
            le(&[1i32, 0, 1, 2, 3, 4, 5, 5, 5]).as_slice()
        );
    }

    /// A per-row graph binds the export's K-wide drafts on a context step
    /// too, zeroed: its producer reads K + 1 logits rows per request
    /// whatever the step verifies, so a zero-width staging would rebind its
    /// `num_steps` to 0 and fail the sampler's shape check.
    #[test]
    fn a_per_row_context_step_stages_k_wide_zero_drafts() {
        let (plan, mut rt, kv) = per_row_staging_fixture();
        let mut set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        let mut context = ReadyBatch {
            spec_plan: SpecStepPlan::Context,
            ..ReadyBatch::default()
        };
        for id in 1..=2 {
            context.sequences.push(engine_core::SequenceInfo {
                id: engine_core::RequestId(id),
                ..Default::default()
            });
        }
        // The warmup's prefill batch plans `Plain`; a served context step
        // plans `Context`. Both verify nothing and share the arm.
        for plan in [SpecStepPlan::Plain, SpecStepPlan::Context] {
            context.spec_plan = plan;
            set.update(&mut rt, &context);
            let (ids, shape) = staged_drafts(&mut set, &mut rt);
            assert_eq!(
                shape.as_slice(),
                &[2, 4],
                "the drafts bind at the export's K"
            );
            assert_eq!(
                ids,
                vec![0; 8],
                "a width-0 step stages zeroed K-wide drafts"
            );
        }
        // The budget the graph reads its verify width from still follows
        // the step: 1 on a context step.
        let budget = set
            .host_bytes(Field::ReturnNLogits)
            .expect("the graph declares the budget");
        assert_eq!(&budget[..8], 1_i64.to_le_bytes());
    }

    /// A per-row verify step at a narrowed width stages the K-wide drafts
    /// the graph's producer and sampler bind, while the budget input
    /// follows the chosen width, so narrowing executes.
    #[test]
    fn a_per_row_narrowed_step_stages_k_drafts_and_the_narrow_budget() {
        let (plan, mut rt, kv) = per_row_staging_fixture();
        let mut set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        let mut narrowed = ReadyBatch {
            spec_plan: SpecStepPlan::Verify { k: 2 },
            ..ReadyBatch::default()
        };
        for id in 1..=2 {
            narrowed.sequences.push(engine_core::SequenceInfo {
                id: engine_core::RequestId(id),
                ..Default::default()
            });
        }
        let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..2)
            .map(|row| (0..4).map(|pos| 1000 + row * 10 + pos).collect())
            .collect();
        narrowed
            .set_spec_draft_tokens(drafts, 4)
            .expect("the drafts fit the batch");
        set.update(&mut rt, &narrowed);
        let (ids, shape) = staged_drafts(&mut set, &mut rt);
        assert_eq!(
            shape.as_slice(),
            &[2, 4],
            "every proposal binds, not the width"
        );
        assert_eq!(
            ids,
            vec![1000, 1001, 1002, 1003, 1010, 1011, 1012, 1013],
            "the carried proposals stage at K"
        );
        let budget = set
            .host_bytes(Field::ReturnNLogits)
            .expect("the graph declares the budget");
        assert_eq!(
            &budget[..8],
            3_i64.to_le_bytes(),
            "the budget follows the chosen width"
        );
    }

    /// A graph that declares no score inputs binds the drafts at the step's
    /// verify width, 0 on a context step, and a verify step stages exactly the
    /// drafts it carries.
    #[test]
    fn a_plain_context_step_stages_no_drafts() {
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "spec", "kind": "spec_decode", "children": [
                {"name": "draft_tokens", "dtype": "int64", "shape": ["batch_size", 4], "device": "gpu:0"},
                {"name": "seed", "dtype": "uint64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "temperature", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "top_k", "dtype": "int64", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "max_k", "dtype": "int64", "shape": [], "device": "cpu:0"},
                {"name": "top_p", "dtype": "float32", "shape": ["batch_size"], "device": "gpu:0"},
                {"name": "min_top_p", "dtype": "float32", "shape": [], "device": "cpu:0"}
            ]}
        ]))
        .expect("tree");
        let (plan, mut rt, kv) = staging_fixture(&tree, &serde_json::json!([]));
        let mut set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        let mut context = ReadyBatch {
            spec_plan: SpecStepPlan::Context,
            ..ReadyBatch::default()
        };
        for id in 1..=2 {
            context.sequences.push(engine_core::SequenceInfo {
                id: engine_core::RequestId(id),
                ..Default::default()
            });
        }
        set.update(&mut rt, &context);
        let (ids, shape) = staged_drafts(&mut set, &mut rt);
        assert_eq!(
            shape.as_slice(),
            &[2, 0],
            "a plain graph binds the verify width"
        );
        assert!(ids.is_empty());

        // A plain verify step stages the drafts it carries, at its own
        // width, not at the declared shape's 4.
        let mut verify = ReadyBatch {
            spec_plan: SpecStepPlan::Verify { k: 2 },
            ..ReadyBatch::default()
        };
        verify.sequences = context.sequences.clone();
        let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..2)
            .map(|row| (0..2).map(|pos| 500 + row * 10 + pos).collect())
            .collect();
        verify
            .set_spec_draft_tokens(drafts, 2)
            .expect("the drafts fit the batch");
        set.update(&mut rt, &verify);
        let (ids, shape) = staged_drafts(&mut set, &mut rt);
        assert_eq!(
            shape.as_slice(),
            &[2, 2],
            "a plain graph binds the verify width"
        );
        assert_eq!(
            ids,
            vec![500, 501, 510, 511],
            "the carried drafts stage at the width"
        );
    }

    /// A per-row verify step that carries fewer drafts than K zero-pads
    /// each row to K: the warmup probes carry width-wide drafts at a
    /// width below K, and the graph still binds K + 1 logits rows.
    #[test]
    fn a_per_row_probe_step_pads_short_drafts_to_k() {
        let (plan, mut rt, kv) = per_row_staging_fixture();
        let mut set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        let mut probe = ReadyBatch {
            spec_plan: SpecStepPlan::Verify { k: 1 },
            ..ReadyBatch::default()
        };
        for id in 1..=2 {
            probe.sequences.push(engine_core::SequenceInfo {
                id: engine_core::RequestId(id),
                ..Default::default()
            });
        }
        let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> =
            vec![SmallVec::from_elem(7, 1), SmallVec::from_elem(8, 1)].into();
        probe
            .set_spec_draft_tokens(drafts, 1)
            .expect("the drafts fit the batch");
        set.update(&mut rt, &probe);
        let (ids, shape) = staged_drafts(&mut set, &mut rt);
        assert_eq!(
            shape.as_slice(),
            &[2, 4],
            "the drafts bind at the export's K"
        );
        assert_eq!(
            ids,
            vec![7, 0, 0, 0, 8, 0, 0, 0],
            "a probe's short drafts zero-pad to K"
        );
    }

    /// A tree whose only group is a two-device `collective_regions` group.
    fn collective_tree() -> Node {
        let group = crate::artifact::test_fixtures::collective_regions_group(2, "uint8", |d| d);
        serde_json::from_value(serde_json::json!([group])).expect("tree")
    }

    /// Each region slot binds once, to the region the group wrapped on the
    /// slot's own device, and the set holds the regions for the map's life.
    #[test]
    fn collective_regions_bind_each_slot_to_its_devices_region() {
        let (plan, rt, kv) = staging_fixture_on(&collective_tree(), &serde_json::json!([]), 2, 1);
        let mut rt = rt.with_execute_recording();
        crate::artifact::test_fixtures::install_collective_init_outputs(&rt, 2);
        let regions = engine_rt::collective_init::run_collective_init(&mut rt, "init.mef", 2)
            .expect("the group's setup")
            .expect("a group with regions")
            .wrap_regions(&mut rt)
            .expect("the group's regions");
        // Wrapped device-major: data, signal, tcm on device 0, then device 1.
        let wrapped: Vec<u32> = (rt.wrap_device_memory_calls().iter())
            .map(|call| call.id.expect("wrapped"))
            .collect();
        let set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        let before = rt.wire_slot_calls().len();
        let set = set
            .with_collective_regions(&mut rt, &plan, regions)
            .expect("bound");
        let wires: Vec<_> = rt.wire_slot_calls()[before..]
            .iter()
            .map(|call| (call.slot_idx, call.tensor_id))
            .collect();
        // Slots run field-major: data on each device, then signal, then tcm.
        let want: Vec<_> = [0, 3, 1, 4, 2, 5]
            .iter()
            .enumerate()
            .map(|(slot, &w)| (slot, Some(wrapped[w])))
            .collect();
        assert_eq!(wires, want);
        assert!(set.collective_regions.is_some());
    }

    /// A decoder that reads another device count than the group spans
    /// refuses the binding instead of reading another device's region.
    #[test]
    fn collective_regions_refuse_a_group_of_other_devices() {
        let (plan, rt, kv) = staging_fixture_on(&collective_tree(), &serde_json::json!([]), 2, 1);
        let mut rt = rt.with_execute_recording();
        crate::artifact::test_fixtures::install_collective_init_outputs(&rt, 1);
        let regions = engine_rt::collective_init::run_collective_init(&mut rt, "init.mef", 1)
            .expect("the group's setup")
            .expect("a group with regions")
            .wrap_regions(&mut rt)
            .expect("the group's regions");
        let set = PlannedInputSet::new(8, 0, &plan, &mut rt, &kv, None, false).expect("set");
        let Err(why) = set.with_collective_regions(&mut rt, &plan, regions) else {
            panic!("a one-device group cannot feed a two-device decoder");
        };
        assert!(why.contains("the group spans 1 devices"), "{why}");
    }
}
