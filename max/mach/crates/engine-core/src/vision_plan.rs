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
//! The vision encoder's planned inputs and outputs, and how a batch's media
//! items pack into one launch of it. See `max/mach/docs/batch-processor.md`.
//!
//! A vision encoder's inputs come from its own preprocessing, so the engine
//! does not know what each one holds. Each sits in a group whose kind says how
//! items pack along it: `vision_rows` concatenate, `vision_segments` are
//! `cu_seqlens` offset by the rows before them, `vision_row_index` indexes the
//! item's rows, `vision_self_index` indexes the field's own entries, and
//! `vision_host_max` is a host scalar maximum. That is the only per-input
//! knowledge here, so a new vision model needs none.

use std::{collections::BTreeMap, fmt, ops::Range};

use engine_batch::{Binding, Device, Dim, Field as BatchField, Kind, Node, Slot};

use crate::{
    DeclaredTensor, Dtype,
    mrope::MROPE_AXES,
    pipeline_artifact::{GraphRole, PipelineArtifact},
    tree_signature::check_leaves,
};

/// Rows of the packing anchor one launch holds; an item over the budget still
/// runs, alone. MAX chunks its vision batches by the same count.
pub const VISION_LAUNCH_ROW_BUDGET: usize = 65_536;

/// One row-major host tensor.
#[derive(Clone, PartialEq, Eq)]
pub struct HostTensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl HostTensor {
    /// Wraps `values` as a tensor of `shape`.
    ///
    /// # Panics
    /// When `values` does not hold `shape`'s element count.
    #[must_use]
    pub fn new<T: Element>(shape: Vec<usize>, values: &[T]) -> Self {
        assert_eq!(
            values.len(),
            shape.iter().product::<usize>(),
            "{} values cannot fill a {shape:?} tensor",
            values.len()
        );
        Self {
            dtype: T::DTYPE,
            shape,
            bytes: values.iter().flat_map(|v| v.le_bytes()).collect(),
        }
    }

    /// Wraps `bytes` already laid out as `dtype` elements of `shape`.
    ///
    /// # Panics
    /// When `bytes` is not `shape`'s element count of `dtype`.
    #[must_use]
    pub fn from_bytes(dtype: Dtype, shape: Vec<usize>, bytes: Vec<u8>) -> Self {
        assert_eq!(
            bytes.len(),
            shape.iter().product::<usize>() * dtype.size_bytes(),
            "{} bytes cannot fill a {shape:?} {dtype:?} tensor",
            bytes.len()
        );
        Self {
            dtype,
            shape,
            bytes,
        }
    }

    /// Borrows the tensor as a graph input.
    #[must_use]
    pub fn view(&self) -> HostInput<'_> {
        HostInput {
            dtype: self.dtype,
            shape: &self.shape,
            bytes: &self.bytes,
        }
    }

    /// The elements of an integer tensor, widened.
    #[must_use]
    pub fn ints(&self) -> Vec<i64> {
        (0..self.elements()).map(|i| self.int(i)).collect()
    }

    fn int(&self, i: usize) -> i64 {
        let at = |n: usize| &self.bytes[i * n..(i + 1) * n];
        match self.dtype {
            Dtype::Int32 => i64::from(i32::from_le_bytes(at(4).try_into().expect("4 bytes"))),
            Dtype::Uint32 => i64::from(u32::from_le_bytes(at(4).try_into().expect("4 bytes"))),
            Dtype::Int64 => i64::from_le_bytes(at(8).try_into().expect("8 bytes")),
            other => unreachable!("{other:?} is not an index dtype; the plan checked"),
        }
    }

    fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Writes `value` as one element of an index tensor.
fn push_int(bytes: &mut Vec<u8>, dtype: Dtype, value: i64) -> Result<(), String> {
    let overflow = || format!("{value} overflows a {dtype:?} index");
    match dtype {
        Dtype::Int32 => bytes.extend(i32::try_from(value).map_err(|_| overflow())?.to_le_bytes()),
        Dtype::Uint32 => bytes.extend(u32::try_from(value).map_err(|_| overflow())?.to_le_bytes()),
        Dtype::Int64 => bytes.extend(value.to_le_bytes()),
        other => unreachable!("{other:?} is not an index dtype; the plan checked"),
    }
    Ok(())
}

/// A summary: pixel tensors run to hundreds of MB and reach panic messages.
impl fmt::Debug for HostTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}{:?}", self.dtype, self.shape)
    }
}

/// A borrowed row-major host tensor, such as a decoded image handed to a
/// graph without a copy.
#[derive(Clone, Copy)]
pub struct HostInput<'a> {
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

/// A summary, as for [`HostTensor`].
impl fmt::Debug for HostInput<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}{:?}", self.dtype, self.shape)
    }
}

/// A host element type a [`HostTensor`] can hold.
pub trait Element: Copy {
    const DTYPE: Dtype;
    fn le_bytes(self) -> impl IntoIterator<Item = u8>;
}

macro_rules! element {
    ($t:ty, $dtype:expr) => {
        impl Element for $t {
            const DTYPE: Dtype = $dtype;
            fn le_bytes(self) -> impl IntoIterator<Item = u8> {
                self.to_le_bytes()
            }
        }
    };
}
element!(i32, Dtype::Int32);
element!(u32, Dtype::Uint32);
element!(i64, Dtype::Int64);
element!(f32, Dtype::Float32);

/// One media item's vision encoder inputs, keyed by the field names of the
/// encoder's input tree, and the embedding rows the encoder returns for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionInputs {
    pub tensors: BTreeMap<String, HostTensor>,
    pub rows: usize,
}

/// What one output of a `vision_preprocess` graph is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreprocessOutput {
    /// The vision encoder input of this name.
    Input(String),
    /// The item's `[MROPE_AXES, tokens]` decoder positions, relative to its
    /// first placeholder token.
    PositionIds,
    /// How far the item moves the running text position.
    PositionAdvance,
}

/// One field the vision encoder takes, under its packing kind.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Field {
    name: String,
    kind: Kind,
    dtype: Dtype,
    shape: Vec<Dim>,
    /// The dim items concatenate along: the first symbolic one.
    axis: usize,
}

/// One launch's packed inputs, by field name, and the embedding rows each item
/// returns, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionLaunch {
    pub tensors: BTreeMap<String, HostTensor>,
    pub item_rows: Vec<usize>,
}

/// A vision encoder graph's inputs and outputs, planned from its trees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionPlan {
    /// One per graph input, in slot order.
    pub inputs: Vec<Slot>,
    /// The leaf shapes the graph declares, by input slot.
    shapes: Vec<Vec<Dim>>,
    /// The packed fields, in slot order.
    fields: Vec<Field>,
    input_tree: Node,
    output_tree: Node,
}

impl VisionPlan {
    /// Plans a vision encoder's `inputs` and `outputs` trees.
    ///
    /// # Errors
    /// A message naming the leaf the engine cannot feed or read.
    pub fn new(inputs: &Node, outputs: &Node) -> Result<Self, String> {
        let slots = engine_batch::plan_unbounded(inputs).map_err(|e| e.to_string())?;
        let shapes: Vec<Vec<Dim>> = engine_batch::tree::leaves(inputs)
            .into_iter()
            .map(|(_, t)| t.shape.clone())
            .collect();
        let mut fields: Vec<Field> = Vec::new();
        for (slot, shape) in slots.iter().zip(&shapes) {
            let fail = |why: String| Err(format!("{}: {why}", slot.path));
            if slot.kind == Kind::TpSignals {
                continue;
            }
            if !slot.kind.is_open() {
                return fail(format!(
                    "a {} group is not a vision encoder input",
                    slot.kind
                ));
            }
            if let Some(field) = fields.iter().find(|f| f.name == slot.name) {
                if field.kind != slot.kind {
                    return fail(format!(
                        "{} names both a {} and a {} field",
                        slot.name, field.kind, slot.kind
                    ));
                }
                // Another device's copy of the field, which the engine
                // uploads from the same bytes.
                if Dtype::from_max_name(&slot.dtype) != Some(field.dtype) || *shape != field.shape {
                    return fail(format!(
                        "differs from the {} the encoder takes on another device",
                        field.name
                    ));
                }
                continue;
            }
            let Some(dtype) = Dtype::from_max_name(&slot.dtype) else {
                return fail(format!("the engine stages no {} tensors", slot.dtype));
            };
            let index = matches!(dtype, Dtype::Int32 | Dtype::Uint32 | Dtype::Int64);
            let axis = shape.iter().position(|d| matches!(d, Dim::Symbolic(_)));
            let checked = match slot.kind {
                Kind::VisionRows => axis.ok_or("has no symbolic dim to concatenate along"),
                Kind::VisionSegments if !index || shape.len() != 1 => {
                    Err("must be a rank-1 integer cu_seqlens")
                }
                Kind::VisionRowIndex if !index || !(1..=2).contains(&shape.len()) => {
                    Err("must be a rank-1 or rank-2 integer index")
                }
                Kind::VisionSelfIndex if !index || shape.len() != 1 => {
                    Err("must be a rank-1 integer index")
                }
                Kind::VisionHostMax if !index || shape.len() > 1 => {
                    Err("must be an integer scalar")
                }
                _ => Ok(0),
            };
            let axis = match checked {
                Ok(axis) => axis,
                Err(why) => return fail(why.into()),
            };
            fields.push(Field {
                name: slot.name.clone(),
                kind: slot.kind,
                dtype,
                shape: shape.clone(),
                axis,
            });
        }
        if fields.first().map(|f| f.kind) != Some(Kind::VisionRows) {
            return Err(
                "the vision encoder's first input must be a vision_rows field, whose rows \
                 the other fields count"
                    .into(),
            );
        }
        let output_slots = engine_batch::plan_outputs(outputs).map_err(|e| e.to_string())?;
        if output_slots.is_empty() {
            return Err("the vision encoder returns no vision_embeddings".into());
        }
        // One copy per device, in device order; the engine reads device 0's,
        // its first output.
        for (d, embeddings) in (0u32..).zip(&output_slots) {
            if embeddings.kind != Kind::VisionEmbeddings
                || embeddings.device != Device::Gpu(d)
                || embeddings.dtype != "bfloat16"
            {
                return Err(format!(
                    "{}: the engine reads the encoder's embeddings as one bf16 \
                     vision_embeddings tensor per device, in device order, not a {} {} on {:?}",
                    embeddings.path, embeddings.dtype, embeddings.kind, embeddings.device
                ));
            }
        }
        Ok(Self {
            inputs: slots,
            shapes,
            fields,
            input_tree: inputs.clone(),
            output_tree: outputs.clone(),
        })
    }

    /// Plans the vision graph `artifact` carries, or `None` when it has none
    /// or its graph names no inputs, which its model family's encoder binds
    /// instead.
    ///
    /// # Errors
    /// When the graph names its inputs but not its outputs, or a leaf the
    /// engine cannot feed or read.
    pub fn for_artifact(artifact: &PipelineArtifact) -> Result<Option<Self>, String> {
        let Some(vision) = artifact.graph(GraphRole::Vision) else {
            return Ok(None);
        };
        let cannot = |e: String| {
            format!(
                "the vision graph in {} cannot be served: {e}",
                artifact.dir.display()
            )
        };
        let Some(inputs) = vision.input_tree().map_err(cannot)? else {
            return Ok(None);
        };
        let outputs = vision.output_tree().map_err(cannot)?.ok_or_else(|| {
            cannot("it names its inputs but not its outputs; re-export it".into())
        })?;
        Self::new(&inputs, &outputs).map(Some).map_err(cannot)
    }

    /// What each output of a `vision_preprocess` graph is, in output order.
    /// That graph returns this encoder's input tree for one item, without the
    /// signal buffers the engine supplies, and may return the item's decoder
    /// positions in an `item_positions` group. `compiled` is what the graph's
    /// MEF declares it returns, which the tree must match.
    ///
    /// # Errors
    /// A message naming an output the encoder does not take in that form,
    /// positions not on the decoder's axes, an output the MEF declares
    /// otherwise, or a field no output fills.
    pub fn preprocess_fields(
        &self,
        outputs: &Node,
        compiled: &[DeclaredTensor],
    ) -> Result<Vec<PreprocessOutput>, String> {
        // The graph runs on the host while its tree names the device the
        // encoder takes each input on, so only dtypes and dims must agree.
        let compiled: Vec<DeclaredTensor> = compiled
            .iter()
            .map(|t| DeclaredTensor {
                device: None,
                ..t.clone()
            })
            .collect();
        let leaves = engine_batch::tree::leaves(outputs);
        check_leaves("output", &leaves, &compiled)?;
        let slots = engine_batch::plan_unbounded(outputs).map_err(|e| e.to_string())?;
        for (slot, (_, leaf)) in slots.iter().zip(&leaves) {
            if slot.kind == Kind::ItemPositions {
                // The engine feeds the decoder `[MROPE_AXES, tokens]` positions,
                // which its plan holds the decoder's declared input to.
                let fits = slot.dtype == "int64"
                    && match slot.field {
                        BatchField::ItemPositionIds => matches!(
                            leaf.shape.as_slice(),
                            [Dim::Static(axes), Dim::Symbolic(_)]
                                if usize::try_from(*axes) == Ok(MROPE_AXES)
                        ),
                        _ => leaf.shape.is_empty(),
                    };
                if !fits {
                    return Err(format!(
                        "{}: the decoder takes an item's positions as int64 \
                         [{MROPE_AXES}, tokens] and its advance as an int64 scalar, not a {} {:?}",
                        slot.path, slot.dtype, leaf.shape
                    ));
                }
                continue;
            }
            let fits = self.fields.iter().any(|f| {
                f.name == slot.name
                    && f.kind == slot.kind
                    && Dtype::from_max_name(&slot.dtype) == Some(f.dtype)
            });
            if !fits {
                return Err(format!(
                    "{}: the vision encoder takes no {} {} {:?}",
                    slot.path, slot.dtype, slot.kind, slot.name
                ));
            }
        }
        for field in &self.fields {
            let filled = slots.iter().filter(|s| s.name == field.name).count();
            if filled != 1 {
                return Err(format!(
                    "{} preprocessing outputs fill the vision input {:?}, not one",
                    filled, field.name
                ));
            }
        }
        if slots
            .iter()
            .filter(|s| s.field == BatchField::ItemPositionIds)
            .count()
            > 1
        {
            return Err("the graph returns more than one item_positions group".into());
        }
        Ok(slots
            .into_iter()
            .map(|s| match s.field {
                BatchField::ItemPositionIds => PreprocessOutput::PositionIds,
                BatchField::PositionAdvance => PreprocessOutput::PositionAdvance,
                _ => PreprocessOutput::Input(s.name),
            })
            .collect())
    }

    /// The size in bytes of persistent input `slot`, whose dims are all
    /// static.
    #[must_use]
    pub fn static_bytes(&self, slot: usize) -> Option<u64> {
        debug_assert_eq!(self.inputs[slot].binding, Binding::Persistent);
        let elements = self.shapes[slot].iter().try_fold(1u64, |n, d| match d {
            Dim::Static(d) => u64::try_from(*d).ok().map(|d| n * d),
            Dim::Symbolic(_) => None,
        })?;
        let dtype = Dtype::from_max_name(&self.inputs[slot].dtype)?;
        Some(elements * dtype.size_bytes() as u64)
    }

    /// Checks the trees against the compiled graph's declared inputs and
    /// outputs ([`check_leaves`]).
    ///
    /// # Errors
    /// A message naming the first leaf that disagrees with the graph.
    pub fn check_signature(
        &self,
        inputs: &[DeclaredTensor],
        outputs: &[DeclaredTensor],
    ) -> Result<(), String> {
        check_leaves(
            "input",
            &engine_batch::tree::leaves(&self.input_tree),
            inputs,
        )?;
        check_leaves(
            "output",
            &engine_batch::tree::leaves(&self.output_tree),
            outputs,
        )
    }

    /// The width of an embedding row, when the graph declares it static.
    #[must_use]
    pub fn embedding_width(&self) -> Option<usize> {
        let leaves = engine_batch::tree::leaves(&self.output_tree);
        let (_, embeddings) = leaves.first()?;
        match embeddings.shape.as_slice() {
            [_, Dim::Static(width)] => usize::try_from(*width).ok(),
            _ => None,
        }
    }

    /// The rows of the packing anchor, the first field, that `item` holds:
    /// its patches, `merge_size` squared per embedding row.
    #[must_use]
    pub fn anchor_rows(&self, item: &VisionInputs) -> usize {
        let anchor = &self.fields[0];
        item.tensors
            .get(&anchor.name)
            .and_then(|t| t.shape.get(anchor.axis))
            .copied()
            .unwrap_or(0)
    }

    /// Splits `items` into launches of whole items holding at most `budget`
    /// anchor rows each, in order; an item over the budget runs alone.
    #[must_use]
    pub fn launches(&self, items: &[&VisionInputs], budget: usize) -> Vec<Range<usize>> {
        let mut ranges = Vec::new();
        let (mut start, mut rows) = (0, 0);
        for (i, item) in items.iter().enumerate() {
            let item_rows = self.anchor_rows(item);
            if i > start && rows + item_rows > budget {
                ranges.push(start..i);
                start = i;
                rows = 0;
            }
            rows += item_rows;
        }
        if start < items.len() {
            ranges.push(start..items.len());
        }
        ranges
    }

    /// Packs `items` into one launch, each field by its kind's rule.
    ///
    /// # Errors
    /// A message naming the field an item lacks or holds in another form
    /// than the graph declares; a preprocessing bug, never a client error.
    pub fn pack(&self, items: &[&VisionInputs]) -> Result<VisionLaunch, String> {
        if items.is_empty() {
            return Err("cannot pack an empty vision launch".into());
        }
        for (i, item) in items.iter().enumerate() {
            self.check_tensors(&item.tensors)
                .map_err(|e| format!("vision item {i}: {e}"))?;
        }
        let rows: Vec<usize> = items.iter().map(|item| self.anchor_rows(item)).collect();
        let total: usize = rows.iter().sum();
        let mut tensors = BTreeMap::new();
        for field in &self.fields {
            let parts: Vec<&HostTensor> = items
                .iter()
                .map(|item| &item.tensors[&field.name])
                .collect();
            let packed = match field.kind {
                Kind::VisionRows => concat(&parts, field.axis),
                Kind::VisionSegments => segments(&parts, &rows),
                Kind::VisionRowIndex => row_index(&parts, &rows, total),
                Kind::VisionSelfIndex => {
                    let own: Vec<usize> = parts.iter().map(|p| p.shape[0]).collect();
                    row_index(&parts, &own, own.iter().sum())
                }
                Kind::VisionHostMax => Ok(host_max(&parts)),
                other => unreachable!("{other} is not a vision field kind; the plan checked"),
            }
            .map_err(|e| format!("{}: {e}", field.name))?;
            tensors.insert(field.name.clone(), packed);
        }
        Ok(VisionLaunch {
            tensors,
            item_rows: items.iter().map(|item| item.rows).collect(),
        })
    }

    /// Checks one item's tensors against the fields the encoder takes.
    ///
    /// # Errors
    /// A message naming the field the item lacks, holds in another form than
    /// the graph declares, or holds although the encoder takes no such input.
    pub fn check_tensors(&self, tensors: &BTreeMap<String, HostTensor>) -> Result<(), String> {
        if let Some(extra) = tensors
            .keys()
            .find(|name| !self.fields.iter().any(|f| &f.name == *name))
        {
            return Err(format!("the vision encoder takes no {extra:?} input"));
        }
        for field in &self.fields {
            let Some(tensor) = tensors.get(&field.name) else {
                return Err(format!("missing the {:?} input", field.name));
            };
            let fits = tensor.dtype == field.dtype
                && tensor.shape.len() == field.shape.len()
                && tensor.shape.iter().zip(&field.shape).all(|(n, d)| match d {
                    Dim::Static(s) => i64::try_from(*n) == Ok(*s),
                    Dim::Symbolic(_) => true,
                });
            if !fits {
                return Err(format!(
                    "{} is a {tensor:?}, but the graph takes a {:?}{:?}",
                    field.name, field.dtype, field.shape
                ));
            }
        }
        Ok(())
    }
}

/// Concatenates `parts` along `axis`; every other dim must agree.
fn concat(parts: &[&HostTensor], axis: usize) -> Result<HostTensor, String> {
    let first = parts[0];
    let mut shape = first.shape.clone();
    shape[axis] = 0;
    for part in parts {
        let mut other = part.shape.clone();
        other[axis] = 0;
        if other != shape {
            return Err(format!(
                "{:?} and {:?} differ off the concatenated dim {axis}",
                first.shape, part.shape
            ));
        }
    }
    shape[axis] = parts.iter().map(|p| p.shape[axis]).sum();
    let outer: usize = first.shape[..axis].iter().product();
    let element = first.dtype.size_bytes();
    let mut bytes = Vec::with_capacity(shape.iter().product::<usize>() * element);
    for o in 0..outer {
        for part in parts {
            let chunk = part.shape[axis..].iter().product::<usize>() * element;
            bytes.extend_from_slice(&part.bytes[o * chunk..(o + 1) * chunk]);
        }
    }
    Ok(HostTensor::from_bytes(first.dtype, shape, bytes))
}

/// Joins each item's `cu_seqlens` after the first, offset by the rows before
/// it.
fn segments(parts: &[&HostTensor], rows: &[usize]) -> Result<HostTensor, String> {
    let dtype = parts[0].dtype;
    let mut bytes = Vec::new();
    push_int(&mut bytes, dtype, 0)?;
    let mut count = 1;
    let mut base = 0i64;
    for (part, &item_rows) in parts.iter().zip(rows) {
        let n = part.elements();
        let item_rows = i64::try_from(item_rows).expect("row count fits in i64");
        if n == 0 || part.int(0) != 0 || part.int(n - 1) != item_rows {
            return Err(format!(
                "an item's cu_seqlens must run from 0 to its {item_rows} rows"
            ));
        }
        for i in 1..n {
            push_int(&mut bytes, dtype, base + part.int(i))?;
        }
        count += n - 1;
        base += item_rows;
    }
    Ok(HostTensor::from_bytes(dtype, vec![count], bytes))
}

/// Joins each item's indices into its own rows, offset by the rows before it.
/// An index equal to the item's row count is padding and becomes the
/// launch's; a rank-2 index pads its columns to the widest item's with it.
fn row_index(parts: &[&HostTensor], rows: &[usize], total: usize) -> Result<HostTensor, String> {
    let dtype = parts[0].dtype;
    let columns = |t: &HostTensor| t.shape.get(1).copied().unwrap_or(1);
    let width = parts.iter().map(|p| columns(p)).max().unwrap_or(1);
    let total = i64::try_from(total).expect("row count fits in i64");
    let mut bytes = Vec::new();
    let mut lines = 0;
    let mut base = 0i64;
    for (part, &item_rows) in parts.iter().zip(rows) {
        let item_rows = i64::try_from(item_rows).expect("row count fits in i64");
        let (n, w) = (part.shape[0], columns(part));
        for line in 0..n {
            for col in 0..width {
                let value = if col < w {
                    match part.int(line * w + col) {
                        v if v == item_rows => total,
                        v if (0..item_rows).contains(&v) => base + v,
                        v => {
                            return Err(format!(
                                "index {v} is outside the item's {item_rows} rows"
                            ));
                        }
                    }
                } else {
                    total
                };
                push_int(&mut bytes, dtype, value)?;
            }
        }
        lines += n;
        base += item_rows;
    }
    let shape = if parts[0].shape.len() == 2 {
        vec![lines, width]
    } else {
        vec![lines]
    };
    Ok(HostTensor::from_bytes(dtype, shape, bytes))
}

/// The largest of the items' scalars.
fn host_max(parts: &[&HostTensor]) -> HostTensor {
    let max = parts
        .iter()
        .map(|p| p.int(0))
        .max()
        .expect("a launch holds an item");
    let mut bytes = Vec::new();
    push_int(&mut bytes, parts[0].dtype, max).expect("the maximum of in-range values fits");
    HostTensor::from_bytes(parts[0].dtype, parts[0].shape.clone(), bytes)
}

// The per-family preprocessors build these inputs under the field names their
// vision graphs declare.
// TODO(kfinn): delete once `--vision-preprocess rust` is dropped and every
// artifact carries the preprocess roles, so no item reaches the planned
// encoder from a Rust preprocessor.

impl From<vision_preprocess::PreprocessedImage> for VisionInputs {
    fn from(image: vision_preprocess::PreprocessedImage) -> Self {
        let n = image.num_patches;
        let tensors = BTreeMap::from([
            (
                "patches_flat".to_owned(),
                HostTensor::from_bytes(Dtype::Bfloat16, vec![n, image.patch_dim], image.patches),
            ),
            (
                "pixel_position_ids".to_owned(),
                HostTensor::new(vec![n, 2], &image.pixel_position_ids),
            ),
            (
                "cu_seqlens".to_owned(),
                HostTensor::new(vec![image.cu_seqlens.len()], &image.cu_seqlens),
            ),
            (
                "pool_gather_index".to_owned(),
                HostTensor::new(
                    vec![image.num_soft_tokens, image.max_pool_patches],
                    &image.pool_gather_index,
                ),
            ),
            (
                "max_seq_len".to_owned(),
                HostTensor::new(vec![], &[image.max_seq_len]),
            ),
        ]);
        Self {
            tensors,
            rows: image.num_soft_tokens,
        }
    }
}

impl From<&vision_preprocess::QwenVisionInputs> for VisionInputs {
    fn from(inputs: &vision_preprocess::QwenVisionInputs) -> Self {
        let n = inputs.num_patches;
        let p = inputs.num_position_rows;
        let tensors = BTreeMap::from([
            (
                "pixel_values".to_owned(),
                HostTensor::new(vec![n, inputs.pixel_values.len() / n], &inputs.pixel_values),
            ),
            (
                "weights".to_owned(),
                HostTensor::new(vec![4, p, 1], &inputs.weights),
            ),
            (
                "idxs".to_owned(),
                HostTensor::new(vec![4, p], &inputs.indices),
            ),
            (
                "rot_pos_ids".to_owned(),
                HostTensor::new(vec![n, 2], &inputs.vision_position_ids),
            ),
            (
                "max_grid_size".to_owned(),
                HostTensor::new(vec![], &[inputs.max_grid_size]),
            ),
            (
                "grid_thw".to_owned(),
                HostTensor::new(vec![inputs.grid_thw.len() / 3, 3], &inputs.grid_thw),
            ),
            (
                "cu_seqlens".to_owned(),
                HostTensor::new(vec![inputs.cu_seqlens.len()], &inputs.cu_seqlens),
            ),
            (
                "max_seqlen".to_owned(),
                HostTensor::new(vec![1], &[inputs.max_seqlen]),
            ),
        ]);
        Self {
            tensors,
            rows: inputs.num_soft_tokens,
        }
    }
}

impl From<&vision_preprocess::M3VisionInputs> for VisionInputs {
    fn from(item: &vision_preprocess::M3VisionInputs) -> Self {
        let n = item.num_patches;
        let mut cu_seqlens = vec![0u32];
        for &segment in &item.segment_patches {
            cu_seqlens.push(cu_seqlens.last().copied().unwrap_or(0) + segment);
        }
        let max_seqlen = item.segment_patches.iter().copied().max().unwrap_or(0);
        let max_grid_size = item.pos_ids.iter().copied().max().unwrap_or(0) + 1;
        let pixel_values = item
            .pixel_values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let tensors = BTreeMap::from([
            (
                "pixel_values".to_owned(),
                HostTensor::from_bytes(
                    Dtype::Bfloat16,
                    vec![n, vision_preprocess::minimax::PATCH_DIM],
                    pixel_values,
                ),
            ),
            (
                "rope_pos_ids".to_owned(),
                HostTensor::new(vec![n, 3], &item.pos_ids),
            ),
            (
                "max_grid_size".to_owned(),
                HostTensor::new(vec![], &[max_grid_size]),
            ),
            (
                "cu_seqlens".to_owned(),
                HostTensor::new(vec![cu_seqlens.len()], &cu_seqlens),
            ),
            (
                "max_seqlen".to_owned(),
                HostTensor::new(vec![1], &[max_seqlen]),
            ),
        ]);
        Self {
            tensors,
            rows: item.num_soft_tokens,
        }
    }
}

/// The vision plans of the models MAX exports, for tests.
#[cfg(any(test, feature = "test-util"))]
pub mod test_plans {
    use engine_batch::Node;
    use vision_preprocess::minimax::PATCH_DIM;

    use super::VisionPlan;

    /// A vision tree MAX's input-tree snapshot records.
    ///
    /// # Panics
    /// When the snapshot cannot be read or holds no such tree.
    #[must_use]
    pub fn snapshot(name: &str) -> Node {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../../max/tests/tests/pipelines/testdata/vision_input_trees.json"
        );
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("read snapshot"))
                .expect("parse snapshot");
        let case = &json[name];
        engine_batch::tree::input_tree(
            &serde_json::from_value(case["in_tree"].clone()).expect("in_tree"),
            &serde_json::from_value::<Vec<engine_batch::Layout>>(case["in_layouts"].clone())
                .expect("in_layouts"),
        )
        .expect("build tree")
        .expect("a named tree")
    }

    /// A vision graph's output tree, `width` wide.
    ///
    /// # Panics
    /// Never; the tree is a literal.
    #[must_use]
    pub fn outputs(width: usize) -> Node {
        serde_json::from_value(serde_json::json!([
            {"name": "embeddings", "kind": "vision_embeddings", "children": [
                {"name": "image_embeddings", "children": [
                    {"dtype": "bfloat16", "shape": ["rows", width], "device": "gpu:0"}
                ]}
            ]}
        ]))
        .expect("output tree")
    }

    /// The snapshot's trees are two-device exports; the engine serves the
    /// one-device ones, so keep only device 0's leaves.
    #[must_use]
    pub fn one_device(node: &Node) -> Node {
        use engine_batch::Item;
        // Every list of tensors in a vision tree, named or positional, is one
        // entry per device.
        let per_device = |children: &Node| {
            children.iter().all(|c| matches!(c, Item::Tensor(_))) && children.len() > 1
        };
        node.iter()
            .map(|item| match item {
                Item::Group(group) if group.kind.is_none() && per_device(&group.children) => {
                    Item::Group(engine_batch::Group {
                        children: group.children[..1].to_vec(),
                        ..group.clone()
                    })
                }
                Item::Group(group) => Item::Group(engine_batch::Group {
                    children: one_device(&group.children),
                    ..group.clone()
                }),
                Item::Node(children) if per_device(children) => Item::Node(children[..1].to_vec()),
                Item::Node(children) => Item::Node(one_device(children)),
                Item::Tensor(t) => Item::Tensor(t.clone()),
            })
            .collect()
    }

    /// The M3 vision graph's tree, as `minimax_m3.model.vision_input_tree`
    /// builds it.
    ///
    /// # Panics
    /// Never; the tree is a literal.
    #[must_use]
    pub fn m3_tree() -> Node {
        serde_json::from_value(serde_json::json!([
            {"name": "patches", "kind": "vision_rows", "children": [
                {"name": "pixel_values", "dtype": "bfloat16", "shape": ["seq", PATCH_DIM], "device": "gpu:0"},
                {"name": "rope_pos_ids", "dtype": "int32", "shape": ["seq", 3], "device": "gpu:0"}
            ]},
            {"name": "grid_bound", "kind": "vision_host_max", "children": [
                {"name": "max_grid_size", "dtype": "int32", "shape": [], "device": "cpu:0"}
            ]},
            {"name": "segments", "kind": "vision_segments", "children": [
                {"name": "cu_seqlens", "dtype": "uint32", "shape": ["n_offsets"], "device": "gpu:0"}
            ]},
            {"name": "segment_bound", "kind": "vision_host_max", "children": [
                {"name": "max_seqlen", "dtype": "uint32", "shape": [1], "device": "cpu:0"}
            ]}
        ]))
        .expect("m3 tree")
    }

    /// The tensors a compiled graph declares for `node`'s leaves, as a fake
    /// runtime reports a graph that matches the tree.
    ///
    /// # Panics
    /// On a leaf of a dtype or device the engine does not know.
    #[must_use]
    pub fn declared(node: &Node) -> Vec<crate::DeclaredTensor> {
        engine_batch::tree::leaves(node)
            .into_iter()
            .map(|(_, t)| crate::DeclaredTensor {
                dtype: crate::Dtype::from_max_name(&t.dtype).expect("a known dtype"),
                shape: Some(
                    t.shape
                        .iter()
                        .map(|d| match d {
                            engine_batch::Dim::Static(n) => u64::try_from(*n).ok(),
                            engine_batch::Dim::Symbolic(_) => None,
                        })
                        .collect(),
                ),
                device: Some(match t.device.split_once(':') {
                    Some(("gpu", id)) => {
                        crate::DeclaredDevice::Gpu(id.parse().expect("an ordinal"))
                    }
                    _ => crate::DeclaredDevice::Cpu,
                }),
            })
            .collect()
    }

    /// `model`'s one-device vision input tree, as [`plan`] plans it.
    ///
    /// # Panics
    /// When the snapshot cannot be read.
    #[must_use]
    pub fn inputs(model: &str) -> Node {
        if model == "minimax_m3" {
            m3_tree()
        } else {
            one_device(&snapshot(model))
        }
    }

    /// What `model`'s `vision_preprocess` graph returns: its vision input
    /// tree without the signal buffers the engine supplies.
    ///
    /// # Panics
    /// When the snapshot cannot be read.
    #[must_use]
    pub fn preprocess_outputs(model: &str) -> Node {
        inputs(model)
            .into_iter()
            .filter(|item| {
                !matches!(item, engine_batch::Item::Group(g) if g.kind.as_deref() == Some("tp_signals"))
            })
            .collect()
    }

    /// The `item_positions` group a preprocessing graph returns for a
    /// decoder that takes M-RoPE positions.
    ///
    /// # Panics
    /// Never; the tree is a literal.
    #[must_use]
    pub fn item_positions() -> Node {
        serde_json::from_value(serde_json::json!([
            {"name": "positions", "kind": "item_positions", "children": [
                {"name": "position_ids", "dtype": "int64", "shape": [3, "tokens"], "device": "cpu:0"},
                {"name": "position_advance", "dtype": "int64", "shape": [], "device": "cpu:0"}
            ]}
        ]))
        .expect("item positions")
    }

    /// The one-device plan of `model`'s vision graph: `gemma4`, `qwen3_5`,
    /// `qwen2_5vl` or `muse_glimmer` from MAX's snapshot, or `minimax_m3`, whose tree lives
    /// outside it.
    ///
    /// # Panics
    /// On another model, or a tree the plan refuses.
    #[must_use]
    pub fn plan(model: &str, width: usize) -> VisionPlan {
        VisionPlan::new(&inputs(model), &outputs(width)).expect("plan")
    }
}

#[cfg(test)]
mod tests {
    use vision_preprocess::{
        M3VisionInputs, M3VisionLaunch, PreprocessedImage, minimax::PATCH_DIM,
    };

    use super::{
        test_plans::{m3_tree, one_device, outputs, snapshot},
        *,
    };

    fn plan(name: &str) -> VisionPlan {
        test_plans::plan(name, 8)
    }

    #[test]
    fn every_vision_tree_max_records_plans() {
        for name in ["gemma4", "qwen3_5", "qwen2_5vl", "muse_glimmer"] {
            plan(name);
        }
    }

    #[test]
    fn a_preprocess_graph_fills_each_vision_input_once() {
        for model in ["gemma4", "qwen3_5", "minimax_m3", "muse_glimmer"] {
            let outputs = test_plans::preprocess_outputs(model);
            let names: Vec<String> = engine_batch::tree::leaves(&outputs)
                .into_iter()
                .map(|(path, _)| path)
                .collect();
            let fields = plan(model)
                .preprocess_fields(&outputs, &test_plans::declared(&outputs))
                .expect(model);
            assert_eq!(fields.len(), names.len(), "{model}");
            for (field, path) in fields.iter().zip(&names) {
                let PreprocessOutput::Input(field) = field else {
                    panic!("{model}: {field:?} for {path}");
                };
                assert!(path.contains(field.as_str()), "{model}: {field} for {path}");
            }
        }
        let mut missing = m3_tree();
        missing.pop();
        let err = plan("minimax_m3")
            .preprocess_fields(&missing, &test_plans::declared(&missing))
            .expect_err("no max_seqlen");
        assert!(err.contains("\"max_seqlen\", not one"), "{err}");
        let err = plan("gemma4")
            .preprocess_fields(&m3_tree(), &test_plans::declared(&m3_tree()))
            .expect_err("another model's tree");
        assert!(err.starts_with("patches.pixel_values:"), "{err}");
    }

    /// An `item_positions` group is the decoder's, not the encoder's: its
    /// outputs are routed by field, on the axes the decoder takes.
    #[test]
    fn a_preprocess_graph_may_return_the_items_positions() {
        let plan = plan("qwen3_5");
        let mut outputs = test_plans::preprocess_outputs("qwen3_5");
        let inputs = outputs.len();
        outputs.extend(test_plans::item_positions());
        let fields = plan
            .preprocess_fields(&outputs, &test_plans::declared(&outputs))
            .expect("positions");
        assert_eq!(
            fields[fields.len() - 2..],
            [
                PreprocessOutput::PositionIds,
                PreprocessOutput::PositionAdvance
            ]
        );
        assert!(
            fields[..fields.len() - 2]
                .iter()
                .all(|f| matches!(f, PreprocessOutput::Input(_))),
            "{fields:?}"
        );

        let mut four_axes = outputs.clone();
        let engine_batch::Item::Group(group) = &mut four_axes[inputs] else {
            panic!("the positions group");
        };
        let engine_batch::Item::Tensor(ids) = &mut group.children[0] else {
            panic!("position_ids");
        };
        ids.shape[0] = Dim::Static(4);
        let err = plan
            .preprocess_fields(&four_axes, &test_plans::declared(&four_axes))
            .expect_err("four axes");
        assert!(err.starts_with("positions.position_ids:"), "{err}");

        let mut twice = outputs;
        twice.extend(
            test_plans::item_positions()
                .into_iter()
                .map(|item| match item {
                    engine_batch::Item::Group(group) => {
                        engine_batch::Item::Group(engine_batch::Group {
                            name: "more_positions".into(),
                            ..group
                        })
                    }
                    other => other,
                }),
        );
        let err = plan
            .preprocess_fields(&twice, &test_plans::declared(&twice))
            .expect_err("two groups");
        assert!(err.contains("more than one item_positions"), "{err}");
    }

    /// A tree that disagrees with what its MEF returns fails at load, not as
    /// an unpackable item on the engine thread.
    #[test]
    fn a_preprocess_tree_the_mef_disagrees_with_is_refused() {
        let outputs = test_plans::preprocess_outputs("minimax_m3");
        let plan = plan("minimax_m3");
        // A CPU graph returns what its tree says the encoder takes on the GPU.
        let mut compiled = test_plans::declared(&outputs);
        for t in &mut compiled {
            t.device = Some(crate::DeclaredDevice::Cpu);
        }
        plan.preprocess_fields(&outputs, &compiled)
            .expect("host outputs");

        let mut fewer = compiled.clone();
        fewer.pop();
        let err = plan
            .preprocess_fields(&outputs, &fewer)
            .expect_err("one output short");
        assert!(
            err.contains("has 5 leaves but the compiled graph has 4"),
            "{err}"
        );

        let mut wider = compiled;
        wider[0].shape = Some(vec![None, Some(PATCH_DIM as u64 + 1)]);
        let err = plan
            .preprocess_fields(&outputs, &wider)
            .expect_err("a static dim off");
        assert!(err.starts_with("patches.pixel_values:"), "{err}");
    }

    #[test]
    fn the_embedding_width_is_the_output_trees_static_width() {
        assert_eq!(plan("gemma4").embedding_width(), Some(8));
        let symbolic: Node = serde_json::from_value(serde_json::json!([
            {"name": "embeddings", "kind": "vision_embeddings", "children": [
                {"name": "image_embeddings", "children": [
                    {"dtype": "bfloat16", "shape": ["rows", "hidden"], "device": "gpu:0"}
                ]}
            ]}
        ]))
        .unwrap();
        let plan = VisionPlan::new(&m3_tree(), &symbolic).expect("plan");
        assert_eq!(plan.embedding_width(), None);
    }

    /// A tensor parallel export takes each input on every device; the copies
    /// pack as the one field device 0's input is.
    #[test]
    fn a_two_device_export_packs_one_field_per_input() {
        let two = VisionPlan::new(&snapshot("gemma4"), &outputs(8)).expect("two devices");
        let one = VisionPlan::new(&one_device(&snapshot("gemma4")), &outputs(8)).expect("one");
        assert_eq!(two.fields, one.fields);
        assert_eq!(two.inputs.len(), 2 * one.inputs.len() - 1);
    }

    /// The output tree MAX's `vision_outputs` exports, as `artifact.json`
    /// records it.
    #[test]
    fn the_exported_output_tree_plans() {
        let out_tree: engine_batch::TreeDef = serde_json::from_value(serde_json::json!(
            {"kind": "ordered_dict", "keys": ["embeddings"], "children": [
                {"kind": "node", "type": "vision_embeddings", "keys": ["image_embeddings"],
                 "children": [{"kind": "tuple", "children": [{"kind": "leaf"}]}]}
            ]}
        ))
        .unwrap();
        let layouts: Vec<engine_batch::Layout> = serde_json::from_value(serde_json::json!([
            {"buffer": false, "dtype": "bfloat16", "shape": ["rows", 8],
             "mesh": {"devices": [{"type": "gpu", "id": 0}], "shape": [1], "axis_names": ["_"]},
             "placements": [{"type": "replicated"}]}
        ]))
        .unwrap();
        let outputs = engine_batch::tree::output_tree(&out_tree, &layouts).expect("output tree");
        VisionPlan::new(&m3_tree(), &outputs).expect("plan");
    }

    /// Embeddings on `devices`, in that order.
    fn embeddings_on(devices: &[&str]) -> Node {
        let copies: Vec<_> = (devices.iter())
            .map(|d| serde_json::json!({"dtype": "bfloat16", "shape": ["rows", 8], "device": d}))
            .collect();
        serde_json::from_value(serde_json::json!([
            {"name": "embeddings", "kind": "vision_embeddings", "children": [
                {"name": "image_embeddings", "children": copies}
            ]}
        ]))
        .unwrap()
    }

    #[test]
    fn embeddings_on_every_device_are_read_from_device_0() {
        let plan = VisionPlan::new(&m3_tree(), &embeddings_on(&["gpu:0", "gpu:1"])).expect("plan");
        assert_eq!(plan.embedding_width(), Some(8));
        let err = VisionPlan::new(&m3_tree(), &embeddings_on(&["gpu:1", "gpu:0"]))
            .expect_err("out of device order");
        assert!(err.contains("in device order"), "{err}");
    }

    #[test]
    fn a_decoder_group_is_not_a_vision_input() {
        let node: Node = serde_json::from_value(serde_json::json!([
            {"name": "batch", "kind": "ragged_batch", "children": [
                {"name": "tokens", "dtype": "int64", "shape": ["n"], "device": "gpu:0"},
                {"name": "row_offsets", "dtype": "uint32", "shape": ["r"], "device": "gpu:0"},
                {"name": "return_n_logits", "dtype": "int64", "shape": [1], "device": "cpu:0"}
            ]}
        ]))
        .unwrap();
        let err = VisionPlan::new(&node, &outputs(8)).expect_err("decoder input");
        assert!(err.contains("not a vision encoder input"), "{err}");
    }

    fn gemma_image(
        patches: usize,
        gather: Vec<i32>,
        tokens: usize,
        width: usize,
    ) -> PreprocessedImage {
        PreprocessedImage {
            patches: vec![0; patches * 768 * 2],
            num_patches: patches,
            patch_dim: 768,
            pixel_position_ids: vec![0; patches * 2],
            cu_seqlens: vec![0, u32::try_from(patches).unwrap()],
            pool_gather_index: gather,
            num_soft_tokens: tokens,
            max_pool_patches: width,
            max_seq_len: u32::try_from(patches).unwrap(),
            merged_grid_w: 1,
            merged_grid_h: 1,
        }
    }

    #[test]
    fn gemma4_items_remap_pool_gather_indices_and_sentinels() {
        let plan = plan("gemma4");
        let a = VisionInputs::from(gemma_image(3, vec![0, 3, 2, 3], 2, 2));
        let b = VisionInputs::from(gemma_image(2, vec![0, 1, 2], 1, 3));
        let launch = plan.pack(&[&a, &b]).expect("pack");
        let t = &launch.tensors;
        assert_eq!(t["cu_seqlens"].ints(), [0, 3, 5]);
        assert_eq!(t["max_seq_len"].ints(), [3]);
        assert_eq!(t["max_seq_len"].shape, Vec::<usize>::new());
        assert_eq!(t["pool_gather_index"].shape, [3, 3]);
        assert_eq!(
            t["pool_gather_index"].ints(),
            [
                0, 5, 5, // a's row 0: its sentinel becomes the launch's
                2, 5, 5, // a's row 1, padded to the widest item
                3, 4, 5, // b's indices offset by a's patches
            ]
        );
        assert_eq!(t["patches_flat"].shape, [5, 768]);
        assert_eq!(launch.item_rows, [2, 1]);
    }

    #[test]
    fn qwen_position_tables_concatenate_along_their_symbolic_dim() {
        let plan = plan("qwen3_5");
        let item = |p: usize, fill: f32| {
            let mut inputs = VisionInputs::from(&vision_preprocess::QwenVisionInputs {
                pixel_values: vec![0.0; p * 1536],
                weights: (0..4 * u16::try_from(p).unwrap())
                    .map(|i| fill + f32::from(i))
                    .collect(),
                indices: vec![0; 4 * p],
                vision_position_ids: vec![0; p * 2],
                max_grid_size: i32::try_from(p).unwrap(),
                grid_thw: vec![1, 1, i64::try_from(p).unwrap()],
                cu_seqlens: vec![0, u32::try_from(p).unwrap()],
                max_seqlen: u32::try_from(p).unwrap(),
                num_patches: p,
                num_position_rows: p,
                num_soft_tokens: p / 4,
            });
            inputs.rows = p / 4;
            inputs
        };
        let (a, b) = (item(4, 0.0), item(8, 100.0));
        let launch = plan.pack(&[&a, &b]).expect("pack");
        let weights = &launch.tensors["weights"];
        assert_eq!(weights.shape, [4, 12, 1]);
        let floats: Vec<f32> = weights
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        // Quadrant 0 holds a's 4 columns then b's 8, and so on.
        assert_eq!(&floats[..4], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(
            &floats[4..12],
            &[100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0]
        );
        assert_eq!(&floats[12..16], &[4.0, 5.0, 6.0, 7.0]);
        assert_eq!(launch.tensors["grid_thw"].ints(), [1, 1, 4, 1, 1, 8]);
        assert_eq!(launch.tensors["max_grid_size"].ints(), [8]);
        assert_eq!(launch.tensors["cu_seqlens"].ints(), [0, 4, 12]);
    }

    /// A Qwen2.5-VL item whose `patches` rows merge 4 to 1 into the tokens
    /// its `window_index` permutes.
    fn qwen2_5vl_item(patches: usize, window_index: &[i64]) -> VisionInputs {
        let p = u32::try_from(patches).unwrap();
        let tensors = BTreeMap::from([
            (
                "pixel_values".to_owned(),
                HostTensor::from_bytes(
                    Dtype::Bfloat16,
                    vec![patches, 1176],
                    vec![0; patches * 1176 * 2],
                ),
            ),
            (
                "rot_pos_ids".to_owned(),
                HostTensor::new(vec![patches, 2], &vec![0i64; patches * 2]),
            ),
            (
                "window_index".to_owned(),
                HostTensor::new(vec![window_index.len()], window_index),
            ),
            (
                "cu_seqlens".to_owned(),
                HostTensor::new(vec![2], &[0u32, p]),
            ),
            (
                "cu_window_seqlens".to_owned(),
                HostTensor::new(vec![2], &[0u32, p]),
            ),
            ("max_seqlen".to_owned(), HostTensor::new(vec![1], &[p])),
            (
                "max_window_seqlen".to_owned(),
                HostTensor::new(vec![1], &[p]),
            ),
            ("max_grid_size".to_owned(), HostTensor::new(vec![], &[4i32])),
        ]);
        VisionInputs {
            tensors,
            rows: window_index.len(),
        }
    }

    /// `window_index` indexes merged tokens, so MAX's Qwen2.5-VL
    /// `batch_processor` offsets each item's by the lengths of the earlier
    /// items' `window_index`, not by their patch rows.
    #[test]
    fn qwen2_5vl_window_indices_offset_by_their_own_lengths() {
        let items = [
            qwen2_5vl_item(4, &[0]),
            qwen2_5vl_item(16, &[2, 0, 3, 1]),
            qwen2_5vl_item(8, &[1, 0]),
        ];
        let refs: Vec<&VisionInputs> = items.iter().collect();
        let max_packs = [0, 3, 1, 4, 2, 6, 5];
        let launch = plan("qwen2_5vl").pack(&refs).expect("pack");
        assert_eq!(launch.tensors["window_index"].ints(), max_packs);

        let as_row_index: Node = test_plans::inputs("qwen2_5vl")
            .into_iter()
            .map(|item| match item {
                engine_batch::Item::Group(mut g) if g.name == "windows" => {
                    g.kind = Some("vision_row_index".into());
                    engine_batch::Item::Group(g)
                }
                other => other,
            })
            .collect();
        let launch = VisionPlan::new(&as_row_index, &outputs(8))
            .expect("plan")
            .pack(&refs)
            .expect("pack");
        assert_ne!(launch.tensors["window_index"].ints(), max_packs);
    }

    #[test]
    fn m3_items_pack_as_the_m3_launch_does() {
        let plan = VisionPlan::new(&m3_tree(), &outputs(6144)).expect("plan");
        let item = |grid: [u32; 3], fill: u16| {
            let n = grid.iter().product::<u32>() as usize;
            M3VisionInputs::from_grid(vec![fill; n * PATCH_DIM], grid).unwrap()
        };
        let items = [item([1, 2, 4], 1), item([6, 2, 2], 2), item([1, 4, 2], 3)];
        let refs: Vec<&M3VisionInputs> = items.iter().collect();
        let expected = M3VisionLaunch::pack(&refs).expect("m3 pack");
        let inputs: Vec<VisionInputs> = items.iter().map(VisionInputs::from).collect();
        let launch = plan.pack(&inputs.iter().collect::<Vec<_>>()).expect("pack");
        let t = &launch.tensors;
        let bits: Vec<u8> = expected
            .pixel_values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(t["pixel_values"].bytes, bits);
        assert_eq!(
            t["rope_pos_ids"],
            HostTensor::new(vec![expected.num_patches, 3], &expected.pos_ids)
        );
        assert_eq!(
            t["cu_seqlens"],
            HostTensor::new(vec![expected.cu_seqlens.len()], &expected.cu_seqlens)
        );
        assert_eq!(t["max_seqlen"].ints(), [i64::from(expected.max_seqlen)]);
        assert_eq!(
            t["max_grid_size"].ints(),
            [i64::from(expected.max_grid_size)]
        );
        assert_eq!(launch.item_rows, expected.item_rows);
    }

    #[test]
    fn launches_group_whole_items_under_the_row_budget() {
        let plan = VisionPlan::new(&m3_tree(), &outputs(6144)).expect("plan");
        let item = |patches: u32| {
            VisionInputs::from(
                &M3VisionInputs::from_grid(
                    vec![0; patches as usize * PATCH_DIM],
                    [1, 2, patches / 2],
                )
                .unwrap(),
            )
        };
        let (a, b, c, big) = (item(4), item(4), item(8), item(32));
        assert_eq!(plan.launches(&[&a, &b, &c], 16), vec![0..3]);
        assert_eq!(plan.launches(&[&a, &b, &c], 8), vec![0..2, 2..3]);
        assert_eq!(plan.launches(&[&a, &big, &b], 8), vec![0..1, 1..2, 2..3]);
    }

    #[test]
    fn an_item_in_another_form_than_the_graph_takes_fails_the_pack() {
        let plan = plan("gemma4");
        let mut item = VisionInputs::from(gemma_image(3, vec![0, 1, 2, 3], 2, 2));
        item.tensors.remove("pixel_position_ids");
        let err = plan.pack(&[&item]).expect_err("missing field");
        assert!(err.contains("pixel_position_ids"), "{err}");
    }
}
