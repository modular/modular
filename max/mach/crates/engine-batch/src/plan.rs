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
//! Resolves every leaf of an input tree against the field table, once at
//! load, so each step only walks the slots.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use crate::{
    fields::{Field, Kind, Residency},
    tree::{Dim, Item, Node, Tensor},
};

/// How a slot gets its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    /// Wired once from a buffer the engine owns for the model's lifetime.
    Persistent,
    /// A device buffer allocated at its maximum size and cut to the batch each
    /// step.
    DeviceView,
    /// A small host value written every step.
    HostScalar,
    /// A graph output, read after each step.
    Read,
}

/// Where a slot's tensor lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Device {
    /// Host memory, for host-resident fields.
    Cpu,
    /// Compute device `n`: GPU `n`, or the CPU under [`Compute::Host`].
    Gpu(u32),
}

/// One graph input slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub path: String,
    pub kind: Kind,
    /// The name of the kinded group the slot belongs to, such as
    /// `sliding_attention`; it ties a cache to its `kv_cache` group.
    pub group: String,
    /// The kinded group's path in the tree, such as
    /// `kv.target.sliding_attention`.
    pub group_path: String,
    pub field: Field,
    /// The field's name as the tree spells it, which for an open kind's
    /// field is the only thing that tells two fields apart.
    pub name: String,
    /// Positions below the group: the device, then a recurrent leaf or an EP
    /// buffer's ordinal.
    pub index: Vec<usize>,
    pub device: Device,
    pub dtype: String,
    pub binding: Binding,
    /// The largest shape the slot takes, or `None` for a persistent slot,
    /// whose owner sizes it, or an output, which the graph sizes.
    pub max_shape: Option<Vec<i64>>,
}

impl Slot {
    /// Sizes a per-step input of an open group once its owner has identified it.
    ///
    /// # Errors
    /// A dimension has no bound in the artifact.
    pub fn bind_device_view(
        &mut self,
        shape: &[Dim],
        dims: &BTreeMap<String, i64>,
    ) -> Result<(), PlanError> {
        self.max_shape = Some(max_shape(&self.path, shape, dims)?);
        self.binding = Binding::DeviceView;
        Ok(())
    }
}

/// A leaf, or a group, the engine cannot feed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanError {
    pub path: String,
    pub reason: String,
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path, self.reason)
    }
}

impl std::error::Error for PlanError {}

/// Plans a graph's inputs, one slot per leaf of `inputs` in slot order.
///
/// `dims` holds the maximum of each symbolic dim of a per-step input, as the
/// artifact's `batch_processor` component records it.
pub fn plan(inputs: &Node, dims: &BTreeMap<String, i64>) -> Result<Vec<Slot>, PlanError> {
    plan_on(inputs, dims, Compute::Gpus)
}

/// [`plan`] for graphs that compute on `compute`.
pub fn plan_on(
    inputs: &Node,
    dims: &BTreeMap<String, i64>,
    compute: Compute,
) -> Result<Vec<Slot>, PlanError> {
    Planner::new(Side::Inputs(Some(dims)), compute).run(inputs)
}

/// Plans a graph's inputs as [`plan()`] does, for a graph the engine feeds
/// tensors sized per call rather than views of buffers sized once, so no slot
/// has a `max_shape`.
pub fn plan_unbounded(inputs: &Node) -> Result<Vec<Slot>, PlanError> {
    Planner::new(Side::Inputs(None), Compute::Gpus).run(inputs)
}

/// Plans a graph's outputs, one slot per leaf of `outputs` in output order,
/// so the engine reads each by its path rather than its position.
pub fn plan_outputs(outputs: &Node) -> Result<Vec<Slot>, PlanError> {
    plan_outputs_on(outputs, Compute::Gpus)
}

/// [`plan_outputs`] for graphs that compute on `compute`.
pub fn plan_outputs_on(outputs: &Node, compute: Compute) -> Result<Vec<Slot>, PlanError> {
    Planner::new(Side::Outputs, compute).run(outputs)
}

/// Where a graph computes, which decides where its device fields live.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Compute {
    /// On GPUs: device fields live on a `gpu:N`.
    #[default]
    Gpus,
    /// On the host, for graphs exported for the CPU: device fields live on
    /// `cpu:0` and plan as compute device 0, which the host runtime backs
    /// with host memory.
    Host,
}

/// Which side of a graph a walk plans.
#[derive(Clone, Copy)]
enum Side<'a> {
    /// The inputs, with the per-step dim maxima when slots are bounded.
    Inputs(Option<&'a BTreeMap<String, i64>>),
    Outputs,
}

/// What the walk knows about the leaves below a point in the tree.
#[derive(Clone, Default)]
struct Scope {
    /// The enclosing kinded group: its kind, name and path.
    group: Option<(Kind, String, String)>,
    /// The innermost name below that group, the field of an unnamed leaf.
    field: Option<String>,
    index: Vec<usize>,
}

struct Planner<'a> {
    side: Side<'a>,
    compute: Compute,
    slots: Vec<Slot>,
    /// The fields each kinded group holds, keyed by its path.
    groups: BTreeMap<String, (Kind, BTreeSet<Field>)>,
}

impl<'a> Planner<'a> {
    fn new(side: Side<'a>, compute: Compute) -> Self {
        Self {
            side,
            compute,
            slots: Vec::new(),
            groups: BTreeMap::new(),
        }
    }

    fn run(mut self, node: &Node) -> Result<Vec<Slot>, PlanError> {
        self.walk(node, "", &Scope::default())?;
        self.check_required()?;
        Ok(self.slots)
    }

    fn walk(&mut self, node: &Node, path: &str, scope: &Scope) -> Result<(), PlanError> {
        for (position, item) in node.iter().enumerate() {
            match item {
                Item::Group(group) => {
                    let path = join(path, &group.name);
                    let mut inner = scope.clone();
                    match &group.kind {
                        Some(name) => {
                            if let Some((outer, ..)) = &scope.group {
                                return Err(error(
                                    &path,
                                    format!("is a group inside a {outer} group"),
                                ));
                            }
                            let kind = Kind::parse(name).ok_or_else(|| {
                                error(&path, format!("unknown group kind {name:?}"))
                            })?;
                            // A `decoder_inputs` root's batch fields can sit in
                            // more than one run, each one unnamed group.
                            self.groups
                                .entry(path.clone())
                                .or_insert_with(|| (kind, BTreeSet::new()));
                            inner = Scope {
                                group: Some((kind, group.name.clone(), path.clone())),
                                ..Scope::default()
                            };
                        }
                        None => inner.field = Some(group.name.clone()),
                    }
                    self.walk(&group.children, &path, &inner)?;
                }
                Item::Node(children) => {
                    let mut inner = scope.clone();
                    inner.index.push(position);
                    self.walk(children, &join(path, &position.to_string()), &inner)?;
                }
                Item::Tensor(tensor) => {
                    let mut inner = scope.clone();
                    let path = if let Some(name) = &tensor.name {
                        inner.field = Some(name.clone());
                        join(path, name)
                    } else {
                        inner.index.push(position);
                        join(path, &position.to_string())
                    };
                    let slot = self.slot(&path, tensor, inner)?;
                    self.slots.push(slot);
                }
            }
        }
        Ok(())
    }

    fn slot(&mut self, path: &str, tensor: &Tensor, scope: Scope) -> Result<Slot, PlanError> {
        let Some((kind, group, group_path)) = scope.group else {
            return Err(error(path, "is not in a group with a kind".into()));
        };
        let planning_outputs = matches!(self.side, Side::Outputs);
        if kind.is_output() != planning_outputs {
            let side = if planning_outputs {
                "an input"
            } else {
                "an output"
            };
            return Err(error(path, format!("a {kind} group is {side} group")));
        }
        let name = scope.field.unwrap_or_default();
        let field = Field::parse(kind, &name).ok_or_else(|| {
            error(
                path,
                format!("the engine cannot feed {name:?} of a {kind} group"),
            )
        })?;
        let mut device = parse_device(&tensor.device)
            .ok_or_else(|| error(path, format!("unknown device {:?}", tensor.device)))?;
        // On the host the compute device is the CPU, so a device field there
        // is on compute device 0.
        if self.compute == Compute::Host
            && device == Device::Cpu
            && field.residency() == Residency::Device
        {
            device = Device::Gpu(0);
        }
        let on_gpu = matches!(device, Device::Gpu(_));
        let fits = match field.residency() {
            Residency::Host => !on_gpu,
            Residency::Device => on_gpu,
            Residency::Either => true,
        };
        if !fits {
            return Err(error(
                path,
                format!("{field} must not live on {}", tensor.device),
            ));
        }
        let binding = if planning_outputs {
            Binding::Read
        } else if field.is_persistent() {
            Binding::Persistent
        } else if on_gpu {
            Binding::DeviceView
        } else {
            Binding::HostScalar
        };
        let max_shape = match (binding, self.side) {
            (Binding::DeviceView | Binding::HostScalar, Side::Inputs(Some(dims))) => {
                Some(max_shape(path, &tensor.shape, dims)?)
            }
            _ => None,
        };
        self.groups
            .get_mut(&group_path)
            .expect("a kinded group is registered before its leaves")
            .1
            .insert(field);
        Ok(Slot {
            path: path.to_string(),
            kind,
            group,
            group_path,
            field,
            name,
            index: scope.index,
            device,
            dtype: tensor.dtype.clone(),
            binding,
            max_shape,
        })
    }

    fn check_required(&self) -> Result<(), PlanError> {
        for (path, (kind, present)) in &self.groups {
            if let Some(missing) = kind
                .fields()
                .find(|f| f.is_required() && !present.contains(f))
            {
                let path = if path.is_empty() { "<root>" } else { path };
                return Err(error(path, format!("a {kind} group needs {missing}")));
            }
        }
        Ok(())
    }
}

fn max_shape(
    path: &str,
    shape: &[Dim],
    dims: &BTreeMap<String, i64>,
) -> Result<Vec<i64>, PlanError> {
    shape
        .iter()
        .map(|dim| match dim {
            Dim::Static(size) => Ok(*size),
            Dim::Symbolic(name) => dims
                .get(name)
                .copied()
                .ok_or_else(|| error(path, format!("dim {name:?} has no maximum"))),
        })
        .collect()
}

/// Reads a layout's `cpu:N` or `gpu:N` device by kind.
#[must_use]
pub fn parse_device(device: &str) -> Option<Device> {
    let (kind, index) = device.split_once(':')?;
    let index = index.parse().ok()?;
    match kind {
        "cpu" => Some(Device::Cpu),
        "gpu" => Some(Device::Gpu(index)),
        _ => None,
    }
}

fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

fn error(path: &str, reason: String) -> PlanError {
    PlanError {
        path: path.to_string(),
        reason,
    }
}
