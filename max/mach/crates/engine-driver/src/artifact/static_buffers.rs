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
//! Immutable, pinned host buffers initialized once by an artifact's graph.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use engine_batch::{Device, Dim, Field, Slot};
use engine_core::{
    Dtype, HostPadToken, RuntimeBridge, TensorMapHandle, TensorSide,
    pipeline_artifact::{CheckpointRole, GraphRole, PipelineArtifact},
    tree_signature::check_leaves,
};
use engine_rt::numa::{self, Placement};
use tracing::{info, warn};

use crate::artifact::decoder_plan::DecoderPlan;

/// Host pads are Send, not Sync. The lock protects startup wiring; no writer
/// sees these buffers after initialization. Each input map retains an owner.
pub(crate) type SharedStaticBuffers = Arc<Mutex<StaticBuffers>>;

#[cfg_attr(test, derive(Default))]
pub(crate) struct StaticBuffers {
    buffers: BTreeMap<String, Buffer>,
}

struct Buffer {
    pad: HostPadToken,
    shape: Vec<i64>,
    dtype: Dtype,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Spec {
    shape: Vec<i64>,
    dtype: Dtype,
}

fn specs(plan: &DecoderPlan) -> Result<BTreeMap<String, Spec>, String> {
    let mut specs = BTreeMap::new();
    for (slot, shape) in plan.inputs.iter().zip(&plan.shapes) {
        if slot.field != Field::StaticBuffer {
            continue;
        }
        if slot.device != Device::Cpu {
            return Err(format!(
                "{}: static buffers currently require CPU storage",
                slot.path
            ));
        }
        let shape: Vec<_> = shape
            .iter()
            .map(|dim| match dim {
                Dim::Static(n) if *n > 0 => Ok(*n),
                _ => Err(format!(
                    "{}: a static buffer needs positive static dimensions",
                    slot.path
                )),
            })
            .collect::<Result<_, _>>()?;
        let dtype = Dtype::from_max_name(&slot.dtype)
            .ok_or_else(|| format!("{}: unknown static buffer dtype {}", slot.path, slot.dtype))?;
        let spec = Spec { shape, dtype };
        if specs.insert(slot.name.clone(), spec).is_some() {
            return Err(format!(
                "{}: duplicate static buffer key {}",
                slot.path, slot.name
            ));
        }
    }
    Ok(specs)
}

impl StaticBuffers {
    /// The pinned host bytes the buffers hold.
    pub(crate) fn bytes(&self) -> u64 {
        (self.buffers.values())
            .map(|buffer| buffer.pad.len() as u64)
            .sum()
    }

    /// Wires a previously validated key while its pad owner is retained by
    /// the input set. The graph may only read this buffer after startup.
    pub(crate) fn wire(
        &self,
        rt: &mut dyn RuntimeBridge,
        map: &mut TensorMapHandle,
        at: usize,
        slot: &Slot,
        shape: &[Dim],
    ) -> Result<(), String> {
        let buffer = self.buffers.get(&slot.name).ok_or_else(|| {
            format!(
                "{}: static initializer supplies no {}",
                slot.path, slot.name
            )
        })?;
        if slot.device != Device::Cpu
            || Dtype::from_max_name(&slot.dtype) != Some(buffer.dtype)
            || shape
                != buffer
                    .shape
                    .iter()
                    .copied()
                    .map(Dim::Static)
                    .collect::<Vec<_>>()
        {
            return Err(format!(
                "{}: static buffer declaration disagrees with its initializer",
                slot.path
            ));
        }
        // SAFETY: this map's input set retains the shared pad owner until
        // the map is dropped, after all launches using it have drained.
        unsafe {
            rt.wire_scalar_slot(map, at, buffer.pad.host_ptr(), &buffer.shape, buffer.dtype);
        }
        Ok(())
    }
}

/// Each declared buffer's byte count, refused when together they need more
/// pinned host memory than the host has `available`.
fn pinned_sizes(declared: &BTreeMap<String, Spec>, available: usize) -> Result<Vec<usize>, String> {
    let sizes = (declared.iter())
        .map(|(key, spec)| {
            (spec.shape.iter())
                .try_fold(spec.dtype.size_bytes(), |n, &dim| {
                    usize::try_from(dim).ok().and_then(|dim| n.checked_mul(dim))
                })
                .ok_or_else(|| format!("static buffer {key} byte count overflows"))
        })
        .collect::<Result<Vec<usize>, String>>()?;
    let total = (sizes.iter())
        .try_fold(0usize, |total, &bytes| total.checked_add(bytes))
        .ok_or("the static buffers' byte count overflows")?;
    if total > available {
        return Err(format!(
            "its static buffers need {total} pinned host bytes, but the host has {available} \
             available (node or cgroup)"
        ));
    }
    Ok(sizes)
}

/// One pinned host pad per declared buffer, of `sizes` bytes, all allocated
/// under the one placement `placement` gives for their total, so its room
/// check counts every byte it places. A failed attempt drops the pads it took
/// before the unplaced retry. Logs the outcome once.
fn allocate(
    rt: &mut dyn RuntimeBridge,
    declared: BTreeMap<String, Spec>,
    sizes: &[usize],
    placement: impl FnOnce(u64) -> Result<Placement, String>,
) -> Result<BTreeMap<String, Buffer>, String> {
    // `pinned_sizes` checked the sum fits a `usize`.
    let total = sizes.iter().map(|&bytes| bytes as u64).sum::<u64>();
    let placed = numa::allocate_placed(placement(total), || {
        (declared.keys().zip(sizes))
            .map(|(key, &bytes)| {
                rt.alloc_host_pad(bytes, 0).ok_or_else(|| {
                    format!("cannot allocate {bytes} pinned host bytes for static buffer {key}")
                })
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    match &placed.placement {
        Ok(placement) => info!(
            ?placement,
            bytes = total,
            buffers = sizes.len(),
            "static buffers placed on their GPUs' NUMA nodes"
        ),
        Err(reason) => warn!(
            %reason,
            bytes = total,
            "static buffers keep the thread's existing NUMA policy"
        ),
    }
    Ok((declared.into_iter().zip(placed.value))
        .map(|((key, spec), pad)| {
            let buffer = Buffer {
                pad,
                shape: spec.shape,
                dtype: spec.dtype,
            };
            (key, buffer)
        })
        .collect())
}

/// Allocates the decoder's named buffers and runs their initializer once,
/// before any decoder can see them: one pinned host buffer per name, which
/// every replica and serving graph reads. Invalid contracts, and buffers the
/// host cannot pin (the bytes `host_available` reads, only once there are
/// buffers to pin), fail before allocation.
///
/// `placement` chooses where the buffers' pages go for their total bytes,
/// asked once with every buffer counted, and every buffer is allocated under
/// it ([`numa::allocate_placed`]). When it gives none, or the allocation
/// under it fails, the buffers are allocated under the thread's existing
/// policy and one warning says why.
pub(crate) fn initialize(
    rt: &mut dyn RuntimeBridge,
    artifact: &PipelineArtifact,
    decoder: &DecoderPlan,
    weights_path: &str,
    host_available: impl FnOnce() -> Result<usize, String>,
    placement: impl FnOnce(u64) -> Result<Placement, String>,
) -> Result<Option<SharedStaticBuffers>, String> {
    let declared = specs(decoder)?;
    let Some(graph) = artifact.graph(GraphRole::StaticInit) else {
        return if declared.is_empty() {
            Ok(None)
        } else {
            Err(
                "the decoder declares static buffers but the artifact has no static_init graph"
                    .into(),
            )
        };
    };
    if declared.is_empty() {
        return Err("static_init has no decoder static buffers to initialize".into());
    }
    let tree = graph
        .input_tree()?
        .ok_or("static_init needs named inputs")?;
    let init_plan = DecoderPlan::new(
        &tree,
        None,
        &BTreeMap::new(),
        &crate::artifact::decoder_plan::Resources {
            data_parallel_degree: 1,
            n_devices: 0,
            compute: engine_batch::Compute::Gpus,
        },
    )?;
    if init_plan
        .inputs
        .iter()
        .any(|slot| slot.field != Field::StaticBuffer)
    {
        return Err("static_init takes inputs other than static_buffers".into());
    }
    if specs(&init_plan)? != declared {
        return Err("static_init and decoder static buffer keys, shapes or dtypes disagree".into());
    }
    if !graph.outputs.is_empty() {
        return Err("static_init must return no output layouts".into());
    }
    if graph.inputs.iter().any(|layout| !layout.buffer) {
        return Err("static_init inputs must be mutable buffers".into());
    }
    let naming = artifact
        .weight_naming
        .transform(GraphRole::StaticInit, CheckpointRole::Target)
        .ok_or("static_init has no target weight_loader entry")?;
    let weights = crate::artifact::weights::load(
        artifact,
        GraphRole::StaticInit,
        CheckpointRole::Target,
        weights_path,
        naming,
    )?;
    let compiled = rt.load_mef(&graph.path()?);
    let inputs = rt
        .submodel_tensors(&compiled, None, TensorSide::Inputs)
        .ok_or("the runtime cannot read static_init input declarations")?;
    let outputs = rt
        .submodel_tensors(&compiled, None, TensorSide::Outputs)
        .ok_or("the runtime cannot read static_init output declarations")?;
    check_leaves("input", &engine_batch::tree::leaves(&tree), &inputs)?;
    if !outputs.is_empty() {
        return Err("static_init must write its buffers and return no outputs".into());
    }
    let available = host_available()
        .map_err(|error| format!("cannot read the host's available memory: {error}"))?;
    let sizes = pinned_sizes(&declared, available)?;
    let buffers = allocate(rt, declared, &sizes, placement)?;
    let resources = StaticBuffers { buffers };
    let (names, data): (Vec<_>, Vec<_>) = weights
        .iter()
        .map(|(name, bytes)| (name, bytes.as_ptr()))
        .unzip();
    // SAFETY: weights' mappings outlive the initializer model and execution.
    let model = unsafe { rt.init_mef_with_weights(&compiled, &names, &data) };
    let mut map = rt.create_input_map(init_plan.inputs.len());
    for (at, (slot, shape)) in init_plan.inputs.iter().zip(&init_plan.shapes).enumerate() {
        resources.wire(rt, &mut map, at, slot, shape)?;
    }
    let outputs = rt.execute_model_with(0, &model, &mut map);
    // Pad reads/writes through raw pointers are not tracked by their owners.
    // No temporary model, map or checkpoint mapping is released before this.
    rt.synchronize_devices();
    drop(outputs);
    drop(map);
    drop(model);
    drop(compiled);
    drop(weights);
    Ok(Some(Arc::new(Mutex::new(resources))))
}

#[cfg(test)]
mod tests {
    use engine_core::{pipeline_artifact::test_support, test_util::FakeBridge};

    use super::*;

    /// A host memory read the initializer must not reach: no buffer to pin.
    fn unread() -> Result<usize, String> {
        panic!("read the host's memory with no buffer to pin")
    }

    /// A placement the initializer must not ask for: no buffer to pin.
    fn unasked(_: u64) -> Result<Placement, String> {
        panic!("asked for a placement with no buffer to pin")
    }

    /// No placement, as on a host whose GPUs' nodes cannot be read: the
    /// buffers are allocated under the thread's existing policy.
    fn unplaced(_: u64) -> Result<Placement, String> {
        Err("the test host reports no NUMA nodes".into())
    }

    fn plan(name: &str, dtype: &str, shape: &serde_json::Value, device: &str) -> DecoderPlan {
        let tree = serde_json::from_value(serde_json::json!([
            {"name": "constants", "kind": "static_buffers", "children": [
                {"name": name, "dtype": dtype, "shape": shape, "device": device, "buffer": true}
            ]}
        ]))
        .expect("named static buffer tree");
        DecoderPlan::new(
            &tree,
            None,
            &BTreeMap::new(),
            &crate::artifact::decoder_plan::Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
        )
        .expect("plan static buffers")
    }

    fn artifact(name: &str) -> (std::path::PathBuf, PipelineArtifact) {
        let dir = test_support::write_artifact(
            &test_support::temp_artifact(name),
            &[("decoder", b"fake mef")],
            &serde_json::json!({}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("load fixture");
        (dir, artifact)
    }

    #[test]
    fn no_resources_need_no_initializer_and_resources_require_one() {
        let (dir, artifact) = artifact("static-buffer-missing-init");
        let empty = DecoderPlan::new(
            &vec![],
            None,
            &BTreeMap::new(),
            &crate::artifact::decoder_plan::Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
        )
        .expect("empty input plan");
        let mut rt = FakeBridge::new();
        assert!(
            initialize(&mut rt, &artifact, &empty, "unused", unread, unasked)
                .expect("no resources")
                .is_none()
        );
        let decoder = plan("table", "uint8", &serde_json::json!([4]), "cpu:0");
        assert!(
            initialize(&mut rt, &artifact, &decoder, "unused", unread, unasked)
                .err()
                .expect("missing initializer is refused")
                .contains("no static_init")
        );
        assert!(rt.execute_model_with_calls().is_empty());
        std::fs::remove_dir_all(dir).expect("remove fixture");
    }

    #[test]
    fn static_buffer_storage_is_static_and_cpu_only() {
        let tree = serde_json::from_value(serde_json::json!([
            {"name": "constants", "kind": "static_buffers", "children": [
                {"name": "table", "dtype": "uint8", "shape": [4], "device": "gpu:0", "buffer": true}
            ]}
        ]))
        .expect("GPU declaration");
        assert!(
            DecoderPlan::new(
                &tree,
                None,
                &BTreeMap::new(),
                &crate::artifact::decoder_plan::Resources {
                    data_parallel_degree: 1,
                    compute: engine_batch::Compute::Gpus,
                    n_devices: 1
                }
            )
            .is_err(),
            "GPU static storage is refused"
        );
        let zero = plan("table", "uint8", &serde_json::json!([0]), "cpu:0");
        assert!(
            specs(&zero)
                .expect_err("empty storage is refused")
                .contains("positive static")
        );
    }

    #[test]
    fn initializer_keys_shapes_and_dtypes_must_match_before_loading_weights() {
        let (dir, mut artifact) = artifact("static-buffer-mismatch");
        let decoder = plan("table", "uint8", &serde_json::json!([4]), "cpu:0");
        for (key, dtype, size) in [
            ("other", "uint8", 4),
            ("table", "int32", 4),
            ("table", "uint8", 5),
        ] {
            let mut graph = artifact
                .graph(GraphRole::Decoder)
                .expect("decoder fixture")
                .clone();
            graph.in_tree = serde_json::from_value(serde_json::json!({
                "kind": "tuple", "children": [
                    {"kind": "tuple", "children": [
                        {"kind": "dict", "keys": ["constants"], "children": [
                            {"kind": "node", "type": "static_buffers", "keys": [key],
                             "children": [{"kind": "leaf"}]}
                        ]}
                    ]}, {"kind": "dict", "keys": [], "children": []}
                ]
            }))
            .expect("initializer tree");
            let mut layout = test_support::layout(dtype, 1, true);
            layout["shape"] = serde_json::json!([size]);
            layout["mesh"]["devices"] = serde_json::json!([{"type": "cpu", "id": 0}]);
            graph.inputs =
                serde_json::from_value(serde_json::json!([layout])).expect("initializer layout");
            artifact.graphs.insert("static_init".into(), graph);
            let mut rt = FakeBridge::new();
            assert!(
                initialize(
                    &mut rt,
                    &artifact,
                    &decoder,
                    "does-not-exist",
                    unread,
                    unasked
                )
                .err()
                .expect("incompatible resources are refused")
                .contains("keys, shapes or dtypes disagree")
            );
            assert!(rt.execute_model_with_calls().is_empty());
        }
        std::fs::remove_dir_all(dir).expect("remove fixture");
    }
    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_spec_only_artifact_initializes_once_and_retains_its_pinned_buffers() {
        let dir = test_support::temp_artifact("static-buffer-spec-only");
        let mut engine = test_support::engine_config();
        engine["speculative"] = test_support::speculative("stochastic", "argmax");
        let dir = test_support::write_artifact(
            &dir,
            &[("spec_decoder", b"spec"), ("static_init", b"init")],
            &serde_json::json!({
                "engine_config": engine,
                "weight_loader": {"static_init": [{"checkpoint": "target", "rules": []}]}
            }),
        );
        let mut artifact = PipelineArtifact::load(&dir).expect("spec-only artifact");
        let graph = artifact.graphs.get_mut("static_init").expect("initializer");
        graph.in_tree = serde_json::from_value(serde_json::json!({
            "kind": "tuple", "children": [
                {"kind": "tuple", "children": [
                    {"kind": "dict", "keys": ["constants"], "children": [
                        {"kind": "node", "type": "static_buffers", "keys": ["table"],
                         "children": [{"kind": "leaf"}]}
                    ]}
                ]}, {"kind": "dict", "keys": [], "children": []}
            ]
        }))
        .expect("initializer tree");
        let mut layout = test_support::layout("uint8", 1, true);
        layout["shape"] = serde_json::json!([4]);
        layout["mesh"]["devices"] = serde_json::json!([{"type": "cpu", "id": 0}]);
        graph.inputs = serde_json::from_value(serde_json::json!([layout])).expect("layout");
        graph.outputs.clear();
        let header = br#"{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(1);
        let weights = dir.join("weights.safetensors");
        std::fs::write(&weights, bytes).expect("checkpoint fixture");
        let decoder = plan("table", "uint8", &serde_json::json!([4]), "cpu:0");
        let configure = |rt: &FakeBridge| {
            rt.set_submodel_tensors(
                "",
                TensorSide::Inputs,
                vec![engine_core::DeclaredTensor {
                    dtype: Dtype::Uint8,
                    shape: Some(vec![Some(4)]),
                    device: Some(engine_core::DeclaredDevice::Cpu),
                }],
            );
            rt.set_submodel_tensors("", TensorSide::Outputs, vec![]);
        };
        let mut rt = FakeBridge::new().with_host_pads().with_execute_recording();
        configure(&rt);
        // Buffers the host cannot pin are refused before any pad.
        let mut cramped = FakeBridge::new().with_host_pads();
        configure(&cramped);
        assert!(
            initialize(
                &mut cramped,
                &artifact,
                &decoder,
                weights.to_str().expect("path"),
                || Ok(3),
                unasked,
            )
            .err()
            .expect("too little host memory")
            .contains("need 4 pinned host bytes, but the host has 3")
        );
        assert!(cramped.host_pad_addrs().is_empty());
        // A host whose available memory cannot be read refuses the boot too.
        let mut unreadable = FakeBridge::new().with_host_pads();
        configure(&unreadable);
        assert!(
            initialize(
                &mut unreadable,
                &artifact,
                &decoder,
                weights.to_str().expect("path"),
                || Err("no MemAvailable".into()),
                unasked,
            )
            .err()
            .expect("an unreadable host")
            .contains("cannot read the host's available memory: no MemAvailable")
        );
        assert!(unreadable.host_pad_addrs().is_empty());
        let resources = initialize(
            &mut rt,
            &artifact,
            &decoder,
            weights.to_str().expect("path"),
            || Ok(4),
            unplaced,
        )
        .expect("initialize")
        .expect("owned buffers");
        assert_eq!(resources.lock().expect("lock").bytes(), 4);
        assert_eq!(rt.execute_model_with_calls().len(), 1);
        assert_eq!(rt.synchronize_devices_calls(), 1);
        assert_eq!(rt.host_pad_addrs().len(), 1);
        for _ in 0..2 {
            let mut map = rt.create_input_map(1);
            resources
                .lock()
                .expect("lock")
                .wire(&mut rt, &mut map, 0, &decoder.inputs[0], &decoder.shapes[0])
                .expect("wire another input map");
        }
        assert_eq!(rt.execute_model_with_calls().len(), 1);
        let mut oom = FakeBridge::new();
        configure(&oom);
        assert!(
            initialize(
                &mut oom,
                &artifact,
                &decoder,
                weights.to_str().expect("path"),
                || Ok(usize::MAX),
                unplaced,
            )
            .err()
            .expect("allocation failure")
            .contains("cannot allocate 4 pinned host bytes")
        );
        assert!(oom.execute_model_with_calls().is_empty());
        assert_readonly_initializer_refused(&mut artifact, &decoder, &weights);
        drop(resources);
        std::fs::remove_dir_all(dir).expect("remove fixture");
    }
    fn assert_readonly_initializer_refused(
        artifact: &mut PipelineArtifact,
        decoder: &DecoderPlan,
        weights: &std::path::Path,
    ) {
        // The decoder may consume read-only tensor aliases. Only the startup
        // graph needs mutable buffers, and a read-only initializer is refused
        // before any persistent pad is allocated.
        artifact
            .graphs
            .get_mut("static_init")
            .expect("initializer")
            .inputs[0]
            .buffer = false;
        let mut readonly = FakeBridge::new().with_host_pads();
        assert!(
            initialize(
                &mut readonly,
                artifact,
                decoder,
                weights.to_str().expect("path"),
                unread,
                unasked,
            )
            .err()
            .expect("read-only initializer")
            .contains("mutable buffers")
        );
        assert!(readonly.host_pad_addrs().is_empty());
    }

    /// A static buffer keeps the dtype its contract declares: the pad holds
    /// that dtype's bytes, and the initializer and every serving graph see
    /// a tensor of that dtype, never raw bytes.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn a_typed_static_buffer_is_sized_and_wired_as_its_dtype() {
        let declared = [
            ("codes", "float8_e4m3fn", Dtype::Float8E4M3fn, [3_i64, 256]),
            ("scales", "float8_e8m0fnu", Dtype::Float8E8M0fnu, [3, 8]),
        ];
        let tree = |dtype_of: &dyn Fn(&str) -> &'static str| {
            serde_json::from_value::<engine_batch::Node>(serde_json::json!([
                {"name": "constants", "kind": "static_buffers", "children":
                    declared.iter().map(|(key, _, _, shape)| serde_json::json!({
                        "name": key, "dtype": dtype_of(key), "shape": shape,
                        "device": "cpu:0", "buffer": true,
                    })).collect::<Vec<_>>()}
            ]))
            .expect("typed static buffer tree")
        };
        let plan_of = |tree: engine_batch::Node| {
            DecoderPlan::new(
                &tree,
                None,
                &BTreeMap::new(),
                &crate::artifact::decoder_plan::Resources {
                    data_parallel_degree: 1,
                    n_devices: 1,
                    compute: engine_batch::Compute::Gpus,
                },
            )
            .expect("plan typed static buffers")
        };
        let name_of = |key: &str| {
            (declared.iter())
                .find(|(k, ..)| *k == key)
                .map(|(_, name, ..)| *name)
                .expect("declared key")
        };
        let decoder = plan_of(tree(&name_of));

        let dir = test_support::temp_artifact("static-buffer-typed");
        let dir = test_support::write_artifact(
            &dir,
            &[("decoder", b"decoder"), ("static_init", b"init")],
            &serde_json::json!({
                "weight_loader": {"static_init": [{"checkpoint": "target", "rules": []}]}
            }),
        );
        let mut artifact = PipelineArtifact::load(&dir).expect("typed artifact");
        let graph = artifact.graphs.get_mut("static_init").expect("initializer");
        graph.in_tree = serde_json::from_value(serde_json::json!({
            "kind": "tuple", "children": [
                {"kind": "tuple", "children": [
                    {"kind": "dict", "keys": ["constants"], "children": [
                        {"kind": "node", "type": "static_buffers", "keys": ["codes", "scales"],
                         "children": [{"kind": "leaf"}, {"kind": "leaf"}]}
                    ]}
                ]}, {"kind": "dict", "keys": [], "children": []}
            ]
        }))
        .expect("initializer tree");
        graph.inputs = (declared.iter())
            .map(|(_, name, _, shape)| {
                let mut layout = test_support::layout(name, 2, true);
                layout["shape"] = serde_json::json!(shape);
                layout["mesh"]["devices"] = serde_json::json!([{"type": "cpu", "id": 0}]);
                serde_json::from_value(layout).expect("initializer layout")
            })
            .collect();
        graph.outputs.clear();
        let header = br#"{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.push(1);
        let weights = dir.join("weights.safetensors");
        std::fs::write(&weights, bytes).expect("checkpoint fixture");
        let weights = weights.to_str().expect("path");
        let mut rt = FakeBridge::new().with_host_pads().with_execute_recording();
        rt.set_submodel_tensors(
            "",
            TensorSide::Inputs,
            (declared.iter())
                .map(|&(_, _, dtype, shape)| engine_core::DeclaredTensor {
                    dtype,
                    shape: Some(shape.iter().map(|&n| u64::try_from(n).ok()).collect()),
                    device: Some(engine_core::DeclaredDevice::Cpu),
                })
                .collect(),
        );
        rt.set_submodel_tensors("", TensorSide::Outputs, vec![]);

        // Raw bytes for an fp8 initializer are a contract mismatch.
        let bytes_only = plan_of(tree(&|_| "uint8"));
        assert!(
            initialize(&mut rt, &artifact, &bytes_only, weights, unread, unasked)
                .err()
                .expect("a uint8 decoder against fp8 buffers")
                .contains("keys, shapes or dtypes disagree")
        );
        assert!(rt.host_pad_addrs().is_empty());

        // Each pad holds its dtype's bytes: 3 x 256 E4M3 + 3 x 8 E8M0.
        // The placement is asked once, for every buffer's bytes together.
        let mut asked = Vec::new();
        let resources = initialize(
            &mut rt,
            &artifact,
            &decoder,
            weights,
            || Ok(3 * 264),
            |bytes| {
                asked.push(bytes);
                unplaced(bytes)
            },
        )
        .expect("initialize")
        .expect("owned buffers");
        assert_eq!(asked, [3 * 264]);
        assert_eq!(resources.lock().expect("lock").bytes(), 3 * 264);
        assert_eq!(rt.host_pad_addrs().len(), 2);
        assert_eq!(rt.execute_model_with_calls().len(), 1);
        let mut map = rt.create_input_map(decoder.inputs.len());
        for (at, (slot, shape)) in decoder.inputs.iter().zip(&decoder.shapes).enumerate() {
            resources
                .lock()
                .expect("lock")
                .wire(&mut rt, &mut map, at, slot, shape)
                .expect("wire a serving input");
        }
        // The initializer's two wirings, then the serving graph's: each the
        // same pad, as its declared dtype and shape.
        let calls = rt.wire_scalar_slot_calls();
        assert_eq!(calls.len(), 4);
        for (init, serve) in calls[..2].iter().zip(&calls[2..]) {
            assert_eq!(init.ptr_addr, serve.ptr_addr);
            assert_eq!((init.dtype, &init.shape), (serve.dtype, &serve.shape));
        }
        for (call, (_, _, dtype, shape)) in calls[2..].iter().zip(&declared) {
            assert_eq!(call.dtype, *dtype);
            assert_eq!(call.shape, shape.to_vec());
        }
        drop(resources);
        std::fs::remove_dir_all(dir).expect("remove fixture");
    }
}
