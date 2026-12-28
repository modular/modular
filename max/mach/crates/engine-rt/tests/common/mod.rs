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
//! The preprocessing test MEFs `//max/mach:test_mefs` builds, and artifacts that
//! hold them as `max export` records its `vision_preprocess` roles.

// Compiled into each binary separately, and no binary uses all of it.
#![allow(dead_code)]

use std::{
    path::{Path, PathBuf},
    sync::Once,
};

use engine_core::pipeline_artifact::{PipelineArtifact, test_support};
use engine_rt::cpu_graph::CpuGraphRunner;
use serde_json::{Value, json};

pub fn mef(family: &str) -> PathBuf {
    test_mef(&format!("{family}_vision_preprocess"))
}

pub fn video_mef(family: &str) -> PathBuf {
    test_mef(&format!("{family}_vision_preprocess_video"))
}

pub fn test_mef(graph: &str) -> PathBuf {
    // A CPU MEF's init JIT-links its kernels, so it needs the host-JIT libs
    // `engine-cli` points MAX at in `main`.
    static JIT_LIBS: Once = Once::new();
    JIT_LIBS.call_once(engine_rt::ensure_mojo_jit_lib_paths);
    // Bazel stages the MEFs in the test's runfiles; a cargo run reads them
    // from where `./bazelw build //max/mach:test_mefs` leaves them.
    let dir = std::env::var_os("MACH_TEST_MEFS_DIR").map_or_else(
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../../bazel-bin/max/mach/tools/test-mefs")
        },
        PathBuf::from,
    );
    let path = dir.join(format!("{graph}.mef"));
    assert!(
        path.is_file(),
        "{} is missing; build it with `./bazelw build --config=cache //max/mach:test_mefs`",
        path.display()
    );
    path
}

pub fn runner(family: &str) -> CpuGraphRunner {
    CpuGraphRunner::load(&mef(family)).expect("the MEF loads")
}

pub fn testdata(family: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../vision-preprocess/testdata")
        .join(family)
}

/// The CPU layout of a `dtype` output of `shape`.
pub fn cpu_layout(dtype: &str, shape: &Value) -> Value {
    json!({"buffer": false, "dtype": dtype, "shape": shape,
           "mesh": {"devices": [{"type": "cpu", "id": 0}], "shape": [1], "axis_names": ["_"]},
           "placements": [{"type": "replicated"}]})
}

/// What `family`'s preprocessing graphs return, as `max export` records it:
/// the output tree and the CPU output layouts. M3's is written out; the
/// others are their vision trees in MAX's snapshot, one device's leaves
/// without the signal buffers the engine supplies, and for Qwen3.5 the
/// item's decoder positions after them.
pub fn preprocess_outputs(family: &str) -> (Value, Value) {
    if family == "minimax_m3" {
        let group = |kind: &str, keys: &[&str]| {
            json!({"kind": "node", "type": kind, "keys": keys,
                   "children": vec![json!({"kind": "leaf"}); keys.len()]})
        };
        let tree = json!({
            "kind": "ordered_dict",
            "keys": ["patches", "grid_bound", "segments", "segment_bound"],
            "children": [
                group("vision_rows", &["pixel_values", "rope_pos_ids"]),
                group("vision_host_max", &["max_grid_size"]),
                group("vision_segments", &["cu_seqlens"]),
                group("vision_host_max", &["max_seqlen"]),
            ],
        });
        let layouts = json!([
            cpu_layout("bfloat16", &json!(["seq", 1176])),
            cpu_layout("int32", &json!(["seq", 3])),
            cpu_layout("int32", &json!([])),
            cpu_layout("uint32", &json!([2])),
            cpu_layout("uint32", &json!([1])),
        ]);
        return (tree, layouts);
    }
    let snapshot: Value = serde_json::from_slice(
        &std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../../max/tests/tests/pipelines/testdata/vision_input_trees.json"),
        )
        .expect("the snapshot"),
    )
    .expect("JSON");
    let case = &snapshot[family];
    let tree = &case["in_tree"]["children"][0]["children"][0];
    let all_layouts = case["in_layouts"].as_array().expect("layouts");
    let (mut keys, mut children, mut layouts, mut leaf) = (vec![], vec![], vec![], 0);
    for (key, group) in tree["keys"]
        .as_array()
        .expect("keys")
        .iter()
        .zip(tree["children"].as_array().expect("children"))
    {
        let mut kept = group.clone();
        let mut fields = vec![];
        for field in group["children"].as_array().expect("fields") {
            // One leaf per device; device 0's comes first.
            let devices = field["children"].as_array().map_or(1, Vec::len);
            let mut layout = all_layouts[leaf].clone();
            layout["mesh"]["devices"] = json!([{"type": "cpu", "id": 0}]);
            layouts.push(layout);
            fields.push(json!({"kind": "tuple", "children": [{"kind": "leaf"}]}));
            leaf += devices;
        }
        if group["type"] == "tp_signals" {
            layouts.truncate(layouts.len() - fields.len());
            continue;
        }
        kept["children"] = json!(fields);
        keys.push(key.clone());
        children.push(kept);
    }
    if family == "qwen3_5" {
        keys.push(json!("positions"));
        children.push(json!({"kind": "node", "type": "item_positions",
                             "keys": ["position_ids", "position_advance"],
                             "children": [{"kind": "leaf"}, {"kind": "leaf"}]}));
        layouts.push(cpu_layout("int64", &json!([3, "tokens"])));
        layouts.push(cpu_layout("int64", &json!([])));
    }
    // The snapshot's layouts are the encoder's inputs, batched over items;
    // `max export` records the graph's outputs for one item, so a dim the MEF
    // fixes is that number: grid_thw is [1, 3] where the encoder takes
    // [n_images, 3].
    for (layout, declared) in layouts.iter_mut().zip(runner(family).outputs()) {
        let Some(shape) = &declared.shape else {
            continue;
        };
        let dims = layout["shape"].as_array_mut().expect("dims");
        for (dim, fixed) in dims.iter_mut().zip(shape) {
            if let Some(fixed) = fixed {
                *dim = json!(fixed);
            }
        }
    }
    (
        json!({"kind": "ordered_dict", "keys": keys, "children": children}),
        json!(layouts),
    )
}

/// The `vision_config.json` MAX exports for `family`, as its snapshot
/// records it.
pub fn exported_vision_config(family: &str) -> Value {
    let snapshot = if family == "minimax_m3" {
        "max/tests/tests/pipelines/testdata/minimax_m3_vision_metadata.json"
    } else {
        "max/tests/tests/pipelines/testdata/vision_metadata.json"
    };
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../..")
        .join(snapshot);
    let all: Value =
        serde_json::from_slice(&std::fs::read(path).expect("the snapshot")).expect("JSON");
    all[family].clone()
}

/// An artifact holding `family`'s preprocessing graphs, image and video,
/// as `max export` records them, and its `vision_config.json`.
pub fn preprocess_artifact(dir: &Path, family: &str) -> PipelineArtifact {
    let _ = std::fs::remove_dir_all(dir);
    let image = std::fs::read(mef(family)).expect("read the MEF");
    let video = (family != "gemma4").then(|| std::fs::read(video_mef(family)).expect("read"));
    let mut graphs = vec![("vision_preprocess", image.as_slice())];
    if let Some(video) = &video {
        graphs.push(("vision_preprocess_video", video.as_slice()));
    }
    let dir = test_support::write_artifact(dir, &graphs, &json!({}));
    test_support::write_vision_config(&dir, &exported_vision_config(family));
    let (tree, layouts) = preprocess_outputs(family);
    let path = dir.join("artifact.json");
    let mut sections: Value =
        serde_json::from_slice(&std::fs::read(&path).expect("artifact.json")).expect("JSON");
    let mut files = vec!["artifact.json".to_owned(), "vision_config.json".to_owned()];
    for (role, _) in &graphs {
        sections["model"][role]["out_tree"] = tree.clone();
        sections["model"][role]["out_layouts"] = layouts.clone();
        files.push(format!("{role}/model.mef"));
    }
    std::fs::write(&path, sections.to_string()).expect("write artifact.json");
    test_support::write_metadata(&dir, &files);
    PipelineArtifact::load(&dir).expect("the artifact loads")
}

pub fn temp_artifact(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("{name}-{}.m", std::process::id()))
}
