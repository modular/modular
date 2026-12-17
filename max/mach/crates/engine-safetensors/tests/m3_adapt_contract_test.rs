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
//! Does the MiniMax-M3 adaptation produce the weight set MAX's does?
//!
//! The two contracts are captured, not authored: `checkpoint` is a sample of
//! a published checkpoint's safetensors headers (dense layer 0, sparse layer
//! 3, experts 0 and 127, every unlayered tensor, and one name of each module
//! the adaptation drops), and `target` is the decoder's weights MAX's rules
//! name over the whole checkpoint, on the same sample. `m3_weight_contract.json`
//! is `MiniMaxAI/MiniMax-M3-MXFP8`, `m3_nvfp4_weight_contract.json` is
//! `nvidia/MiniMax-M3-NVFP4`, and `m31_weight_contract.json` is MAX's
//! MiniMax-M3.1 preview2 (compressed-tensors NVFP4 experts). Regenerate with
//! `//max/mach/tools/minimax-m3-contract:record_m3_weight_contract`.

use std::{collections::BTreeMap, fs, io::Write as _, path::Path};

use engine_core::WeightAdaptation;
use engine_safetensors::WeightLoader;
use serde_json::Value;

const M3: WeightAdaptation = WeightAdaptation::MiniMaxM3 {
    num_hidden_layers: 60,
};

/// `name -> (dtype, shape)`.
type Header = BTreeMap<String, (String, Vec<usize>)>;

fn side(v: &Value) -> Header {
    v.as_object()
        .expect("object")
        .iter()
        .map(|(name, e)| {
            let shape = e["shape"]
                .as_array()
                .expect("shape")
                .iter()
                .map(|d| usize::try_from(d.as_u64().expect("dim")).expect("dim fits"))
                .collect();
            (
                name.clone(),
                (e["dtype"].as_str().expect("dtype").to_owned(), shape),
            )
        })
        .collect()
}

fn parse_contract(raw: &str) -> (Header, Header) {
    let v: Value = serde_json::from_str(raw).expect("fixture parses");
    (side(&v["checkpoint"]), side(&v["target"]))
}

fn contract() -> (Header, Header) {
    parse_contract(include_str!("m3_weight_contract.json"))
}

/// The same capture over `nvidia/MiniMax-M3-NVFP4`: NVFP4 routed experts,
/// MXFP8 everywhere else.
fn nvfp4_contract() -> (Header, Header) {
    parse_contract(include_str!("m3_nvfp4_weight_contract.json"))
}

/// The same capture over MiniMax-M3.1 preview2: compressed-tensors NVFP4
/// routed experts, MXFP8 everywhere else, and the indexer on dense layer 0.
fn m31_contract() -> (Header, Header) {
    parse_contract(include_str!("m31_weight_contract.json"))
}

fn dtype_bytes(d: &str) -> usize {
    match d {
        "F32" => 4,
        "BF16" => 2,
        "U8" | "F8_E4M3" => 1,
        other => panic!("unhandled fixture dtype {other}"),
    }
}

/// A safetensors file with `header`'s names, dtypes and shapes and a sparse
/// body: the sample holds two 2.4 GB embedding tables.
fn write_checkpoint_sparse(dir: &Path, header: &Header) {
    let mut json = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, (dtype, shape)) in header {
        let bytes = shape.iter().product::<usize>() * dtype_bytes(dtype);
        json.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + bytes],
            }),
        );
        offset += bytes;
    }
    let hj = serde_json::to_vec(&Value::Object(json)).expect("header");
    let mut f = fs::File::create(dir.join("model.safetensors")).expect("create fixture");
    f.write_all(&(hj.len() as u64).to_le_bytes())
        .expect("header length");
    f.write_all(&hj).expect("header");
    f.set_len((8 + hj.len() + offset) as u64)
        .expect("sparse body");
}

struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tempdir() -> TempDir {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("m3-adapt-test-{}-{id}", std::process::id()));
    fs::create_dir_all(&path).expect("tempdir");
    TempDir(path)
}

/// Compare `produced` against `target`, naming what is missing, extra, or
/// mistyped.
fn assert_same_set(produced: &Header, target: &Header) {
    let missing: Vec<&String> = target
        .keys()
        .filter(|n| !produced.contains_key(*n))
        .collect();
    let extra: Vec<&String> = produced
        .keys()
        .filter(|n| !target.contains_key(*n))
        .collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "weight-set mismatch\n  missing {}: {:?}\n  extra {}: {:?}",
        missing.len(),
        &missing[..missing.len().min(12)],
        extra.len(),
        &extra[..extra.len().min(12)],
    );
    let wrong: Vec<String> = target
        .iter()
        .filter(|(n, want)| produced[*n] != **want)
        .map(|(n, want)| format!("{n}: got {:?} want {want:?}", produced[n]))
        .collect();
    assert!(
        wrong.is_empty(),
        "dtype or shape mismatches:\n  {}",
        wrong.join("\n  ")
    );
}

fn adapted(loader: &WeightLoader) -> Header {
    let mut out = Header::new();
    for w in loader.adapt(&M3) {
        let prev = out.insert(w.name, (w.dtype, w.shape.to_vec()));
        assert!(prev.is_none(), "the adaptation emitted a duplicate");
    }
    out
}

#[test]
fn the_m3_adaptation_produces_max_s_weight_set() {
    let (checkpoint, target) = contract();
    let dir = tempdir();
    write_checkpoint_sparse(&dir.0, &checkpoint);
    let loader = WeightLoader::load(&dir.0, ToOwned::to_owned).expect("load");
    assert_same_set(&adapted(&loader), &target);
}

/// NVFP4 leaves pass through by dtype: packed `U8` weights, `F8_E4M3` group
/// scales, and `F32` `weight_scale_2` / `input_scale`, next to the MXFP8
/// renames and relabels of the attention, indexer, dense and shared layers.
#[test]
fn the_m3_adaptation_produces_max_s_nvfp4_weight_set() {
    let (checkpoint, target) = nvfp4_contract();
    let dir = tempdir();
    write_checkpoint_sparse(&dir.0, &checkpoint);
    let loader = WeightLoader::load(&dir.0, ToOwned::to_owned).expect("load");
    assert_same_set(&adapted(&loader), &target);
}

/// compressed-tensors leaves: `weight_packed` renamed to the `U8` weight, both
/// 0-d `F32` global scales under their stored names. Their values are checked
/// by the ignored whole-checkpoint test and, on synthetic tensors, by
/// `m3_adapt_rules.json`.
#[test]
fn the_m3_adaptation_produces_max_s_m3_1_weight_set() {
    let (checkpoint, target) = m31_contract();
    assert!(
        target
            .keys()
            .any(|n| n.starts_with("layers.0.self_attn.index_k_proj."))
    );
    let dir = tempdir();
    write_checkpoint_sparse(&dir.0, &checkpoint);
    let loader = WeightLoader::load(&dir.0, ToOwned::to_owned).expect("load");
    assert_same_set(&adapted(&loader), &target);
}

/// `num_hidden_layers` cuts the decoder like MAX's layer cutoff: at 3 the
/// sparse layer 3 goes, and everything outside the layers stays.
#[test]
fn the_m3_adaptation_drops_layers_past_the_cutoff() {
    let (checkpoint, target) = contract();
    let dir = tempdir();
    write_checkpoint_sparse(&dir.0, &checkpoint);
    let loader = WeightLoader::load(&dir.0, ToOwned::to_owned).expect("load");
    let mut produced = Header::new();
    for w in loader.adapt(&WeightAdaptation::MiniMaxM3 {
        num_hidden_layers: 3,
    }) {
        produced.insert(w.name, (w.dtype, w.shape.to_vec()));
    }
    let kept: Header = target
        .into_iter()
        .filter(|(name, _)| !name.starts_with("layers.3."))
        .collect();
    assert!(kept.keys().any(|n| n.starts_with("layers.0.")));
    assert_same_set(&produced, &kept);
}

/// A compressed-tensors NVFP4 (MiniMax-M3.1) checkpoint read from disk: 0-d
/// `F32` globals parse, and the loader yields MAX's adapted set and values
/// (`ct_checkpoint` / `ct_target` in `m3_adapt_rules.json`, recorded from
/// MAX's rules).
#[test]
fn a_compressed_tensors_checkpoint_loads_to_max_s_weights_and_values() {
    let rules: Value =
        serde_json::from_str(include_str!("m3_adapt_rules.json")).expect("rules parse");
    let f32_bytes = |e: &Value| -> Option<Vec<u8>> {
        #[allow(clippy::cast_possible_truncation)]
        e.get("values").map(|v| {
            v.as_array()
                .expect("values")
                .iter()
                .flat_map(|x| (x.as_f64().expect("a float") as f32).to_le_bytes())
                .collect()
        })
    };
    let checkpoint = rules["ct_checkpoint"].as_object().expect("checkpoint");
    let mut json = serde_json::Map::new();
    let mut body = Vec::new();
    for (name, e) in checkpoint {
        let (dtype, shape) = &side(&serde_json::json!({ name: e }))[name];
        let bytes = f32_bytes(e)
            .unwrap_or_else(|| vec![0; shape.iter().product::<usize>() * dtype_bytes(dtype)]);
        json.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [body.len(), body.len() + bytes.len()],
            }),
        );
        body.extend(bytes);
    }
    let dir = tempdir();
    let hj = serde_json::to_vec(&Value::Object(json)).expect("header");
    let mut f = fs::File::create(dir.0.join("model.safetensors")).expect("create fixture");
    f.write_all(&(hj.len() as u64).to_le_bytes())
        .expect("header length");
    f.write_all(&hj).expect("header");
    f.write_all(&body).expect("body");
    drop(f);

    let loader = WeightLoader::load(&dir.0, ToOwned::to_owned).expect("load");
    let num_hidden_layers =
        usize::try_from(rules["num_hidden_layers"].as_u64().expect("a depth")).expect("fits");
    let adapted = loader.adapt(&WeightAdaptation::MiniMaxM3 { num_hidden_layers });
    let produced: Header = adapted
        .iter()
        .map(|w| (w.name.clone(), (w.dtype.clone(), w.shape.to_vec())))
        .collect();
    assert_same_set(&produced, &side(&rules["ct_target"]));
    for (name, e) in rules["ct_target"].as_object().expect("target") {
        if let Some(want) = f32_bytes(e) {
            let got = adapted.iter().find(|w| &w.name == name).expect("adapted");
            assert_eq!(got.bytes.as_ref(), want.as_slice(), "{name}");
        }
    }
}

/// The whole checkpoint against MAX's whole adapted set. Needs the real
/// headers and MAX's dump:
///
/// ```text
/// ./bazelw run //max/mach/tools/minimax-m3-contract:record_m3_weight_contract -- \
///     <checkpoint> --out <contract.json> --full /tmp/m3_max_adapted.json
/// M3_CHECKPOINT=<checkpoint> M3_MAX_ADAPTED=/tmp/m3_max_adapted.json \
///     cargo test -p engine-safetensors --test m3_adapt_contract_test -- --ignored
/// ```
#[test]
#[ignore = "needs a full M3 checkpoint and MAX's adapted-set dump"]
fn the_m3_adaptation_matches_max_over_the_whole_checkpoint() {
    let checkpoint = std::env::var("M3_CHECKPOINT").expect("M3_CHECKPOINT");
    let dump = std::env::var("M3_MAX_ADAPTED").expect("M3_MAX_ADAPTED");
    let dump: Value = serde_json::from_str(&fs::read_to_string(dump).expect("dump")).expect("json");
    let target = side(&dump);
    let loader = WeightLoader::load(Path::new(&checkpoint), ToOwned::to_owned).expect("load");
    let produced = adapted(&loader);
    assert_same_set(&produced, &target);
    // 45,315 for MiniMax-M3-MXFP8, 89,091 for nvidia/MiniMax-M3-NVFP4, 89,109
    // for MiniMax-M3.1 preview2 (whose 43,776 scalar values also match).
    if let Ok(expected) = std::env::var("M3_ADAPTED_COUNT") {
        assert_eq!(produced.len(), expected.parse::<usize>().expect("a count"));
    }
    // The dump carries the value of every one-element F32 tensor, which
    // covers MiniMax-M3.1's compressed-tensors global scales.
    let mut checked = 0usize;
    for w in loader.adapt(&M3) {
        let scalar = w.dtype == "F32" && w.shape.iter().product::<usize>() == 1;
        let values = dump[&w.name].get("values");
        if scalar {
            assert!(
                values.is_some(),
                "{}: one-element F32 tensor has no values in the dump; regenerate \
                 with --full",
                w.name
            );
        }
        let Some(values) = values else {
            return;
        };
        let want: Vec<f32> = values
            .as_array()
            .expect("values")
            .iter()
            .map(|v| {
                #[allow(clippy::cast_possible_truncation)]
                let f = v.as_f64().expect("a float") as f32;
                f
            })
            .collect();
        let got: Vec<f32> = w
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{}",
            w.name
        );
        checked += 1;
    }
    assert!(checked > 0, "no scalar values were checked");
    eprintln!("{checked} scalar values match MAX's");
}

/// The boot-time weight-registry cross-check, run on a real export: a MEF
/// exported with `gen_mef --weight-registry` against Mach's adaptation of the
/// same checkpoint. `M3_MID_LAYERS` (default 6) is the export's depth: 6 for
/// a 6-layer slice, 60 for the full model.
///
/// ```text
/// M3_MID_CHECKPOINT=<checkpoint> M3_MID_MEF=<export>.mef M3_MID_LAYERS=60 \
///     cargo test -p engine-safetensors --test m3_adapt_contract_test -- --ignored
/// ```
#[test]
#[ignore = "needs an M3 checkpoint and its exported MEF sidecar"]
fn the_m3_adaptation_satisfies_an_exported_mef_s_weight_registry() {
    let checkpoint = std::env::var("M3_MID_CHECKPOINT").expect("M3_MID_CHECKPOINT");
    let mef = std::env::var("M3_MID_MEF").expect("M3_MID_MEF");
    let contract = engine_safetensors::read_weight_contract(&mef)
        .expect("readable")
        .expect("the export wrote a weight registry");
    let loader = WeightLoader::load(Path::new(&checkpoint), ToOwned::to_owned).expect("load");
    let num_hidden_layers = std::env::var("M3_MID_LAYERS")
        .map_or(6, |v| v.parse().expect("M3_MID_LAYERS is a layer count"));
    let adapted = loader.adapt(&WeightAdaptation::MiniMaxM3 { num_hidden_layers });
    let supplied = engine_safetensors::supplied_from_adapted(&adapted);
    let report = engine_safetensors::check_weights_against_contract(&contract, &supplied)
        .expect("every weight the graph resolves is supplied at its width");
    // 89,091 on the full nvidia/MiniMax-M3-NVFP4 TP2/EP2 export.
    assert_eq!(report.checked, contract.weights.len(), "{report:?}");
    assert_eq!(report.unused, 0, "{report:?}");
}
