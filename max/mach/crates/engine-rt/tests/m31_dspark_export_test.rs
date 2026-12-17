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
//! A real MiniMax-M3.1 `DSpark` spec export against what the engine checks
//! and binds: the sidecar passes the startup checks, the adapter accepts its
//! layout and score scratch, and the MEF's `draft.*` weights are exactly the
//! drafter adaptation's, by name, dtype and shape.
//!
//! The export compiles on MAX's virtual SM100 devices, so this needs no GPU.
//! It expects the export the gen-mef README gives for M3.1's drafter: TP2,
//! batch 32, length 32768, K = 7, FP8 KV, greedy or stochastic.

use std::collections::BTreeMap;

use engine_core::{
    SpecAlgorithm,
    config::{check_spec_mef_sidecar_for_model, read_input_spec_manifest},
    minimax_m3_dspark_contract::check_inputs,
};
use engine_rt::minimax_m3_dspark_spec_step_executor::{
    DsparkExport, MiniMaxM3DsparkSpecStepExecutor,
};
use engine_safetensors::WeightLoader;

const M31: &str = "modular/MiniMax-M3.1-preview-tp";

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name}"))
}

#[test]
#[ignore = "needs an M3.1 DSpark spec export (M31_DSPARK_SPEC_MEF) and the drafter (M31_DSPARK_DIR)"]
fn a_real_export_passes_startup_and_binds_the_adapted_drafter() {
    let mef = env("M31_DSPARK_SPEC_MEF");
    assert_eq!(
        check_spec_mef_sidecar_for_model(M31, &mef, SpecAlgorithm::Dflash, 7, Some("bfloat16")),
        Ok(false)
    );
    let manifest = read_input_spec_manifest(&mef).expect("sidecar");
    check_inputs(&manifest, 2, "float8_e4m3fn").expect("the contract's layout");
    MiniMaxM3DsparkSpecStepExecutor::new(
        DsparkExport {
            n_devices: 2,
            target_kv_dtype: "float8_e4m3fn",
            spec_k: 7,
            max_batch_size: 32,
            max_seq_len: 32768,
            hidden_size: 6144,
            max_image_embedding_rows: 4096,
            data_parallel_degree: 1,
            expert_parallel: false,
        },
        &manifest,
    )
    .expect("the adapter takes the export");

    let registry: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(mef.replace(".mef", ".weight-registry.json"))
            .expect("weight registry"),
    )
    .expect("registry parses");
    let declared: BTreeMap<String, (String, Vec<u64>)> = registry["weights"]
        .as_object()
        .expect("weights")
        .iter()
        .filter_map(|(name, w)| {
            let name = name.strip_prefix("draft.")?;
            let shape = w["shape"]
                .as_array()
                .expect("shape")
                .iter()
                .map(|d| d.as_u64().expect("dim"))
                .collect();
            Some((
                name.to_owned(),
                (w["dtype"].as_str().expect("dtype").to_owned(), shape),
            ))
        })
        .collect();
    let loader = WeightLoader::load(env("M31_DSPARK_DIR"), str::to_owned).expect("drafter");
    let supplied: BTreeMap<String, (String, Vec<u64>)> = loader
        .adapt_minimax_m3_dspark_draft(5)
        .into_iter()
        .map(|w| {
            let dtype = match w.dtype.as_str() {
                "BF16" => "bfloat16",
                "F8_E4M3" => "float8_e4m3fn",
                "F8_E8M0" => "float8_e8m0fnu",
                other => panic!("{}: unexpected {other}", w.name),
            };
            let shape = w.shape.iter().map(|&d| d as u64).collect();
            (w.name, (dtype.to_owned(), shape))
        })
        .collect();
    assert_eq!(supplied, declared);
}
