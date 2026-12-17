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
//! The MiniMax-M3.1 `DSpark` drafter checkpoint against MAX's recorded
//! adaptation (`m31_dspark_adapt_rules.json`): every tensor the real drafter
//! ships adapts to the name and dtype MAX gives it, at the shape it was
//! stored with, borrowed from the mmap.

use std::{borrow::Cow, collections::BTreeMap};

use engine_safetensors::WeightLoader;
use serde_json::Value;

const NUM_DRAFT_LAYERS: usize = 5;

#[test]
#[ignore = "needs the M3.1 drafter checkpoint (M31_DSPARK_DIR, e.g. <ckpt>/dspark)"]
fn the_real_drafter_adapts_to_max_s_names_and_dtypes() {
    let dir = std::env::var("M31_DSPARK_DIR").expect("M31_DSPARK_DIR");
    let rules: Value =
        serde_json::from_str(include_str!("m31_dspark_adapt_rules.json")).expect("rules parse");
    let want: BTreeMap<&str, &str> = rules["adapted"]
        .as_object()
        .expect("adapted")
        .iter()
        .map(|(n, d)| (n.as_str(), d.as_str().expect("dtype")))
        .collect();
    let loader = WeightLoader::load(&dir, str::to_owned).expect("drafter loads");
    let adapted = loader.adapt_minimax_m3_dspark_draft(NUM_DRAFT_LAYERS);
    let got: BTreeMap<&str, &str> = adapted
        .iter()
        .map(|w| (w.name.as_str(), w.dtype.as_str()))
        .collect();
    assert_eq!(got, want);
    for w in &adapted {
        assert!(matches!(w.bytes, Cow::Borrowed(_)), "{} copied", w.name);
        let elements: usize = w.shape.iter().product();
        let width = match w.dtype.as_str() {
            "BF16" => 2,
            _ => 1,
        };
        assert_eq!(w.bytes.len(), elements * width, "{}", w.name);
    }
    let fc = adapted.iter().find(|w| w.name == "fc.weight").expect("fc");
    // Five target taps of 6144 each.
    assert_eq!(fc.shape.as_slice(), [6144, 5 * 6144]);
}
