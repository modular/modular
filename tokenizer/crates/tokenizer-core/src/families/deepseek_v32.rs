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
//! DeepSeek V3.1 onwards, V3.2-Exp included: V3's vocabulary with four
//! placeholder ids given names.

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Normalizer, Preserve, SegmenterSpec, SpecialsSource,
    SpecialsSpec, Tokenizer,
    families::{
        deepseek_r1::THINK_MARKERS,
        deepseek_v3::{BLOB, FIM_AND_TOOL_SPECIALS, NON_SPECIAL_NAMES, PATTERN, RECIPE},
        spec::Lazy,
    },
    reasoning::{EffortContract, ReasoningSpec, Toggle, keys},
    scheme::Scheme,
};

/// What V3.1 renames over V3's table, together with R1's
/// [`THINK_MARKERS`], and the whole of the difference between the two
/// tokenizers: 128796/128797 become the search markers and 128798/128799 the
/// think markers, where V3 leaves reserved placeholders. Everything else --
/// the vocabulary, the merges, the pre-tokenizer and the other 800 special
/// tokens -- is byte-identical, which is why every V3-line spec reads one blob.
const SEARCH_MARKERS: &[(&str, u32)] =
    &[("<｜search▁begin｜>", 128796), ("<｜search▁end｜>", 128797)];

/// DeepSeek V3.1, V3.1-Terminus and V3.2-Exp.
///
/// No dispatch rule of its own: every DeepSeek name reaches
/// [`DEEPSEEK_V3`](super::deepseek_v3::DEEPSEEK_V3), and the framing's flavor
/// decides which of the two tokenizers the request gets, because the same name
/// may name either. V3.2 encodes with this table too, but its thinking mode is
/// not framed, so `reasoning` here is only the V3.1 line's; each flavor
/// reports its own.
pub static DEEPSEEK_V32: FamilySpec = FamilySpec {
    name: "deepseek-v3",
    matches: &[],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    normalizer: Normalizer::None,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::DEEPSEEK_V3,
        pattern: PATTERN,
    },
    engine: EngineSpec::Backtracking,
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        // V3's own additions, then the renames on top: layered rather than
        // respelled, so a marker added to the V3 line reaches both flavors.
        overrides: &[FIM_AND_TOOL_SPECIALS, SEARCH_MARKERS, THINK_MARKERS],
    },
    preserved: Preserve {
        named: NON_SPECIAL_NAMES,
        ..Preserve::NOTHING
    },
    templates: &[],
    // The three templates read `{% if not thinking %}`: false closes the
    // generation prompt with `</think>`, anything truthy opens it with
    // `<think>`. An absent key is set to false first, and the test is Jinja's
    // truthiness, so a null is off and the string "false" is on. None of them
    // reads `enable_thinking`, so that spelling is not accepted here either.
    reasoning: ReasoningSpec {
        toggle: Toggle::Truthy {
            key: keys::THINKING,
            default: false,
        },
        accepts: &[],
        effort: EffortContract::None,
    },
    publishes_vocabulary: false,
    extra_roles: &[],
    prompt_bos: None,
    chat: None,
    lazy: Lazy::new(),
};

/// The DeepSeek V3.1+ tokenizer.
#[must_use]
pub fn deepseek_32() -> &'static Tokenizer {
    DEEPSEEK_V32.load()
}
