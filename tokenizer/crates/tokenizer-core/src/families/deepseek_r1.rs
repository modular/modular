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
//! DeepSeek R1 and R1-0528: V3's vocabulary with the think markers named and
//! the search ids still reserved.

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Normalizer, Preserve, SegmenterSpec, SpecialsSource,
    SpecialsSpec, Tokenizer,
    families::{
        deepseek_v3::{BLOB, FIM_AND_TOOL_SPECIALS, NON_SPECIAL_NAMES, PATTERN, RECIPE},
        spec::Lazy,
    },
    reasoning::ReasoningSpec,
    scheme::Scheme,
};

/// The two placeholders R1 names, and the half of V3.1's renames it shares:
/// R1 leaves 128796/128797 reserved where V3.1 names the search markers.
pub(super) const THINK_MARKERS: &[(&str, u32)] = &[("<think>", 128798), ("</think>", 128799)];

/// DeepSeek R1, R1-Zero and R1-0528, NVIDIA's quantized copies included.
///
/// No dispatch rule of its own, like
/// [`DEEPSEEK_V32`](super::deepseek_v32::DEEPSEEK_V32): the framing's flavor
/// picks this table. No R1 template reads a reasoning kwarg.
pub static DEEPSEEK_R1: FamilySpec = FamilySpec {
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
        overrides: &[FIM_AND_TOOL_SPECIALS, THINK_MARKERS],
    },
    preserved: Preserve {
        named: NON_SPECIAL_NAMES,
        ..Preserve::NOTHING
    },
    templates: &[],
    reasoning: ReasoningSpec::NONE,
    publishes_vocabulary: false,
    extra_roles: &[],
    prompt_bos: None,
    chat: None,
    lazy: Lazy::new(),
};

/// The DeepSeek R1 tokenizer.
#[must_use]
pub fn deepseek_r1() -> &'static Tokenizer {
    DEEPSEEK_R1.load()
}
