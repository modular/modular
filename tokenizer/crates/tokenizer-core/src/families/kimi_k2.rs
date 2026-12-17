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
//! Kimi K2: a 163 840-entry tiktoken vocabulary and the `o200k` pattern with Han
//! given an alternative of its own.

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer,
    families::spec::Lazy,
    reasoning::ReasoningSpec,
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

/// The compiled artifact, embedded once and borrowed by all three Kimi
/// generations: K2.5 and K3 ship this rank file byte for byte and differ only in
/// the names they give a few of its reserved ids.
pub(super) const BLOB: &str = "kimi_k2";

/// Where the tables come from in a checkpoint being served.
pub(super) const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::RankFile("tiktoken.model"),
    added: AddedRecipe::TokenizerConfigWithReserved { count: 256 },
};

/// `tokenization_kimi.py`'s `pat_str`, verbatim.
pub(super) const PATTERN: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}--\p{Han}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}--\p{Han}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}--\p{Han}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}--\p{Han}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The tool-call frame markers are `special: false` in HF, so it keeps them in
/// decoded text under `skip_special_tokens=true` for a tool-call parser to scan
/// for. This vocabulary carries no flags to read that off, so the names say it.
pub(super) const PRESERVE_TOOL_CALL_FRAME: Preserve = Preserve {
    containing: &["tool_call"],
    ..Preserve::NOTHING
};

/// Kimi K2 (`moonshotai/Kimi-K2-Instruct` and its quants).
pub static KIMI_K2: FamilySpec = FamilySpec {
    name: "kimi-k2",
    // Gated on `kimi`: a bare `k2` elsewhere in a name is not this family, and a
    // misnamed checkpoint fails loudly in Universal rather than being framed
    // plausibly and wrongly.
    matches: &[Match {
        name: "kimi-k2",
        all: &["kimi"],
        any: &["k2"],
        ..Match::ANY
    }],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    normalizer: Normalizer::None,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::KIMI,
        pattern: PATTERN,
    },
    engine: EngineSpec::Backtracking,
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[],
    },
    preserved: PRESERVE_TOOL_CALL_FRAME,
    // Framing is code for this family; `tokenizer-models` renders it.
    templates: &[],
    reasoning: ReasoningSpec::NONE,
    publishes_vocabulary: false,
    extra_roles: &[],
    prompt_bos: None,
    chat: None,
    lazy: Lazy::new(),
};

/// The shared Kimi K2 tokenizer.
#[must_use]
pub fn kimi_k2() -> &'static Tokenizer {
    KIMI_K2.load()
}
