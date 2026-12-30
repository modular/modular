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
//! Llama 3.0 through 3.3: Meta's own tiktoken-family pattern and vocab, shared
//! byte-identically across the four releases.

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer,
    families::spec::{Lazy, TemplateSpec},
    reasoning::ReasoningSpec,
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

/// `meta-llama/Llama-3.1-8B-Instruct`'s own `original/tokenizer.model`, compiled.
const BLOB: &str = "llama3";

/// Where the tables come from in a checkpoint being served.
const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::Ranks,
    added: AddedRecipe::TokenizerJson,
};

/// Meta's own pattern, from `llama-models`' `Tokenizer.pat_str`, byte-identical
/// across 3.0/3.1/3.2/3.3. Caps digit runs at three like `o200k` but keeps one
/// unified letter arm with no case split.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Llama 3.1, 3.2 text-only and 3.3.
pub static LLAMA3: FamilySpec = FamilySpec {
    name: "llama3",
    // Community fine-tunes reuse the Llama-3.1 vocab with their OWN chat
    // template (Hermes-3-Llama-3.1-8B ships ChatML), which a bare substring
    // match would mis-render, so llama must lead the repo component rather than
    // be an ingredient of it. 3.0 has a tool-less template and the Vision
    // variants are multimodal; neither has a vendored template here, so both
    // fall through to Universal.
    matches: &[Match {
        name: "llama3",
        repo_prefix: &["llama-3", "meta-llama-3"],
        repo_any: &["3.1", "3-1", "3.2", "3-2", "3.3", "3-3"],
        repo_none: &["vision", "mllama"],
        ..Match::ANY
    }],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    normalizer: Normalizer::None,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::LLAMA3,
        pattern: PATTERN,
    },
    engine: EngineSpec::Backtracking,
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[],
    },
    // Every added token in the real vocab is `special: true` (verified against
    // the checkpoint's tokenizer.json), so HF/vLLM drops all of them under
    // skip_special_tokens=true.
    preserved: Preserve::NOTHING,
    templates: &[
        TemplateSpec {
            label: "standard",
            sha256: "e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65",
            source: None,
            reasoning: None,
        },
        TemplateSpec {
            label: "lite",
            sha256: "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4",
            source: None,
            reasoning: None,
        },
    ],
    reasoning: ReasoningSpec::NONE,
    publishes_vocabulary: false,
    extra_roles: &[],
    prompt_bos: Some("<|begin_of_text|>"),
    chat: None,
    lazy: Lazy::new(),
};

/// The shared Llama 3 tokenizer (3.0/3.1/3.2/3.3 share one vocab, BPE and
/// pattern).
#[must_use]
pub fn llama3() -> &'static Tokenizer {
    LLAMA3.load()
}
