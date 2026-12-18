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
//! Kimi K2.5: K2's vocabulary with six reserved ids given names.

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer,
    families::{
        kimi_k2::{BLOB, PATTERN, PRESERVE_TOOL_CALL_FRAME, RECIPE},
        spec::Lazy,
    },
    reasoning::{ReasoningSpec, keys},
    scheme::Scheme,
};

/// Present in `moonshotai/Kimi-K2.5` but not in `Kimi-K2-Instruct`. The two
/// share one vocabulary and one BPE (verified against both HF tokenizers); K2.5
/// only adds these six, over ids K2 spells as reserved.
const EXTRA_SPECIALS: &[(&str, u32)] = &[
    ("<|media_begin|>", 163602),
    ("<|media_content|>", 163603),
    ("<|media_end|>", 163604),
    ("<|media_pad|>", 163605),
    ("<think>", 163606),
    ("</think>", 163607),
];

/// Kimi K2.5, and K2.6 and K2.7-Code, which ship the same vocabulary under
/// different chat templates.
///
/// Listed ahead of [`KIMI_K2`](super::kimi_k2::KIMI_K2) so `kimi-k2.5` reaches
/// it rather than matching on the `k2` inside it.
pub static KIMI_K25: FamilySpec = FamilySpec {
    name: "kimi-k2.5",
    matches: &[
        // K2.7-Code has its own framing and so its own id, ahead of the K2.5
        // spellings, which `k2.7` also matches.
        Match {
            name: "kimi-k2.7",
            all: &["kimi"],
            any: &["k2.7", "k2-7", "k27"],
            ..Match::ANY
        },
        // K2.6 ships K2.5's tokenizer (DISTINF-150) and K2.5's template plus
        // `preserve_thinking`, so it shares the framing under its own id.
        Match {
            name: "kimi-k2.6",
            all: &["kimi"],
            any: &["k2.6", "k2-6", "k26"],
            ..Match::ANY
        },
        Match {
            name: "kimi-k2.5",
            all: &["kimi"],
            any: &["k2.5", "k2-5", "k25"],
            ..Match::ANY
        },
    ],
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
        overrides: &[EXTRA_SPECIALS],
    },
    // Every special this family layers on survives a skip-specials decode, on
    // top of K2's tool-call frame.
    preserved: Preserve {
        ids: &[163602, 163603, 163604, 163605, 163606, 163607],
        ..PRESERVE_TOOL_CALL_FRAME
    },
    templates: &[],
    // The reference reads `thinking is defined and thinking is false`, and
    // Jinja's `is false` holds for the boolean alone: a string, a number or a
    // null leaves thinking on, as absence does. It never reads
    // `enable_thinking`, so that spelling is not accepted here either.
    reasoning: ReasoningSpec::flag(keys::THINKING, true),
    publishes_vocabulary: false,
    extra_roles: &[],
    prompt_bos: None,
    chat: None,
    lazy: Lazy::new(),
};

/// The Kimi K2.5 tokenizer: K2's vocabulary and BPE plus the six extra special
/// tokens (`<|media_*|>`, `<think>`, `</think>`) K2.5 adds. Use it for K2.5
/// rather than [`kimi_k2`](super::kimi_k2::kimi_k2), whose table byte-splits
/// those strings.
#[must_use]
pub fn kimi_k25() -> &'static Tokenizer {
    KIMI_K25.load()
}
