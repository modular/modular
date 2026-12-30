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
//! Hy4-preview and Hy4 VL: DeepSeek V3's three-stage pre-tokenizer over Tencent's
//! own byte-level BPE, with 832 added tokens.
//!
//! The vocabulary is not id-topological (four merges have an operand whose id is
//! not below the result's), so it runs on the rank-priority engine over the
//! checkpoint's merge list.

use bpe::applicative::PiecePath;

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer, Vocabulary,
    families::{
        chat::{ChatFlavor, ChatSpec, KwargsTransform, ToolTransform},
        spec::{Lazy, TemplateSpec},
    },
    reasoning::{EffortContract, EffortMap, EffortScale, ReasoningSpec, Toggle, keys},
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

/// `tencent/Hy4-preview`'s `tokenizer.json`, compiled into tables.
const BLOB: &str = "hy4";

/// Where the tables come from in a checkpoint being served.
const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::TokenizerJson(PiecePath::Bytes),
    added: AddedRecipe::TokenizerJson,
};

/// The checkpoint's three `Split` stages, joined as the artifact reader records them.
/// Its JSON spells CR and LF as the characters, not as regex escapes.
const PATTERN: &str = "\\p{N}{1,3}|[一-龥぀-ゟ゠-ヿ]+|[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

/// 120,000 model rows plus 832 added tokens at 120,000-120,831.
pub const HY4_VOCAB_SIZE: u32 = 120_832;

const HIGH: &str = "high";
const NO_THINK: &str = "no_think";

/// The template's own contract: two efforts, `high` by default, and a raise on any
/// other word. MAX Serve maps a request onto it differently, so the Hy4 framing does
/// not resolve through this; it describes the template for the shared checks.
const HY4_REASONING: ReasoningSpec = ReasoningSpec {
    toggle: Toggle::None,
    accepts: &[],
    effort: EffortContract::Scale(EffortScale {
        key: keys::REASONING_EFFORT,
        ladder: &[NO_THINK, HIGH],
        default: HIGH,
        rejects_unknown: true,
        refuses_none: false,
        // For the shared checks only: they reach the floor through `minimal`, the one way
        // to `no_think` for a template with no switch. Served, `minimal` renders `high`
        // (see the Hy4 framing's `max_kwargs`).
        map: EffortMap {
            minimal: NO_THINK,
            low: HIGH,
            medium: HIGH,
            high: HIGH,
            xhigh: HIGH,
        },
    }),
};

/// Hy4-preview's template, with MAX Serve's effort mapping in place of a
/// reasoning contract: the template takes only `high` and `no_think`.
pub static HY4_CHAT: ChatSpec = ChatSpec {
    encoder: "hy4",
    flavors: &[ChatFlavor::only("hy4-preview")],
    kwargs_transform: Some(KwargsTransform::Hy4Effort),
    takes_checkpoint_template: false,
    ..ChatSpec::PLAIN
};

/// Hy4 VL's template, which takes list content as parts, as vLLM's served
/// frontend hands it, and tools as vLLM dumps them.
pub static HY4_VL_CHAT: ChatSpec = ChatSpec {
    encoder: "hy4-vl",
    flavors: &[ChatFlavor::only("hy4-vl")],
    tool_transform: Some(ToolTransform::VllmFunctionDefinition),
    renders_parts: true,
    ..HY4_CHAT
};

/// Hy4-preview, its FP8 checkpoint and minimized fixtures of it, all named `hy4-*`.
pub static HY4: FamilySpec = FamilySpec {
    name: "hy4",
    // The repo component alone, and only with a dash after it: a later `Hy4.1` may
    // ship another template and stays on Universal until it is vendored here.
    matches: &[Match {
        name: "hy4",
        repo_prefix: &["hy4-"],
        ..Match::ANY
    }],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    normalizer: Normalizer::None,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::DEEPSEEK_V3,
        pattern: PATTERN,
    },
    engine: EngineSpec::Applicative(PiecePath::Bytes),
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[],
    },
    // The think, tool-call, argument and grounding markers are `special: false`; HF
    // keeps exactly those.
    preserved: Preserve::NON_SPECIAL,
    templates: &[TemplateSpec {
        label: "hy4-preview",
        sha256: "dc6113d43370db693d0348cb3decb7f2355ed2828006e227a510e1cbe575583c",
        source: None,
        reasoning: Some(HY4_REASONING),
    }],
    reasoning: ReasoningSpec::NONE,
    publishes_vocabulary: true,
    extra_roles: &[],
    prompt_bos: None,
    chat: Some(&HY4_CHAT),
    lazy: Lazy::new(),
};

/// The added tokens where `tencent/Hy4-FP8` differs from Hy4-preview: the image and
/// video markers, and the preview's grounding markers respelled as special
/// placeholders. The rows, merges and every other added token are the preview's.
const VL_SPECIALS: &[(&str, u32)] = &[
    ("<｜hy_image▁start:opensource｜>", 120_118),
    ("<｜hy_image▁end:opensource｜>", 120_119),
    ("<｜hy_image▁pad:opensource｜>", 120_120),
    ("<｜hy_image▁newline:opensource｜>", 120_121),
    ("<｜hy_video▁start:opensource｜>", 120_122),
    ("<｜hy_video▁end:opensource｜>", 120_123),
    ("<｜hy_video▁pad:opensource｜>", 120_124),
    ("<｜hy_place▁holder▁no▁108｜>", 120_126),
    ("<｜hy_place▁holder▁no▁109｜>", 120_127),
    ("<｜hy_place▁holder▁no▁110｜>", 120_128),
    ("<｜hy_place▁holder▁no▁111｜>", 120_129),
    ("<｜hy_place▁holder▁no▁112｜>", 120_130),
    ("<｜hy_place▁holder▁no▁113｜>", 120_131),
    ("<｜hy_place▁holder▁no▁114｜>", 120_132),
    ("<｜hy_place▁holder▁no▁115｜>", 120_133),
    ("<｜hy_place▁holder▁no▁116｜>", 120_134),
    ("<｜hy_place▁holder▁no▁117｜>", 120_135),
    ("<｜hy_place▁holder▁no▁118｜>", 120_136),
    ("<｜hy_place▁holder▁no▁119｜>", 120_137),
    ("<｜hy_place▁holder▁no▁120｜>", 120_138),
    ("<｜hy_place▁holder▁no▁121｜>", 120_139),
];

/// Hy4 VL (`tencent/Hy4-FP8`) and fixtures cut from it, named `hy4vl-*`, and
/// Hy4-flash, which ships the same `tokenizer.json` and template. Its template
/// adds image and video parts and wraps a whole tool result once.
pub static HY4_VL: FamilySpec = FamilySpec {
    name: "hy4-vl",
    // Ahead of `hy4` in the registry, whose `hy4-` prefix also claims these.
    // Hy4-flash-base ships Hy4-base's tokenizer, not this one.
    matches: &[
        Match {
            name: "hy4-vl",
            repo_prefix: &["hy4-fp8", "hy4vl-"],
            ..Match::ANY
        },
        Match {
            name: "hy4-vl",
            repo_prefix: &["hy4-flash"],
            repo_none: &["base"],
            ..Match::ANY
        },
    ],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[VL_SPECIALS],
    },
    templates: &[TemplateSpec {
        label: "hy4-vl",
        sha256: "11b12531403da5726b7e1f6003f479043b05999e6746d39af949cbcdfd715c35",
        source: None,
        reasoning: Some(HY4_REASONING),
    }],
    chat: Some(&HY4_VL_CHAT),
    lazy: Lazy::new(),
    ..HY4
};

/// The shared Hy4 tokenizer. Thread-safe; later calls are O(1).
#[must_use]
pub fn hy4() -> &'static Tokenizer {
    HY4.load()
}

/// Built from the rows the encoder emits, so a grammar mask agrees with it.
#[must_use]
pub fn hy4_vocabulary() -> &'static Vocabulary {
    HY4.vocabulary().expect("hy4 publishes a vocabulary table")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_artifact_is_the_hy4_bpe_on_the_applicative_engine() {
        let tok = hy4();
        let bpe = tok.applicative().expect("hy4 is not id-topological");
        assert_eq!(bpe.piece_path(), PiecePath::Bytes);
        assert_eq!(bpe.num_merges(), 119_744);
        assert_eq!(tok.num_tokens(), 120_000, "model rows");
    }

    #[test]
    fn the_added_tokens_sit_past_the_rows_and_26_survive_a_skip() {
        let tok = hy4();
        let added = HY4.added_tokens();
        assert_eq!(added.len(), 832);
        assert_eq!(
            added.iter().map(|(_, id, _)| *id).collect::<Vec<u32>>(),
            (120_000..HY4_VOCAB_SIZE).collect::<Vec<u32>>()
        );
        // The `special: false` ids of the checkpoint's `added_tokens`.
        let non_special: Vec<u32> = [120_029..=120_036, 120_040..=120_043, 120_126..=120_139]
            .into_iter()
            .flatten()
            .collect();
        let preserved: Vec<u32> = (0..HY4_VOCAB_SIZE)
            .filter(|&id| tok.preserves_special_id(id))
            .collect();
        assert_eq!(preserved, non_special);
        for (content, id) in [
            ("<｜hy_start:opensource｜>", 120_000u32),
            ("<｜hy_middle:opensource｜>", 120_001),
            ("<｜hy_pad:opensource｜>", 120_002),
            ("<think:opensource>", 120_029),
            ("</tool_calls:opensource>", 120_036),
        ] {
            assert_eq!(tok.encode(content, None), vec![id], "{content}");
        }
        assert_eq!(HY4.id_upper_bound(), HY4_VOCAB_SIZE);
        let vocab = hy4_vocabulary();
        assert_eq!(vocab.len(), HY4_VOCAB_SIZE as usize);
        assert_eq!(vocab.special_ids().len(), 832 - non_special.len());
    }

    /// The checkpoint's three `Split` regexes are DeepSeek V3's pattern, bar the
    /// spelling of CR and LF.
    #[test]
    fn the_pattern_is_the_checkpoint_s_and_deepseek_v3_s() {
        let SegmenterSpec::Scheme { pattern, .. } =
            crate::families::deepseek_v3::DEEPSEEK_V3.segmenter
        else {
            unreachable!("deepseek carries a scheme");
        };
        assert_eq!(PATTERN.replace('\r', r"\r").replace('\n', r"\n"), pattern);
        assert_eq!(
            HY4.blob().text(bpe::blob::Section::PretokenizerPattern),
            Some(PATTERN)
        );
    }
}
