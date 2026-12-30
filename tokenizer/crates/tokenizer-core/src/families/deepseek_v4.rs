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
//! DeepSeek V4 (Flash-0731): the V3 rank table with V4's added-token flags and ids.
//!
//! The ranks, merges, pre-tokenizer and decoder equal V4.1's; nine added tokens
//! differ, seven of them `special: false`, which [`SpecialsSpec::overrides`]
//! cannot express, so the family compiles its own table.

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer,
    families::spec::Lazy,
    reasoning::ReasoningSpec,
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

const BLOB: &str = "deepseek_v4";

/// Where the tables come from in a checkpoint being served.
const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::Ranks,
    added: AddedRecipe::TokenizerJson,
};

/// MAX Serve's `deepseekV4_modulev3/tokenizer.py` resolves the switch as V4.1's
/// does and hands the encoder an effort word, so the contract is V4.1's.
pub const REASONING: ReasoningSpec = super::deepseek_v41::REASONING;

pub static DEEPSEEK_V4: FamilySpec = FamilySpec {
    name: "deepseek-v4",
    matches: &[Match {
        name: "deepseek-v4",
        all: &["deepseek"],
        any: &["v4"],
        none: &["v4.1", "v4-1", "v41", "v4p1", "distill", "qwen", "llama"],
        // Flash only: Pro has not been checked against this table.
        repo_prefix: &["deepseek-v4-flash"],
        ..Match::ANY
    }],
    artifact: Artifact {
        name: BLOB,
        recipe: RECIPE,
    },
    normalizer: Normalizer::None,
    segmenter: SegmenterSpec::Scheme {
        scheme: Scheme::DEEPSEEK_V3,
        pattern: super::deepseek_v3::PATTERN,
    },
    engine: EngineSpec::Backtracking,
    decoder: Decoder::RAW,
    specials: SpecialsSpec {
        source: SpecialsSource::All,
        overrides: &[],
    },
    preserved: Preserve::NON_SPECIAL,
    templates: &[],
    reasoning: REASONING,
    publishes_vocabulary: true,
    extra_roles: &["latest_reminder"],
    prompt_bos: None,
    chat: None,
    lazy: Lazy::new(),
};

#[must_use]
pub fn deepseek_v4() -> &'static Tokenizer {
    DEEPSEEK_V4.load()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::deepseek_v41::{DEEPSEEK_V41, deepseek_v41};

    #[test]
    fn v4_added_tokens_and_flags_match_the_checkpoint() {
        let tok = deepseek_v4();
        assert_eq!(DEEPSEEK_V4.added_tokens().len(), 1283);
        assert_eq!(DEEPSEEK_V4.id_upper_bound(), 129280);
        assert_eq!(DEEPSEEK_V4.vocabulary().unwrap().len(), 129280);
        for (text, id, preserved) in [
            ("<｜begin▁of▁sentence｜>", 0, false),
            ("<｜end▁of▁sentence｜>", 1, false),
            ("<｜User｜>", 128803, true),
            ("<｜Assistant｜>", 128804, true),
            ("<think>", 128821, true),
            ("</think>", 128822, true),
            ("｜DSML｜", 128825, true),
            ("<｜latest_reminder｜>", 128828, true),
            ("<｜place▁holder▁no▁799｜>", 128799, false),
            ("<｜image2｜>", 129264, true),
            ("<｜/table>｜", 129265, true),
            ("<｜table｜>", 129266, true),
            ("<｜/td｜>", 129267, true),
            ("<｜td｜>", 129268, true),
            ("<｜/tr｜>", 129269, true),
            ("<｜tr｜>", 129270, true),
            ("<｜image｜>", 129279, false),
        ] {
            assert_eq!(tok.encode(text, None), vec![id], "{text}");
            assert_eq!(tok.preserves_special_id(id), preserved, "{text}");
            assert_eq!(tok.decode_with(&[id], false), text);
            assert_eq!(
                tok.decode_with(&[id], true),
                if preserved { text } else { "" }
            );
        }
    }

    /// The nine ids V4.1 respells, and the V4.1 spellings V4 encodes as text.
    #[test]
    fn v4_differs_from_v41_at_exactly_nine_ids() {
        let (v4, v41) = (DEEPSEEK_V4.added_tokens(), DEEPSEEK_V41.added_tokens());
        assert_eq!(v4.len(), v41.len());
        let differing: Vec<u32> = v4
            .iter()
            .zip(&v41)
            .filter(|(a, b)| a != b)
            .map(|(a, _)| a.1)
            .collect();
        assert_eq!(
            differing,
            [
                128799, 129264, 129265, 129266, 129267, 129268, 129269, 129270, 129279
            ]
        );
        for text in ["<｜System｜>", "<｜deepseek_image｜>"] {
            let ids = deepseek_v4().encode(text, None);
            assert!(ids.len() > 1, "{text} is text under V4: {ids:?}");
            assert_eq!(deepseek_v4().decode_with(&ids, false), text);
        }
        let plain = "Hello, 世界! 12345 \n\n  tabs\t";
        assert_eq!(
            deepseek_v4().encode(plain, None),
            deepseek_v41().encode(plain, None)
        );
    }

    #[test]
    fn v4_flash_names_route_here_and_nothing_else_does() {
        for model in [
            "deepseek-ai/DeepSeek-V4-Flash-0731",
            "deepseek-ai/DeepSeek-V4-Flash",
            "/home/ubuntu/hf/DeepSeek-V4-Flash-0731",
        ] {
            assert_eq!(
                FamilySpec::detect(model).unwrap().1,
                "deepseek-v4",
                "{model}"
            );
        }
        for (model, family) in [
            ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseek-v4.1"),
            ("nvidia/DeepSeek-V4.1-Flash-NVFP4", "deepseek-v4.1"),
            ("org/DeepSeek-V4-1-Flash", "deepseek-v4.1"),
            ("deepseek-ai/DeepSeek-V3.1", "deepseek-v3"),
            ("org/DeepSeek-V3-ft-v4", "deepseek-v3"),
        ] {
            assert_eq!(FamilySpec::detect(model).unwrap().1, family, "{model}");
        }
        for model in [
            "deepseek-ai/DeepSeek-V4-Pro",
            "org/DeepSeek-V4-Flash-Distill-Qwen-7B",
            "org/my-model-v4-flash",
            "deepseek-ai/DeepSeek-V40-Flash",
        ] {
            assert!(FamilySpec::detect(model).is_none(), "{model}");
        }
    }
}
