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
//! DeepSeek V4.1: the V3 rank table with V4.1's added-token flags and ids.

use crate::{
    Artifact, Decoder, EngineSpec, FamilySpec, Match, Normalizer, Preserve, SegmenterSpec,
    SpecialsSource, SpecialsSpec, Tokenizer,
    families::spec::Lazy,
    reasoning::{EffortContract, ReasoningSpec, Toggle},
    scheme::Scheme,
    tables::{AddedRecipe, Recipe, VocabRecipe},
};

const BLOB: &str = "deepseek_v41";

/// Where the tables come from in a checkpoint being served.
const RECIPE: Recipe = Recipe {
    vocab: VocabRecipe::Ranks,
    added: AddedRecipe::TokenizerJson,
};

pub const REASONING: ReasoningSpec = ReasoningSpec {
    // MAX Serve's `deepseekV41/reasoning_effort.py` ORs `thinking` and
    // `enable_thinking` and never reads `thinking_mode`, which the orchestrator
    // adds whenever a client sets either flag.
    toggle: Toggle::Either {
        key: "thinking",
        default: true,
        ignored: &["thinking_mode"],
    },
    accepts: &["enable_thinking"],
    effort: EffortContract::Verbatim,
};

pub static DEEPSEEK_V41: FamilySpec = FamilySpec {
    name: "deepseek-v4.1",
    matches: &[Match {
        name: "deepseek-v4.1",
        all: &["deepseek"],
        any: &["v4.1", "v4-1", "v41", "v4p1"],
        none: &["distill", "qwen", "qwen2", "qwen3", "llama"],
        // Anchored to the repo's own name so a V3 fine-tune carrying a v4.1
        // release tag (`DeepSeek-V3-ft-v4.1`) keeps V3's framing, while the
        // `any` tokens still keep an accidental `v410` out.
        repo_prefix: &[
            "deepseek-v4.1",
            "deepseek-v4-1",
            "deepseek-v41",
            "deepseek-v4p1",
        ],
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
pub fn deepseek_v41() -> &'static Tokenizer {
    DEEPSEEK_V41.load()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn v41_added_tokens_and_flags_match_the_checkpoint() {
        let tok = deepseek_v41();
        assert_eq!(DEEPSEEK_V41.added_tokens().len(), 1283);
        assert_eq!(DEEPSEEK_V41.id_upper_bound(), 129280);
        assert_eq!(DEEPSEEK_V41.vocabulary().unwrap().len(), 129280);
        for (text, id, preserved) in [
            ("<think>", 128821, true),
            ("</think>", 128822, true),
            ("<｜System｜>", 128799, true),
            ("｜DSML｜", 128825, true),
            ("<｜deepseek_image｜>", 129264, true),
            ("<|place_holder_mm_span_0436|>", 129265, true),
            ("<｜end_of_query｜>", 128846, false),
            ("<|place_holder_mm_span_0442|>", 129279, false),
        ] {
            assert_eq!(tok.encode(text, None), vec![id]);
            assert_eq!(tok.preserves_special_id(id), preserved);
            assert_eq!(tok.decode_with(&[id], false), text);
            assert_eq!(
                tok.decode_with(&[id], true),
                if preserved { text } else { "" }
            );
        }
    }
    #[test]
    fn v41_names_route_without_claiming_v4() {
        for model in [
            "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "org/DeepSeek-V4-1",
            "org/DeepSeek-V41",
            "org/DeepSeek-V4p1",
        ] {
            assert_eq!(
                FamilySpec::detect(model).unwrap().1,
                "deepseek-v4.1",
                "{model}"
            );
        }
        // V4.1 sits before V3 in the registry, so a V3-based fine-tune whose
        // name carries a v4.1 release tag must not inherit V4.1's framing.
        for model in [
            "org/DeepSeek-V3-ft-v4.1",
            "deepseek-ai/DeepSeek-V3.2-Exp-v41",
            "someone/deepseek-v3-2025-v4-1",
        ] {
            assert_eq!(
                FamilySpec::detect(model).unwrap().1,
                "deepseek-v3",
                "{model}"
            );
        }
        // Distills ship another vocabulary; V4 has a family of its own;
        // `v410` is not a delimited `v41` and the repo prefix must not claim it.
        assert!(FamilySpec::detect("deepseek-ai/DeepSeek-V4.1-Distill-Qwen-32B").is_none());
        assert_eq!(
            FamilySpec::detect("deepseek-ai/DeepSeek-V4-Flash")
                .unwrap()
                .1,
            "deepseek-v4"
        );
        assert!(FamilySpec::detect("nvidia/DeepSeek-V410").is_none());
    }
}
