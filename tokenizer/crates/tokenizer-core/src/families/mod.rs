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
//! One module per family, one [`FamilySpec`] const each, one [`FAMILIES`] list.
//!
//! A family is five named choices -- normalizer, segmenter, engine, decoder,
//! specials -- plus its selecting names and chat templates, so these modules hold
//! data and no machinery. [`spec`] holds the machinery.
//!
//! Adding one: drop the vendored vocabulary in `data/` and add it to
//! `tokenizer-testdata`'s `compile_test_tables`, write `families/<name>.rs`
//! with the const and its [`Recipe`](crate::tables::Recipe), add it to
//! [`FAMILIES`] and the model to `testdata/models.json`. `cargo test` verifies
//! it against the compiled tables.

pub mod chat;
pub mod checkpoints;
pub mod deepseek_r1;
pub mod deepseek_v3;
pub mod deepseek_v32;
pub mod deepseek_v4;
pub mod deepseek_v41;
pub mod descriptor;
pub mod gemma4;
pub mod glm5;
pub mod hy4;
pub mod kimi_k2;
pub mod kimi_k25;
pub mod kimi_k3;
pub mod llama3;
pub mod mimo_v2;
pub mod mistral_large4;
pub mod muse_spark;
pub mod nemotron_35_lightning;
pub mod qwen35;
pub mod spec;

pub use spec::{
    Artifact, DecodeStep, Decoder, EngineSpec, FamilySpec, Lazy, Match, Preserve, SegmenterSpec,
    SpecError, SpecialsSource, SpecialsSpec, TABLES_DIR_ENV, TEMPLATES_DIR_ENV, TemplateSpec,
    contains_token,
};

use crate::families::{
    deepseek_r1::DEEPSEEK_R1,
    deepseek_v3::DEEPSEEK_V3,
    deepseek_v32::DEEPSEEK_V32,
    gemma4::GEMMA4,
    glm5::GLM5,
    hy4::{HY4, HY4_VL},
    kimi_k2::KIMI_K2,
    kimi_k3::KIMI_K3,
    kimi_k25::KIMI_K25,
    llama3::LLAMA3,
    mimo_v2::MIMO_V2,
    mistral_large4::MISTRAL_LARGE4,
    muse_spark::MUSE_SPARK,
    nemotron_35_lightning::NEMOTRON_35_LIGHTNING,
    qwen35::QWEN35,
};

/// Every family this crate ships. The one list: dispatch, the differentials and
/// the benches all read it, so nothing downstream keeps a list of its own.
///
/// Order is dispatch precedence, which the Kimi generations rely on: `k2.5` reaches
/// K2.5 rather than the `k2` inside it because K2.5 is listed first.
pub static FAMILIES: &[&FamilySpec] = &[
    &KIMI_K3,
    &KIMI_K25,
    &KIMI_K2,
    &deepseek_v41::DEEPSEEK_V41,
    &deepseek_v4::DEEPSEEK_V4,
    &DEEPSEEK_V3,
    &DEEPSEEK_V32,
    &DEEPSEEK_R1,
    &QWEN35,
    &GEMMA4,
    &LLAMA3,
    &MIMO_V2,
    &NEMOTRON_35_LIGHTNING,
    &MISTRAL_LARGE4,
    &GLM5,
    &HY4_VL,
    &HY4,
    &MUSE_SPARK,
];

/// The extra message roles the model's registered family renders; empty for
/// a family that declares none or a model no family matches.
#[must_use]
pub fn extra_roles(model: &str) -> &'static [&'static str] {
    FamilySpec::detect(model).map_or(&[], |(spec, _)| spec.extra_roles)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each built-in template's vendored copy, test data in
    /// [`TEMPLATES_DIR_ENV`]'s directory, is the checkpoint template its
    /// `sha256` names, and every vendored copy is some template's.
    #[test]
    fn every_built_in_template_hash_names_a_vendored_template() {
        let mut vendored = 0;
        for family in FAMILIES {
            for template in family.templates {
                assert_eq!(
                    template.source, None,
                    "{} carries {}",
                    family.name, template.label
                );
                let text = template.in_templates_dir().unwrap_or_else(|| {
                    panic!(
                        "no template in {TEMPLATES_DIR_ENV} hashes to {}'s {} ({})",
                        family.name, template.label, template.sha256
                    )
                });
                assert!(template.matches(text));
                vendored += 1;
            }
        }
        let dirs = std::env::var_os(TEMPLATES_DIR_ENV).expect("the tests set it");
        let files = std::env::split_paths(&dirs)
            .flat_map(|dir| std::fs::read_dir(dir).expect("a templates directory"))
            .filter(|entry| {
                entry
                    .as_ref()
                    .is_ok_and(|entry| entry.path().extension().is_some_and(|ext| ext == "jinja"))
            })
            .count();
        assert_eq!(files, vendored, "a vendored template no family names");
    }

    #[test]
    fn families_declare_their_extra_roles() {
        for family in FAMILIES {
            let expected: &[&str] = if family.name == deepseek_v41::DEEPSEEK_V41.name
                || family.name == deepseek_v4::DEEPSEEK_V4.name
            {
                &["latest_reminder"]
            } else {
                &[]
            };
            // V4's rule claims Flash checkpoints only, not the bare family name.
            let model = if family.name == deepseek_v4::DEEPSEEK_V4.name {
                "deepseek-ai/DeepSeek-V4-Flash-0731"
            } else {
                family.name
            };
            assert_eq!(extra_roles(model), expected, "{}", family.name);
        }
        assert!(extra_roles("universal").is_empty());
    }

    #[test]
    fn every_family_spec_matches_its_artifact() {
        for family in FAMILIES {
            family.verify().unwrap_or_else(|e| panic!("{e}"));
        }
    }

    /// Llama 3's scheme is Qwen's shape without `\p{M}` in the letter arm, so the
    /// two split most English alike and diverge only on a combining mark or a
    /// two-digit number -- the near miss a golden would never catch.
    #[test]
    fn a_mis_declared_scheme_names_the_field_and_the_arm() {
        let SegmenterSpec::Scheme { pattern, .. } = QWEN35.segmenter else {
            unreachable!("qwen carries a scheme");
        };
        let wrong = FamilySpec {
            name: "qwen3.5",
            matches: &[],
            artifact: Artifact {
                name: QWEN35.artifact.name,
                recipe: QWEN35.artifact.recipe,
            },
            normalizer: QWEN35.normalizer,
            segmenter: SegmenterSpec::Scheme {
                scheme: crate::scheme::Scheme::LLAMA3,
                pattern,
            },
            engine: QWEN35.engine,
            decoder: QWEN35.decoder,
            specials: QWEN35.specials,
            preserved: QWEN35.preserved,
            templates: &[],
            reasoning: QWEN35.reasoning,
            publishes_vocabulary: false,
            extra_roles: &[],
            prompt_bos: None,
            chat: None,
            lazy: Lazy::new(),
        };
        let error = (wrong.verify_blob(QWEN35.blob())).expect_err("the scheme is not qwen's");
        assert_eq!(error.field, "segmenter");
        assert!(
            error.detail.contains("arm 1"),
            "the message must localize the difference: {error}"
        );
    }

    /// `encode_prompt` panics on a `prompt_bos` that is not a special, so
    /// verification must refuse one before a request can reach it.
    #[test]
    fn a_prompt_bos_that_is_not_a_special_names_the_field() {
        let wrong = FamilySpec {
            name: "qwen3.5",
            matches: &[],
            artifact: Artifact {
                name: QWEN35.artifact.name,
                recipe: QWEN35.artifact.recipe,
            },
            normalizer: QWEN35.normalizer,
            segmenter: QWEN35.segmenter,
            engine: QWEN35.engine,
            decoder: QWEN35.decoder,
            specials: QWEN35.specials,
            preserved: QWEN35.preserved,
            templates: &[],
            reasoning: QWEN35.reasoning,
            publishes_vocabulary: false,
            extra_roles: &[],
            prompt_bos: Some("<|not-a-special|>"),
            chat: None,
            lazy: Lazy::new(),
        };
        let error = (wrong.verify_blob(QWEN35.blob())).expect_err("no such special");
        assert_eq!(error.field, "prompt_bos");
        assert!(error.detail.contains("<|not-a-special|>"), "{error}");
    }

    /// `k2.5`, `k2.6` and `k2.7` all contain `k2`, and `hy4-fp8` and `hy4-flash` start
    /// with `hy4-`, so two rules match each and the list order decides. Every other name
    /// is claimed by exactly one rule, pinned here because a second claimant would make
    /// that family's identity positional.
    #[test]
    fn the_registry_order_resolves_the_overlapping_rules() {
        for (model, family, claimants) in [
            ("moonshotai/Kimi-K2-Instruct", "kimi-k2", 1),
            ("moonshotai/Kimi-K2.5", "kimi-k2.5", 2),
            ("moonshotai/Kimi-K2.6", "kimi-k2.6", 2),
            ("moonshotai/Kimi-K2.7-Code", "kimi-k2.7", 2),
            ("moonshotai/Kimi-K3", "kimi-k3", 1),
            ("deepseek-ai/DeepSeek-V3.2-Exp", "deepseek-v3", 1),
            ("deepseek-ai/DeepSeek-V4-Flash-0731", "deepseek-v4", 1),
            ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseek-v4.1", 1),
            ("Qwen/Qwen3.8-27B", "qwen3.5", 1),
            ("google/gemma-4-27b-it", "gemma4", 1),
            ("meta-llama/Llama-3.1-8B-Instruct", "llama3", 1),
            ("ProCreations/MiMo-V2.6-Flash-RL-NVFP4", "mimo-v2", 1),
            ("RadixArk/GLM-5.3-NVFP4", "glm5", 1),
            ("tencent/Hy4-preview", "hy4", 1),
            ("tencent/Hy4-preview-FP8", "hy4", 1),
            ("tencent/Hy4-FP8", "hy4-vl", 2),
            ("tencent/Hy4-flash", "hy4-vl", 2),
            ("tencent/Hy4-flash-base", "hy4", 1),
            ("/data/hy4vl-18L-256E-fp8", "hy4-vl", 1),
        ] {
            assert_eq!(
                FamilySpec::detect(model).map(|(_, name)| name),
                Some(family),
                "{model}"
            );
            let lower = model.to_lowercase();
            let repo = lower.rsplit('/').next().unwrap_or(lower.as_str());
            let hits = FAMILIES
                .iter()
                .flat_map(|f| f.matches)
                .filter(|m| m.matches(&lower, repo))
                .count();
            assert_eq!(hits, claimants, "{model}");
        }
        // A bare `kimi` with no version token has no family.
        assert!(FamilySpec::detect("kimi-foundation").is_none());
    }
}
