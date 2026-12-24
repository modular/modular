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
//! Reasoning contracts for checkpoints rendered from their own chat template.
//!
//! A family with a tokenizer in this crate declares its contract beside its
//! vocabulary. A checkpoint the Universal path renders has no such home, and
//! one model name can cover templates that disagree: GLM-5.1 has a switch and
//! no effort, GLM-5.2 adds two rungs of effort, GLM-5.3 drops the switch. So a
//! name only narrows the choice to a few candidate shapes, and the tokenizer
//! takes the first one the loaded template verifies against, or none at all.
//!
//! Ladders are declared rather than probed for, because rendering cannot say
//! which words a template means: gpt-oss pastes any word into its prompt, and
//! GLM's catch-all branch is itself a rung.
//!
//! A candidate can also default a kwarg the request leaves unset, where the
//! template's own default suits another use than a chat endpoint.

use std::{collections::BTreeMap, sync::OnceLock};

use super::{
    mistral_large4::{MISTRAL_LARGE4_MATCH, MISTRAL_REASONING},
    spec::Match,
};
use crate::reasoning::{EffortContract, EffortMap, EffortScale, ReasoningSpec, Toggle, keys};

/// One declared contract a checkpoint's template may implement.
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    /// The template this shape was read from, for diagnostics.
    pub label: &'static str,
    /// What that template understands about reasoning.
    pub reasoning: ReasoningSpec,
    /// Kwargs a chat endpoint sets when a request leaves them unset, where the
    /// template's own default is meant for another use.
    pub defaults: &'static [KwargDefault],
}

/// A boolean kwarg's value when the request does not set the kwarg at all.
///
/// Applied only once the loaded template verifies `effect`, since a
/// checkpoint rule matches by name and a template can drift under it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KwargDefault {
    pub key: &'static str,
    pub value: bool,
    pub effect: DefaultEffect,
}

/// What setting a [`KwargDefault`] must do to the rendered prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefaultEffect {
    /// An assistant turn before the latest user turn keeps its reasoning.
    KeepsEarlierReasoning,
}

/// The candidate shapes for every checkpoint one name rule covers.
pub struct CheckpointContracts {
    pub name: &'static str,
    pub matches: &'static [Match],
    /// Tried in order, though order should never decide: each shape fails
    /// against every other listed template, and the sweeps check that.
    pub candidates: &'static [Candidate],
}

const GLM_HIGH: &str = "high";
const GLM_MAX: &str = "max";
const GLM_LOW: &str = "low";

/// GLM reads `enable_thinking is defined and not enable_thinking` for off, so a
/// string such as `"false"` is Jinja-truthy and leaves thinking on.
const GLM_SWITCH: Toggle = Toggle::Truthy {
    key: keys::ENABLE_THINKING,
    default: true,
};

/// Every GLM template drops earlier turns' reasoning when `clear_thinking` is
/// true. 5.1's and 5.2's do so when it is unset, too, while 5.3's keeps it.
/// Every GLM checkpoint keeps it by default, as Z.ai's Coding Plan endpoint
/// does and its thinking-mode guide recommends for coding and agents; a
/// request that wants it dropped sends `true`.
const GLM_KEEP_THINKING: &[KwargDefault] = &[KwargDefault {
    key: "clear_thinking",
    value: false,
    effect: DefaultEffect::KeepsEarlierReasoning,
}];

/// Shared with the `glm5` fast path, which renders the same template.
pub const GLM_5_3: Candidate = Candidate {
    label: "glm-5.3",
    defaults: GLM_KEEP_THINKING,
    reasoning: ReasoningSpec {
        toggle: Toggle::None,
        // The template has no off switch, but the generic flags still say "do
        // not reason", which `resolve` serves at the floor rung as MAX does.
        accepts: &[keys::ENABLE_THINKING, keys::THINKING],
        effort: EffortContract::Scale(EffortScale {
            key: keys::REASONING_EFFORT,
            ladder: &[GLM_LOW, GLM_HIGH, GLM_MAX],
            default: GLM_MAX,
            rejects_unknown: false,
            refuses_none: false,
            map: EffortMap {
                minimal: GLM_LOW,
                low: GLM_LOW,
                medium: GLM_HIGH,
                high: GLM_HIGH,
                xhigh: GLM_MAX,
            },
        }),
    },
};

/// Every GLM ladder falls back to `max` for a word it does not name, so `max`
/// is the default and an unknown word renders rather than failing.
pub static GLM: CheckpointContracts = CheckpointContracts {
    name: "glm",
    matches: &[Match {
        name: "glm",
        all: &["glm"],
        ..Match::ANY
    }],
    candidates: &[
        Candidate {
            label: "glm-5.2",
            defaults: GLM_KEEP_THINKING,
            reasoning: ReasoningSpec {
                toggle: GLM_SWITCH,
                accepts: &[],
                effort: EffortContract::Scale(EffortScale {
                    key: keys::REASONING_EFFORT,
                    ladder: &[GLM_HIGH, GLM_MAX],
                    default: GLM_MAX,
                    rejects_unknown: false,
                    refuses_none: false,
                    map: EffortMap {
                        minimal: GLM_HIGH,
                        low: GLM_HIGH,
                        medium: GLM_HIGH,
                        high: GLM_HIGH,
                        xhigh: GLM_MAX,
                    },
                }),
            },
        },
        GLM_5_3,
        Candidate {
            label: "glm-5.1",
            defaults: GLM_KEEP_THINKING,
            reasoning: ReasoningSpec {
                toggle: GLM_SWITCH,
                accepts: &[],
                effort: EffortContract::None,
            },
        },
    ],
};

const GPT_OSS_LOW: &str = "low";
const GPT_OSS_MEDIUM: &str = "medium";
const GPT_OSS_HIGH: &str = "high";

/// gpt-oss renders `Reasoning: <word>` with whatever word it is given, so only
/// the three its model was trained on are declared.
pub static GPT_OSS: CheckpointContracts = CheckpointContracts {
    name: "gpt-oss",
    matches: &[Match {
        name: "gpt-oss",
        any: &["gpt-oss"],
        ..Match::ANY
    }],
    candidates: &[Candidate {
        label: "gpt-oss",
        defaults: &[],
        reasoning: ReasoningSpec {
            toggle: Toggle::None,
            accepts: &[],
            effort: EffortContract::Scale(EffortScale {
                key: keys::REASONING_EFFORT,
                ladder: &[GPT_OSS_LOW, GPT_OSS_MEDIUM, GPT_OSS_HIGH],
                default: GPT_OSS_MEDIUM,
                rejects_unknown: false,
                refuses_none: true,
                map: EffortMap {
                    minimal: GPT_OSS_LOW,
                    low: GPT_OSS_LOW,
                    medium: GPT_OSS_MEDIUM,
                    high: GPT_OSS_HIGH,
                    xhigh: GPT_OSS_HIGH,
                },
            }),
        },
    }],
};

/// Mistral Large 4 reads only `reasoning_effort`, on the ladder its template
/// validates: low, medium or high, defaulting to high, with every other word
/// refused. There is no thinking switch to find by rendering, so Universal
/// needs the declaration to translate a client ladder onto it.
pub static MISTRAL: CheckpointContracts = CheckpointContracts {
    name: "mistral-large4",
    matches: &[MISTRAL_LARGE4_MATCH],
    candidates: &[Candidate {
        label: "mistral-large4",
        defaults: &[],
        reasoning: MISTRAL_REASONING,
    }],
};

/// Every checkpoint rule, checked in order.
pub static CHECKPOINTS: &[&CheckpointContracts] = &[&GLM, &GPT_OSS, &MISTRAL];

/// The candidate contracts for `model`, or none when no rule covers it: a
/// rule here, else the checkpoint candidates of a registered family the name
/// selects.
#[must_use]
pub fn candidates_for(model: &str) -> &'static [Candidate] {
    let lower = model.to_lowercase();
    let repo = lower.rsplit('/').next().unwrap_or(lower.as_str());
    CHECKPOINTS
        .iter()
        .find(|rule| rule.matches.iter().any(|m| m.matches(&lower, repo)))
        .map(|rule| rule.candidates)
        .or_else(|| {
            super::descriptor::registered()
                .into_iter()
                .filter(|spec| spec.matches.iter().any(|m| m.matches(&lower, repo)))
                .find_map(|spec| spec.chat.map(|chat| chat.checkpoint_candidates))
        })
        .unwrap_or(&[])
}

/// The repo a checkpoint's tokenizer artifacts live in, which is the model's
/// own except where a release ships weights alone and its metadata is a
/// sibling repo's. The NVFP4 release of Mistral Large 4 carries `params.json`
/// and safetensors only; its `tokenizer.json`, `tokenizer_config.json` and
/// `chat_template.jinja` are the base repo's, byte-identical, so Universal
/// resolves them from there. The alias names the whole repo id, not the repo
/// name alone: a requant of the same model in another org ships its own files
/// and is read from its own repo, as every other checkpoint is.
pub static ALIASED_REPOS: &[(Match, &str)] = &[(
    Match {
        name: "mistral-large4-nvfp4",
        all: &["mistralai/mistral-large-4-1t-a52b-nvfp4"],
        ..Match::ANY
    },
    "mistralai/Mistral-Large-4-1T-A52B",
)];

/// The repo `model` loads its tokenizer artifacts from.
#[must_use]
pub fn artifact_repo(model: &str) -> &str {
    let lower = model.to_lowercase();
    let repo = lower.rsplit('/').next().unwrap_or(lower.as_str());
    ALIASED_REPOS
        .iter()
        .find(|(m, _)| m.matches(&lower, repo))
        .map_or(model, |(_, base)| *base)
}

/// The revisions a family pins its tokenizer artifacts to, keyed by the repo the
/// pin belongs to: [`artifact_repo`] is applied first, so a commit is only ever
/// looked up in the repo that carries it. A third-party requant or fine-tune of
/// the same model keeps its own repo and its own `main`, which is exactly the
/// checkpoint whose own tokenizer files you want.
///
/// A pin says the repo's tip is not the reference. Either the repo ships no
/// tokenizer files and inherits a sibling's, or the family's native path
/// compiles a snapshot of the checkpoint's `tokenizer.json` and cannot follow
/// the tip — reference, fallback and compiled data then all have to name the
/// commit that snapshot was cut from. `tokenizer/docs/benchmarks-and-verification.md`
/// covers each case and how a pin is retired.
///
/// A data file rather than a table in this module, so a reader outside Rust
/// (the MAX-side test that holds the two engines' revisions together) reads the
/// same bytes instead of parsing this file's formatting.
static PINNED_REVISIONS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/data/pinned_revisions.json"
));

/// `PINNED_REVISIONS` parsed once: repo id, lowercased, to revision.
fn pinned_revisions() -> &'static BTreeMap<String, String> {
    static PINS: OnceLock<BTreeMap<String, String>> = OnceLock::new();
    PINS.get_or_init(|| {
        let parsed: BTreeMap<String, String> =
            serde_json::from_str(PINNED_REVISIONS).expect("the pinned revisions are a JSON object");
        parsed
            .into_iter()
            .map(|(repo, revision)| (repo.to_lowercase(), revision))
            .collect()
    })
}

/// The revision `model` loads its tokenizer artifacts at: the pin of the repo it
/// resolves to, or `main` where that repo tracks the tip.
#[must_use]
pub fn artifact_revision(model: &str) -> Option<&'static str> {
    let repo = artifact_repo(model).to_lowercase();
    pinned_revisions().get(&repo).map(String::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn served_names_reach_their_candidates() {
        for model in [
            "zai-org/GLM-5.1-FP8",
            "nvidia/GLM-5.2-NVFP4",
            "zai-org/GLM-5.3",
            "nvidia/GLM-5.3-NVFP4",
            "RadixArk/GLM-5.3-NVFP4",
        ] {
            assert_eq!(candidates_for(model).len(), GLM.candidates.len(), "{model}");
        }
        assert_eq!(candidates_for("openai/gpt-oss-120b")[0].label, "gpt-oss");
        assert!(candidates_for("meta-llama/Llama-3.1-8B-Instruct").is_empty());
    }

    #[test]
    fn pinned_revisions_follow_their_repos() {
        for model in [
            "mistralai/Mistral-Large-4-1T-A52B",
            "mistralai/Mistral-Large-4-1T-A52B-NVFP4",
        ] {
            assert_eq!(
                artifact_revision(model),
                Some("f12dabdc0c1e99e7f7924461a6f308859b05af4d"),
                "{model}"
            );
        }
        assert_eq!(artifact_revision("zai-org/GLM-5.3"), None);
        // Gemma 4 E2B compiles a snapshot of its checkpoint's `tokenizer.json`,
        // so its pin is the commit that snapshot came from, not its tip.
        assert_eq!(
            artifact_revision("google/gemma-4-E2B-it"),
            Some("3e22461f65e89153144f8adb70e3b8c2cc9845a7")
        );
        // Muse Spark compiles its vocabulary and template from this commit, as Gemma 4 E2B
        // does; the BF16 repo has commits of its own and keeps its `main`.
        assert_eq!(
            artifact_revision("meta-models/Muse-Spark-Open-816B-A42B-NVFP4"),
            Some("4239e4db19376904f2e82c167e78f70abb5455fe")
        );
        assert_eq!(
            artifact_revision("meta-models/Muse-Spark-Open-816B-A42B"),
            None
        );
        // The pin belongs to mistralai's repo: a requant of the same model in
        // another org keeps its own repo's `main`, which is where its own
        // tokenizer files are, and never the commit that exists only upstream.
        for model in [
            "acme/Mistral-Large-4-1T-A52B-FP8",
            "acme/mistral-large-4-sft",
            // The NVFP4 alias names one repo id, not a repo name, so a
            // same-named requant in another org is not redirected either.
            "acme/Mistral-Large-4-1T-A52B-NVFP4",
        ] {
            assert_eq!(artifact_revision(model), None, "{model}");
        }
    }
}
