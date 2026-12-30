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
//! How a family's chat template is rendered, as data.
//!
//! A family whose framing is its checkpoint's own Jinja template needs no
//! encoder of its own: `tokenizer-models`' template encoder reads a
//! [`ChatSpec`] and renders any such family. What differs between those
//! families -- which template a model name selects, the patches a vendored
//! template takes, how messages, tools and kwargs reach it -- is a value here,
//! so a family loaded from a descriptor at run time renders like a built-in
//! one. The few transforms that are code rather than text are named by
//! [`BuiltinPatch`], [`ToolTransform`] and [`KwargsTransform`]; the encoder
//! implements them.

use super::checkpoints::{Candidate, KwargDefault};

/// A family rendered through its chat template.
#[derive(Debug)]
pub struct ChatSpec {
    /// The name the encoder reports as its family, e.g. `"glm5"`.
    pub encoder: &'static str,
    /// Tried in order; the first whose rule matches the model name wins. The
    /// last one is the default for a name no rule matches.
    pub flavors: &'static [ChatFlavor],
    /// The minijinja environment the template renders in.
    pub environment: Environment,
    /// Applied to every template the family renders, vendored or a
    /// checkpoint's own, in order.
    pub patches: &'static [TemplatePatch],
    /// Roles renamed before the template sees them, e.g. `developer` to
    /// `system` for a template that raises on `developer`.
    pub role_aliases: &'static [(&'static str, &'static str)],
    /// Reorder tool results as GLM-5's linearized template expects them.
    pub orders_tool_results: bool,
    /// What the template's `tools` is for a request with no tools.
    pub tools: ToolsArg,
    /// Rewrites each tool before rendering.
    pub tool_transform: Option<ToolTransform>,
    /// Rewrites the kwargs before rendering, in place of the reasoning
    /// resolution a [`ReasoningSpec`](crate::reasoning::ReasoningSpec) does.
    pub kwargs_transform: Option<KwargsTransform>,
    /// Extra variables every render sees, e.g. Gemma 4's `bos_token`.
    pub context: &'static [(&'static str, &'static str)],
    /// Whether list content reaches the template as parts rather than text.
    pub renders_parts: bool,
    /// Roles the template hoists into its opening when they lead the
    /// conversation, so per-message rendering treats a leading run of them as
    /// part of the head.
    pub hoisted_roles: &'static [&'static str],
    /// Render a growing conversation per message, checked once per
    /// configuration against a full render.
    pub decomposes: bool,
    /// Encode through the per-segment cache.
    pub caches_segments: bool,
    /// Whether a checkpoint whose own template renders differently from the
    /// vendored one is served through Universal under `BuildMode::Auto`.
    pub defers_on_divergence: bool,
    /// Whether an artifact's template, the checkpoint's own, replaces the
    /// vendored one. A family that renders only the template it ships says no.
    pub takes_checkpoint_template: bool,
    /// Reasoning contracts the Universal path tries for this family's
    /// checkpoints, when it renders them from their own template.
    pub checkpoint_candidates: &'static [Candidate],
}

/// One template of a family, and the model names that select it.
#[derive(Debug)]
pub struct ChatFlavor {
    /// The [`TemplateSpec`](super::spec::TemplateSpec) label it renders.
    pub label: &'static str,
    /// When this flavor applies. [`FlavorRule::ANY`] for the default.
    pub rule: FlavorRule,
    /// Filters added to the environment for this template only.
    pub filters: &'static [Filter],
    /// Kwargs set when a request leaves them unset.
    pub kwarg_defaults: &'static [KwargDefault],
}

/// A test on a lowercased model name. Every non-empty list must match.
#[derive(Debug, Clone, Copy)]
pub struct FlavorRule {
    /// One of these appears in the repo component as a whole token.
    pub repo_tokens: &'static [&'static str],
    /// One of these appears anywhere in the name.
    pub contains: &'static [&'static str],
    /// The repo component starts with one of these.
    pub repo_prefix: &'static [&'static str],
}

impl FlavorRule {
    /// Matches every name.
    pub const ANY: Self = Self {
        repo_tokens: &[],
        contains: &[],
        repo_prefix: &[],
    };

    fn matches(&self, lower: &str, repo: &str) -> bool {
        (self.repo_tokens.is_empty()
            || self
                .repo_tokens
                .iter()
                .any(|t| super::contains_token(repo, t)))
            && (self.contains.is_empty() || self.contains.iter().any(|t| lower.contains(t)))
            && (self.repo_prefix.is_empty() || self.repo_prefix.iter().any(|p| repo.starts_with(p)))
    }
}

impl ChatSpec {
    /// The flavor `model` selects.
    ///
    /// # Panics
    ///
    /// When the spec lists no flavors, which [`ChatSpec`]'s constructors and
    /// the descriptor reader refuse.
    #[must_use]
    pub fn flavor(&self, model: &str) -> &'static ChatFlavor {
        let lower = model.to_lowercase();
        let repo = lower.rsplit('/').next().unwrap_or(lower.as_str());
        self.flavors
            .iter()
            .find(|flavor| flavor.rule.matches(&lower, repo))
            .or(self.flavors.last())
            .expect("a chat spec lists at least one flavor")
    }

    /// The flavor labelled `label`, if the family has one.
    #[must_use]
    pub fn flavor_labelled(&self, label: &str) -> Option<&'static ChatFlavor> {
        self.flavors.iter().find(|flavor| flavor.label == label)
    }

    /// The default flavor.
    #[must_use]
    pub fn default_flavor(&self) -> &'static ChatFlavor {
        self.flavors
            .last()
            .expect("a chat spec lists at least one flavor")
    }
}

/// The minijinja environment a template renders in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Environment {
    /// HF's `apply_chat_template` environment: pycompat methods and
    /// `raise_exception`.
    Reference,
    /// [`Environment::Reference`] plus Universal's extra filters, with Python's
    /// argument-less `strip` family, which also trims U+001C..U+001F.
    ReferenceWithPythonStrip,
}

/// A filter a template needs beyond the environment's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    /// `string` as CPython's `str()`: `True`, `False`, `None`.
    PythonString,
}

/// What a request without tools hands the template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolsArg {
    /// `None` for none, the list as sent otherwise, an empty one included.
    AsGiven,
    /// `None` for none or an empty list, as transformers passes.
    NoneWhenEmpty,
    /// `[]` for none, for a template that reads `tools|length`.
    EmptyList,
}

/// A change to a vendored or checkpoint template before it compiles. Patched
/// rather than re-vendored, so the vendored bytes stay the checkpoint's and the
/// drift guards still fire.
#[derive(Debug, Clone, Copy)]
pub enum TemplatePatch {
    /// Inserts `text` before the one occurrence of `anchor`, when every string
    /// in `requires` is in the template and none in `unless` is. A template
    /// that qualifies but has no single anchor is refused: the template changed
    /// upstream.
    InsertBefore {
        anchor: &'static str,
        text: &'static str,
        requires: &'static [&'static str],
        unless: &'static [&'static str],
    },
    /// Replaces every `find` with `with`. A `required` patch refuses a
    /// template without `find`.
    ReplaceAll {
        find: &'static str,
        with: &'static str,
        required: bool,
    },
    /// A patch that is code.
    Builtin(BuiltinPatch),
}

/// The patches the template encoder implements in code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinPatch {
    /// Reopens Gemma 4's model turn for the generation prompt once text after
    /// tool responses has closed it.
    ReopenTurnAfterToolText,
    /// Swaps GLM-5's tool-result ordering for a linear one.
    LinearToolResults,
    /// Unwraps transformers' `generation` blocks, which minijinja has no
    /// statement for.
    UnwrapGenerationBlocks,
}

/// A rewrite of each tool before rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolTransform {
    /// As vLLM's chat route dumps `FunctionDefinition`: the template prints a
    /// tool's keys in dict order.
    VllmFunctionDefinition,
}

/// A rewrite of the kwargs before rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KwargsTransform {
    /// MAX Serve's Hy4 effort mapping: a false toggle, `none` or `no_think` is
    /// `no_think`, any other stated effort `high`.
    Hy4Effort,
}

impl ChatSpec {
    /// A spec rendering one template with every option at its plainest, to be
    /// narrowed by struct update.
    pub const PLAIN: Self = Self {
        encoder: "",
        flavors: &[],
        environment: Environment::Reference,
        patches: &[],
        role_aliases: &[],
        orders_tool_results: false,
        tools: ToolsArg::NoneWhenEmpty,
        tool_transform: None,
        kwargs_transform: None,
        context: &[],
        renders_parts: false,
        hoisted_roles: &[],
        decomposes: false,
        caches_segments: true,
        defers_on_divergence: false,
        takes_checkpoint_template: true,
        checkpoint_candidates: &[],
    };
}

impl ChatFlavor {
    /// The flavor every name selects, rendering `label`.
    #[must_use]
    pub const fn only(label: &'static str) -> Self {
        Self {
            label,
            rule: FlavorRule::ANY,
            filters: &[],
            kwarg_defaults: &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static FLAVORS: &[ChatFlavor] = &[
        ChatFlavor {
            rule: FlavorRule {
                repo_tokens: &["m3.1", "m3-1"],
                ..FlavorRule::ANY
            },
            ..ChatFlavor::only("m3.1")
        },
        ChatFlavor {
            rule: FlavorRule {
                contains: &["e2b"],
                ..FlavorRule::ANY
            },
            ..ChatFlavor::only("small")
        },
        ChatFlavor {
            rule: FlavorRule {
                repo_prefix: &["qwen3.5"],
                ..FlavorRule::ANY
            },
            ..ChatFlavor::only("qwen3.5")
        },
        ChatFlavor::only("default"),
    ];

    static SPEC: ChatSpec = ChatSpec {
        flavors: FLAVORS,
        ..ChatSpec::PLAIN
    };

    #[test]
    fn the_first_matching_flavor_wins_and_the_last_is_the_default() {
        for (model, label) in [
            ("org/Model-M3.1", "m3.1"),
            ("org/model-m3-1-flash", "m3.1"),
            // A token, not a substring.
            ("org/model-m31", "default"),
            // Read off the repo component alone.
            ("m3.1-org/model", "default"),
            ("google/gemma-4-E2B-it", "small"),
            ("Qwen/Qwen3.5-27B", "qwen3.5"),
            ("someone/qwen3.5-finetune/Other", "default"),
            ("anything", "default"),
        ] {
            assert_eq!(SPEC.flavor(model).label, label, "{model}");
        }
        assert_eq!(SPEC.default_flavor().label, "default");
        assert!(SPEC.flavor_labelled("small").is_some());
        assert!(SPEC.flavor_labelled("nope").is_none());
    }
}
