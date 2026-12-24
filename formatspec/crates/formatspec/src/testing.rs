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

//! Shared test scaffolding.

use serde_json::Value;

use crate::{
    ConstraintPolicy, ConstraintRequest, Constraints, FormatSpec, PlanError, PlanOptions,
    PromptContext, PromptOrigin, plan_constraints_with,
};

const SYNTHETIC_TESTMODEL: &str = r#"{
    "format": "formatspec.spec",
    "spec_version": 1,
    "call": {
        "begin": {"id": 100, "text": "<tool_call>"},
        "end": {"id": 101, "text": "</tool_call>"},
        "section": {
            "begin": {"id": 102, "text": "<tool_calls>"},
            "end": {"id": 103, "text": "</tool_calls>"}
        },
        "sep": {"id": 104, "text": ":"},
        "name_layout": {
            "kind": "id_then_sep",
            "strip_prefix": "functions.",
            "strip_index": true
        }
    },
    "delivery": {"kind": "id"},
    "reasoning": {
        "open": {"text": "<think>"},
        "close": {"text": "</think>"},
        "default": "off",
        "prompt_start": "prefilled_when_on"
    },
    "argument_syntax": "json",
    "json_whitespace": "compact"
}"#;

/// A synthetic, canonical id-close "testmodel".
#[must_use]
pub fn synthetic_spec() -> FormatSpec {
    crate::spec_from_json(SYNTHETIC_TESTMODEL)
        .expect("the canonical synthetic testmodel is a valid spec document")
}

/// The canonical document behind [`synthetic_spec`], for tests that need the
/// pre-parse bytes (such as content-addressed registration).
#[must_use]
pub fn synthetic_spec_json() -> &'static str {
    SYNTHETIC_TESTMODEL
}

const SYNTHETIC_REASONING: &str = r#"{
    "format": "formatspec.spec",
    "spec_version": 1,
    "call": {
        "begin": {"id": 100, "text": "<tool_call>"},
        "end": {"id": 101, "text": "</tool_call>"},
        "name_layout": {"kind": "prefixed", "prefix": "call:", "open": "{", "close": "}"}
    },
    "delivery": {"kind": "id", "string_delim": {"id": 52, "text": "\""}},
    "reasoning": {
        "open": {"id": 200, "text": "<think>"},
        "close": {"id": 201, "text": "</think>"},
        "default": "on",
        "prompt_start": "prefilled_when_on"
    },
    "argument_syntax": "key_value",
    "json_whitespace": "compact"
}"#;

/// A synthetic sectionless id-close "testmodel" with an id-delivered reasoning
/// channel that prefills its open when on, so a reasoning-on request begins
/// in-region.
#[must_use]
pub fn synthetic_reasoning_spec() -> FormatSpec {
    crate::spec_from_json(SYNTHETIC_REASONING)
        .expect("the canonical synthetic reasoning testmodel is a valid spec document")
}

/// One `get_weather` tool with an open-object schema, shared by both integration
/// suites.
pub const WEATHER_TOOLS: &str =
    r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}]"#;

/// [`WEATHER_TOOLS`] marked `strict`.
pub const STRICT_WEATHER_TOOLS: &str = r#"[{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object"}}}]"#;

/// `options` holding every offered tool to its schema, best effort: what a test
/// of schema folding plans under, since the default tool-call policy holds a
/// tool that does not declare `strict` to its envelope alone.
#[must_use]
pub fn holding_schemas(options: PlanOptions) -> PlanOptions {
    options.with_tool_call_policy(ConstraintPolicy::ForceStrictTrueAndBestEffort)
}

/// [`plan_constraints_with`] under [`holding_schemas`] strict options.
///
/// # Errors
///
/// Whatever planning the request failed with.
pub fn plan_holding_schemas(
    spec: &FormatSpec,
    req: &ConstraintRequest,
    prompt: &PromptContext,
) -> Result<Constraints, PlanError> {
    plan_constraints_with(spec, req, prompt, &holding_schemas(PlanOptions::strict()))
}

/// A certified-template prompt with no tail to scan, so reasoning resolution reads
/// the spec's own default.
#[must_use]
pub fn certified_prompt() -> PromptContext<'static> {
    PromptContext {
        token_ids: &[],
        origin: PromptOrigin::CertifiedTemplate,
        explicit_initial_state: None,
    }
}

/// The converter's `oneOf` disjointness proof, ported in
/// `plan/converter_refusals.rs`, run on one union in isolation: no document
/// surrounds it, so it starts a fresh proof budget. The converter-backed
/// tests compare its verdict with the converter's own.
pub fn one_of_provably_disjoint(branches: &Value) -> bool {
    let mut work = crate::plan::converter_refusals::PROOF_WORK_BUDGET;
    crate::plan::converter_refusals::one_of_provably_disjoint(branches, &mut work)
}
