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

//! Value decoders: turn a styled tool-argument body into a JSON object string.
//!
//! [`decode`] selects a decoder by the model's [`ArgumentSyntax`]; syntaxes are
//! shared across models, so there is no per-model decode code. A `parameter_tags`
//! value carries nothing that types it, so that decoder reads the declared form
//! off the same tool schema the grammar fold splices; `glm_xml` values are
//! JSON-first and coerce back toward that same schema; the other two syntaxes
//! bracket their values and need no plan. A `namespace_xml` body nests at any
//! depth and is read by [`decode_namespace_xml`] against the tool's own schema.
mod attr_parameters;
mod glm_xml;
mod hy_v4_xml;
mod json;
mod key_value;
mod namespace_xml;
pub(crate) mod parameter_schema;
mod parameter_tags;

// Shared with the walker: the key_value sentinel substitution, the marker
// text_walker scans for to open a parameter, and the plan-aware split that
// tells it where that parameter ends.
pub(crate) use attr_parameters::{AttrLiterals, decode_attr_parameters};
pub(crate) use glm_xml::{
    JsonType, decode_glm_xml, decode_value, property_schema, ref_index, resolve_ref, schema_types,
};
pub(crate) use json::decode_json_frame;
pub(crate) use key_value::STRING_DELIM_SENTINEL;
pub(crate) use namespace_xml::{Lexed, MAX_DEPTH, Tag, decode_namespace_xml, lex_tag};
pub(crate) use parameter_tags::{PARAMETER_OPEN_PREFIX, parameter_tag_end};
use serde_json::Value;

use crate::spec::{ArgumentSyntax, ValueSeam};

/// What a decoder falls back to when it cannot write its object out.
pub(crate) const EMPTY_OBJECT: &str = "{}";

/// The result of decoding an arg body to JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecodedArgs {
    /// JSON object string (normalized; key order preserved from input).
    pub(crate) json: String,
    /// True when the body looked truncated or malformed.
    pub(crate) partial: bool,
}

/// `object` as the decoders' JSON object string.
fn decoded(object: impl Into<Value>, partial: bool) -> DecodedArgs {
    DecodedArgs {
        json: serde_json::to_string(&object.into()).unwrap_or_else(|_| EMPTY_OBJECT.to_string()),
        partial,
    }
}

/// A value syntax [`decode`] has no flat decoder for: only `namespace_xml`, whose
/// body needs the namespace spelling and the whole tool schema, so the section
/// walker reads it through [`decode_namespace_xml`] instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("no value decoder for {0:?} in this build")]
pub(crate) struct UnsupportedSyntax(pub(crate) ArgumentSyntax);

/// Decode a styled tool-argument `body` to a JSON object string, selected by
/// the model's [`ArgumentSyntax`]. An absent `parameter_plan` leaves every
/// value at the grammar's own level-1 fallback rather than dropping the call.
/// Only `parameter_tags` reads `seam`; the other syntaxes bracket their
/// values.
///
/// [`decode_glm_xml`] is separate: the GLM reader coerces against the tool's
/// own `parameters` schema rather than a precomputed plan.
pub(crate) fn decode(
    syntax: ArgumentSyntax,
    body: &str,
    parameter_plan: Option<&parameter_schema::ParameterPlan>,
    seam: ValueSeam,
) -> Result<DecodedArgs, UnsupportedSyntax> {
    match syntax {
        ArgumentSyntax::Json => Ok(json::decode_json(body)),
        ArgumentSyntax::KeyValue => Ok(key_value::decode_key_value(body)),
        ArgumentSyntax::ParameterTags => Ok(parameter_tags::decode_parameter_tags(
            body,
            parameter_plan,
            seam,
        )),
        ArgumentSyntax::GlmXml
        | ArgumentSyntax::NamespaceXml
        | ArgumentSyntax::AttrParameters
        | ArgumentSyntax::NamedParameters => Err(UnsupportedSyntax(syntax)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_key_value_and_parameter_tags_have_decoders() {
        let seam = ValueSeam::default();
        assert!(decode(ArgumentSyntax::Json, "{}", None, seam).is_ok());
        assert!(decode(ArgumentSyntax::KeyValue, "a:1", None, seam).is_ok());
        assert!(
            decode(
                ArgumentSyntax::ParameterTags,
                "<parameter=a>1</parameter>",
                None,
                seam
            )
            .is_ok()
        );
    }

    #[test]
    fn deferred_syntaxes_have_no_decoder() {
        assert_eq!(
            decode(
                ArgumentSyntax::NamespaceXml,
                "x",
                None,
                ValueSeam::default()
            ),
            Err(UnsupportedSyntax(ArgumentSyntax::NamespaceXml))
        );
    }
}
