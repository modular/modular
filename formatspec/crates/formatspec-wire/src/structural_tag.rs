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

//! The StructuralTag grammar document and its transport frame.

use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};
use thiserror::Error;

use crate::TokenId;

/// The largest accepted serialized [`GrammarPayload`], in bytes.
pub const MAX_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

/// A grammar document in xgrammar's StructuralTag format.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StructuralTag(Box<RawValue>);

impl StructuralTag {
    /// Builds a tag from a JSON document, canonicalizing the tag structure and
    /// splicing any embedded `json_schema` verbatim.
    #[must_use]
    pub fn from_value(document: &Value) -> Self {
        let mut json = String::new();
        write_json(document, KeyOrder::TagSorted, &mut json);
        Self(RawValue::from_string(json).expect("the writer emits valid JSON"))
    }

    /// Returns the StructuralTag JSON to hand to a grammar compiler.
    #[must_use]
    pub fn as_json(&self) -> &str {
        self.0.get()
    }
}

// `RawValue` compares by identity, not content; a StructuralTag is its bytes.
impl PartialEq for StructuralTag {
    fn eq(&self, other: &Self) -> bool {
        self.0.get() == other.0.get()
    }
}

impl Eq for StructuralTag {}

/// When a grammar starts being enforced, relative to the model's free-form
/// output.
///
/// Some of what a model may write is outside any grammar — a reasoning channel,
/// or the prose before it decides to call a tool — and the grammar cannot express
/// that region without admitting everything beside it. So the region is a runtime
/// gate instead, and this says where it ends.
///
/// It travels with the grammar because it is the same decision: which token opens
/// the structure is a fact about the model's surface, and a host that answered it
/// separately from the grammar could answer it differently.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gate {
    /// Ids that end the free phase without being fed to the matcher, e.g. a
    /// reasoning-close delimiter: it closes the free region and is not part of
    /// the structure that follows.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suspend_until: Vec<TokenId>,
    /// Ids that end the free phase and are themselves the structure's first
    /// token, e.g. a tool-call open.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trigger: Vec<TokenId>,
}

impl Gate {
    /// Whether the grammar is enforced from the first generated token, leaving no
    /// free region at all.
    #[must_use]
    pub fn is_immediate(&self) -> bool {
        self.suspend_until.is_empty() && self.trigger.is_empty()
    }
}

/// A versioned grammar payload crossing the host/engine boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrammarPayload {
    /// A bare xgrammar StructuralTag document.
    Xgrammar {
        /// The StructuralTag schema version this document targets.
        schema_version: u16,
        /// The StructuralTag data.
        tag: StructuralTag,
        /// When enforcement begins. Absent on the wire means immediately.
        #[serde(default, skip_serializing_if = "Gate::is_immediate")]
        gate: Gate,
    },
}

impl GrammarPayload {
    /// When this payload's grammar starts being enforced.
    #[must_use]
    pub fn gate(&self) -> &Gate {
        let GrammarPayload::Xgrammar { gate, .. } = self;
        gate
    }

    /// Deserializes a payload, rejecting input larger than [`MAX_PAYLOAD_BYTES`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] if the input exceeds the size limit or is not a
    /// valid `GrammarPayload`.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, DecodeError> {
        if bytes.len() > MAX_PAYLOAD_BYTES {
            return Err(DecodeError::TooLarge {
                size: bytes.len(),
                max: MAX_PAYLOAD_BYTES,
            });
        }
        serde_json::from_slice(bytes).map_err(|error| DecodeError::Json(error.to_string()))
    }

    /// Serializes a payload for the wire, rejecting one an engine would refuse to
    /// read.
    ///
    /// The bound is checked here as well as in [`from_slice`](Self::from_slice) so
    /// an over-large document is a fault of the request that drove it, caught where
    /// the host can still say so. Reaching an engine, the same bytes are a frame it
    /// cannot read — a protocol failure, and the wrong thing to tell a client.
    ///
    /// # Errors
    ///
    /// [`EncodeError::TooLarge`] when the serialized form exceeds
    /// [`MAX_PAYLOAD_BYTES`].
    pub fn to_wire(&self) -> Result<String, EncodeError> {
        // A payload holds a `RawValue` that was valid JSON when it was built, so
        // the only way this fails is the size bound.
        let wire = serde_json::to_string(self).expect("a payload is serializable");
        if wire.len() > MAX_PAYLOAD_BYTES {
            return Err(EncodeError::TooLarge {
                size: wire.len(),
                max: MAX_PAYLOAD_BYTES,
            });
        }
        Ok(wire)
    }
}

/// A failure decoding a [`GrammarPayload`] off the wire.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DecodeError {
    /// The payload exceeds [`MAX_PAYLOAD_BYTES`].
    #[error("grammar payload is {size} bytes, exceeding the {max}-byte limit")]
    TooLarge {
        /// The received size.
        size: usize,
        /// The accepted maximum.
        max: usize,
    },
    /// The payload is not a valid `GrammarPayload`.
    #[error("grammar payload is not a valid GrammarPayload: {0}")]
    Json(String),
}

/// A payload that cannot be put on the wire.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum EncodeError {
    /// The serialized payload exceeds [`MAX_PAYLOAD_BYTES`], so no engine will
    /// read it.
    #[error("grammar payload is {size} bytes, exceeding the {max}-byte limit")]
    TooLarge {
        /// The serialized size.
        size: usize,
        /// The accepted maximum.
        max: usize,
    },
}

/// Serializes a JSON value with recursively sorted object keys and no
/// insignificant whitespace.
///
/// The ordering is explicit rather than relying on serde_json's map backing, so
/// the canonical form is stable regardless of the `preserve_order` feature.
#[must_use]
pub fn canonical_json(value: &Value) -> String {
    let mut output = String::new();
    write_json(value, KeyOrder::Sorted, &mut output);
    output
}

/// How an object's keys are laid out.
#[derive(Clone, Copy, PartialEq, Eq)]
enum KeyOrder {
    /// Sorted, all the way down.
    Sorted,
    /// Sorted, except that a `json_schema` value is written as it arrived.
    ///
    /// A JSON Schema's `properties` order is not decoration: xgrammar emits
    /// required properties in the order it reads them, so sorting them rewrites
    /// the document the model has to produce. The orchestrator takes the schema
    /// verbatim out of the request body for that reason; canonicalizing it here
    /// would undo that.
    TagSorted,
    /// As it arrived.
    AsGiven,
}

/// The `json_schema` node field whose value is the caller's schema.
///
/// Both sides of the wire treat this key as off-limits: the writer below splices
/// its value as it arrived, and the engine's tag scan neither harvests token
/// edges from it nor descends into it. Two copies of the name would let one side
/// start reading request data as grammar structure while the other stayed green.
pub const SCHEMA_KEY: &str = "json_schema";

fn write_json(value: &Value, order: KeyOrder, output: &mut String) {
    match value {
        Value::Object(map) => {
            output.push('{');
            let mut keys: Vec<&String> = map.keys().collect();
            if order != KeyOrder::AsGiven {
                keys.sort_unstable();
            }
            for (index, key) in keys.into_iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                output.push_str(
                    &serde_json::to_string(key).expect("serializing a JSON string cannot fail"),
                );
                output.push(':');
                let child = match order {
                    KeyOrder::TagSorted if key == SCHEMA_KEY => KeyOrder::AsGiven,
                    other => other,
                };
                write_json(&map[key], child, output);
            }
            output.push('}');
        }
        Value::Array(items) => {
            output.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                write_json(item, order, output);
            }
            output.push(']');
        }
        scalar => output.push_str(
            &serde_json::to_string(scalar).expect("serializing a JSON scalar cannot fail"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    const OK_TAG: &str =
        r#"{"format":{"type":"const_string","value":"ok"},"type":"structural_tag"}"#;

    const GEMMA_TAG: &str = r#"{"format":{"at_least_one":false,"stop_after_first":false,"tags":[{"begin":{"token":48,"type":"token"},"content":{"elements":[{"type":"const_string","value":"call:"},{"any_whitespace":false,"json_schema":{"z":2,"a":1},"separators":[",",":"],"string_value_delimiter_token":52,"style":"json","type":"json_schema"}],"type":"sequence"},"end":{"token":49,"type":"token"},"type":"tag"}],"trigger_tokens":[48],"type":"token_triggered_tags"},"type":"structural_tag"}"#;

    fn ok_payload() -> GrammarPayload {
        GrammarPayload::Xgrammar {
            schema_version: 1,
            tag: serde_json::from_str(OK_TAG).expect("valid StructuralTag json"),
            gate: Gate::default(),
        }
    }

    #[test]
    fn a_payload_round_trips_through_the_wire() {
        let payload = ok_payload();
        let wire = payload.to_wire().expect("small enough");
        assert_eq!(
            GrammarPayload::from_slice(wire.as_bytes()).expect("reads back"),
            payload
        );
    }

    #[test]
    fn an_over_large_payload_is_refused_before_the_wire() {
        let tag = format!(
            r#"{{"format":{{"type":"const_string","value":"{}"}},"type":"structural_tag"}}"#,
            "x".repeat(MAX_PAYLOAD_BYTES)
        );
        let payload = GrammarPayload::Xgrammar {
            schema_version: 1,
            tag: serde_json::from_str(&tag).expect("valid StructuralTag json"),
            gate: Gate::default(),
        };
        assert!(matches!(
            payload.to_wire(),
            Err(EncodeError::TooLarge { .. })
        ));
    }

    fn gemma_document() -> Value {
        json!({
            "type": "structural_tag",
            "format": {
                "type": "token_triggered_tags",
                "stop_after_first": false,
                "at_least_one": false,
                "trigger_tokens": [48],
                "tags": [{
                    "type": "tag",
                    "end": {"type": "token", "token": 49},
                    "begin": {"type": "token", "token": 48},
                    "content": {
                        "type": "sequence",
                        "elements": [
                            {"type": "const_string", "value": "call:"},
                            {
                                "type": "json_schema",
                                "style": "json",
                                "json_schema": {"z": 2, "a": 1},
                                "string_value_delimiter_token": 52,
                                "separators": [",", ":"],
                                "any_whitespace": false
                            }
                        ]
                    }
                }]
            }
        })
    }

    #[test]
    fn grammar_payload_nests_tag_as_json_and_round_trips() {
        let payload = ok_payload();
        let wire = serde_json::to_string(&payload).expect("serialize");
        assert_eq!(
            wire,
            r#"{"xgrammar":{"schema_version":1,"tag":{"format":{"type":"const_string","value":"ok"},"type":"structural_tag"}}}"#
        );
        assert_eq!(
            GrammarPayload::from_slice(wire.as_bytes()).expect("decode"),
            payload
        );
    }

    #[test]
    fn structural_tag_exposes_its_bytes() {
        let GrammarPayload::Xgrammar { tag, .. } = ok_payload();
        assert_eq!(tag.as_json(), OK_TAG);
    }

    #[test]
    fn grammar_payload_rejects_unknown_backend() {
        let wire = r#"{"llguidance":{"schema_version":1,"tag":{"type":"structural_tag"}}}"#;
        assert!(matches!(
            GrammarPayload::from_slice(wire.as_bytes()),
            Err(DecodeError::Json(_))
        ));
    }

    #[test]
    fn grammar_payload_rejects_oversize_input() {
        let oversize = vec![b' '; MAX_PAYLOAD_BYTES + 1];
        assert!(matches!(
            GrammarPayload::from_slice(&oversize),
            Err(DecodeError::TooLarge { .. })
        ));
    }

    #[test]
    fn canonical_json_sorts_keys_recursively_including_embedded_schema() {
        assert_eq!(
            canonical_json(&gemma_document()),
            GEMMA_TAG.replace(
                r#""json_schema":{"z":2,"a":1}"#,
                r#""json_schema":{"a":1,"z":2}"#
            ),
            "canonical_json is the order-insensitive form; only a tag spares the schema"
        );
    }

    #[test]
    fn structural_tag_from_value_canonicalizes() {
        let tag = StructuralTag::from_value(&gemma_document());
        assert_eq!(tag.as_json(), GEMMA_TAG);
    }

    /// The schema's own key order survives the tag around it being sorted.
    ///
    /// xgrammar emits required properties in schema order, so a sorted schema is
    /// a different grammar: it would force `{"next":...,"value":...}` on a model
    /// asked for `{"value":...,"next":...}`, and a self-referential schema then
    /// has to be written inside-out.
    #[test]
    fn an_embedded_schema_keeps_its_property_order() {
        let tag = StructuralTag::from_value(&json!({
            "type": "structural_tag",
            "format": {
                "type": "json_schema",
                "json_schema": {
                    "type": "object",
                    "properties": {"value": {"type": "string"}, "next": {"type": "null"}},
                    "required": ["value", "next"],
                },
            },
        }));
        assert!(
            tag.as_json()
                .contains(r#""properties":{"value":{"type":"string"},"next":"#),
            "the schema is spliced as it arrived: {}",
            tag.as_json()
        );
    }

    #[test]
    fn embedded_schema_is_preserved_through_canonicalization() {
        let schema = json!({
            "oneOf": [{"const": "a"}, {"const": "b"}],
            "patternProperties": {"^x$": {"type": "integer"}},
        });
        let tag = StructuralTag::from_value(&json!({
            "type": "structural_tag",
            "format": {"type": "json_schema", "json_schema": schema.clone()},
        }));
        let reparsed: Value = serde_json::from_str(tag.as_json()).expect("valid json");
        assert_eq!(reparsed["format"]["json_schema"], schema);
    }
}
