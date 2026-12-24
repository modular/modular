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

//! A content-addressed spec store: a plain map from a [`SpecId`] (the digest of
//! a canonical spec document) to a validated, reference-counted [`FormatSpec`].

use std::{collections::HashMap, fmt, fmt::Write as _, sync::Arc};

use formatspec_wire::canonical_json;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{FormatSpec, SpecJsonError, spec_from_json};

/// A content-derived spec identity: the SHA-256 of a canonical spec document.
///
/// Addressing a spec by the digest of its bytes means identical documents map
/// to the same id without inventing a second model namespace, and a changed
/// document is a changed id by construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpecId([u8; 32]);

impl SpecId {
    /// The digest of a spec document's canonical form.
    ///
    /// Takes the parsed document rather than its text, so identity cannot depend
    /// on how the bytes happened to be laid out: two documents differing only in
    /// whitespace or key order describe one spec and have to address as one. A
    /// caller holding text parses it first, which it must do to validate anyway.
    /// The digest excludes any binding-supplied `source_name`, which never enters
    /// the document.
    #[must_use]
    pub fn of(document: &Value) -> SpecId {
        let mut hasher = Sha256::new();
        hasher.update(canonical_json(document).as_bytes());
        SpecId(hasher.finalize().into())
    }

    /// The lowercase-hex serialization.
    #[must_use]
    pub fn as_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in self.0 {
            write!(s, "{b:02x}").expect("writing to a String cannot fail");
        }
        s
    }

    /// Parses a [`SpecId`] from its lowercase-hex serialization (the inverse of
    /// [`Self::as_hex`]). A binding that handed the hex to a caller resolves it
    /// back to a store key here.
    #[must_use]
    pub fn from_hex(hex: &str) -> Option<SpecId> {
        // Hex digits are ASCII, so a non-ASCII string cannot be a valid id. The
        // guard also keeps the byte-boundary slices below panic-free: a 64-byte
        // string with a multi-byte char would otherwise slice mid-codepoint.
        if hex.len() != 64 || !hex.is_ascii() {
            return None;
        }
        let mut bytes = [0u8; 32];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?;
        }
        Some(SpecId(bytes))
    }
}

impl fmt::Display for SpecId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_hex())
    }
}

/// Failure registering a spec. Surfaced at bring-up, not per request.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RegisterError {
    /// The spec JSON failed to deserialize or validate.
    #[error(transparent)]
    Json(#[from] SpecJsonError),
    /// Two different validated documents produced the same digest — a hash
    /// collision. Fails closed rather than silently serving the wrong spec.
    #[error("spec id collision: a different validated spec already has digest {0}")]
    IdCollision(SpecId),
}

/// Maps a content-derived [`SpecId`] to a validated, shared [`FormatSpec`]. A
/// plain, lock-free type — a binding wraps it in its own synchronization.
#[derive(Debug, Default)]
pub struct SpecStore {
    specs: HashMap<SpecId, Arc<FormatSpec>>,
}

impl SpecStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates a spec document and stores it under its content id. Idempotent:
    /// re-registering equivalent content returns the same id ([`FormatSpec`] is
    /// `Eq`, including the cached envelope), whatever whitespace or key order the
    /// document arrived in. A digest collision between two different validated
    /// documents fails closed with [`RegisterError::IdCollision`].
    ///
    /// # Errors
    ///
    /// Returns [`RegisterError::Json`] if the document fails to deserialize or
    /// validate, or [`RegisterError::IdCollision`] if a different spec is already
    /// stored under the same digest.
    pub fn register_json(&mut self, document: &str) -> Result<SpecId, RegisterError> {
        let spec = spec_from_json(document)?;
        // Validation deserialized these same bytes, so they parse.
        let parsed: Value =
            serde_json::from_str(document).expect("a validated spec document is JSON");
        let id = SpecId::of(&parsed);
        match self.specs.get(&id) {
            Some(existing) if **existing != spec => return Err(RegisterError::IdCollision(id)),
            Some(_) => {}
            None => {
                self.specs.insert(id, Arc::new(spec));
            }
        }
        Ok(id)
    }

    /// The spec stored under `id`, if any.
    #[must_use]
    pub fn get(&self, id: SpecId) -> Option<Arc<FormatSpec>> {
        self.specs.get(&id).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::synthetic_spec_json;

    fn parsed_synthetic_spec() -> Value {
        serde_json::from_str(synthetic_spec_json()).expect("the synthetic spec is JSON")
    }

    /// Identity is a property of what the document says, not of how it was
    /// written: one spec re-indented, or with its keys in another order, must
    /// not register as a second spec.
    #[test]
    fn formatting_does_not_change_a_spec_s_identity() {
        let compact = parsed_synthetic_spec();
        let pretty: Value =
            serde_json::from_str(&serde_json::to_string_pretty(&compact).expect("re-serializes"))
                .expect("still JSON");

        let mut store = SpecStore::new();
        let from_compact = store
            .register_json(&serde_json::to_string(&compact).expect("serializes"))
            .expect("register compact");
        let from_pretty = store
            .register_json(&serde_json::to_string_pretty(&pretty).expect("serializes"))
            .expect("register pretty");

        assert_eq!(from_compact, from_pretty);
        assert!(store.get(from_compact).is_some());
    }

    #[test]
    fn identical_bytes_get_the_same_id_idempotently() {
        let json = synthetic_spec_json();
        let mut store = SpecStore::new();
        let id = store.register_json(json).expect("register");
        // Re-registering byte-identical content is a no-op returning the same id.
        assert_eq!(store.register_json(json).expect("re-register"), id);
        assert!(store.get(id).is_some());
    }

    #[test]
    fn different_content_gets_a_different_id() {
        let mut store = SpecStore::new();
        let id = store
            .register_json(synthetic_spec_json())
            .expect("register");
        // A mutated marker spelling is different content -> a different id, and
        // both coexist (no collision, distinct digests).
        let mutated = synthetic_spec_json().replace("<tool_call>", "<call>");
        let other = store.register_json(&mutated).expect("register mutated");
        assert_ne!(id, other);
        assert!(store.get(id).is_some());
        assert!(store.get(other).is_some());
    }

    #[test]
    fn spec_id_is_lowercase_hex_of_len_64() {
        let id = SpecId::of(&parsed_synthetic_spec());
        let hex = id.as_hex();
        assert_eq!(hex.len(), 64);
        assert!(
            hex.chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
        // Display matches as_hex.
        assert_eq!(id.to_string(), hex);
    }

    #[test]
    fn from_hex_is_the_inverse_of_as_hex_and_rejects_non_hex() {
        let id = SpecId::of(&parsed_synthetic_spec());
        assert_eq!(SpecId::from_hex(&id.as_hex()), Some(id));
        // Wrong length, non-hex digits, and a 64-byte non-ASCII string (which
        // must not panic on a mid-codepoint slice) all fail closed.
        assert_eq!(SpecId::from_hex("abc123"), None);
        assert_eq!(SpecId::from_hex(&"g".repeat(64)), None);
        assert_eq!(SpecId::from_hex(&format!("€{}", "a".repeat(61))), None);
    }

    #[test]
    fn malformed_json_is_a_json_error() {
        let mut store = SpecStore::new();
        assert!(matches!(
            store.register_json("{not a spec}"),
            Err(RegisterError::Json(_))
        ));
    }

    #[test]
    fn two_stores_are_independent() {
        let json = synthetic_spec_json();
        let mut a = SpecStore::new();
        let id = a.register_json(json).expect("register in a");
        // A spec registered in one store is not visible through another.
        let b = SpecStore::new();
        assert!(b.get(id).is_none());
        assert!(a.get(id).is_some());
    }
}
