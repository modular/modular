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

//! Constraint admission: the one gate a host runs before a stream opens.
//!
//! A failure carries its route as a class taken from the error variant, never from
//! a parse of its text: a bad request, a wire disagreement, or an engine fault.
//!
//! Admission hands back the session that will serve the request, so no separate
//! pre-check can drift from what the stream enforces.

use formatspec_wire::{DecodeError, GrammarPayload};

use crate::{
    error::GrammarError,
    runtime::{GrammarRuntime, Lookup, MatcherSession},
    wire_decode::XGRAMMAR_SCHEMA_VERSION,
};

/// A constraint-admission failure, in the three classes a host routes on.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum GrammarAdmissionError {
    #[error(transparent)]
    Reject(#[from] CompileRejectReason),
    #[error(transparent)]
    Protocol(#[from] ProtocolError),
    #[error(transparent)]
    Internal(#[from] GrammarInternalError),
}

/// Why admission refused the request's grammar. Routed to a 400.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CompileRejectReason {
    /// The serialized payload exceeds the engine's wire bound.
    #[error("grammar payload of {size} bytes exceeds this engine's {max}-byte bound")]
    TooLarge { size: usize, max: usize },
    /// The grammar does not compile: a tag this engine cannot scan, an edge id
    /// outside the vocabulary, or a form the grammar compiler refuses.
    #[error("grammar does not compile: {0}")]
    Uncompilable(String),
}

/// A host/engine disagreement about the wire. Routed to a deployment error.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ProtocolError {
    /// The bytes are not a [`GrammarPayload`] this engine can read. Carries the
    /// wire decoder's own message, which already names the frame.
    #[error("{0}")]
    MalformedFrame(String),
    /// The payload targets a StructuralTag schema version this engine does not
    /// implement.
    #[error("StructuralTag schema version {found}, expected {expected}")]
    SchemaVersion { found: u16, expected: u16 },
    /// The installed backend cannot compile this payload's form.
    ///
    /// Only a backend that says so structurally lands here. A grammar compiler that
    /// merely lacks a node kind reports a compile failure indistinguishable from a
    /// bad schema, so [`SchemaVersion`](Self::SchemaVersion), not this, guards a
    /// fold newer than the engine.
    #[error("backend {backend} does not support this grammar: {reason}")]
    UnsupportedForm {
        backend: &'static str,
        reason: String,
    },
}

/// A fault admission should never see. Routed to a 500.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum GrammarInternalError {
    /// The backend reported a matcher failure while compiling, before any token
    /// could have been accepted.
    #[error("backend faulted while compiling: {0}")]
    CompileFaulted(String),
}

impl From<DecodeError> for GrammarAdmissionError {
    fn from(error: DecodeError) -> Self {
        match error {
            // The request drove the size, so the client can send fewer or smaller tools.
            DecodeError::TooLarge { size, max } => {
                CompileRejectReason::TooLarge { size, max }.into()
            }
            // The host's own fold wrote this frame, so an unreadable one is a skew,
            // as is any variant added later.
            other => ProtocolError::MalformedFrame(other.to_string()).into(),
        }
    }
}

/// Reject a payload whose StructuralTag schema version this engine does not
/// implement.
///
/// Above the backend, not left to it: a backend need never look at the version (the
/// reference backend does not), so a document from a version this engine does not
/// implement would otherwise reach a grammar compiler.
///
/// # Errors
///
/// [`ProtocolError::SchemaVersion`] when the versions differ.
pub(crate) fn check_schema_version(payload: &GrammarPayload) -> Result<(), GrammarAdmissionError> {
    let GrammarPayload::Xgrammar { schema_version, .. } = payload;
    if *schema_version == XGRAMMAR_SCHEMA_VERSION {
        return Ok(());
    }
    Err(ProtocolError::SchemaVersion {
        found: *schema_version,
        expected: XGRAMMAR_SCHEMA_VERSION,
    }
    .into())
}

/// The admission class for a compile-stage failure, by [`GrammarError`] variant.
pub(crate) fn classify(error: GrammarError) -> GrammarAdmissionError {
    match error {
        GrammarError::Compile(reason) => {
            tracing::debug!(%reason, "grammar compile refused");
            let reason = without_log_location(&reason).unwrap_or(reason);
            CompileRejectReason::Uncompilable(reason).into()
        }
        GrammarError::Unsupported { backend, reason } => {
            ProtocolError::UnsupportedForm { backend, reason }.into()
        }
        GrammarError::Matcher(reason) => GrammarInternalError::CompileFaulted(reason).into(),
    }
}

/// `reason` without the `[hh:mm:ss] <file>:<line>: ` prefix xgrammar's fatal log
/// puts before its message: the client gets the reason, not a build path.
/// Only the first `[` is read, so a schema value the reason quotes is kept.
/// `None` when there is no such prefix.
fn without_log_location(reason: &str) -> Option<String> {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let (head, rest) = reason.split_once('[')?;
    let (clock, rest) = rest.split_once("] ")?;
    let (site, message) = rest.split_once(": ")?;
    let (file, line) = site.rsplit_once(':')?;
    let clock: Vec<&str> = clock.split(':').collect();
    (clock.len() == 3
        && clock.iter().all(|part| part.len() == 2 && digits(part))
        && !file.is_empty()
        && !file.contains(' ')
        && digits(line))
    .then(|| format!("{head}{message}"))
}

impl GrammarRuntime {
    /// Admit `payload` for one request, returning the session that will enforce it.
    ///
    /// Compiles inline on a cache miss, so this blocks for as long as the grammar
    /// takes. A host that cannot stall its scheduling path for that drives
    /// [`lookup`](GrammarRuntime::lookup),
    /// [`GrammarCompiler::compile`](crate::GrammarCompiler::compile) and
    /// [`insert`](GrammarRuntime::insert) itself, which is the same three steps with
    /// the slow one placed where the host wants it.
    ///
    /// # Errors
    ///
    /// A [`GrammarAdmissionError`] whose class is the route.
    pub fn admit(
        &mut self,
        payload: &GrammarPayload,
    ) -> Result<MatcherSession, GrammarAdmissionError> {
        match self.lookup(payload) {
            Lookup::Failed(error) => return Err(error),
            // A resident template can still refuse to fork, so this is not certain.
            Lookup::Ready => {
                if let Some(session) = self.cached_session(payload) {
                    return Ok(session);
                }
            }
            Lookup::Absent => {}
        }
        let outcome = self.compiler().compile(payload);
        self.insert(payload, outcome)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use formatspec_wire::{MAX_PAYLOAD_BYTES, TokenId, VocabSize};

    use super::*;
    use crate::{
        backend::{GrammarBackend, Matcher},
        mask::TokenMask,
        reference::{TokenSeqBackend, token_seq_spec},
        runtime::{CacheStats, TEMPLATE_CACHE_CAPACITY},
    };

    const VOCAB: VocabSize = VocabSize(16);

    fn runtime() -> GrammarRuntime {
        GrammarRuntime::new(Arc::new(TokenSeqBackend::new(VOCAB)))
    }

    /// A backend whose compile always fails with one chosen error, so every
    /// [`GrammarError`] variant is classified through the real admission path.
    /// Counts its calls, so a test can prove a compile did not happen.
    struct FailingBackend {
        error: GrammarError,
        compiles: AtomicUsize,
    }

    impl FailingBackend {
        fn new(error: GrammarError) -> Self {
            Self {
                error,
                compiles: AtomicUsize::new(0),
            }
        }
    }

    impl GrammarBackend for FailingBackend {
        fn compile(&self, _payload: &GrammarPayload) -> Result<Box<dyn Matcher>, GrammarError> {
            self.compiles.fetch_add(1, Ordering::Relaxed);
            Err(self.error.clone())
        }

        fn allocate_mask(&self) -> TokenMask {
            TokenMask::new_disallow_all(VOCAB)
        }
    }

    /// `MatcherSession` is not `Debug`, so the Ok side is discarded before
    /// asserting on the error.
    fn admit_failing(error: GrammarError) -> GrammarAdmissionError {
        GrammarRuntime::new(Arc::new(FailingBackend::new(error)))
            .admit(&token_seq_spec(&[1]))
            .err()
            .expect("this backend never compiles")
    }

    /// Read a wire frame and admit it, the way a host binding does: both failures
    /// land in one error type.
    fn admit_frame(bytes: &[u8]) -> Result<(), GrammarAdmissionError> {
        let payload = GrammarPayload::from_slice(bytes)?;
        runtime().admit(&payload).map(|_| ())
    }

    #[test]
    fn an_admitted_payload_returns_the_session_that_enforces_it() {
        let mut session = runtime().admit(&token_seq_spec(&[1, 2])).expect("admits");
        session.fill();
        assert!(session.mask().is_allowed(TokenId(1)));
    }

    #[test]
    fn admission_compiles_once_per_distinct_payload() {
        let mut runtime = runtime();
        let payload = token_seq_spec(&[1, 2]);
        runtime.admit(&payload).expect("first");
        runtime.admit(&payload).expect("second");
        assert_eq!(
            runtime.cache_stats(),
            CacheStats {
                hits: 1,
                misses: 1,
                ..CacheStats::default()
            }
        );
    }

    #[test]
    fn a_cached_template_does_not_bypass_gate_validation() {
        let mut runtime = runtime();
        let valid = token_seq_spec(&[1, 2]);
        runtime.admit(&valid).expect("warm cache");

        let mut invalid = valid;
        let GrammarPayload::Xgrammar { gate, .. } = &mut invalid;
        gate.trigger = vec![TokenId(VOCAB.get())];
        let result = runtime.admit(&invalid);
        assert!(matches!(result, Err(GrammarAdmissionError::Reject(_))));
    }

    #[test]
    fn a_future_schema_version_is_a_protocol_error() {
        let mut payload = token_seq_spec(&[1]);
        let GrammarPayload::Xgrammar { schema_version, .. } = &mut payload;
        *schema_version += 1;

        // The backend itself compiles this document — it never reads the version.
        // Failing closed is the runtime's doing, not a backend's.
        assert!(TokenSeqBackend::new(VOCAB).compile(&payload).is_ok());

        let error = runtime().admit(&payload).err().expect("rejected");
        assert_eq!(
            error,
            ProtocolError::SchemaVersion {
                found: XGRAMMAR_SCHEMA_VERSION + 1,
                expected: XGRAMMAR_SCHEMA_VERSION,
            }
            .into()
        );
    }

    #[test]
    fn a_form_the_backend_lacks_is_a_protocol_error() {
        let error = admit_failing(GrammarError::Unsupported {
            backend: "token-seq",
            reason: "no such node kind".into(),
        });
        assert!(matches!(
            error,
            GrammarAdmissionError::Protocol(ProtocolError::UnsupportedForm {
                backend: "token-seq",
                ..
            })
        ));
    }

    #[test]
    fn a_grammar_that_does_not_compile_is_a_reject() {
        let error = admit_failing(GrammarError::Compile("bad schema".into()));
        assert!(matches!(
            error,
            GrammarAdmissionError::Reject(CompileRejectReason::Uncompilable(_))
        ));
    }

    #[test]
    fn a_refusal_keeps_the_reason_without_the_compiler_log_location() {
        let error = admit_failing(GrammarError::Compile(
            "xgrammar StructuralTag compilation failed: [01:04:47] \
             external/+http_archive+xgrammar/cpp/json_schema_converter.cc:6382: \
             \"enum\" takes dispatch priority over sibling \"type\", which would drop it\n"
                .into(),
        ));
        assert_eq!(
            error.to_string(),
            "grammar does not compile: xgrammar StructuralTag compilation failed: \
             \"enum\" takes dispatch priority over sibling \"type\", which would drop it\n"
        );
    }

    #[test]
    fn a_refusal_without_a_log_location_is_unchanged() {
        for reason in [
            "unsupported schema keyword: patternProperties",
            "enum [1, 2] at a: b",
            "[01:04:47] no file here",
            "enum [\"[12:00:00] k:1: v\"] at a",
            "enum [1] a:2: b",
        ] {
            let error = admit_failing(GrammarError::Compile(reason.into()));
            assert_eq!(
                error.to_string(),
                format!("grammar does not compile: {reason}")
            );
        }
    }

    #[test]
    fn a_matcher_fault_while_compiling_is_internal() {
        let error = admit_failing(GrammarError::Matcher("dead state".into()));
        assert!(matches!(
            error,
            GrammarAdmissionError::Internal(GrammarInternalError::CompileFaulted(_))
        ));
    }

    #[test]
    fn a_failed_compile_is_reported_again_without_recompiling() {
        let backend = Arc::new(FailingBackend::new(GrammarError::Compile(
            "bad schema".into(),
        )));
        let mut runtime = GrammarRuntime::new(Arc::clone(&backend) as Arc<dyn GrammarBackend>);
        let payload = token_seq_spec(&[1]);

        let first = runtime.admit(&payload).err().expect("never compiles");
        assert_eq!(runtime.lookup(&payload), Lookup::Failed(first.clone()));
        let second = runtime.admit(&payload).err().expect("still fails");

        assert_eq!(first, second, "a remembered failure routes the same way");
        assert_eq!(
            backend.compiles.load(Ordering::Relaxed),
            1,
            "the second request must not pay for the compile again"
        );
    }

    #[test]
    fn remembered_failures_stay_bounded() {
        // Distinct bad payloads would otherwise pin their tag bytes without limit.
        let backend = Arc::new(FailingBackend::new(GrammarError::Compile("bad".into())));
        let mut runtime = GrammarRuntime::new(backend);
        for token in 0..u32::try_from(TEMPLATE_CACHE_CAPACITY + 8).expect("small") {
            drop(runtime.admit(&token_seq_spec(&[token])));
        }
        assert!(runtime.cached_failures() <= TEMPLATE_CACHE_CAPACITY);
    }

    #[test]
    fn the_version_gate_holds_on_the_split_path() {
        // A host driving lookup/compile/insert itself must not be able to slip a
        // document from another version past the gate `admit` applies.
        let mut payload = token_seq_spec(&[1]);
        let GrammarPayload::Xgrammar { schema_version, .. } = &mut payload;
        *schema_version += 1;

        let mut runtime = runtime();
        assert!(matches!(
            runtime.lookup(&payload),
            Lookup::Failed(GrammarAdmissionError::Protocol(
                ProtocolError::SchemaVersion { .. }
            ))
        ));
        assert!(matches!(
            runtime.compiler().compile(&payload),
            Err(GrammarAdmissionError::Protocol(
                ProtocolError::SchemaVersion { .. }
            ))
        ));
    }

    #[test]
    fn a_well_formed_frame_admits() {
        let bytes = serde_json::to_vec(&token_seq_spec(&[1, 2])).expect("serializes");
        assert!(admit_frame(&bytes).is_ok());
    }

    #[test]
    fn an_oversized_frame_is_a_reject() {
        let oversized = vec![b' '; MAX_PAYLOAD_BYTES + 1];
        assert!(matches!(
            admit_frame(&oversized),
            Err(GrammarAdmissionError::Reject(
                CompileRejectReason::TooLarge { .. }
            ))
        ));
    }

    #[test]
    fn an_unreadable_frame_is_a_protocol_error() {
        assert!(matches!(
            admit_frame(br#"{"llguidance":{}}"#),
            Err(GrammarAdmissionError::Protocol(
                ProtocolError::MalformedFrame(_)
            ))
        ));
    }
}
