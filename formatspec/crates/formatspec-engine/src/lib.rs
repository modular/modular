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

//! The engine-side constrained-decoding contract.
//!
//! The host authors a [`GrammarPayload`]; this crate compiles it into a
//! [`Matcher`], fills a packed [`TokenMask`] each step, and applies it with the
//! engine-owned kernel [`apply_mask_inplace_f32`], kept off the backend trait so
//! the mask stays graph-resident. The payload is opaque: the production backend
//! forwards its bytes to the grammar compiler verbatim, never rebuilding them
//! into a typed tree.

mod admission;
mod backend;
mod error;
mod mask;
#[cfg(any(test, feature = "test-util"))]
mod reference;
mod runtime;
mod vocab;
mod wire_decode;

pub use admission::{
    CompileRejectReason, GrammarAdmissionError, GrammarInternalError, ProtocolError,
};
pub use backend::{Accepted, GrammarBackend, Matcher, MatcherStatus};
pub use error::GrammarError;
// Re-export the wire contract the engine surfaces so engine callers need one
// import.
pub use formatspec_wire::{
    DecodeError, Gate, GrammarPayload, StructuralTag, TokenId, VocabInfo, VocabSize,
};
pub use mask::{TokenMask, apply_mask_inplace_f32};
#[cfg(any(test, feature = "test-util"))]
pub use reference::{TokenSeqBackend, token_seq_spec};
pub use runtime::{
    CacheStats, FAILURE_TTL, GrammarCompiler, GrammarRuntime, Lookup, MatcherSession,
    TEMPLATE_CACHE_CAPACITY,
};
pub use vocab::{validate_vocab, vocab_fingerprint, vocab_from_flat};
pub use wire_decode::{
    DecodedPayload, XGRAMMAR_SCHEMA_VERSION, check_schema_depths, decode_payload,
};
