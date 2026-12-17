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

//! The grammar backend and matcher traits.
//!
//! A backend compiles a [`GrammarPayload`] into a per-request [`Matcher`]. Mask
//! application stays off the trait ([`apply_mask_inplace_f32`](crate::apply_mask_inplace_f32)):
//! the engine owns the logits layout and applies masks uniformly across
//! backends.

use formatspec_wire::{GrammarPayload, TokenId};

use crate::{error::GrammarError, mask::TokenMask};

/// What a matcher reports after any step: filling a mask, advancing, or rolling
/// back. `terminated` is the backend-defined terminal state: for the reference
/// backend it is "the fixed token sequence is consumed", and for a backend such
/// as XGrammar it follows the stop-token semantics, which are distinct from
/// whether the grammar's root document is complete.
///
/// A named struct rather than a bare `bool`, which could blur token acceptance
/// with the backend's terminal state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatcherStatus {
    /// True when the backend considers the matcher terminated. A backend with
    /// stop-token semantics may report this without the stop token having been
    /// consumed as part of the grammar's root document.
    pub terminated: bool,
}

/// What came of offering one token to a matcher.
///
/// A refusal is an answer about the model's output; an error is the backend
/// failing to give one. They are separate types because a caller that reads them
/// as the same thing goes wrong in both directions: it reports a routine refusal
/// as a failed request, or it commits a prefix against a matcher whose state
/// nobody knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accepted {
    /// The token advanced the state.
    Advanced(MatcherStatus),
    /// The grammar does not allow this token here, and the state is unchanged.
    Refused,
}

impl Accepted {
    /// True when the token advanced the state.
    #[must_use]
    pub fn is_advanced(self) -> bool {
        matches!(self, Self::Advanced(_))
    }

    /// The status of an advance, or `None` when the grammar refused.
    #[must_use]
    pub fn status(self) -> Option<MatcherStatus> {
        match self {
            Self::Advanced(status) => Some(status),
            Self::Refused => None,
        }
    }
}

/// A compiled grammar backend, built once from a vocabulary.
///
/// The backend owns per-vocab structures and compiles a [`GrammarPayload`] into
/// a per-request [`Matcher`] at its start state, ready for `fill_mask`. The
/// production backend matches the payload's backend variant and forwards its
/// bytes to the grammar compiler verbatim.
pub trait GrammarBackend: Send + Sync {
    /// Compile a grammar payload into a matcher at its start state.
    ///
    /// # Errors
    ///
    /// Returns [`GrammarError`] when the payload's backend variant is
    /// unsupported by this backend or the grammar fails to compile.
    fn compile(&self, payload: &GrammarPayload) -> Result<Box<dyn Matcher>, GrammarError>;

    /// Allocate a zeroed mask sized to this backend's vocab.
    fn allocate_mask(&self) -> TokenMask;
}

/// Per-request matcher state.
///
/// A matcher is a strictly left-to-right FSM: it advances one accepted token at
/// a time and fills the allow-mask for the next token. Stop-token termination is
/// returned by `fill_mask` and the advancing methods. The optional
/// `is_complete_without_stop_token` query separately asks whether the root
/// document matched, which some backends cannot determine.
///
/// Every method takes `&mut self`, including [`fork`](Self::fork), so a shared
/// `&dyn Matcher` can reach no state at all. That is what makes `Sync` — which a
/// serving engine needs, since it holds a matcher per in-flight request in a
/// structure it shares across threads — sound for a backend wrapping a foreign
/// handle, without any claim about that handle's own thread safety.
pub trait Matcher: Send + Sync {
    /// Fill `mask` with the tokens allowed at the current state. `mask` must come
    /// from the same backend's `allocate_mask`, matching its vocab size.
    fn fill_mask(&mut self, mask: &mut TokenMask) -> MatcherStatus;

    /// Offer one token to the matcher, advancing the state if it is allowed.
    ///
    /// # Errors
    ///
    /// Returns [`GrammarError::Matcher`] when the backend could not decide,
    /// which leaves the matcher's state unknown and the session unusable. A
    /// token the grammar merely disallows is [`Accepted::Refused`].
    fn accept_token(&mut self, token: TokenId) -> Result<Accepted, GrammarError>;

    /// Whether rollback can restore arbitrary accepted-token suffixes.
    fn supports_rollback(&self) -> bool {
        false
    }

    /// Roll back `n` accepted tokens (spec-decode reject or preemption replay).
    ///
    /// # Errors
    ///
    /// Returns [`GrammarError::Matcher`] when `n` exceeds the accepted length.
    fn rollback(&mut self, n: usize) -> Result<MatcherStatus, GrammarError>;

    /// Whether the grammar's root document is fully matched, without requiring
    /// a stop token to have been consumed. Backends without an authoritative
    /// query report `false`; a backend fault remains an error, never a positive
    /// completion verdict.
    fn is_complete_without_stop_token(&mut self) -> Result<bool, GrammarError> {
        Ok(false)
    }

    /// How many of `tokens` are accepted as a prefix, without committing.
    ///
    /// A backend that faults mid-probe reports it through
    /// [`take_fill_error`](Self::take_fill_error), because the count alone cannot
    /// say whether the prefix ended at the grammar's refusal or at a failure.
    fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize;

    /// An independent copy at the current state, sharing no mutable state with
    /// the original, so a host can walk an overlap window without disturbing the
    /// committed matcher. `None` if the backend cannot fork, and the engine
    /// treats the window as unconstrained.
    ///
    /// Takes `&mut self` although a fork only reads: see the trait's note on
    /// `Sync`.
    fn fork(&mut self) -> Option<Box<dyn Matcher>> {
        None
    }

    /// The most recent latched error, taken (cleared) so it reports once. The
    /// calls that cannot return one answer fail-safe and record here.
    fn take_fill_error(&mut self) -> Option<GrammarError> {
        None
    }

    /// Approximate host bytes of the compiled grammar behind this matcher, which
    /// its forks share. A template cache budgets against it: one tool schema's
    /// per-state token masks can run to hundreds of MB. Zero when the backend
    /// cannot tell, which leaves a byte budget unable to see the template.
    fn memory_bytes(&mut self) -> usize {
        0
    }
}
