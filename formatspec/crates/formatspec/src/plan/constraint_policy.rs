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

//! The constraint policy: how strictly a plan holds a declared schema, a tool's
//! arguments or a `response_format`.

use std::{fmt, str::FromStr};

/// How strictly a plan holds a declared schema: a tool's parameters under the
/// tool-call policy, a `response_format`'s schema under the response-format
/// policy.
///
/// A schema's effective `strict` decides its grammar. A strict schema is held
/// as declared. A non-strict one is held to the loosest shape its position
/// allows: a tool call to its envelope, its declared name with any JSON object
/// as arguments, and a response to any JSON value. The `force_*` values ignore
/// the request's `strict`; the `default_*` values honor it and decide what an
/// absent one means. `_best_effort` serves a strict schema the grammar cannot
/// hold exactly with what it can hold; `_reject_unsupported` refuses the
/// request, which the host enforces from
/// [`reject_unsupported`](Self::reject_unsupported).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ConstraintPolicy {
    /// No grammar holds the schema: a tool call is still parsed, but nothing
    /// constrains it, so `tool_choice: "required"` cannot force one.
    ForceUnconstrained,
    /// Every schema is non-strict, whatever its `strict`.
    ForceStrictFalse,
    /// Every schema is strict, whatever its `strict`, and held best effort.
    ForceStrictTrueAndBestEffort,
    /// Every schema is strict, whatever its `strict`, and held or the request
    /// refused.
    ForceStrictTrueAndRejectUnsupported,
    /// A schema is strict only if its `strict` is true, and held best effort.
    DefaultStrictFalseAndBestEffort,
    /// A schema is strict only if its `strict` is true, and held or the request
    /// refused.
    DefaultStrictFalseAndRejectUnsupported,
    /// A schema is strict unless its `strict` is false, and held best effort.
    DefaultStrictTrueAndBestEffort,
    /// A schema is strict unless its `strict` is false, and held or the request
    /// refused.
    DefaultStrictTrueAndRejectUnsupported,
}

impl ConstraintPolicy {
    /// Every policy.
    pub const ALL: [ConstraintPolicy; 8] = [
        ConstraintPolicy::ForceUnconstrained,
        ConstraintPolicy::ForceStrictFalse,
        ConstraintPolicy::ForceStrictTrueAndBestEffort,
        ConstraintPolicy::ForceStrictTrueAndRejectUnsupported,
        ConstraintPolicy::DefaultStrictFalseAndBestEffort,
        ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported,
        ConstraintPolicy::DefaultStrictTrueAndBestEffort,
        ConstraintPolicy::DefaultStrictTrueAndRejectUnsupported,
    ];

    /// The value as the command line spells it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ConstraintPolicy::ForceUnconstrained => "force_unconstrained",
            ConstraintPolicy::ForceStrictFalse => "force_strict_false",
            ConstraintPolicy::ForceStrictTrueAndBestEffort => "force_strict_true_and_best_effort",
            ConstraintPolicy::ForceStrictTrueAndRejectUnsupported => {
                "force_strict_true_and_reject_unsupported"
            }
            ConstraintPolicy::DefaultStrictFalseAndBestEffort => {
                "default_strict_false_and_best_effort"
            }
            ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported => {
                "default_strict_false_and_reject_unsupported"
            }
            ConstraintPolicy::DefaultStrictTrueAndBestEffort => {
                "default_strict_true_and_best_effort"
            }
            ConstraintPolicy::DefaultStrictTrueAndRejectUnsupported => {
                "default_strict_true_and_reject_unsupported"
            }
        }
    }

    /// A schema's effective `strict` under this policy, given the `strict` the
    /// request declared for it, `None` when it declared none.
    #[must_use]
    pub fn resolve_strict(self, requested: Option<bool>) -> bool {
        match self {
            ConstraintPolicy::ForceStrictTrueAndBestEffort
            | ConstraintPolicy::ForceStrictTrueAndRejectUnsupported => true,
            ConstraintPolicy::ForceStrictFalse => false,
            ConstraintPolicy::ForceUnconstrained
            | ConstraintPolicy::DefaultStrictFalseAndBestEffort
            | ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported => {
                requested.unwrap_or(false)
            }
            ConstraintPolicy::DefaultStrictTrueAndBestEffort
            | ConstraintPolicy::DefaultStrictTrueAndRejectUnsupported => requested.unwrap_or(true),
        }
    }

    /// Whether no grammar holds a schema at all.
    #[must_use]
    pub fn is_unconstrained(self) -> bool {
        self == ConstraintPolicy::ForceUnconstrained
    }

    /// Whether a strict schema the grammar cannot hold exactly refuses the
    /// request rather than being served best effort.
    #[must_use]
    pub fn reject_unsupported(self) -> bool {
        matches!(
            self,
            ConstraintPolicy::ForceStrictTrueAndRejectUnsupported
                | ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported
                | ConstraintPolicy::DefaultStrictTrueAndRejectUnsupported
        )
    }
}

impl fmt::Display for ConstraintPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A spelling no constraint policy has.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown constraint policy {0:?}; available: {available}", available = available())]
pub struct UnknownConstraintPolicy(pub String);

fn available() -> String {
    ConstraintPolicy::ALL
        .iter()
        .map(|policy| policy.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

impl FromStr for ConstraintPolicy {
    type Err = UnknownConstraintPolicy;

    /// Reads the spelling exactly: no case folding, no trimming.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        ConstraintPolicy::ALL
            .into_iter()
            .find(|policy| policy.as_str() == value)
            .ok_or_else(|| UnknownConstraintPolicy(value.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `resolve_strict` over every policy and every declared `strict`.
    #[test]
    fn resolve_strict_covers_every_policy_and_declared_strict() {
        use ConstraintPolicy::*;
        // (policy, strict for `true`, `false`, absent)
        let table = [
            (ForceUnconstrained, true, false, false),
            (ForceStrictFalse, false, false, false),
            (ForceStrictTrueAndBestEffort, true, true, true),
            (ForceStrictTrueAndRejectUnsupported, true, true, true),
            (DefaultStrictFalseAndBestEffort, true, false, false),
            (DefaultStrictFalseAndRejectUnsupported, true, false, false),
            (DefaultStrictTrueAndBestEffort, true, false, true),
            (DefaultStrictTrueAndRejectUnsupported, true, false, true),
        ];
        assert_eq!(table.len(), ConstraintPolicy::ALL.len());
        for (policy, when_true, when_false, when_absent) in table {
            assert_eq!(policy.resolve_strict(Some(true)), when_true, "{policy}");
            assert_eq!(policy.resolve_strict(Some(false)), when_false, "{policy}");
            assert_eq!(policy.resolve_strict(None), when_absent, "{policy}");
        }
    }

    #[test]
    fn only_the_reject_values_reject_unsupported() {
        let rejecting: Vec<_> = ConstraintPolicy::ALL
            .into_iter()
            .filter(|policy| policy.reject_unsupported())
            .map(ConstraintPolicy::as_str)
            .collect();
        assert_eq!(
            rejecting,
            [
                "force_strict_true_and_reject_unsupported",
                "default_strict_false_and_reject_unsupported",
                "default_strict_true_and_reject_unsupported",
            ]
        );
    }

    #[test]
    fn every_value_round_trips_through_its_spelling() {
        for policy in ConstraintPolicy::ALL {
            assert_eq!(policy.as_str().parse::<ConstraintPolicy>(), Ok(policy));
            assert_eq!(policy.to_string(), policy.as_str());
        }
    }

    #[test]
    fn an_unknown_spelling_is_refused_with_the_legal_ones() {
        for wrong in ["", "Force_Unconstrained", " force_unconstrained", "strict"] {
            let error = wrong
                .parse::<ConstraintPolicy>()
                .expect_err("not a policy's spelling");
            assert_eq!(error, UnknownConstraintPolicy(wrong.to_string()));
            let message = error.to_string();
            for policy in ConstraintPolicy::ALL {
                assert!(message.contains(policy.as_str()), "{message}");
            }
        }
    }
}
