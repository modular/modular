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

//! Errors from grammar compilation and matching.

use thiserror::Error;

/// A grammar-compilation or matcher failure. No panics live on the fill or
/// accept hot path; failures surface as these values.
///
/// The variant a backend picks is also the routing class a host sees: a
/// compiler's message cannot be classified after the fact.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GrammarError {
    /// The spec failed to compile (bad schema, malformed grammar). Routes to a reject.
    #[error("grammar failed to compile: {0}")]
    Compile(String),

    /// This backend does not implement this spec form, so it refuses rather than
    /// generating unconstrained. Routes to a deployment error, not a reject.
    #[error("backend {backend} does not support this spec: {reason}")]
    Unsupported {
        backend: &'static str,
        reason: String,
    },

    /// A matcher operation failed (e.g. rollback past origin, dead state). A
    /// backend raising this during compile is an engine fault, not a bad request.
    #[error("matcher error: {0}")]
    Matcher(String),
}
