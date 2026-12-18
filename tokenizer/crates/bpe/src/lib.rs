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
//! Byte Pair Encoding (BPE) implementation for efficient text tokenization.
//!
//! Two engines live here -- length-optimal backtracking
//! ([`byte_pair_encoding`]) and rank-priority merging ([`applicative`]) -- and
//! the machinery they share, which is where most of their cost is:
//!
//! - [`hash`]: folded-multiply hashing of short pieces and of id pairs.
//! - [`token_table`]: id -> bytes, flat, for both engines and for the
//!   byte-level view a consumer reads.
//! - [`token_index`]: bytes -> id, verified against the table.
//! - [`pair_table`]: a pair of ids -> what the merge list says about it.
//! - [`host`]: the machine's cache hierarchy, so a size can be derived from
//!   the host rather than written down.
//! - [`row_spans`]: where a long piece may be cut into pieces a cache can
//!   hold, proven from the rows rather than from a family's regex.
//! - [`blob`]: the one compiled form both engines are loaded from, and the
//!   compiler that writes it; [`artifact`] reads a checkpoint into the source
//!   that compiler takes. Together they move every table the engines index out
//!   of process start and into the build.
//!
//! Neither engine owns a piece cache. What one pre-token costs is dominated by
//! the lookup in front of the merges, and a cache for it memoizes a pure
//! function of (piece bytes, vocabulary), so it belongs to the caller's
//! per-thread session and is shared by both engines rather than reimplemented
//! inside each.
//!
//! This crate is the machinery under one axis of the `tokenizer` crate's five,
//! and it is deliberately model-agnostic: [`engine::Engine`] names a
//! vocabulary, a piece, a workspace and an output buffer and says nothing
//! about merges, so a Unigram or WordPiece engine implements it and inherits
//! the cache, the workspace, the segmenters and parallel encode unchanged. The
//! design record for all five axes, and the argument for each component's
//! shape, is `tokenizer/docs/architecture.md`; the measurement that fixed each
//! constant is `tokenizer/docs/benchmarks-and-verification.md`.
pub mod applicative;
pub mod artifact;
pub mod backtrack_encoder;
pub mod bitfield;
pub mod blob;
pub mod byte_level;
pub mod byte_pair_encoding;
pub mod engine;
pub mod hash;
pub mod host;
pub mod pair_table;
pub mod piece_cache;
pub mod row_spans;
pub mod token_index;
pub mod token_table;
pub mod workspace;

pub use blob::Blob;
pub use engine::Engine;
pub use host::Host;
pub use token_table::TokenTable;
pub use workspace::Workspace;
