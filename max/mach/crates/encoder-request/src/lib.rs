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
//! `encoder-request` — the request front end of the multimodal encoder.
//!
//! Turns raw `OpenAI` chat-completion bytes into a parsed request ([`openai`])
//! and the media it references, in prompt order, normalized onto two orthogonal
//! axes — [`Modality`] and [`MediaSource`] ([`media`]) — so the rest of the
//! pipeline routes on `(modality, source)` and never on a wire field name.
//!
//! Pure and I/O-free: it says *which* media a request carries and in what order;
//! resolving a [`MediaSource::Url`] to bytes happens at the transport edge, not
//! here. The k-th extracted ref maps to the k-th placeholder in the token stream.

pub mod media;
pub mod openai;

pub use media::{MediaHints, MediaRef, MediaSource, Modality, content_key_material, extract};
pub use openai::{ChatCompletionRequest, Content, ImageUrl, Message, Part, VideoUrl};
