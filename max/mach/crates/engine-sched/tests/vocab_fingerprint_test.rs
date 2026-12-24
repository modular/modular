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
//! Tests for [`engine_sched::vocab_fingerprint`].
//!
//! `GetModelInfo` publishes this so a client can compare its own vocabulary
//! against the engine's, so it must be stable for one model and must move
//! whenever the table it describes would.

use engine_sched::vocab_fingerprint;

/// A model whose family the tokenizer can recover bytes for.
const GEMMA4: &str = "google/gemma-4-12B-it";

/// This value is what the orchestrator's capability gate compares, so a change to
/// it is a cross-repo event rather than a test to re-bless.
#[test]
fn the_gemma4_fingerprint_is_the_published_one() {
    use std::fmt::Write;

    let digest = vocab_fingerprint(GEMMA4, &[1]).expect("gemma4 has a vocabulary");
    let hex = digest.iter().fold(String::new(), |mut hex, byte| {
        write!(hex, "{byte:02x}").expect("a String write cannot fail");
        hex
    });
    assert_eq!(
        hex,
        "c4da33417dfd067c713c9341ab040dd4f3230771f2721afe12bf386ba5cf9412"
    );
}

#[test]
fn the_same_model_fingerprints_the_same_way() {
    let first = vocab_fingerprint(GEMMA4, &[1]).expect("gemma4 has a vocabulary");
    let second = vocab_fingerprint(GEMMA4, &[1]).expect("gemma4 has a vocabulary");
    assert_eq!(first, second);
}

#[test]
fn changing_the_stop_ids_does_not_change_the_fingerprint() {
    // Termination config stays outside the digest: a stop-list disagreement
    // fails visibly, while the digest guards the silent id-meaning mismatch,
    // and a client cannot always name a single canonical stop id.
    let one = vocab_fingerprint(GEMMA4, &[1]).expect("gemma4 has a vocabulary");
    let two = vocab_fingerprint(GEMMA4, &[2]).expect("gemma4 has a vocabulary");
    assert_eq!(one, two);
}

#[test]
fn a_model_without_byte_recovery_has_no_fingerprint() {
    // No table means nothing to fingerprint, and the engine reports no grammar
    // support rather than publishing a digest of a vocabulary it guessed.
    assert!(vocab_fingerprint("", &[1]).is_none());
    assert!(vocab_fingerprint("not-a-model-this-engine-knows", &[1]).is_none());
}
