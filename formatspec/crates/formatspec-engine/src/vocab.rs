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

//! What a vocabulary has to be for a grammar backend to index it, and the digest
//! two processes compare to agree they hold the same one.
//!
//! Building a [`VocabInfo`] is the caller's job. A token's true bytes are not
//! its surface, and recovering them is a tokenizer's work — a host that has one
//! already knows the answer, and a host that does not (an engine handed token
//! ids and a weights directory) reads it out of the model's files. Either way
//! the answer arrives here; it is not derived here.

use std::collections::HashSet;

use formatspec_wire::{TokenId, VocabInfo, VocabSize};
use sha2::{Digest, Sha256};

use crate::error::GrammarError;

/// The byte a special token's entry carries in front of its content in the
/// fingerprinted table.
///
/// It is not a byte any token's true bytes can begin with, which is the point: a
/// special token is one no byte-level grammar may match, and the mark keeps it
/// distinguishable from an ordinary token that happens to spell the same text.
const SPECIAL_MARKER: u8 = 0xFF;

/// A digest over the vocabulary facts grammar enforcement depends on, so two
/// processes can agree they hold the same vocabulary before one of them trusts a
/// mask the other computed.
///
/// A mask is a statement about token ids, and it means nothing unless both sides
/// agree what each id's bytes are. So the digest covers every token's bytes, not
/// just the count: a vocabulary that renamed one token would otherwise pass.
///
/// SHA-256 over, in order:
///
/// 1. Each id ascending: id (u32 LE), byte length (u32 LE), bytes — prefixed with
///    a marker byte when the id is special.
/// 2. Each special ascending: id (u32 LE), content length (u32 LE), content.
///
/// The legs overlap deliberately: leg 1 fixes what a mask bit means, leg 2 fixes
/// which ids are beyond a grammar's reach, and a vocabulary can differ in the
/// second while agreeing on the first.
///
/// Termination config is deliberately NOT hashed. The digest guards the silent
/// failure — a mask or a marker meaning different things on the two sides — and
/// every input for that is owned by the vocabulary table. A stop-list
/// disagreement fails visibly (wrong finish_reason, wrong lengths), and hashing
/// an eos id would force every host to source one, which multi-terminator
/// models cannot do canonically.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    reason = "ids and token byte lengths fit in u32 by construction"
)]
pub fn vocab_fingerprint(vocab: &VocabInfo) -> [u8; 32] {
    let special_ids: HashSet<TokenId> = vocab.specials.iter().map(|&(id, _)| id).collect();
    let mut hasher = Sha256::new();
    for (index, bytes) in vocab.encoded_vocab.iter().enumerate() {
        let id = TokenId(index as u32);
        let is_special = special_ids.contains(&id);
        hasher.update(id.get().to_le_bytes());
        hasher.update(((bytes.len() + usize::from(is_special)) as u32).to_le_bytes());
        if is_special {
            hasher.update([SPECIAL_MARKER]);
        }
        hasher.update(bytes);
    }

    // The digest must not depend on the order a host happened to build `specials`
    // in, and nothing enforces one: `formatspec-wire` documents no ordering
    // invariant and `validate_vocab` does not check for one. This sort is the
    // only thing making the digest order-independent.
    let mut specials: Vec<&(TokenId, Vec<u8>)> = vocab.specials.iter().collect();
    specials.sort_unstable_by_key(|(id, _)| id.get());
    for (id, content) in specials {
        hasher.update(id.get().to_le_bytes());
        hasher.update((content.len() as u32).to_le_bytes());
        hasher.update(content);
    }

    hasher.finalize().into()
}

/// Cut a flat vocabulary table back into a [`VocabInfo`]: every token's true
/// bytes concatenated in id order, `lens` cutting them back into rows, and the
/// ids no byte-level grammar may match listed separately.
///
/// `None` when the rows do not tile the table exactly — overrunning it, or
/// stopping short and leaving bytes no row claims — or when a special id falls
/// outside it, which would leave the mark on no token. Both directions matter:
/// a digest taken over a prefix is still a digest, and the two processes
/// comparing it have no way to tell it apart from a real disagreement.
///
/// Public because a host that already holds the flat form must not recover the
/// rows a second time: a second recovery is the disagreement
/// [`vocab_fingerprint`] exists to catch.
pub fn vocab_from_flat(flat: &[u8], lens: &[u32], specials: &[u32]) -> Option<VocabInfo> {
    let mut encoded_vocab = Vec::with_capacity(lens.len());
    let mut at = 0usize;
    for &len in lens {
        let end = at + len as usize;
        encoded_vocab.push(flat.get(at..end)?.to_vec());
        at = end;
    }
    if at != flat.len() {
        return None;
    }
    let specials = specials
        .iter()
        .map(|&id| {
            let bytes = encoded_vocab.get(id as usize)?.clone();
            Some((TokenId(id), bytes))
        })
        .collect::<Option<Vec<_>>>()?;
    // Termination ids are deliberately absent: `vocab_fingerprint` hashes the
    // vocabulary surface only, and a flat table carries no termination config.
    Some(VocabInfo {
        vocab_size: VocabSize(u32::try_from(encoded_vocab.len()).ok()?),
        encoded_vocab,
        eos_token_ids: Vec::new(),
        specials,
    })
}

/// Check the sizing invariants a grammar backend indexes by.
///
/// The host builds [`VocabInfo`] field by field, so a disagreement would reach
/// mask time as an out-of-bounds read or a mask allowing forbidden tokens.
///
/// # Errors
///
/// [`GrammarError::Compile`] naming the disagreeing field.
pub fn validate_vocab(info: &VocabInfo) -> Result<(), GrammarError> {
    let size = info.vocab_size.as_usize();
    if info.encoded_vocab.len() != size {
        return Err(GrammarError::Compile(format!(
            "vocab: encoded_vocab has {} entries but vocab_size is {size}",
            info.encoded_vocab.len()
        )));
    }
    if let Some(id) = info.eos_token_ids.iter().find(|t| t.index() >= size) {
        return Err(GrammarError::Compile(format!(
            "vocab: eos id {id} is out of range for vocab_size {size}"
        )));
    }
    if let Some((id, _)) = info.specials.iter().find(|(t, _)| t.index() >= size) {
        return Err(GrammarError::Compile(format!(
            "vocab: special id {id} is out of range for vocab_size {size}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use formatspec_wire::VocabSize;

    use super::*;

    fn vocab(rows: &[&[u8]], specials: &[u32], eos: u32) -> VocabInfo {
        VocabInfo {
            encoded_vocab: rows.iter().map(|r| r.to_vec()).collect(),
            vocab_size: VocabSize(rows.len() as u32),
            eos_token_ids: vec![TokenId(eos)],
            specials: specials
                .iter()
                .map(|&id| (TokenId(id), rows[id as usize].to_vec()))
                .collect(),
        }
    }

    /// The digest is a wire contract, so its value is pinned rather than merely
    /// recomputed: an implementation agreeing with itself would pass either way.
    #[test]
    fn the_fingerprint_is_the_value_both_sides_compare() {
        let info = vocab(
            &[b"a", b" a", b"\n", "\u{20ac}".as_bytes(), b"<eos>"],
            &[4],
            4,
        );
        let hex = vocab_fingerprint(&info)
            .iter()
            .fold(String::new(), |mut acc, b| {
                use std::fmt::Write as _;
                let _ = write!(acc, "{b:02x}");
                acc
            });
        assert_eq!(
            hex,
            "1d3416c03c0224c0149dc0f50f6283a4ad57301d7b216d7c4f70ac11bb732c4e"
        );
    }

    /// Each leg of the definition is hashed, so a vocabulary differing in any of
    /// them fingerprints differently. Without this a leg could be dropped and
    /// the pinned value above would still hold.
    #[test]
    fn every_leg_of_the_definition_changes_the_digest() {
        let rows: &[&[u8]] = &[b"a", b" a", b"\n", "\u{20ac}".as_bytes(), b"<eos>"];
        let baseline = vocab_fingerprint(&vocab(rows, &[4], 4));

        assert_eq!(
            vocab_fingerprint(&vocab(rows, &[4], 3)),
            baseline,
            "termination config must NOT move the digest; it is not vocabulary"
        );
        assert_ne!(
            vocab_fingerprint(&vocab(rows, &[], 4)),
            baseline,
            "which ids are special"
        );

        let renamed: &[&[u8]] = &[b"b", b" a", b"\n", "\u{20ac}".as_bytes(), b"<eos>"];
        assert_ne!(
            vocab_fingerprint(&vocab(renamed, &[4], 4)),
            baseline,
            "token bytes"
        );
    }

    #[test]
    fn validate_rejects_a_vocabulary_a_backend_would_index_past() {
        let mut info = vocab(&[b"a"], &[], 0);
        info.vocab_size = VocabSize(2);
        assert!(validate_vocab(&info).is_err());
    }

    /// The two ways into the digest must agree: a host across the FFI hands in a
    /// flat table, a host in this workspace builds the vocabulary directly. A
    /// recovery differing by one row would surface only as an engine refusing a
    /// request nobody could explain.
    #[test]
    fn a_flat_table_digests_the_same_as_the_vocabulary_it_describes() {
        let rows: &[&[u8]] = &[b"a", b" a", b"\n", "\u{20ac}".as_bytes(), b"<eos>"];
        let flat: Vec<u8> = rows.concat();
        let lens: Vec<u32> = rows.iter().map(|r| r.len() as u32).collect();

        let recovered = vocab_from_flat(&flat, &lens, &[4]).expect("rows that tile the table");
        assert_eq!(
            vocab_fingerprint(&recovered),
            vocab_fingerprint(&vocab(rows, &[4], 4)),
            "the flat form carries no termination config, which the digest does not hash anyway"
        );
    }

    /// A special id past the end would leave the mark on no token, so the table
    /// is refused rather than digested as if the id were ordinary.
    #[test]
    fn a_special_id_outside_the_table_is_refused() {
        assert!(vocab_from_flat(b"ab", &[1, 1], &[2]).is_none());
    }

    /// Rows that do not tile the table are refused in both directions.
    ///
    /// Overrunning would be read past — an over-read digested into the value
    /// the two sides compare, differing per run. Stopping short is the quieter
    /// one: cutting the rows apart succeeds over a prefix, so the digest is
    /// well-formed and simply describes a vocabulary neither side holds, which
    /// reaches a gate as a mismatch on a healthy engine.
    #[test]
    fn rows_that_do_not_tile_the_table_are_refused() {
        assert!(
            vocab_from_flat(b"ab", &[1, 5], &[]).is_none(),
            "overrunning"
        );
        assert!(
            vocab_from_flat(b"abc", &[1, 1], &[]).is_none(),
            "stopping short"
        );
    }
}
