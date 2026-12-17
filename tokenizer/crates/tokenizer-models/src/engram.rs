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
//! Engram's first-seen compressed ids, using the reference tokenizers normalizers.

use std::{collections::HashMap, sync::OnceLock};

use tokenizer_core::families::deepseek_v41::DEEPSEEK_V41;
use tokenizers::{
    NormalizedString, Normalizer,
    normalizers::{
        Lowercase, NFD, NFKC, Replace, Sequence, Strip, StripAccents, replace::ReplacePattern,
    },
};

pub const MAP_SHA256: &str = "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481";

#[derive(Debug)]
pub struct CompressedTokenMap {
    pub map: Vec<u32>,
    pub size: u32,
}

fn normalizer() -> Sequence {
    Sequence::new(vec![
        NFKC.into(),
        NFD.into(),
        StripAccents.into(),
        Lowercase.into(),
        Replace::new(ReplacePattern::Regex("[ \t\r\n]+".into()), " ")
            .expect("fixed regex")
            .into(),
        Replace::new(ReplacePattern::Regex("^ $".into()), "\u{e000}")
            .expect("fixed regex")
            .into(),
        Strip::new(true, true).into(),
        Replace::new("\u{e000}", " ")
            .expect("literal sentinel")
            .into(),
    ])
}

fn build_map(mut row: impl FnMut(u32) -> (String, String), len: u32) -> CompressedTokenMap {
    let normalizer = normalizer();
    let mut keys = HashMap::new();
    let mut map = Vec::with_capacity(len as usize);
    for id in 0..len {
        let (text, raw) = row(id);
        let key = if text.contains('\u{fffd}') {
            raw
        } else {
            let mut normalized = NormalizedString::from(text.as_str());
            normalizer
                .normalize(&mut normalized)
                .expect("fixed normalizer");
            let key = normalized.get();
            if key.is_empty() { text } else { key.to_owned() }
        };
        let next = keys.len() as u32;
        map.push(*keys.entry(key).or_insert(next));
    }
    CompressedTokenMap {
        map,
        size: keys.len() as u32,
    }
}

/// Returns the V4.1 map once per process. Its 129,280 rows map into 99,092 ids.
#[must_use]
pub fn deepseek_v41_token_map() -> &'static CompressedTokenMap {
    static MAP: OnceLock<CompressedTokenMap> = OnceLock::new();
    MAP.get_or_init(|| {
        let tok = DEEPSEEK_V41.load();
        // Recover the raw ByteLevel spelling, not lossy UTF-8, for partial-byte rows.
        let mut alphabet = ['\0'; 256];
        let mut escaped = 0;
        for byte in 0..=255u8 {
            alphabet[byte as usize] = match byte {
                b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => char::from(byte),
                _ => {
                    let c = char::from_u32(256 + escaped).expect("ByteLevel alphabet");
                    escaped += 1;
                    c
                }
            };
        }
        let map = build_map(
            |id| {
                let text = tok.decode_with(&[id], false);
                let raw = tok
                    .token_bytes(id)
                    .iter()
                    .map(|b| alphabet[*b as usize])
                    .collect();
                (text, raw)
            },
            DEEPSEEK_V41.id_upper_bound(),
        );
        assert_eq!(map.size, 99_092, "Engram compressed vocabulary");
        map
    })
}

/// Rebuilds from a checkpoint backend for a row-for-row differential.
#[must_use]
pub fn compressed_token_map_from_backend(backend: &tokenizers::Tokenizer) -> CompressedTokenMap {
    build_map(
        |id| {
            (
                backend.decode(&[id], false).expect("backend decode"),
                backend.id_to_token(id).expect("dense vocabulary"),
            )
        },
        backend.get_vocab_size(true) as u32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn map_matches_every_int32_le_byte_of_the_python_sha_golden() {
        let map = deepseek_v41_token_map();
        assert_eq!(map.map.len(), 129_280);
        assert_eq!(map.size, 99_092);
        let bytes = map
            .map
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>();
        // The generator asserts SHA-256 == MAP_SHA256 before writing this artifact.
        assert_eq!(
            bytes.as_slice(),
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/testdata/deepseek_v41_engram.bin"
            ))
        );
        for (id, new_id) in [(2, 2), (128799, 98611), (129264, 99076)] {
            assert_eq!(map.map[id], new_id);
        }
        for text in ["The", " The", " the"] {
            let ids = DEEPSEEK_V41.load().encode(text, None);
            assert_eq!(ids.len(), 1);
            assert_eq!(map.map[ids[0] as usize], 237);
        }
    }

    /// FIPS 180-4 SHA-256, so the digest gate needs no dependency.
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let mut padded = data.to_vec();
        padded.push(0x80);
        while padded.len() % 64 != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
        for block in padded.as_chunks::<64>().0 {
            let mut w = [0u32; 64];
            for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
                w[i] = u32::from_be_bytes(*word);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let mut v = h;
            for i in 0..64 {
                let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
                let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
                let t1 = v[7]
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
                let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
                let t2 = s0.wrapping_add(maj);
                v = [
                    t1.wrapping_add(t2),
                    v[0],
                    v[1],
                    v[2],
                    v[3].wrapping_add(t1),
                    v[4],
                    v[5],
                    v[6],
                ];
            }
            for (a, b) in h.iter_mut().zip(v) {
                *a = a.wrapping_add(b);
            }
        }
        h.iter().map(|word| format!("{word:08x}")).collect()
    }

    #[test]
    fn the_sha256_helper_matches_a_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn the_computed_map_hashes_to_the_python_digest() {
        let bytes = deepseek_v41_token_map()
            .map
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(sha256_hex(&bytes), MAP_SHA256);
    }
}
