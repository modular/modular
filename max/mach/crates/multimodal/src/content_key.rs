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
//! The media identity hash: `content_key`.

use xxhash_rust::xxh3::Xxh3;

/// The routing-stable identity of a media item: `xxh3_64(content ++ tier_le)`
/// reinterpreted as a signed `i64`.
///
/// `tier` is the size class (`max_long_side_pixel` for MiniMax-M3) folded into
/// the key so the same bytes requested at different resolutions route
/// distinctly. The hash runs over the raw request bytes, so it never depends on
/// image decoding or float preprocessing and cannot drift across torch
/// versions, CPU, or BLAS. MAX reads this same key from the request manifest
/// rather than recomputing it, so the orchestrator and engine agree on it by
/// construction.
///
/// The 8 tier bytes are appended in little-endian order through a streaming
/// hasher, which avoids copying the (image-sized) `content`. XXH3 guarantees a
/// streamed digest equals the one-shot `xxh3_64(content ++ tier_le)`; the unit
/// tests pin that invariant.
#[must_use]
pub fn content_key(content: &[u8], tier: u64) -> i64 {
    let mut hasher = Xxh3::new();
    hasher.update(content);
    hasher.update(&tier.to_le_bytes());
    hasher.digest() as i64
}

#[cfg(test)]
mod tests {
    use xxhash_rust::xxh3::xxh3_64;

    use super::*;

    fn varied_bytes(n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| (i.wrapping_mul(131).wrapping_add(7) & 0xff) as u8)
            .collect()
    }

    #[test]
    fn streaming_equals_one_shot() {
        // The streaming hasher must equal the one-shot hash over the same
        // concatenated bytes across every XXH3 length regime; this is the
        // invariant that lets `content_key` avoid copying `content`.
        for len in [0usize, 1, 8, 16, 17, 128, 200, 240, 241, 4096] {
            let bytes = varied_bytes(len);
            for tier in [0u64, 1, 2016, u64::MAX] {
                let mut payload = bytes.clone();
                payload.extend_from_slice(&tier.to_le_bytes());
                assert_eq!(
                    content_key(&bytes, tier),
                    xxh3_64(&payload) as i64,
                    "len={len} tier={tier}"
                );
            }
        }
    }

    #[test]
    fn tier_participates() {
        let b = b"some image bytes";
        assert_ne!(content_key(b, 0), content_key(b, 1));
        assert_ne!(content_key(b, 2016), content_key(b, 2017));
    }

    #[test]
    fn empty_content_is_a_function_of_tier() {
        assert_ne!(content_key(&[], 0), content_key(&[], 1));
    }
}

/// The cache/routing key for one FRAME of a video, derived from the clip's
/// [`content_key`] and the frame's SOURCE index — its display-order position
/// in the container's sample table (an element of `sample_frame_indices`'s
/// output), NOT its ordinal within the sampled set.
///
/// A clip travels as a single media item with one content key, but its frames
/// are independent embeddings: each is encoded separately and cached separately.
/// Reusing the clip key for every frame would make the engine's embedding cache
/// return frame 0's rows for the whole clip, so the model would see the first
/// frame N times.
///
/// The index must be the source index because the caches these keys feed
/// outlive a request while the sampled set's shape is wire-supplied: the same
/// bytes sampled at 4 and at 8 frames put DIFFERENT source frames at the same
/// ordinal, so ordinal-keyed entries would silently serve one request's frame
/// content to another. Source-index keys make requests at different sampling
/// densities share exactly the frames they actually have in common (the
/// embedding is density-independent: one resize plan per clip).
///
/// This lives in the shared crate, not engine-side, deliberately. Today only the
/// engine derives these keys, because the key feeds nothing but its embedding
/// cache. Once media content keys fold into KV page hashes, the ROUTER has to
/// derive byte-identical per-frame keys, or a routed prefix hit would miss for
/// every video. One implementation, reachable from both sides over the C ABI,
/// is what keeps that from becoming a silent divergence.
///
/// The mix is the `splitmix64` finalizer over the index, `XOR`ed into the clip key:
/// order-sensitive, cheap, and collision-resistant enough for a cache key. It is
/// NOT a cryptographic hash and does not need to be.
#[must_use]
pub fn frame_content_key(content_key: i64, source_frame_index: u32) -> i64 {
    let mut x = u64::from(source_frame_index).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    #[allow(clippy::cast_possible_wrap)]
    (content_key ^ x as i64)
}

#[cfg(test)]
mod frame_key_tests {
    use super::*;

    /// Pinned values. These are duplicated verbatim in mach's copy of this crate
    /// and in the Go binding's test, because all three must agree: the engine
    /// derives frame keys today and the router will derive them once content
    /// keys fold into KV page hashes.
    #[test]
    fn frame_content_key_goldens() {
        for (key, idx, want) in [
            (0i64, 0u32, -2_152_535_657_050_944_081_i64),
            (0, 1, -7_995_527_694_508_729_151),
            (0x5eed, 0, -2_152_535_657_050_959_038),
            (0x1234, 31, -2_929_144_642_507_114_274),
        ] {
            assert_eq!(frame_content_key(key, idx), want, "key={key} idx={idx}");
        }
    }

    /// Distinct frames of one clip must not collide, and the same frame of two
    /// different clips must not either.
    #[test]
    fn frame_keys_are_distinct_across_frames_and_clips() {
        let a: Vec<i64> = (0..32).map(|i| frame_content_key(0x1234, i)).collect();
        let mut uniq = a.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), 32, "frame keys collided within one clip");
        for i in 0..32u32 {
            assert_ne!(
                frame_content_key(0x1234, i),
                frame_content_key(0x5678, i),
                "frame {i} collided across clips"
            );
        }
    }

    /// Frame 0 is NOT the clip key: a single-frame clip must still get its own
    /// entry rather than aliasing whatever else shares that key.
    #[test]
    fn frame_zero_differs_from_the_clip_key() {
        assert_ne!(frame_content_key(0x1234, 0), 0x1234);
    }
}
