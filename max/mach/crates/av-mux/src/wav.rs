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
//! 16-bit PCM WAV, byte-for-byte what MAX's `encode_wav_bytes`
//! (`max/serve/media/audio.py`) writes: samples clipped to `[-1, 1]`,
//! scaled by 32767, truncated toward zero, interleaved little-endian after a
//! 44-byte RIFF header. Needs no `FFmpeg`.

const INT16_PEAK: f32 = 32767.0;
const HEADER_BYTES: usize = 44;

/// Encodes planar `[channels, samples]` f32 audio as a WAV file.
///
/// `planar` holds `channels` runs of equal length, channel 0 first. NaN
/// encodes as silence.
///
/// # Panics
/// On zero channels, a zero sample rate, an empty or ragged `planar`, or
/// a payload past the format's 4 GiB limit, or a block alignment or byte rate
/// that cannot fit its header field.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the clipped, scaled sample fits i16; truncation toward zero is the format contract"
)]
pub fn encode_wav(planar: &[f32], channels: u16, sample_rate: u32) -> Vec<u8> {
    assert!(channels > 0, "a waveform needs at least one channel");
    assert!(sample_rate > 0, "sample rate must be positive");
    let ch = usize::from(channels);
    assert!(
        !planar.is_empty() && planar.len().is_multiple_of(ch),
        "{} samples do not split into {channels} equal non-empty channels",
        planar.len(),
    );
    let frames = planar.len() / ch;
    let block_align = channels
        .checked_mul(2)
        .expect("WAV block alignment exceeds u16");
    let data_bytes = planar
        .len()
        .checked_mul(2)
        .expect("WAV payload exceeds 4 GiB");
    let data_len = u32::try_from(data_bytes).expect("WAV payload exceeds 4 GiB");
    let riff_len = data_len.checked_add(36).expect("WAV payload exceeds 4 GiB");
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .expect("WAV byte rate exceeds u32");
    let file_len = HEADER_BYTES
        .checked_add(data_bytes)
        .expect("WAV file size exceeds usize");

    let mut out = Vec::with_capacity(file_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..frames {
        for c in 0..ch {
            let s = planar[c * frames + i];
            // `as` saturates and maps NaN to 0.
            let v = (s.clamp(-1.0, 1.0) * INT16_PEAK) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u32_at(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
    }

    fn u16_at(b: &[u8], at: usize) -> u16 {
        u16::from_le_bytes(b[at..at + 2].try_into().expect("2 bytes"))
    }

    #[test]
    fn header_describes_stereo_16_bit_pcm() {
        let wav = encode_wav(&vec![0.0; 2 * 32_000], 2, 32_000);
        assert_eq!(wav.len(), 44 + 4 * 32_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32_at(&wav, 4) as usize, wav.len() - 8);
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(u32_at(&wav, 16), 16);
        assert_eq!(u16_at(&wav, 20), 1, "PCM");
        assert_eq!(u16_at(&wav, 22), 2, "channels");
        assert_eq!(u32_at(&wav, 24), 32_000, "sample rate");
        assert_eq!(u32_at(&wav, 28), 128_000, "byte rate");
        assert_eq!(u16_at(&wav, 32), 4, "block align");
        assert_eq!(u16_at(&wav, 34), 16, "bits per sample");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32_at(&wav, 40), 128_000);
    }

    #[test]
    fn samples_interleave_clip_and_truncate_like_max() {
        // Left: 1.5 clips to 32767, -0.5 truncates -16383.5 to -16383.
        // Right: NaN is silence, 1e-5 truncates 0.327 to 0.
        let planar = [1.5, -0.5, f32::NAN, 1e-5];
        let wav = encode_wav(&planar, 2, 8_000);
        let samples: Vec<i16> = wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        assert_eq!(samples, [32767, 0, -16383, 0]);
    }

    #[test]
    #[should_panic(expected = "equal non-empty channels")]
    fn ragged_planar_input_panics() {
        drop(encode_wav(&[0.0; 3], 2, 8_000));
    }
}
