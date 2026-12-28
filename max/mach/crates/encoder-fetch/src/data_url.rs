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
//! RFC 2397 `data:` URL decoding, and base64 payload decoding for inline media.
//!
//! Ported from mammoth's Go `decodeDataURL`. A `;base64` segment in the metadata
//! selects base64 (the media case); otherwise the payload is percent-decoded.
//! The encoded length is bounded *before* decoding so an oversized URL cannot
//! force a large allocation, and the decoded length is checked against the cap.

use base64::{
    Engine,
    engine::general_purpose::{STANDARD, STANDARD_NO_PAD},
};

use crate::FetchError;

/// Decodes an RFC 2397 `data:` URL to its raw bytes. `max_bytes` (when nonzero)
/// caps the decoded size; `0` is unbounded. The `data:` scheme is matched
/// case-insensitively.
///
/// # Errors
///
/// Returns [`FetchError`] if the input is not a `data:` URL, is malformed
/// (missing comma), fails base64/percent decoding, or exceeds `max_bytes`.
pub fn decode_data_url(raw: &str, max_bytes: u64) -> Result<Vec<u8>, FetchError> {
    const PREFIX: usize = "data:".len();
    if raw.len() < PREFIX || !raw[..PREFIX].eq_ignore_ascii_case("data:") {
        return Err(FetchError::NotDataUrl);
    }
    let comma = raw.find(',').ok_or(FetchError::MalformedDataUrl)?;
    let meta = &raw[PREFIX..comma];
    let payload = &raw[comma + 1..];

    if is_base64_meta(meta) {
        return decode_base64(payload, max_bytes);
    }
    let decoded = percent_decode(payload)?;
    check_cap(decoded.len(), max_bytes)?;
    Ok(decoded)
}

/// Decodes a base64 media payload, tolerating embedded whitespace and missing
/// padding (both appear in real-world `data:` URLs and in `OpenAI` `input_audio`
/// data). The encoded length is bounded before decoding.
///
/// # Errors
///
/// Returns [`FetchError::ExceedsCap`] if the payload is too large, or
/// [`FetchError::Base64`] if it is not valid base64.
pub fn decode_base64(payload: &str, max_bytes: u64) -> Result<Vec<u8>, FetchError> {
    // Reject on encoded length before allocating the decoded buffer: base64
    // expands 3 bytes to 4, so an N-byte cap admits at most N/3*4 (+4 slack for
    // padding) encoded chars.
    if max_bytes > 0 && payload.len() as u64 > max_bytes / 3 * 4 + 4 {
        return Err(FetchError::ExceedsCap);
    }
    let cleaned: String = payload
        .chars()
        .filter(|c| !matches!(c, '\n' | '\r' | ' ' | '\t'))
        .collect();
    // Padded first (StdEncoding), then unpadded (RawStdEncoding) as a fallback,
    // matching the Go decoder.
    let data = STANDARD
        .decode(cleaned.as_bytes())
        .or_else(|_| STANDARD_NO_PAD.decode(cleaned.as_bytes()))
        .map_err(|_| FetchError::Base64)?;
    check_cap(data.len(), max_bytes)?;
    Ok(data)
}

fn is_base64_meta(meta: &str) -> bool {
    meta.split(';').any(|seg| seg == "base64")
}

fn check_cap(len: usize, max_bytes: u64) -> Result<(), FetchError> {
    if max_bytes > 0 && len as u64 > max_bytes {
        return Err(FetchError::ExceedsCap);
    }
    Ok(())
}

/// Decodes `%XX` escapes; other bytes pass through (matching Go's
/// `url.PathUnescape`, which does not turn `+` into a space).
fn percent_decode(s: &str) -> Result<Vec<u8>, FetchError> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            if i + 2 >= b.len() {
                return Err(FetchError::PercentDecode);
            }
            let hi = hex_val(b[i + 1])?;
            let lo = hex_val(b[i + 2])?;
            out.push(hi << 4 | lo);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn hex_val(c: u8) -> Result<u8, FetchError> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(FetchError::PercentDecode),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAP: u64 = 20 << 20;

    fn data_url(bytes: &[u8]) -> String {
        format!("data:image/png;base64,{}", STANDARD.encode(bytes))
    }

    #[test]
    fn base64_payload() {
        assert_eq!(decode_data_url(&data_url(b"hello"), CAP).unwrap(), b"hello");
    }

    #[test]
    fn uppercase_data_scheme_is_case_insensitive() {
        let u = format!("DATA:image/png;base64,{}", STANDARD.encode(b"hi"));
        assert_eq!(decode_data_url(&u, 0).unwrap(), b"hi");
    }

    #[test]
    fn base64_with_no_media_type() {
        let u = format!("data:;base64,{}", STANDARD.encode(b"xy"));
        assert_eq!(decode_data_url(&u, 0).unwrap(), b"xy");
    }

    #[test]
    fn base64_tolerates_embedded_whitespace() {
        let enc = STANDARD.encode(b"whitespace ok");
        let spaced = format!("{}\n{}", &enc[..4], &enc[4..]);
        let u = format!("data:image/png;base64,{spaced}");
        assert_eq!(decode_data_url(&u, 0).unwrap(), b"whitespace ok");
    }

    #[test]
    fn unpadded_base64_decodes_via_raw_fallback() {
        // "xy" -> "eHk=" padded; the unpadded "eHk" must still decode.
        let unpadded = STANDARD_NO_PAD.encode(b"xy");
        assert_eq!(unpadded, "eHk");
        let u = format!("data:image/png;base64,{unpadded}");
        assert_eq!(decode_data_url(&u, 0).unwrap(), b"xy");
    }

    #[test]
    fn percent_encoded_non_base64_payload() {
        assert_eq!(
            decode_data_url("data:text/plain,hello%20world", 0).unwrap(),
            b"hello world"
        );
    }

    #[test]
    fn missing_comma_is_an_error() {
        assert!(matches!(
            decode_data_url("data:image/png;base64", 0),
            Err(FetchError::MalformedDataUrl)
        ));
    }

    #[test]
    fn not_a_data_url_is_an_error() {
        assert!(matches!(
            decode_data_url("https://example.com/x.png", 0),
            Err(FetchError::NotDataUrl)
        ));
    }

    #[test]
    fn invalid_base64_is_an_error() {
        assert!(matches!(
            decode_data_url("data:image/png;base64,@@@@not-base64@@@@", 0),
            Err(FetchError::Base64)
        ));
    }

    #[test]
    fn decoded_payload_over_cap_is_rejected() {
        assert!(matches!(
            decode_data_url(&data_url(&[0u8; 100]), 10),
            Err(FetchError::ExceedsCap)
        ));
    }

    #[test]
    fn encoded_length_over_cap_is_rejected_before_decode() {
        let huge = "A".repeat(10_000);
        let u = format!("data:image/png;base64,{huge}");
        assert!(matches!(
            decode_data_url(&u, 16),
            Err(FetchError::ExceedsCap)
        ));
    }

    #[test]
    fn percent_decoded_payload_over_cap_is_rejected() {
        let u = format!("data:text/plain,{}", "a".repeat(100));
        assert!(matches!(
            decode_data_url(&u, 10),
            Err(FetchError::ExceedsCap)
        ));
    }

    #[test]
    fn truncated_percent_escape_is_an_error() {
        assert!(matches!(
            decode_data_url("data:text/plain,bad%2", 0),
            Err(FetchError::PercentDecode)
        ));
    }
}
