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
//! `SynthID` dual-key deployment and segment policy.

use std::{collections::BTreeMap, fmt, sync::Arc};

use engine_telemetry::timing::WatermarkAdmission;

use super::{
    STATE, WatermarkDecision, WatermarkRequest, WatermarkSession, is_greedy, size,
    unsupported_parameters,
};
use crate::{EngineError, SamplerConfig, ready_batch::StateSegment};

/// The artifact dim of the tokens of history a state row keeps.
const HISTORY_DIM: &str = "watermark_history";

/// The dual-key profile, which an artifact records as `synthid_dual_key`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    keys: Arc<WatermarkKeys>,
    /// The tokens of history a state row keeps.
    history: usize,
    /// Whether a reasoning span is watermarked too. Otherwise a request whose
    /// prompt leaves it reasoning is watermarked from the token after the
    /// first span close it generates.
    thinking_enabled: bool,
}

impl Config {
    /// Loads the draft and target keys for a dual-key artifact of `dims`.
    ///
    /// # Errors
    /// Returns an error if the history has no size, or if either key is
    /// missing, invalid, or reused.
    pub(super) fn from_env(
        dims: &BTreeMap<String, i64>,
        thinking_enabled: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            keys: Arc::new(WatermarkKeys::from_env().map_err(|e| e.to_string())?),
            history: size(dims, HISTORY_DIM)?,
            thinking_enabled,
        })
    }

    /// Resolves the segment boundary from this profile's prompt convention:
    /// only a prompt that ends with the close skips the wait. A prompt that
    /// closes a span and then continues still waits for a generated close.
    /// An adaptive prompt can omit both delimiters and still generate a close.
    fn marker(&self, reasoning: Option<[i64; 2]>, prompt: &[i64]) -> Option<i64> {
        reasoning
            .filter(|_| !self.thinking_enabled)
            .map(|[_, close]| close)
            .filter(|&close| prompt.last() != Some(&close))
    }

    /// Resolves the request switch and sampling mode before the request runs.
    pub(super) fn admit(
        &self,
        request: Option<&WatermarkRequest>,
        sampling: &SamplerConfig,
        reasoning: Option<[i64; 2]>,
        prompt: &[i64],
    ) -> Result<WatermarkDecision, EngineError> {
        let asked = match request {
            None => false,
            Some(WatermarkRequest::Deployment(asked)) => *asked,
            Some(WatermarkRequest::Parameters(_)) => return Err(unsupported_parameters()),
        };
        let status = if !asked {
            WatermarkAdmission::NotRequested
        } else if is_greedy(sampling) {
            WatermarkAdmission::Greedy
        } else {
            let marker = self.marker(reasoning, prompt);
            return Ok(WatermarkDecision {
                status: WatermarkAdmission::Applied { marker },
                session: Some(WatermarkSession::DualKey(Session {
                    marker,
                    keys: Arc::clone(&self.keys),
                    history: self.history,
                })),
            });
        };
        Ok(WatermarkDecision {
            status,
            session: None,
        })
    }
}

/// A watermarked request's part in the deployment's watermark.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Session {
    /// The token that opens the request's watermarked segment; `None`
    /// watermarks from its first generated token.
    pub marker: Option<i64>,
    pub keys: Arc<WatermarkKeys>,
    /// The tokens of history the request's state row keeps.
    pub history: usize,
}

impl Session {
    /// A session that waits for `marker`, under keys that no deployment has.
    #[cfg(feature = "test-util")]
    #[must_use]
    pub fn for_test(marker: Option<i64>) -> Self {
        let key = |digit: &str| format!("0x{}", digit.repeat(64));
        let keys = WatermarkKeys::parse(&key("1"), &key("2")).expect("two full-length keys");
        Self {
            marker,
            keys: Arc::new(keys),
            history: 8,
        }
    }

    /// The segment's history after `generated`: everything from the first
    /// generated token, or what follows the first marker; `None` while no
    /// marker has been generated. A later marker does not restart it.
    #[must_use]
    fn segment<'a>(&self, generated: &'a [i64]) -> Option<&'a [i64]> {
        match self.marker {
            None => Some(generated),
            Some(marker) => generated
                .iter()
                .position(|&token| token == marker)
                .map(|at| &generated[at + 1..]),
        }
    }

    /// The state row after `generated`, as `watermark.mojo` lays it out: the
    /// segment's length, or -1 while no marker has been generated, an empty
    /// draft-used record, the active flag, the marker, the keys, and the ring
    /// with the segment's token `i` at `i % history`.
    pub(super) fn start(&self, generated: &[i64]) -> Vec<StateSegment> {
        let int = |n: i64| i32::try_from(n).expect("a token id or a length fits i32");
        let segment = self.segment(generated);
        let length = segment.map_or(-1, |tokens| {
            i32::try_from(tokens.len()).expect("a sequence length fits i32")
        });
        let header = [length, 0, 1, int(self.marker.unwrap_or(-1))];
        let tokens = segment.unwrap_or_default();
        let kept = tokens.len().min(self.history);
        let mut ring = vec![0; kept];
        for (i, &token) in tokens.iter().enumerate().skip(tokens.len() - kept) {
            ring[i % self.history] = int(token);
        }
        let words = |words: &[i32]| {
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            bytes
        };
        vec![StateSegment {
            state: STATE,
            offset: 0,
            bytes: [&words(&header), self.keys.0.as_flattened(), &words(&ring)]
                .concat()
                .into(),
        }]
    }
}

const KEY_BYTES: usize = 32;
const KEY_COUNT: usize = 2;

/// The draft key, then the target key, each its 32 big-endian bytes. Neither
/// `Debug` nor an error ever prints them.
#[derive(Clone, PartialEq, Eq)]
pub struct WatermarkKeys([[u8; KEY_BYTES]; KEY_COUNT]);

impl WatermarkKeys {
    /// The variable the draft key is read from: a decimal or `0x`-prefixed
    /// hexadecimal integer below 2^256.
    const DRAFT_ENV: &'static str = "MACH_WATERMARK_DRAFT_KEY";
    /// The variable the target key is read from, as [`Self::DRAFT_ENV`].
    const TARGET_ENV: &'static str = "MACH_WATERMARK_TARGET_KEY";
    /// The fewest bits a key may take: a shorter one is a misconfiguration,
    /// not a random 256-bit key.
    const MIN_BITS: u32 = 129;

    /// Reads both keys from [`Self::DRAFT_ENV`] and [`Self::TARGET_ENV`].
    ///
    /// # Errors
    /// [`WatermarkKeyError`] when a variable is unset or holds no valid key,
    /// or when both hold the same key.
    fn from_env() -> Result<Self, WatermarkKeyError> {
        let read = |name: &'static str| {
            std::env::var(name).map_err(|_| WatermarkKeyError::Missing { name })
        };
        Self::parse(&read(Self::DRAFT_ENV)?, &read(Self::TARGET_ENV)?)
    }

    /// Parses the draft and target keys.
    ///
    /// # Errors
    /// As [`Self::from_env`].
    fn parse(draft: &str, target: &str) -> Result<Self, WatermarkKeyError> {
        let draft = parse_key(draft, Self::DRAFT_ENV)?;
        let target = parse_key(target, Self::TARGET_ENV)?;
        if draft == target {
            return Err(WatermarkKeyError::Identical);
        }
        Ok(Self([draft, target]))
    }
}

impl fmt::Debug for WatermarkKeys {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("WatermarkKeys(..)")
    }
}

/// Why the watermark keys cannot serve. Names the variable, never its value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum WatermarkKeyError {
    Missing { name: &'static str },
    Invalid { name: &'static str },
    Short { name: &'static str },
    Identical,
}

impl fmt::Display for WatermarkKeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { name } => write!(f, "{name} is not set"),
            Self::Invalid { name } => write!(
                f,
                "{name} is not a decimal or 0x-prefixed hexadecimal integer below 2^256"
            ),
            Self::Short { name } => write!(
                f,
                "{name} holds a key shorter than {} bits; use a full-length random 256-bit key",
                WatermarkKeys::MIN_BITS
            ),
            Self::Identical => write!(
                f,
                "{} and {} hold the same key; the draft and target keys must differ",
                WatermarkKeys::DRAFT_ENV,
                WatermarkKeys::TARGET_ENV
            ),
        }
    }
}

impl std::error::Error for WatermarkKeyError {}

/// A key's 32 big-endian bytes from its decimal or `0x` hexadecimal text.
fn parse_key(text: &str, name: &'static str) -> Result<[u8; KEY_BYTES], WatermarkKeyError> {
    let invalid = || WatermarkKeyError::Invalid { name };
    let text = text.trim();
    let (digits, radix) = match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(hex) => (hex, 16),
        None => (text, 10),
    };
    if digits.is_empty() {
        return Err(invalid());
    }
    let mut key = [0u8; KEY_BYTES];
    for c in digits.chars() {
        let digit = c.to_digit(radix).ok_or_else(invalid)?;
        // key = key * radix + digit, from the least significant byte up.
        let mut carry = digit;
        for byte in key.iter_mut().rev() {
            let wide = u32::from(*byte) * radix + carry;
            *byte = (wide & 0xFF) as u8;
            carry = wide >> 8;
        }
        if carry != 0 {
            return Err(invalid());
        }
    }
    let bits = key.iter().fold(0, |bits, &byte| match bits {
        0 => byte.bit_width(),
        _ => bits + u8::BITS,
    });
    if bits < WatermarkKeys::MIN_BITS {
        return Err(WatermarkKeyError::Short { name });
    }
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::watermark::{WatermarkProfile, admit};

    const DRAFT: &str = "0x2B7E151628AED2A6ABF7158809CF4F3C762E7160F38B4DA56A784D9045190CFE";
    const TARGET: &str = "0x51A3C09D7E24F6B8D1F0E9C7B5A3928103F4A5B6C7D8E9FA0B1C2D3E4F506172";

    fn config(thinking_enabled: bool) -> Config {
        Config {
            keys: Arc::new(WatermarkKeys::parse(DRAFT, TARGET).expect("valid keys")),
            history: 4,
            thinking_enabled,
        }
    }

    #[test]
    fn dual_key_admits_only_requested_non_greedy_deployment_rows() {
        let config = config(false);
        let profile = WatermarkProfile::DualKey(config.clone());
        let sampling = SamplerConfig {
            temperature: 1.0,
            top_k: 8,
            ..Default::default()
        };
        let decide = |request, sampling: &SamplerConfig| {
            admit(Some(&profile), request, sampling, Some([8, 9]), &[8])
        };
        let on = WatermarkRequest::Deployment(true);
        let applied = decide(Some(&on), &sampling).unwrap().unwrap();
        assert_eq!(
            applied.session,
            Some(WatermarkSession::DualKey(Session {
                marker: Some(9),
                keys: config.keys,
                history: 4,
            }))
        );
        let skipped = decide(None, &sampling).unwrap().unwrap();
        assert_eq!(skipped.status, WatermarkAdmission::NotRequested);
        assert!(skipped.session.is_none());
        let params = WatermarkRequest::Parameters(Box::default());
        assert!(matches!(
            decide(Some(&params), &sampling),
            Err(EngineError::RequestNotSupported(_))
        ));
        let greedy = decide(
            Some(&on),
            &SamplerConfig {
                top_k: 1,
                ..sampling
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(greedy.status, WatermarkAdmission::Greedy);
        assert!(greedy.session.is_none());
    }

    #[test]
    fn keys_parse_hex_and_decimal_to_big_endian_bytes() {
        let keys = WatermarkKeys::parse(DRAFT, TARGET).expect("valid keys");
        let bytes = keys.0.as_flattened();
        assert_eq!(bytes[0], 0x2B);
        assert_eq!(bytes[31], 0xFE);
        assert_eq!(bytes[32], 0x51);
        // 2^200 + 1 in decimal lands on the same bytes as in hex.
        let decimal = "1606938044258990275541962092341162602522202993782792835301377";
        let hex = format!("0x1{}1", "0".repeat(49));
        let a = parse_key(decimal, "D").expect("decimal");
        let b = parse_key(&hex, "H").expect("hex");
        assert_eq!(a, b);
        assert_eq!(a[6], 1);
        assert_eq!(a[31], 1);
    }

    #[test]
    fn keys_refuse_short_identical_and_malformed_text_without_echoing_it() {
        let short = format!("0x1{}", "0".repeat(31)); // 125 bits
        let err = WatermarkKeys::parse(&short, TARGET).expect_err("short");
        assert_eq!(
            err,
            WatermarkKeyError::Short {
                name: WatermarkKeys::DRAFT_ENV
            }
        );
        assert!(!err.to_string().contains(&short));
        assert_eq!(
            WatermarkKeys::parse(DRAFT, DRAFT),
            Err(WatermarkKeyError::Identical)
        );
        let too_long = format!("0x1{}", "0".repeat(64));
        assert!(WatermarkKeys::parse(&too_long, TARGET).is_err());
        let err = WatermarkKeys::parse("secret-text", TARGET).expect_err("malformed");
        assert!(!err.to_string().contains("secret-text"));
        assert_eq!(
            format!("{:?}", WatermarkKeys::parse(DRAFT, TARGET).unwrap()),
            "WatermarkKeys(..)"
        );
    }

    #[test]
    fn only_a_final_close_skips_the_wait_for_reasoning() {
        let mut config = config(false);
        let delimiters = Some([8, 9]);
        assert_eq!(config.marker(None, &[8]), None);
        assert_eq!(config.marker(delimiters, &[1, 9]), None);
        assert_eq!(config.marker(delimiters, &[9, 1]), Some(9));
        assert_eq!(config.marker(delimiters, &[9, 8]), Some(9));
        config.thinking_enabled = true;
        assert_eq!(config.marker(delimiters, &[8]), None);
    }

    fn session(marker: Option<i64>) -> Session {
        Session {
            marker,
            keys: config(false).keys,
            history: 4,
        }
    }

    #[test]
    fn a_segment_starts_after_the_first_marker() {
        let open = session(None);
        assert_eq!(open.segment(&[5, 6, 7]), Some(&[5, 6, 7][..]));
        let waits = session(Some(9));
        assert_eq!(waits.segment(&[5, 6, 7]), None);
        assert_eq!(waits.segment(&[5, 6, 9]), Some(&[][..]));
        assert_eq!(waits.segment(&[5, 9, 6, 9, 7]), Some(&[6, 9, 7][..]));
    }

    /// The row is laid out as `watermark.mojo` reads it: the header, the keys,
    /// then the ring, which keeps a long segment's newest tokens where the
    /// kernels look for them.
    #[test]
    fn the_row_holds_the_header_the_keys_and_the_ring() {
        let session = session(Some(9));
        let row = |generated: &[i64]| {
            let segments = session.start(generated);
            let [part] = segments.as_slice() else {
                panic!("one part");
            };
            assert_eq!((part.state, part.offset), (STATE, 0));
            assert_eq!(part.bytes[16..80], *session.keys.0.as_flattened());
            let words: Vec<i32> = (part.bytes.as_chunks::<4>().0.iter())
                .map(|&word| i32::from_le_bytes(word))
                .collect();
            (words[..4].to_vec(), words[20..].to_vec())
        };
        // The length, an empty record, the active flag and the marker.
        assert_eq!(row(&[7]), (vec![-1, 0, 1, 9], vec![]));
        assert_eq!(row(&[7, 9]), (vec![0, 0, 1, 9], vec![]));
        assert_eq!(row(&[7, 9, 10, 11]), (vec![2, 0, 1, 9], vec![10, 11]));
        // Six tokens in a ring of four: tokens 4 and 5 are at 0 and 1.
        assert_eq!(
            row(&[9, 10, 11, 12, 13, 14, 15]),
            (vec![6, 0, 1, 9], vec![14, 15, 12, 13])
        );
        // A log can show how long a part is, but not the keys in it.
        assert_eq!(
            format!("{:?}", session.start(&[7])),
            r#"[StateSegment { state: "watermark", offset: 0, len: 80, .. }]"#
        );
    }
}
