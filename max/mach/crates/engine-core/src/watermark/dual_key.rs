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

use engine_batch::{Dim, Slot};
use engine_telemetry::timing::WatermarkAdmission;
use smallvec::SmallVec;

use super::{
    RowWatermark, StepInput, WatermarkBinding, WatermarkDecision, WatermarkRequest,
    WatermarkSession, check_replica, is_greedy, unsupported_parameters,
};
use crate::{Dtype, EngineError, Request, SamplerConfig, SequenceInfo};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    inputs: Vec<(usize, Input)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Keys,
    State,
    Step(Step),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Rows,
    Preset(usize),
}

impl Layout {
    pub(super) fn plan<'a>(
        fields: &mut impl Iterator<Item = (usize, (&'a mut Slot, &'a [Dim]))>,
        dims: &BTreeMap<String, i64>,
        replicas: usize,
        replica_devices: usize,
    ) -> Result<Self, String> {
        let mut inputs = Vec::new();
        let mut row_dims = Vec::new();
        let mut state_dims = Vec::new();
        for (name, dtype) in [
            ("keys", Dtype::Uint8),
            ("state", Dtype::Int32),
            ("rows", Dtype::Int32),
            ("preset", Dtype::Int32),
        ] {
            let mut common_width = None;
            for replica in 0..replicas {
                let (at, (slot, shape)) = fields
                    .next()
                    .ok_or_else(|| format!("missing watermark {name} for replica {replica}"))?;
                check_replica(slot, name, dtype, replica, replica * replica_devices)?;
                let invalid = || format!("{}: invalid watermark {name} shape {shape:?}", slot.path);
                let [leading, Dim::Static(width)] = shape else {
                    return Err(invalid());
                };
                if *width <= 0 || *common_width.get_or_insert(*width) != *width {
                    return Err(invalid());
                }
                let input = match name {
                    "keys"
                        if *leading == Dim::Static(key_shape()[0]) && *width == key_shape()[1] =>
                    {
                        Input::Keys
                    }
                    // The step's rows, as `rows` declares them below.
                    "state" => {
                        state_dims.push((slot.path.clone(), leading));
                        Input::State
                    }
                    "rows" if usize::try_from(*width) == Ok(Row::CONTROL_WORDS) => {
                        row_dims.push(leading);
                        Input::Step(Step::Rows)
                    }
                    "preset" if leading == row_dims[replica] => Input::Step(Step::Preset(
                        usize::try_from(*width).map_err(|_| invalid())?,
                    )),
                    _ => return Err(invalid()),
                };
                if matches!(input, Input::State | Input::Step(_)) {
                    slot.bind_device_view(shape, dims)
                        .map_err(|e| e.to_string())?;
                }
                inputs.push((at, input));
            }
        }
        for ((path, leading), rows) in state_dims.into_iter().zip(&row_dims) {
            if leading != *rows {
                return Err(format!(
                    "{path}: watermark state is not over the step's rows"
                ));
            }
        }
        Ok(Self { inputs })
    }

    pub(super) fn bindings<'a>(
        &self,
        config: Option<&'a Config>,
    ) -> Vec<(usize, WatermarkBinding<'a>)> {
        self.inputs
            .iter()
            .map(|&(at, input)| {
                let binding = match input {
                    Input::Keys => WatermarkBinding::Constant {
                        shape: key_shape(),
                        bytes: Config::key_input(config),
                    },
                    Input::State => WatermarkBinding::Carried,
                    Input::Step(step) => WatermarkBinding::PerStep(StepInput::DualKey(step)),
                };
                (at, binding)
            })
            .collect()
    }
}

/// The dual-key profile, which an artifact records as `synthid_dual_key`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    /// The draft key, then the target key.
    keys: WatermarkKeys,
    /// Whether a reasoning span is watermarked too. Otherwise a request whose
    /// prompt leaves it reasoning is watermarked from the token after the
    /// first span close it generates.
    thinking_enabled: bool,
}

impl Config {
    /// Loads the draft and target keys for a dual-key artifact.
    ///
    /// # Errors
    /// Returns an error if either key is missing, invalid, or reused.
    pub(super) fn from_env(thinking_enabled: bool) -> Result<Self, WatermarkKeyError> {
        Ok(Self {
            keys: WatermarkKeys::from_env()?,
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

    /// Shape and payload for the graph's key input. An engine with no active
    /// profile, such as an export-only one, still binds a zeroed key tensor to
    /// the captured graph.
    #[must_use]
    fn key_input(config: Option<&Self>) -> &[u8] {
        let keys = config.map_or(&[[0; KEY_BYTES]; KEY_COUNT], |config| &config.keys.0);
        keys.as_flattened()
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
                session: Some(WatermarkSession::DualKey(Session { marker })),
            });
        };
        Ok(WatermarkDecision {
            status,
            session: None,
        })
    }
}

/// A watermarked request's part in the deployment's watermark.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Session {
    /// The token that opens the request's watermarked segment; `None`
    /// watermarks from its first generated token.
    pub marker: Option<i64>,
}

impl Session {
    /// The segment's history after `generated`: everything from the first
    /// generated token, or what follows the first marker; `None` while no
    /// marker has been generated. A later marker does not restart it.
    #[must_use]
    fn history<'a>(&self, generated: &'a [i64]) -> Option<&'a [i64]> {
        match self.marker {
            None => Some(generated),
            Some(marker) => generated
                .iter()
                .position(|&token| token == marker)
                .map(|at| &generated[at + 1..]),
        }
    }

    /// Starts a fresh request or a replayed prompt from the generated
    /// history.
    #[must_use]
    pub(super) fn row(&self, request: &Request, restart: bool) -> Row {
        self.row_from_generated(&request.generated_tokens, restart)
    }

    fn row_from_generated(&self, generated: &[i64], restart: bool) -> Row {
        Row {
            marker: self.marker,
            start: restart.then(|| match self.history(generated) {
                None => Start::Waiting,
                Some(history) => Start::History(Arc::from(history)),
            }),
        }
    }
}

/// A watermarked row's controls for one step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// The token that opens the request's segment, if it waits for one.
    pub marker: Option<i64>,
    /// How the row starts its state; `None` continues the state its request
    /// carried from its last step.
    pub start: Option<Start>,
}

/// How the row starts its request's state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Start {
    /// Before the segment: the state waits for the marker.
    Waiting,
    /// Inside the segment, with these generated tokens of history, oldest
    /// first.
    History(Arc<[i64]>),
}

impl Row {
    const CONTROL_WORDS: usize = 3;

    /// One row of the dual-key graph's controls. The first word is the row's
    /// slot in the step's state, its index; a negative slot disables the row.
    /// The third word keeps the state (-2), waits for the segment (-1), or
    /// restores the full length even when only a suffix fits the preset.
    #[must_use]
    fn controls(row: Option<&Self>, index: usize) -> [i32; Self::CONTROL_WORDS] {
        let Some(row) = row else { return [-1, -1, -2] };
        [
            i32::try_from(index).expect("a row index fits i32"),
            row.marker
                .map_or(-1, |id| i32::try_from(id).expect("a token id fits i32")),
            match &row.start {
                None => -2,
                Some(Start::Waiting) => -1,
                Some(Start::History(tokens)) => {
                    i32::try_from(tokens.len()).expect("sequence length fits i32")
                }
            },
        ]
    }
}

impl Step {
    pub(super) fn stage(self, rows: &[SequenceInfo]) -> ([i64; 2], SmallVec<[u8; 32]>) {
        let width = match self {
            Self::Rows => Row::CONTROL_WORDS,
            Self::Preset(width) => width,
        };
        // Keep the capture shape fixed even when no row restarts. Write the
        // suffix directly into the staging bytes to avoid a second history copy.
        let mut bytes = SmallVec::from_elem(0, rows.len() * width * size_of::<i32>());
        for (index, (seq, dst)) in rows
            .iter()
            .zip(bytes.chunks_exact_mut(width * size_of::<i32>()))
            .enumerate()
        {
            let row = seq
                .watermark
                .as_deref()
                .filter(|_| !seq.is_padding)
                .and_then(|row| match row {
                    RowWatermark::DualKey(row) => Some(row),
                    RowWatermark::Binomial(_) => None,
                });
            let words = dst.as_chunks_mut::<4>().0;
            match self {
                Self::Rows => {
                    for (word, value) in words.iter_mut().zip(Row::controls(row, index)) {
                        *word = value.to_le_bytes();
                    }
                }
                Self::Preset(_) => {
                    if let Some(Start::History(tokens)) = row.and_then(|row| row.start.as_ref()) {
                        let tail = &tokens[tokens.len().saturating_sub(width)..];
                        for (word, &token) in words.iter_mut().zip(tail) {
                            let id = i32::try_from(token).expect("a token id fits i32");
                            *word = id.to_le_bytes();
                        }
                    }
                }
            }
        }
        let shape =
            [rows.len(), width].map(|n| i64::try_from(n).expect("graph dimensions fit i64"));
        (shape, bytes)
    }
}

const KEY_BYTES: usize = 32;
const KEY_COUNT: usize = 2;
fn key_shape() -> [i64; 2] {
    [KEY_COUNT, KEY_BYTES].map(|n| i64::try_from(n).expect("key dimensions fit i64"))
}

/// The watermark's two keys, each its 32 big-endian bytes. Neither `Debug`
/// nor an error ever prints them.
#[derive(Clone, PartialEq, Eq)]
struct WatermarkKeys([[u8; KEY_BYTES]; KEY_COUNT]);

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
    use engine_batch::{Binding, Field, Kind};

    use super::*;
    use crate::watermark::{WatermarkLayout, WatermarkProfile, WatermarkProfileId, admit};

    const DRAFT: &str = "0x2B7E151628AED2A6ABF7158809CF4F3C762E7160F38B4DA56A784D9045190CFE";
    const TARGET: &str = "0x51A3C09D7E24F6B8D1F0E9C7B5A3928103F4A5B6C7D8E9FA0B1C2D3E4F506172";

    #[test]
    fn every_replica_needs_the_same_profile_on_its_first_device() {
        let mut slots = Vec::new();
        let mut shapes = Vec::new();
        for (field, dtype, leading, width) in [
            ("keys", "uint8", Dim::Static(2), 32),
            ("state", "int32", Dim::Symbolic("rows".into()), 5128),
            ("rows", "int32", Dim::Symbolic("rows".into()), 3),
            ("preset", "int32", Dim::Symbolic("rows".into()), 1028),
        ] {
            for replica in 0..2 {
                slots.push(Slot {
                    path: format!("watermark.{field}.{replica}"),
                    group: "watermark".into(),
                    group_path: "watermark".into(),
                    kind: Kind::Watermark,
                    field: Field::WatermarkInput,
                    name: field.into(),
                    index: vec![replica],
                    device: engine_batch::Device::Gpu(if replica == 0 { 0 } else { 2 }),
                    dtype: dtype.into(),
                    binding: Binding::Persistent,
                    max_shape: None,
                });
                shapes.push(vec![leading.clone(), Dim::Static(width)]);
            }
        }
        let dims = BTreeMap::from([("rows".into(), 16), ("other_rows".into(), 16)]);
        let plan = |slots: &mut [Slot], shapes: &[Vec<Dim>], devices| {
            WatermarkLayout::from_inputs(
                slots,
                shapes,
                &dims,
                2,
                devices,
                Some(WatermarkProfileId::DualKey),
            )
        };
        let layout = plan(&mut slots, &shapes, 4).unwrap().unwrap();
        let bindings = layout.bindings(None);
        for replica in 0..2 {
            let WatermarkBinding::Constant { shape, bytes } = bindings[replica].1 else {
                panic!("expected constant keys");
            };
            assert_eq!(shape, [2, 32]);
            assert_eq!(bytes, &[0; 64]);
            assert!(matches!(bindings[replica + 2].1, WatermarkBinding::Carried));
            assert_eq!(slots[replica + 2].binding, Binding::DeviceView);
            assert_eq!(slots[replica + 2].max_shape, Some(vec![16, 5128]));
            assert_eq!(slots[replica + 4].binding, Binding::DeviceView);
            assert_eq!(slots[replica + 4].max_shape, Some(vec![16, 3]));
            assert_eq!(slots[replica + 6].max_shape, Some(vec![16, 1028]));
        }
        assert!(plan(&mut slots[2..], &shapes[2..], 4).is_err());
        assert!(plan(&mut slots, &shapes, 2).is_err());
        // The artifact's record and the graph's inputs must agree.
        let err = WatermarkLayout::from_inputs(&mut slots, &shapes, &dims, 2, 4, None).unwrap_err();
        assert!(err.contains("records no watermark profile"), "{err}");
        let err = WatermarkLayout::from_inputs(
            &mut [],
            &[],
            &dims,
            2,
            4,
            Some(WatermarkProfileId::DualKey),
        )
        .unwrap_err();
        assert!(err.contains("takes no watermark inputs"), "{err}");
        assert!(plan(&mut slots[..7], &shapes[..7], 4).is_err());
        shapes[7][0] = Dim::Static(16);
        assert!(plan(&mut slots, &shapes, 4).is_err());
        shapes[7][0] = shapes[5][0].clone();
        shapes[3][1] = Dim::Static(5127);
        assert!(plan(&mut slots, &shapes, 4).is_err());
        shapes[3][1] = Dim::Static(5128);
        shapes[3][0] = Dim::Symbolic("other_rows".into());
        let err = plan(&mut slots, &shapes, 4).unwrap_err();
        assert!(err.contains("not over the step's rows"), "{err}");
    }

    #[test]
    fn dual_key_admits_only_requested_non_greedy_deployment_rows() {
        let profile = WatermarkProfile::DualKey(Config {
            keys: WatermarkKeys::parse(DRAFT, TARGET).unwrap(),
            thinking_enabled: false,
        });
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
            Some(WatermarkSession::DualKey(Session { marker: Some(9) }))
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
        let config = Config {
            keys,
            thinking_enabled: false,
        };
        let bytes = Config::key_input(Some(&config));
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
        let mut config = Config {
            keys: WatermarkKeys::parse(DRAFT, TARGET).unwrap(),
            thinking_enabled: false,
        };
        let delimiters = Some([8, 9]);
        assert_eq!(config.marker(None, &[8]), None);
        assert_eq!(config.marker(delimiters, &[1, 9]), None);
        assert_eq!(config.marker(delimiters, &[9, 1]), Some(9));
        assert_eq!(config.marker(delimiters, &[9, 8]), Some(9));
        config.thinking_enabled = true;
        assert_eq!(config.marker(delimiters, &[8]), None);
    }

    #[test]
    fn history_starts_after_the_first_marker() {
        let open = Session { marker: None };
        assert_eq!(open.history(&[5, 6, 7]), Some(&[5, 6, 7][..]));
        let waits = Session { marker: Some(9) };
        assert_eq!(waits.history(&[5, 6, 7]), None);
        assert_eq!(waits.history(&[5, 6, 9]), Some(&[][..]));
        assert_eq!(waits.history(&[5, 9, 6, 9, 7]), Some(&[6, 9, 7][..]));
        let row = waits.row_from_generated(&[5, 9, 6], true);
        assert_eq!(row.start, Some(Start::History(Arc::from([6_i64]))));
        assert_eq!(waits.row_from_generated(&[5, 9, 6], false).start, None);
        assert_eq!(
            waits.row_from_generated(&[5], true).start,
            Some(Start::Waiting)
        );
    }

    #[test]
    fn preset_is_bounded_but_controls_keep_the_segment_length() {
        let session = Session { marker: Some(9) };
        let row = session.row_from_generated(&[7, 9, 10, 11, 12], true);
        let active = SequenceInfo {
            watermark: Some(Arc::new(RowWatermark::DualKey(row))),
            ..Default::default()
        };
        let padding = SequenceInfo {
            is_padding: true,
            ..active.clone()
        };
        // A row's slot in the step's state is its index.
        let rows = [padding, active, SequenceInfo::default()];
        let stage = |step| {
            let (shape, bytes) = StepInput::DualKey(step).stage(&rows);
            let words: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| i32::from_le_bytes(word))
                .collect();
            (shape, words)
        };
        assert_eq!(stage(Step::Preset(2)), ([3, 2], vec![0, 0, 11, 12, 0, 0]));
        assert_eq!(
            stage(Step::Rows),
            ([3, 3], vec![-1, -1, -2, 1, 9, 3, -1, -1, -2])
        );
    }
}
