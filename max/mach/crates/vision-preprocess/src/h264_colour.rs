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
//! The colour matrix and range a libavcodec decode of an H.264 MP4 tags its
//! frames with, which decide how `PyAV` converts them to RGB. `OpenH264`
//! decodes the planes but reports neither, so they are read from the two
//! places `FFmpeg` 8.0 reads them, the SPS's VUI (ITU-T H.264 7.3.2.1.1,
//! E.1.1) and the sample entry's `colr` box, and resolved as it resolves
//! them (measured with `PyAV` 17.0.1 on clips covering every combination):
//!
//! - Range: the SPS's `video_full_range_flag` when it signals a video type,
//!   else an `nclx` box's full-range bit, else limited.
//! - Matrix: the SPS's `matrix_coefficients` when it has a colour
//!   description (the reserved 3 read as 2, unspecified), else the `colr`
//!   box's (`nclx` or `nclc`) as written, else 2.

use crate::yuv_rgb::UNSPECIFIED_MATRIX;

/// A frame's resolved colour tagging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrameColour {
    /// `AVColorSpace` / H.273 `matrix_coefficients`.
    pub(crate) matrix: u16,
    /// Full (JPEG) range rather than limited (MPEG) range.
    pub(crate) full_range: bool,
}

/// The decoded frames' colour tagging, from the track's first SPS and the
/// MP4 bytes' `colr` box.
///
/// # Errors
///
/// A description of an SPS that ends before its colour fields.
pub(crate) fn frame_colour(sps: &[u8], mp4: &[u8]) -> Result<FrameColour, String> {
    const RESERVED: u16 = 3;
    let sps = video_signal(sps)?;
    let colr = colr_box(mp4);
    Ok(FrameColour {
        full_range: sps
            .full_range
            .or(colr.and_then(|c| c.full_range))
            .unwrap_or(false),
        matrix: match sps.matrix.map(u16::from) {
            Some(RESERVED) => UNSPECIFIED_MATRIX,
            Some(matrix) => matrix,
            None => colr.map_or(UNSPECIFIED_MATRIX, |c| c.matrix),
        },
    })
}

/// A `colr` box's colour fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Colr {
    matrix: u16,
    /// `None` for an `nclc` box, which carries no range.
    full_range: Option<bool>,
}

/// The `colr` box (`nclx` or `nclc`) of the first video track's first sample
/// entry, if any; anything malformed reads as no box.
fn colr_box(mp4: &[u8]) -> Option<Colr> {
    let moov = child(mp4, *b"moov")?;
    let stsd = boxes(moov)
        .filter(|(kind, _)| kind == b"trak")
        .find_map(|(_, trak)| {
            let mdia = child(trak, *b"mdia")?;
            let hdlr = child(mdia, *b"hdlr")?;
            (hdlr.get(8..12)? == b"vide")
                .then(|| child(child(child(mdia, *b"minf")?, *b"stbl")?, *b"stsd"))
                .flatten()
        })?;
    // Full box header and entry count, then the first sample entry, whose
    // children follow its 78 bytes of visual sample entry fields.
    let (_, entry) = boxes(stsd.get(8..)?).next()?;
    let colr = child(entry.get(78..)?, *b"colr")?;
    let field = |at: usize| Some(u16::from_be_bytes(colr.get(at..at + 2)?.try_into().ok()?));
    match colr.get(..4)? {
        b"nclx" => Some(Colr {
            matrix: field(8)?,
            full_range: Some(colr.get(10)? & 0x80 != 0),
        }),
        b"nclc" => Some(Colr {
            matrix: field(8)?,
            full_range: None,
        }),
        _ => None,
    }
}

/// The payload of the first `kind` box among `data`'s boxes.
fn child(data: &[u8], kind: [u8; 4]) -> Option<&[u8]> {
    boxes(data)
        .find(|(k, _)| *k == kind)
        .map(|(_, payload)| payload)
}

/// `(type, payload)` of each box in `data`, stopping at the first malformed
/// one.
fn boxes(data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut at = 0usize;
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?);
        let kind: [u8; 4] = data.get(at + 4..at + 8)?.try_into().ok()?;
        let (header, size) = match size {
            0 => (8, data.len() - at),
            1 => (
                16,
                usize::try_from(u64::from_be_bytes(
                    data.get(at + 8..at + 16)?.try_into().ok()?,
                ))
                .ok()?,
            ),
            n => (8, usize::try_from(n).ok()?),
        };
        let payload = data.get(at + header..at.checked_add(size)?)?;
        at += size;
        Some((kind, payload))
    })
}

/// What an SPS's VUI says about its samples' colour, each field `None` when
/// the SPS does not signal it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VideoSignal {
    /// `video_full_range_flag`, when `video_signal_type_present_flag` is set.
    full_range: Option<bool>,
    /// `matrix_coefficients` (H.273 numbering, which `AVColorSpace` shares),
    /// when `colour_description_present_flag` is set.
    matrix: Option<u8>,
}

/// Reads the colour signalling of one SPS NAL unit (header byte included).
///
/// # Errors
///
/// A description of the first field the SPS ends before, or a NAL unit that
/// is not an SPS.
fn video_signal(nal: &[u8]) -> Result<VideoSignal, String> {
    const SPS_NAL_TYPE: u8 = 7;
    let (&header, payload) = nal.split_first().ok_or("empty SPS NAL unit")?;
    if header & 0x1f != SPS_NAL_TYPE {
        return Err(format!("NAL unit type {} is not an SPS", header & 0x1f));
    }
    let rbsp = unescape(payload);
    let mut r = BitReader::new(&rbsp);
    let profile_idc = r.bits(8)?;
    r.skip(16)?; // constraint flags, reserved bits, level_idc
    r.ue()?; // seq_parameter_set_id
    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        let chroma_format_idc = r.ue()?;
        if chroma_format_idc == 3 {
            r.skip(1)?; // separate_colour_plane_flag
        }
        r.ue()?; // bit_depth_luma_minus8
        r.ue()?; // bit_depth_chroma_minus8
        r.skip(1)?; // qpprime_y_zero_transform_bypass_flag
        if r.flag()? {
            let lists = if chroma_format_idc == 3 { 12 } else { 8 };
            for i in 0..lists {
                if r.flag()? {
                    skip_scaling_list(&mut r, if i < 6 { 16 } else { 64 })?;
                }
            }
        }
    }
    r.ue()?; // log2_max_frame_num_minus4
    match r.ue()? {
        0 => {
            r.ue()?; // log2_max_pic_order_cnt_lsb_minus4
        }
        1 => {
            r.skip(1)?; // delta_pic_order_always_zero_flag
            r.se()?; // offset_for_non_ref_pic
            r.se()?; // offset_for_top_to_bottom_field
            for _ in 0..r.ue()? {
                r.se()?; // offset_for_ref_frame
            }
        }
        _ => {}
    }
    r.ue()?; // max_num_ref_frames
    r.skip(1)?; // gaps_in_frame_num_value_allowed_flag
    r.ue()?; // pic_width_in_mbs_minus1
    r.ue()?; // pic_height_in_map_units_minus1
    if !r.flag()? {
        r.skip(1)?; // mb_adaptive_frame_field_flag
    }
    r.skip(1)?; // direct_8x8_inference_flag
    if r.flag()? {
        for _ in 0..4 {
            r.ue()?; // frame_crop_{left,right,top,bottom}_offset
        }
    }
    let mut signal = VideoSignal::default();
    if !r.flag()? {
        return Ok(signal); // no VUI
    }
    if r.flag()? {
        const EXTENDED_SAR: u32 = 255;
        if r.bits(8)? == EXTENDED_SAR {
            r.skip(32)?; // sar_width, sar_height
        }
    }
    if r.flag()? {
        r.skip(1)?; // overscan_appropriate_flag
    }
    if r.flag()? {
        r.skip(3)?; // video_format
        signal.full_range = Some(r.flag()?);
        if r.flag()? {
            r.skip(16)?; // colour_primaries, transfer_characteristics
            signal.matrix = Some(u8::try_from(r.bits(8)?).expect("8 bits"));
        }
    }
    Ok(signal)
}

/// `scaling_list()` (7.3.2.1.1.1), read only to step past it.
fn skip_scaling_list(r: &mut BitReader<'_>, size: usize) -> Result<(), String> {
    let (mut last, mut next) = (8i64, 8i64);
    for _ in 0..size {
        if next != 0 {
            next = (last + r.se()? + 256) % 256;
        }
        if next != 0 {
            last = next;
        }
    }
    Ok(())
}

/// The RBSP of a NAL payload: every `00 00 03` loses its emulation-prevention
/// `03`.
fn unescape(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len());
    let mut zeros = 0;
    for &b in payload {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// A big-endian bit reader over an RBSP.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bit(&mut self) -> Result<u32, String> {
        let byte = self
            .data
            .get(self.pos / 8)
            .ok_or_else(|| format!("SPS ends at bit {}", self.pos))?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Ok(u32::from(bit))
    }

    fn flag(&mut self) -> Result<bool, String> {
        Ok(self.bit()? == 1)
    }

    fn bits(&mut self, n: u32) -> Result<u32, String> {
        (0..n).try_fold(0, |acc, _| Ok((acc << 1) | self.bit()?))
    }

    fn skip(&mut self, n: usize) -> Result<(), String> {
        for _ in 0..n {
            self.bit()?;
        }
        Ok(())
    }

    /// `ue(v)`: Exp-Golomb, at most 32 leading zeros as the syntax allows.
    fn ue(&mut self) -> Result<u32, String> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return Err(format!("Exp-Golomb code at bit {} is too long", self.pos));
            }
        }
        let value = (1u64 << zeros) - 1 + u64::from(self.bits(zeros)?);
        u32::try_from(value).map_err(|_| format!("Exp-Golomb value {value} overflows"))
    }

    /// `se(v)`.
    fn se(&mut self) -> Result<i64, String> {
        let k = i64::from(self.ue()?);
        Ok(if k % 2 == 1 { (k + 1) / 2 } else { -(k / 2) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes bits MSB first, for building SPSs field by field.
    #[derive(Default)]
    struct BitWriter {
        bytes: Vec<u8>,
        len: usize,
    }

    impl BitWriter {
        fn bits(&mut self, value: u32, n: u32) -> &mut Self {
            for i in (0..n).rev() {
                if self.len.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                let bit = u8::try_from((value >> i) & 1).unwrap();
                *self.bytes.last_mut().unwrap() |= bit << (7 - self.len % 8);
                self.len += 1;
            }
            self
        }

        fn ue(&mut self, value: u32) -> &mut Self {
            let coded = value + 1;
            let width = 32 - coded.leading_zeros();
            self.bits(0, width - 1).bits(coded, width)
        }

        fn se(&mut self, value: i32) -> &mut Self {
            let mapped = if value > 0 {
                2 * value.unsigned_abs() - 1
            } else {
                2 * value.unsigned_abs()
            };
            self.ue(mapped)
        }

        /// The NAL unit: header, then the payload with emulation prevention.
        fn nal(&self) -> Vec<u8> {
            let mut out = vec![0x67];
            let mut zeros = 0;
            for &b in &self.bytes {
                if zeros >= 2 && b <= 3 {
                    out.push(3);
                    zeros = 0;
                }
                zeros = if b == 0 { zeros + 1 } else { 0 };
                out.push(b);
            }
            out
        }
    }

    /// A High-profile SPS with a scaling matrix, POC type 1, field coding,
    /// cropping and every VUI field before the colour description, so each
    /// skipped branch has to be stepped over correctly.
    fn high_profile_sps(signal: Option<(u32, Option<u32>)>) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.bits(100, 8).bits(0, 8).bits(40, 8).ue(0);
        w.ue(1).ue(0).ue(0).bits(0, 1); // 4:2:0, 8-bit, no bypass
        w.bits(1, 1); // seq_scaling_matrix_present_flag
        for i in 0..8 {
            let present = i == 0 || i == 6;
            w.bits(u32::from(present), 1);
            if present {
                w.se(-8); // next_scale 0: the rest of the list is implied
            }
        }
        w.ue(0).ue(1).bits(0, 1).se(-2).se(1).ue(2).se(5).se(-3);
        w.ue(4)
            .bits(0, 1)
            .ue(19)
            .ue(14)
            .bits(0, 1)
            .bits(1, 1)
            .bits(1, 1);
        w.bits(1, 1).ue(0).ue(2).ue(0).ue(1); // cropping
        w.bits(1, 1); // vui_parameters_present_flag
        w.bits(1, 1).bits(255, 8).bits(4, 16).bits(3, 16); // extended SAR
        w.bits(1, 1).bits(1, 1); // overscan
        match signal {
            None => {
                w.bits(0, 1);
            }
            Some((full, colour)) => {
                w.bits(1, 1).bits(5, 3).bits(full, 1);
                match colour {
                    None => {
                        w.bits(0, 1);
                    }
                    Some(matrix) => {
                        w.bits(1, 1).bits(1, 8).bits(1, 8).bits(matrix, 8);
                    }
                }
            }
        }
        w.bits(0, 1).bits(1, 1); // timing absent, then trailing bits
        w.nal()
    }

    #[test]
    fn reads_the_range_and_matrix_past_every_optional_field() {
        assert_eq!(
            video_signal(&high_profile_sps(Some((1, Some(1))))),
            Ok(VideoSignal {
                full_range: Some(true),
                matrix: Some(1),
            })
        );
        assert_eq!(
            video_signal(&high_profile_sps(Some((0, None)))),
            Ok(VideoSignal {
                full_range: Some(false),
                matrix: None,
            })
        );
        assert_eq!(
            video_signal(&high_profile_sps(None)),
            Ok(VideoSignal::default())
        );
    }

    #[test]
    fn a_truncated_or_foreign_nal_is_an_error() {
        let sps = high_profile_sps(Some((1, Some(9))));
        assert!(video_signal(&sps[..sps.len() - 4]).is_err());
        assert!(video_signal(&[0x68, 0xff]).is_err());
        assert!(video_signal(&[]).is_err());
    }

    #[test]
    fn emulation_prevention_bytes_are_removed() {
        assert_eq!(
            unescape(&[0, 0, 3, 1, 0, 0, 3, 0, 3]),
            [0, 0, 1, 0, 0, 0, 3]
        );
    }

    /// An MP4 whose first video track's `avc1` entry carries `colr`, behind
    /// a sound track that must be skipped.
    fn mp4_with_colr(colr: Option<&[u8]>) -> Vec<u8> {
        fn bx(kind: [u8; 4], payload: &[u8]) -> Vec<u8> {
            let mut out = u32::try_from(payload.len() + 8)
                .unwrap()
                .to_be_bytes()
                .to_vec();
            out.extend_from_slice(&kind);
            out.extend_from_slice(payload);
            out
        }
        let trak = |handler: &[u8; 4], entry: Vec<u8>| {
            let hdlr = [&[0u8; 8][..], handler, &[0; 12]].concat();
            let stsd = [&[0, 0, 0, 0, 0, 0, 0, 1][..], &entry].concat();
            let stbl = bx(*b"stbl", &bx(*b"stsd", &stsd));
            let mdia = [bx(*b"hdlr", &hdlr), bx(*b"minf", &stbl)].concat();
            bx(*b"trak", &bx(*b"mdia", &mdia))
        };
        let mut avc1 = vec![0u8; 78];
        avc1.extend(bx(*b"avcC", &[1, 100, 0, 40]));
        if let Some(colr) = colr {
            avc1.extend(bx(*b"colr", colr));
        }
        let mut sound = vec![0u8; 28];
        sound.extend(bx(*b"colr", b"nclx\0\x01\0\x01\0\x05\x80"));
        let moov = [
            trak(b"soun", bx(*b"mp4a", &sound)),
            trak(b"vide", bx(*b"avc1", &avc1)),
        ]
        .concat();
        [
            bx(*b"ftyp", b"isom"),
            bx(*b"mdat", &[0; 64]),
            bx(*b"moov", &moov),
        ]
        .concat()
    }

    fn nclx(matrix: u8, full: bool) -> Vec<u8> {
        [&b"nclx"[..], &[0, 1, 0, 1, 0, matrix, u8::from(full) << 7]].concat()
    }

    fn colour(matrix: u16, full_range: bool) -> FrameColour {
        FrameColour { matrix, full_range }
    }

    /// The precedence `PyAV` 17.0.1 showed on clips built for each case
    /// (`.work` probe clips `a` to `h`): the SPS wins field by field, the
    /// `colr` box fills what it leaves out, and a reserved SPS matrix reads
    /// as unspecified while a `colr` one is kept.
    #[test]
    fn the_sps_wins_field_by_field_over_the_colr_box() {
        let none = high_profile_sps(None);
        let tv_709 = high_profile_sps(Some((0, Some(1))));
        let pc_601 = high_profile_sps(Some((1, Some(6))));
        let pc_only = high_profile_sps(Some((1, None)));
        let tv_reserved = high_profile_sps(Some((0, Some(3))));
        let nclc_709 = [&b"nclc"[..], &[0, 1, 0, 1, 0, 1]].concat();
        for (sps, colr, want) in [
            (&none, None, colour(2, false)),
            (&tv_709, None, colour(1, false)),
            (&pc_only, None, colour(2, true)),
            (&none, Some(nclx(1, true)), colour(1, true)),
            (&none, Some(nclx(6, false)), colour(6, false)),
            (&none, Some(nclx(3, false)), colour(3, false)),
            (&none, Some(nclc_709), colour(1, false)),
            (&tv_709, Some(nclx(6, true)), colour(1, false)),
            (&pc_601, Some(nclx(1, false)), colour(6, true)),
            (&pc_only, Some(nclx(1, false)), colour(1, true)),
            (&tv_reserved, Some(nclx(1, true)), colour(2, false)),
        ] {
            let mp4 = mp4_with_colr(colr.as_deref());
            assert_eq!(frame_colour(sps, &mp4), Ok(want), "{colr:?}");
        }
    }

    #[test]
    fn a_malformed_container_reads_as_no_colr_box() {
        let sps = high_profile_sps(None);
        let mp4 = mp4_with_colr(Some(&nclx(1, true)));
        for cut in [0, 7, 40, mp4.len() - 3] {
            assert!(frame_colour(&sps, &mp4[..cut]).is_ok(), "{cut}");
        }
        assert_eq!(colr_box(&mp4[..mp4.len() - 3]), None);
        assert_eq!(colr_box(b"\0\0\0\x01moov"), None);
    }
}
