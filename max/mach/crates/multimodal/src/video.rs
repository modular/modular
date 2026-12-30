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
//! Video container metadata and frame-sampling math, shared byte-for-byte
//! between the engine and the router: mach's `crates/multimodal/src/video.rs`
//! and mammoth's `rust/multimodal/src/video.rs` are the same file, enforced by
//! mammoth's `scripts/check-multimodal-sync.sh`.
//!
//! The router has to declare a video's placeholder layout — how many frames,
//! how many soft tokens each, and the per-frame timestamp text — BEFORE it can
//! splice the prompt, and it must do so without decoding pixels (decode is the
//! engine's job, and CPU-heavy work does not belong in a shared router).
//!
//! Everything here is derived from the MP4 sample tables alone: dimensions,
//! frame count, timescale and duration. That is the video analogue of reading
//! an image's header for its dimensions.
//!
//! # Why the frame count comes from the sample tables
//!
//! `MAX`'s `Gemma4VideoProcessor._decode_video` decodes every frame and samples
//! by index into `len(all_frames)`. The router cannot do that. It uses the
//! container's sample count instead, and the engine MUST use the same number
//! rather than its own decoded count, or the two sides disagree on indices and
//! timestamps and every request fails its declared-count assertion.
//!
//! For a well-formed, NON-FRAGMENTED MP4 the two are equal (verified on the
//! fixture here and on the eval corpus). A fragmented MP4 (`moof`/`trun`)
//! carries samples the `moov` `stsz` does not count, so the engine's demuxer
//! sees more samples than this parser declares and the request fails the
//! declared-count assertion — a clean rejection, not a shifted clip. Where
//! the counts differ on a plain MP4 the file is damaged, with the same clean
//! per-request rejection instead of silently shifting every frame.
//!
//! Sampling and timestamps match the reference exactly:
//!   * `indices = linspace(0, total-1, num_frames)` truncated to integers, or
//!     `0..total` when the clip is shorter than the request,
//!   * `fps = sample_count / (duration / timescale)`, falling back to 24.0,
//!   * `timestamps[i] = indices[i] / fps` — derived from the INDEX, not from
//!     container presentation timestamps.

/// Frames sampled per video when the caller expresses no preference
/// (`Gemma4VideoProcessor.num_frames`).
pub const DEFAULT_NUM_FRAMES: usize = 32;

/// Frame rate assumed when the container reports none, matching the
/// reference's `effective_fps = fps or 24.0`.
pub const FALLBACK_FPS: f64 = 24.0;

/// Why video metadata could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VideoError {
    /// The bytes are not a recognizable MP4/ISO-BMFF container.
    NotMp4,
    /// No video track was found (audio-only, or a damaged sample table).
    NoVideoTrack,
    /// A box declared a length that runs past the end of the payload.
    Truncated,
    /// The container holds a video track with zero frames.
    NoFrames,
    /// The video track's codec is not one the engine can decode. Carries the
    /// sample-entry fourcc so the message can name it.
    UnsupportedCodec([u8; 4]),
}

impl core::fmt::Display for VideoError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotMp4 => write!(f, "not an MP4 container"),
            Self::NoVideoTrack => write!(f, "MP4 has no video track"),
            Self::Truncated => write!(f, "MP4 box runs past the end of the payload"),
            Self::NoFrames => write!(f, "MP4 video track has no frames"),
            Self::UnsupportedCodec(cc) => write!(
                f,
                "unsupported video codec '{}'; only H.264 (avc1) in MP4 is supported",
                String::from_utf8_lossy(cc)
            ),
        }
    }
}

impl std::error::Error for VideoError {}

/// What the sample tables say about a video track, with no pixel decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mp4Metadata {
    /// Coded frame width in pixels (the `stsd` visual sample entry).
    pub width: u32,
    /// Coded frame height in pixels.
    pub height: u32,
    /// Number of coded frames (`stsz` sample count).
    pub frame_count: u32,
    /// Media timescale, in units per second (`mdhd`).
    pub timescale: u32,
    /// Track duration in `timescale` units (`mdhd`).
    pub duration: u64,
    /// Sample-entry fourcc, e.g. `avc1`.
    pub codec: [u8; 4],
    /// Whether the track's composition-time offsets (`ctts`) actually VARY,
    /// which means frame reordering, which in practice means B-frames.
    ///
    /// `ctts` presence alone is not the signal: some encoders/remuxers emit a
    /// `ctts` with all-zero or constant offsets on streams with no reordering
    /// at all (a constant delay normalizes back to `cts == dts`, which is
    /// also how the engine's demuxer sees it), and flagging those would
    /// misreport perfectly ordinary clips. A malformed/truncated `ctts`
    /// counts as reordering, conservatively — but the bit gates nothing, so
    /// that only affects what this metadata reports.
    ///
    /// Informational container metadata: reordered clips are served, and no
    /// production code consults this bit. The engine's decode path makes its
    /// own routing decision (decode-all vs keyframe-seek) from the demuxed
    /// samples' composition-vs-decode timestamps, which derive from the same
    /// `ctts` variance signal independently of this parser. A clip whose
    /// sample tables are genuinely broken fails in the engine's demux or
    /// decode with a typed error rather than being rejected from metadata.
    pub has_reordering: bool,
}

impl Mp4Metadata {
    /// Average frame rate, `sample_count / (duration / timescale)`, which is
    /// what `PyAV` reports as `stream.average_rate`. `None` when the container
    /// gives no usable duration, in which case callers use [`FALLBACK_FPS`].
    #[must_use]
    pub fn average_fps(&self) -> Option<f64> {
        if self.timescale == 0 || self.duration == 0 {
            return None;
        }
        let seconds = self.duration as f64 / f64::from(self.timescale);
        if seconds <= 0.0 {
            return None;
        }
        Some(f64::from(self.frame_count) / seconds)
    }

    /// [`Self::average_fps`] with the reference's 24.0 fallback applied.
    #[must_use]
    pub fn effective_fps(&self) -> f64 {
        self.average_fps().unwrap_or(FALLBACK_FPS)
    }

    /// True when the track's codec is one the engine's decoder handles.
    ///
    /// Only `avc1`. `avc3` is H.264 too, but it carries its parameter sets
    /// in-band rather than in an `avcC` box, which the engine's
    /// avcC-header-prepending packetizer does not handle (and the engine's
    /// demuxer does not recognize the `avc3` sample entry at all), so
    /// accepting it here would make the router forward a clip the engine is
    /// guaranteed to reject. Re-add it only together with in-band
    /// parameter-set decode.
    #[must_use]
    pub fn is_h264(&self) -> bool {
        matches!(&self.codec, b"avc1")
    }

    /// True when the track is H.265/HEVC: `hvc1` (parameter sets in the
    /// `hvcC` box) or `hev1` (parameter sets also in band). The engine
    /// decodes these through libavcodec, which reads both, so unlike `avc3`
    /// the in-band variant is accepted. Only MiniMax-M3's clip path decodes
    /// HEVC, and only in an engine built with its `hevc` feature.
    #[must_use]
    pub fn is_hevc(&self) -> bool {
        matches!(&self.codec, b"hvc1" | b"hev1")
    }
}

/// Frames per second the `qwen3_5` path samples at
/// (`Qwen3VLVideoProcessor.fps`), independent of the container's own rate.
pub const QWEN_TARGET_FPS: f64 = 2.0;

/// Fewest frames the `qwen3_5` path samples, unless the clip is shorter
/// (`Qwen3VLVideoProcessor.min_frames`).
pub const QWEN_MIN_FRAMES: usize = 4;

/// Most frames the `qwen3_5` path samples
/// (`Qwen3VLVideoProcessor.max_frames`).
pub const QWEN_MAX_FRAMES: usize = 768;

/// How many frames the `qwen3_5` path samples from a clip of `total` frames at
/// `container_fps`, per `Qwen3VLVideoProcessor.sample_frames`:
///
/// ```text
/// n = int(total / container_fps * 2)
/// n = min(max(n, 4), 768, total)
/// ```
///
/// Duration-dependent, unlike the fixed [`DEFAULT_NUM_FRAMES`] the gemma4 path
/// uses — a longer clip yields more frames. Both the router and the engine call
/// this so they agree on the count without putting it on the wire.
///
/// A clip shorter than [`QWEN_MIN_FRAMES`] yields every frame: the `total`
/// clamp is applied last and wins over the floor.
#[must_use]
pub fn qwen_sampled_frame_count(total: usize, container_fps: f64) -> usize {
    if total == 0 {
        return 0;
    }
    let fps = if container_fps > 0.0 {
        container_fps
    } else {
        FALLBACK_FPS
    };
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "Python int() truncates toward zero, and the value is clamped to `total` below"
    )]
    let scaled = (total as f64 / fps * QWEN_TARGET_FPS) as usize;
    scaled.clamp(QWEN_MIN_FRAMES, QWEN_MAX_FRAMES).min(total)
}

/// `linspace(0, total-1, num_frames)` with numpy's `.round()` — the `qwen3_5`
/// path's `sample_frames`.
///
/// Deliberately separate from [`sample_frame_indices`], which TRUNCATES to
/// match gemma4's `dtype=int` reference. numpy rounds half to EVEN, so the two
/// pick different frames wherever a `linspace` value lands on `.5`: at
/// `total = 6, num_frames = 5` the middle value 2.5 rounds to 2 here and
/// truncates to 2 there, but at `total = 10, num_frames = 5` the 4.5 rounds to
/// 4 while away-from-zero rounding would give 5.
#[must_use]
pub fn qwen_sample_frame_indices(total: usize, num_frames: usize) -> Vec<usize> {
    if num_frames == 0 || total == 0 {
        return Vec::new();
    }
    if num_frames == 1 {
        return vec![0];
    }
    if total <= num_frames {
        return (0..total).collect();
    }
    let last = (total - 1) as f64;
    let denom = (num_frames - 1) as f64;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "values lie in [0, total-1] and round_ties_even keeps them integral"
    )]
    (0..num_frames)
        .map(|i| (i as f64 * last / denom).round_ties_even() as usize)
        .collect()
}

/// The per-temporal-patch timestamp labels a `qwen3_5` video prompt carries,
/// in seconds, per `Qwen3VLProcessor._calculate_timestamps`.
///
/// Each label is the AVERAGE of its temporal patch's two frame timestamps, not
/// either frame's own: `indices` is first padded to a multiple of
/// `temporal_patch_size` by repeating the last index, then consecutive pairs
/// are averaged. The result has one entry per patch, i.e. per placeholder run.
///
/// Rendered as `<{t:.1f} seconds>` in the prompt — NOT gemma4's `MM:SS`, which
/// [`format_timestamp`] produces.
#[must_use]
pub fn qwen_frame_timestamps(
    indices: &[usize],
    container_fps: f64,
    temporal_patch_size: usize,
) -> Vec<f64> {
    if indices.is_empty() || temporal_patch_size == 0 {
        return Vec::new();
    }
    let fps = if container_fps > 0.0 {
        container_fps
    } else {
        FALLBACK_FPS
    };
    let mut padded: Vec<usize> = indices.to_vec();
    while !padded.len().is_multiple_of(temporal_patch_size) {
        padded.push(*padded.last().expect("non-empty"));
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "frame indices are far below f64's exact-integer range"
    )]
    padded
        .chunks(temporal_patch_size)
        .map(|chunk| {
            let first = chunk[0] as f64 / fps;
            let last = chunk[chunk.len() - 1] as f64 / fps;
            f64::midpoint(first, last)
        })
        .collect()
}

/// `linspace(0, total-1, num_frames)` truncated to integers — the reference's
/// `_sample_frame_indices`. A clip shorter than the request yields every frame.
///
/// # Panics
///
/// Never: `num_frames == 0` returns an empty vector rather than dividing by
/// zero, and the `total <= num_frames` branch covers `total == 0`.
#[must_use]
pub fn sample_frame_indices(total: usize, num_frames: usize) -> Vec<usize> {
    if num_frames == 0 {
        return Vec::new();
    }
    if total <= num_frames {
        return (0..total).collect();
    }
    // numpy truncates toward zero for non-negative values, so `as usize` on the
    // f64 product reproduces `dtype=int` exactly.
    let last = (total - 1) as f64;
    let denom = (num_frames - 1) as f64;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    (0..num_frames)
        .map(|i| (i as f64 * last / denom) as usize)
        .collect()
}

/// Per-frame timestamps in seconds, `index / fps` — derived from the sampled
/// INDEX rather than the container's presentation timestamps, matching the
/// reference.
#[must_use]
pub fn frame_timestamps(indices: &[usize], fps: f64) -> Vec<f64> {
    let fps = if fps > 0.0 { fps } else { FALLBACK_FPS };
    #[allow(clippy::cast_precision_loss)]
    indices.iter().map(|&i| i as f64 / fps).collect()
}

/// Renders a timestamp the way gemma4's per-frame prompt text does: `MM:SS`,
/// truncated to whole seconds, with minutes growing past 99 rather than
/// wrapping.
#[must_use]
pub fn format_timestamp(seconds: f64) -> String {
    let total = if seconds.is_finite() && seconds > 0.0 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            seconds as u64
        }
    } else {
        0
    };
    format!("{:02}:{:02}", total / 60, total % 60)
}

// ---------------------------------------------------------------- box parsing

/// One ISO-BMFF box header: its fourcc and the payload range within the input.
struct Box<'a> {
    kind: [u8; 4],
    payload: &'a [u8],
    /// Offset just past this box, for iterating siblings.
    end: usize,
}

/// Reads the box starting at `at`. Handles the 32-bit, 64-bit (`size == 1`) and
/// to-end-of-file (`size == 0`) length encodings.
fn read_box(data: &[u8], at: usize) -> Result<Box<'_>, VideoError> {
    let hdr = data.get(at..at + 8).ok_or(VideoError::Truncated)?;
    let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
    let kind = [hdr[4], hdr[5], hdr[6], hdr[7]];
    let (body_start, size) = match size32 {
        // 64-bit largesize follows the header.
        1 => {
            let l = data.get(at + 8..at + 16).ok_or(VideoError::Truncated)?;
            let large = u64::from_be_bytes([l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7]]);
            let large = usize::try_from(large).map_err(|_| VideoError::Truncated)?;
            (at + 16, large)
        }
        // Extends to end of file.
        0 => (at + 8, data.len() - at),
        _ => (at + 8, size32),
    };
    if size < body_start - at {
        return Err(VideoError::Truncated);
    }
    let end = at.checked_add(size).ok_or(VideoError::Truncated)?;
    if end > data.len() {
        return Err(VideoError::Truncated);
    }
    Ok(Box {
        kind,
        payload: data.get(body_start..end).ok_or(VideoError::Truncated)?,
        end,
    })
}

/// Calls `f` for each direct child box of `data`, stopping early if it returns
/// `false`. A malformed child aborts the walk rather than being skipped.
fn walk(data: &[u8], mut f: impl FnMut(&Box<'_>) -> bool) -> Result<(), VideoError> {
    let mut at = 0usize;
    while at + 8 <= data.len() {
        let b = read_box(data, at)?;
        // A zero-length box would loop forever.
        if b.end <= at {
            return Err(VideoError::Truncated);
        }
        let next = b.end;
        if !f(&b) {
            break;
        }
        at = next;
    }
    Ok(())
}

/// Finds the first direct child with `kind`. A malformed box ends the search
/// rather than propagating, so a caller that simply has no such child and one
/// whose child list is damaged both see `None`.
fn find(data: &[u8], kind: [u8; 4]) -> Option<&[u8]> {
    let mut at = 0usize;
    while at + 8 <= data.len() {
        let b = read_box(data, at).ok()?;
        if b.end <= at {
            return None;
        }
        if b.kind == kind {
            return Some(b.payload);
        }
        at = b.end;
    }
    None
}

/// `mdhd` timescale and duration, for both version 0 (32-bit times) and
/// version 1 (64-bit times).
fn parse_mdhd(p: &[u8]) -> Option<(u32, u64)> {
    let version = *p.first()?;
    if version == 1 {
        // version+flags(4) creation(8) modification(8) timescale(4) duration(8)
        let ts = u32::from_be_bytes(p.get(20..24)?.try_into().ok()?);
        let dur = u64::from_be_bytes(p.get(24..32)?.try_into().ok()?);
        Some((ts, dur))
    } else {
        // version+flags(4) creation(4) modification(4) timescale(4) duration(4)
        let ts = u32::from_be_bytes(p.get(12..16)?.try_into().ok()?);
        let dur = u32::from_be_bytes(p.get(16..20)?.try_into().ok()?);
        Some((ts, u64::from(dur)))
    }
}

/// `stsz` sample count: `version+flags(4)` `sample_size(4)` `sample_count(4)`.
fn parse_stsz_count(p: &[u8]) -> Option<u32> {
    Some(u32::from_be_bytes(p.get(8..12)?.try_into().ok()?))
}

/// Whether a `ctts` payload implies actual frame reordering: true only when
/// its composition offsets VARY. An all-zero or constant-offset `ctts`
/// (emitted by some encoders/remuxers on streams with no B-frames) describes
/// `cts == dts` after the constant delay is normalized away, so flagging on
/// mere presence would misreport ordinary clips. A truncated/undecipherable
/// table is treated as reordering, conservatively; the bit is informational
/// only (the engine routes its decode path from the demuxed samples'
/// timestamps, not from this parser), and a genuinely broken table fails the
/// engine's demux with a typed error.
///
/// Layout: `version+flags(4)` `entry_count(4)`, then `entry_count` x
/// `[sample_count u32][sample_offset u32|i32]`. Offsets are compared as raw
/// big-endian bytes, which detects variance for both the unsigned (version 0)
/// and signed (version 1) encodings.
fn ctts_implies_reordering(p: &[u8]) -> bool {
    let Some(count) = p
        .get(4..8)
        .map(|b| u32::from_be_bytes(b.try_into().expect("4 bytes")))
    else {
        return true;
    };
    let mut first: Option<&[u8]> = None;
    for i in 0..count as usize {
        let Some(at) = i.checked_mul(8).and_then(|o| o.checked_add(12)) else {
            return true;
        };
        let Some(offset) = p.get(at..at + 4) else {
            return true;
        };
        match first {
            None => first = Some(offset),
            Some(f) if f != offset => return true,
            Some(_) => {}
        }
    }
    false
}

/// The first visual sample entry in `stsd`: its fourcc and coded dimensions.
///
/// Layout: `version+flags(4)` `entry_count(4)`, then each entry as
/// `[u32 size][fourcc][6 reserved][u16 data_ref]` followed by the visual
/// sample entry body, whose width and height are two `u16` at offset 24.
fn parse_stsd_visual(p: &[u8]) -> Option<([u8; 4], u32, u32)> {
    let entries = p.get(4..)?;
    let b = read_box(entries, 4).ok()?;
    // Visual sample entry body: 6 reserved + 2 data_ref + 16 predefined/reserved
    // = 24 bytes before width/height.
    let w = u16::from_be_bytes(b.payload.get(24..26)?.try_into().ok()?);
    let h = u16::from_be_bytes(b.payload.get(26..28)?.try_into().ok()?);
    Some((b.kind, u32::from(w), u32::from(h)))
}

/// Reads a video track's metadata from MP4 bytes without decoding any pixels.
///
/// # Errors
///
/// [`VideoError::NotMp4`] when there is no `moov`, [`VideoError::NoVideoTrack`]
/// when no track has a `vide` handler with a readable sample table,
/// [`VideoError::NoFrames`] for an empty track, and [`VideoError::Truncated`]
/// when a box length runs past the payload.
pub fn parse_mp4_metadata(data: &[u8]) -> Result<Mp4Metadata, VideoError> {
    let moov = find(data, *b"moov").ok_or(VideoError::NotMp4)?;

    let mut result: Option<Mp4Metadata> = None;
    walk(moov, |b| {
        if &b.kind != b"trak" {
            return true;
        }
        let Some(mdia) = find(b.payload, *b"mdia") else {
            return true;
        };
        // Only the video track; hdlr's handler_type sits after version+flags
        // and a predefined word.
        let is_video = find(mdia, *b"hdlr")
            .and_then(|h| h.get(8..12))
            .is_some_and(|t| t == b"vide");
        if !is_video {
            return true;
        }
        let Some((timescale, duration)) = find(mdia, *b"mdhd").and_then(parse_mdhd) else {
            return true;
        };
        let Some(stbl) = find(mdia, *b"minf").and_then(|minf| find(minf, *b"stbl")) else {
            return true;
        };
        let Some(frame_count) = find(stbl, *b"stsz").and_then(parse_stsz_count) else {
            return true;
        };
        let Some((codec, width, height)) = find(stbl, *b"stsd").and_then(parse_stsd_visual) else {
            return true;
        };
        let has_reordering = find(stbl, *b"ctts").is_some_and(ctts_implies_reordering);
        result = Some(Mp4Metadata {
            width,
            height,
            frame_count,
            timescale,
            duration,
            codec,
            has_reordering,
        });
        false
    })?;

    let meta = result.ok_or(VideoError::NoVideoTrack)?;
    if meta.frame_count == 0 {
        return Err(VideoError::NoFrames);
    }
    Ok(meta)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 16 frames, 8 fps, 64x64, H.264 in MP4 — generated with `PyAV`, which is
    /// the same decoder `MAX` uses, so its reported metadata is the reference.
    const TINY: &[u8] = include_bytes!("../testdata/tiny_16f_8fps_64x64.mp4");

    #[test]
    fn parses_fixture_metadata_without_decoding() {
        let m = parse_mp4_metadata(TINY).unwrap();
        assert_eq!((m.width, m.height), (64, 64));
        assert_eq!(m.frame_count, 16, "stsz sample count");
        assert_eq!((m.timescale, m.duration), (16_384, 32_768));
        assert_eq!(&m.codec, b"avc1");
        assert!(m.is_h264());
        // The PyAV-encoded fixture uses B-frames, so it carries a ctts box.
        assert!(m.has_reordering, "fixture is a reordered (B-frame) stream");
    }

    /// Returns the fixture with every `ctts` `sample_offset` rewritten to
    /// `off`. Box layout from the fourcc: `[fourcc][version+flags u32]`
    /// `[entry_count u32]`, then `[sample_count u32][sample_offset u32]` per
    /// entry.
    fn with_constant_ctts_offsets(bytes: &[u8], off: u32) -> Vec<u8> {
        let pos = bytes
            .windows(4)
            .position(|w| w == b"ctts")
            .expect("fixture has a ctts box");
        let count = u32::from_be_bytes(bytes[pos + 8..pos + 12].try_into().unwrap()) as usize;
        assert!(count > 0, "fixture ctts must have entries");
        let mut out = bytes.to_vec();
        for i in 0..count {
            let at = pos + 16 + i * 8;
            out[at..at + 4].copy_from_slice(&off.to_be_bytes());
        }
        out
    }

    /// A `ctts` whose offsets are all zero or all one constant describes NO
    /// reordering (`cts == dts` once the constant delay normalizes away);
    /// flagging it would misreport ordinary clips. Only varying offsets
    /// count.
    #[test]
    fn constant_or_zero_ctts_offsets_are_not_reordering() {
        for off in [0u32, 1024] {
            let bytes = with_constant_ctts_offsets(TINY, off);
            let m = parse_mp4_metadata(&bytes).unwrap();
            assert!(!m.has_reordering, "constant offset {off} is not reordering");
        }
    }

    /// A `ctts` that cannot be read to the end counts as reordering,
    /// conservatively. The bit is informational, so this only pins what the
    /// metadata reports; a genuinely broken table fails the engine's demux.
    #[test]
    fn truncated_ctts_counts_as_reordering() {
        let pos = TINY.windows(4).position(|w| w == b"ctts").unwrap();
        let mut bad = TINY.to_vec();
        bad[pos + 8..pos + 12].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(parse_mp4_metadata(&bad).unwrap().has_reordering);
    }

    /// `avc3` is H.264, but its in-band parameter sets are not something the
    /// engine's avcC-based packetizer (or demuxer) handles; advertising it
    /// would accept clips the engine is guaranteed to reject.
    #[test]
    fn avc3_does_not_pass_the_codec_gate() {
        let m = Mp4Metadata {
            codec: *b"avc3",
            ..parse_mp4_metadata(TINY).unwrap()
        };
        assert!(!m.is_h264());
        assert!(!m.is_hevc());
        let msg = VideoError::UnsupportedCodec(*b"avc3").to_string();
        assert!(
            msg.ends_with("only H.264 (avc1) in MP4 is supported"),
            "{msg}"
        );
    }

    /// Both HEVC sample entries are HEVC and neither is H.264.
    #[test]
    fn hvc1_and_hev1_are_hevc() {
        for codec in [*b"hvc1", *b"hev1"] {
            let m = Mp4Metadata {
                codec,
                ..parse_mp4_metadata(TINY).unwrap()
            };
            assert!(m.is_hevc() && !m.is_h264(), "{codec:?}");
        }
        assert!(!parse_mp4_metadata(TINY).unwrap().is_hevc());
    }

    /// `PyAV` reports `average_rate` 8 for the fixture; the sample tables must give
    /// the same answer, because the engine derives timestamps from it.
    #[test]
    fn average_fps_matches_the_container() {
        let m = parse_mp4_metadata(TINY).unwrap();
        assert!((m.average_fps().unwrap() - 8.0).abs() < 1e-9);
        assert!((m.effective_fps() - 8.0).abs() < 1e-9);
    }

    #[test]
    fn average_fps_falls_back_without_a_duration() {
        let m = Mp4Metadata {
            width: 64,
            height: 64,
            frame_count: 10,
            timescale: 1000,
            duration: 0,
            codec: *b"avc1",
            has_reordering: false,
        };
        assert_eq!(m.average_fps(), None);
        assert!((m.effective_fps() - FALLBACK_FPS).abs() < 1e-9);
    }

    /// Goldens from numpy: `np.linspace(0, total-1, num, dtype=int)`.
    #[test]
    fn sample_frame_indices_matches_numpy_linspace() {
        assert_eq!(
            sample_frame_indices(16, 8),
            vec![0, 2, 4, 6, 8, 10, 12, 15],
            "note the last index is 15, not 14"
        );
        assert_eq!(sample_frame_indices(16, 4), vec![0, 5, 10, 15]);
        assert_eq!(sample_frame_indices(100, 4), vec![0, 33, 66, 99]);
        assert_eq!(sample_frame_indices(1000, 32).len(), 32);
        assert_eq!(*sample_frame_indices(1000, 32).last().unwrap(), 999);
    }

    /// Pinned to `Qwen3VLVideoProcessor.sample_frames` run for real: the count
    /// scales with DURATION, unlike the gemma4 path's fixed 32.
    #[test]
    fn qwen_frame_count_follows_duration() {
        // (total, container_fps, expected)
        for &(total, fps, want) in &[
            (240usize, 24.0f64, 20usize), // 10 s at 24 fps -> 20 frames
            (300, 30.0, 20),              // 10 s at 30 fps -> 20 as well
            (16, 8.0, 4),                 // the 2 s test fixture
            (100, 25.0, 8),
            (61, 30.0, 4),
            (48000, 24.0, 768), // clamps at max_frames
            (7, 1.0, 7),        // container slower than the target rate
        ] {
            assert_eq!(
                qwen_sampled_frame_count(total, fps),
                want,
                "{total} frames at {fps} fps"
            );
        }
    }

    /// The `total` clamp is applied last, so a clip shorter than the floor
    /// yields every frame rather than being padded up to four.
    #[test]
    fn qwen_frame_count_clamps_to_the_clip() {
        assert_eq!(qwen_sampled_frame_count(5, 24.0), 4);
        assert_eq!(qwen_sampled_frame_count(2, 24.0), 2);
        assert_eq!(qwen_sampled_frame_count(1, 24.0), 1);
        assert_eq!(qwen_sampled_frame_count(0, 24.0), 0);
        // No declared rate falls back to 24, it does not divide by zero.
        assert_eq!(qwen_sampled_frame_count(240, 0.0), 20);
    }

    /// numpy's `.round()` is banker's rounding, and these three cases are
    /// where that differs from rounding half away from zero. Getting it wrong
    /// silently samples different frames than the reference.
    #[test]
    fn qwen_sample_indices_round_half_to_even() {
        assert_eq!(qwen_sample_frame_indices(6, 5), vec![0, 1, 2, 4, 5]); // 2.5 -> 2
        assert_eq!(qwen_sample_frame_indices(10, 5), vec![0, 2, 4, 7, 9]); // 4.5 -> 4
        assert_eq!(qwen_sample_frame_indices(14, 5), vec![0, 3, 6, 10, 13]); // 6.5 -> 6
    }

    /// The qwen sampler ROUNDS where the gemma4 one TRUNCATES, so they are not
    /// interchangeable even at the same requested count.
    #[test]
    fn qwen_sample_indices_differ_from_the_truncating_sampler() {
        assert_eq!(qwen_sample_frame_indices(240, 20)[1], 13);
        assert_eq!(sample_frame_indices(240, 20)[1], 12);
        assert_eq!(qwen_sample_frame_indices(16, 4), vec![0, 5, 10, 15]);
        assert_eq!(
            qwen_sample_frame_indices(100, 8),
            vec![0, 14, 28, 42, 57, 71, 85, 99]
        );
        assert!(qwen_sample_frame_indices(0, 4).is_empty());
        assert!(qwen_sample_frame_indices(10, 0).is_empty());
        assert_eq!(qwen_sample_frame_indices(10, 1), vec![0]);
    }

    /// A run's label is the AVERAGE of its temporal patch's two frames, so a
    /// 4-frame clip at 8 fps labels its two runs 0.06s and 0.31s -- not the
    /// first frame's time in each pair.
    #[test]
    fn qwen_timestamps_average_each_temporal_patch() {
        let indices = qwen_sample_frame_indices(16, 4); // [0, 5, 10, 15]
        let stamps = qwen_frame_timestamps(&indices, 8.0, 2);
        assert_eq!(
            stamps.len(),
            2,
            "one label per temporal patch, not per frame"
        );
        assert!((stamps[0] - f64::midpoint(0.0, 5.0 / 8.0)).abs() < 1e-12);
        assert!((stamps[1] - f64::midpoint(10.0 / 8.0, 15.0 / 8.0)).abs() < 1e-12);
    }

    /// An odd index count pads by repeating the LAST index, matching the
    /// reference, so the final patch's label is that frame's own time.
    #[test]
    fn qwen_timestamps_pad_an_odd_count() {
        let stamps = qwen_frame_timestamps(&[0, 4, 8], 4.0, 2);
        assert_eq!(stamps.len(), 2);
        assert!((stamps[0] - f64::midpoint(0.0, 1.0)).abs() < 1e-12);
        // Third index repeated: (8/4 + 8/4) / 2 = 2.0
        assert!((stamps[1] - 2.0).abs() < 1e-12);
        assert!(qwen_frame_timestamps(&[], 4.0, 2).is_empty());
        assert!(qwen_frame_timestamps(&[0, 1], 4.0, 0).is_empty());
    }

    /// A clip shorter than the request yields every frame, so a 16-frame clip
    /// asked for 32 gives 16 runs — not 32 with padding.
    #[test]
    fn short_clips_yield_every_frame() {
        assert_eq!(sample_frame_indices(16, 32), (0..16).collect::<Vec<_>>());
        assert_eq!(sample_frame_indices(1, 32), vec![0]);
        assert!(sample_frame_indices(0, 32).is_empty());
        assert!(sample_frame_indices(10, 0).is_empty());
    }

    #[test]
    fn timestamps_come_from_the_index_not_container_pts() {
        let m = parse_mp4_metadata(TINY).unwrap();
        let idx = sample_frame_indices(m.frame_count as usize, 8);
        let ts = frame_timestamps(&idx, m.effective_fps());
        let want = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.875];
        assert_eq!(ts.len(), want.len());
        for (got, want) in ts.iter().zip(want) {
            assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        }
    }

    #[test]
    fn timestamps_render_as_mm_ss() {
        assert_eq!(format_timestamp(0.0), "00:00");
        assert_eq!(format_timestamp(1.875), "00:01");
        assert_eq!(format_timestamp(61.9), "01:01");
        assert_eq!(format_timestamp(3599.0), "59:59");
        assert_eq!(format_timestamp(3600.0), "60:00", "minutes grow, not wrap");
        assert_eq!(format_timestamp(-1.0), "00:00");
        assert_eq!(format_timestamp(f64::NAN), "00:00");
    }

    #[test]
    fn rejects_non_mp4_and_truncated_input() {
        assert_eq!(parse_mp4_metadata(b""), Err(VideoError::NotMp4));
        assert_eq!(parse_mp4_metadata(b"not a video"), Err(VideoError::NotMp4));
        // A PNG header is a valid-looking box run but carries no moov.
        assert_eq!(
            parse_mp4_metadata(&[0x89, b'P', b'N', b'G', 0, 0, 0, 0]),
            Err(VideoError::NotMp4)
        );
        // Truncating mid-file must not panic; either error is acceptable.
        for cut in [16usize, 64, 512, 1024, 2000] {
            let _ = parse_mp4_metadata(&TINY[..cut.min(TINY.len())]);
        }
    }

    /// A box declaring a huge length must be rejected, not indexed past.
    #[test]
    fn rejects_a_box_longer_than_the_payload() {
        let mut bad = TINY.to_vec();
        bad[0..4].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(parse_mp4_metadata(&bad).is_err());
    }

    /// Differential check against real-world files, which the synthetic fixture
    /// cannot stand in for. Ignored by default because it needs media on disk:
    ///
    /// ```text
    /// MULTIMODAL_VIDEO_DIR=/path/to/mp4s cargo test -- --ignored --nocapture
    /// ```
    ///
    /// Prints what the sample tables say so the values can be diffed against
    /// `PyAV` (`stream.frames`, `average_rate`, `codec_context.width/height`),
    /// which is the decoder MAX uses.
    #[test]
    #[ignore = "needs real MP4s on disk; set MULTIMODAL_VIDEO_DIR"]
    fn parses_real_world_mp4s() {
        let Ok(dir) = std::env::var("MULTIMODAL_VIDEO_DIR") else {
            return;
        };
        let mut seen = 0;
        for entry in std::fs::read_dir(dir).expect("read dir").flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("mp4") {
                continue;
            }
            let bytes = std::fs::read(&path).expect("read mp4");
            let m =
                parse_mp4_metadata(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let idx = sample_frame_indices(m.frame_count as usize, DEFAULT_NUM_FRAMES);
            let ts = frame_timestamps(&idx, m.effective_fps());
            println!(
                "{}: {}x{} frames={} timescale={} duration={} codec={} fps={:.4} \
                 first_ts={:?} last_ts={:?}",
                path.file_name().unwrap().to_string_lossy(),
                m.width,
                m.height,
                m.frame_count,
                m.timescale,
                m.duration,
                String::from_utf8_lossy(&m.codec),
                m.effective_fps(),
                ts.first().map(|t| format_timestamp(*t)),
                ts.last().map(|t| format_timestamp(*t)),
            );
            assert!(m.is_h264(), "{}: not H.264", path.display());
            seen += 1;
        }
        assert!(seen > 0, "no .mp4 files found in MULTIMODAL_VIDEO_DIR");
    }

    /// A whole 32-frame clip's placeholder budget, the number that has to fit
    /// the engine's max-length: 32 frames x 66 soft tokens for 16:9.
    #[test]
    fn thirty_two_frames_of_16_9_is_2112_soft_tokens() {
        let per_frame = crate::video_config_for("gemma4")
            .expect("gemma4 serves video")
            .layout(1280, 720, None)
            .unwrap()
            .token_count;
        assert_eq!(per_frame, 66);
        assert_eq!(per_frame * 32, 2112);
    }
}
