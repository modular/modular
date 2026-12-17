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
//! In-engine video decode: MP4/H.264 container bytes to uniformly sampled,
//! patchified frames.
//!
//! MP4 demux is pure Rust (`re_mp4`) and H.264 decode is the vendored Cisco
//! `OpenH264` (`openh264`'s `source` feature, compiled in-tree by `cc`), so the
//! engine gains no system ffmpeg dependency and its container image is
//! unchanged. Only H.264 in MP4 is decodable; anything else is a typed
//! rejection rather than a silent failure.
//!
//! Decode is keyframe-aware: only the runs from each sampled frame's governing
//! keyframe (the container's `stss` sync-sample table) through that frame are
//! decoded, so a long clip sampled to 32 frames no longer decodes every frame
//! it carries. The seek path is reserved for B-frame-free streams, where an
//! IDR fully resets decoder state and sample position equals display position;
//! the equality test pins it to the decode-all reference byte-for-byte.
//! Reordered (B-frame) streams decode start-to-end instead: the container
//! hands samples in decode order, `OpenH264`'s reorder buffer emits frames in
//! display order, and the byte-exact `PyAV` reference test pins that mapping.
//! [`H264Demux::decode_sampled_parallel`] splits a reordered stream at its
//! closed GOPs, skips the GOPs that hold no sampled frame, and decodes the
//! rest on parallel threads.
//!
//! # Frame count comes from the sample tables, not the decode loop
//!
//! MAX's `Gemma4VideoProcessor` samples into `len(all_frames)` — the count it
//! got from decoding. The engine cannot do that here, because the ROUTER
//! already declared how many placeholder runs it spliced, and it derived that
//! number from the container's sample tables without decoding.
//!
//! So both sides sample against `multimodal::parse_mp4_metadata`'s frame count.
//! For a well-formed MP4 that equals the decoded count (verified on the eval
//! corpus). When it does not, the file is damaged, and rather than silently
//! shifting every frame the mismatch is reported so the request fails cleanly.

use std::sync::{
    Condvar, Mutex, PoisonError,
    atomic::{AtomicUsize, Ordering},
    mpsc::sync_channel,
};

use multimodal::{Mp4Metadata, sample_frame_indices};
use openh264::{
    decoder::{DecodeOptions, Decoder, Flush},
    formats::YUVSource,
};
use re_mp4::{Mp4, StsdBoxContent, TrackKind};

use crate::{PreprocessError, PreprocessedImage, Preprocessor};

/// One sampled, patchified frame together with the sample-table index it was
/// decoded from.
///
/// `source_index` is the frame's DISPLAY-order position within the container's
/// sample table — the identity of the pixels — not the ordinal within the
/// sampled set. Cache keys must bind the former: the ordinal's meaning shifts
/// with the requested `frame_count` (ordinal 1 of a 4-frame sampling and of an
/// 8-frame sampling are different source frames), so keying on it would alias
/// different frames of the same clip across requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampledFrame {
    /// Display-order index within the container's sample table.
    pub source_index: usize,
    /// The decoded, resized, patchified frame.
    pub image: PreprocessedImage,
}

/// Header-only sampling and resize decisions for a gemma4 clip.
#[derive(Clone, Debug)]
pub struct FrameClipPlan {
    /// Container metadata used for sampling and labels.
    pub metadata: Mp4Metadata,
    /// Display-order indices to decode.
    pub indices: Vec<usize>,
    plan: crate::Plan,
}

impl FrameClipPlan {
    /// Embedding rows produced by each sampled frame.
    #[must_use]
    pub fn tokens_per_run(&self) -> usize {
        self.plan.num_soft_tokens
    }
}

/// SPS/PPS plus the AVCC NAL length-prefix size, parsed from an `avcC` box.
struct AvcConfig {
    sps: Vec<Vec<u8>>,
    pps: Vec<Vec<u8>>,
    length_size: usize,
}

/// Parses the raw `avcC` payload (`re_mp4` hands it back starting at
/// `configurationVersion`, with no box header). Layout per ISO 14496-15:
/// `[version][profile][compat][level][6 bits reserved | 2 bits lengthSizeMinusOne]`
/// `[3 bits reserved | 5 bits numSPS]`, then each SPS as `[u16 len][bytes]`,
/// `[numPPS]`, then each PPS the same way.
fn parse_avcc(p: &[u8]) -> Result<AvcConfig, PreprocessError> {
    let err = || PreprocessError::Decode("truncated avcC box".to_owned());
    let mut i = 4usize; // version, profile, compat, level
    let length_size = (*p.get(i).ok_or_else(err)? & 0x3) as usize + 1;
    i += 1;
    let num_sps = (*p.get(i).ok_or_else(err)? & 0x1f) as usize;
    i += 1;
    let mut sps = Vec::with_capacity(num_sps);
    for _ in 0..num_sps {
        i = read_nal(p, i, &mut sps).ok_or_else(err)?;
    }
    let pps_count = *p.get(i).ok_or_else(err)? as usize;
    i += 1;
    let mut pps = Vec::with_capacity(pps_count);
    for _ in 0..pps_count {
        i = read_nal(p, i, &mut pps).ok_or_else(err)?;
    }
    Ok(AvcConfig {
        sps,
        pps,
        length_size,
    })
}

/// Reads one `[u16 len][bytes]` NAL at `i`, pushes it, and returns the new
/// offset, or `None` on truncation.
fn read_nal(p: &[u8], i: usize, out: &mut Vec<Vec<u8>>) -> Option<usize> {
    let hi = *p.get(i)? as usize;
    let lo = *p.get(i + 1)? as usize;
    let len = (hi << 8) | lo;
    let start = i + 2;
    let end = start.checked_add(len)?;
    out.push(p.get(start..end)?.to_vec());
    Some(end)
}

/// Rewrites one length-prefixed AVCC NAL stream as Annex-B (`00 00 00 01`
/// start codes), which is what `OpenH264` consumes.
fn avcc_to_annexb(data: &[u8], length_size: usize, buf: &mut Vec<u8>) {
    let mut j = 0usize;
    while j + length_size <= data.len() {
        let mut nlen = 0usize;
        for k in 0..length_size {
            nlen = (nlen << 8) | data[j + k] as usize;
        }
        j += length_size;
        let end = match j.checked_add(nlen) {
            Some(e) if e <= data.len() => e,
            _ => break,
        };
        buf.extend_from_slice(&[0, 0, 0, 1]);
        buf.extend_from_slice(&data[j..end]);
        j = end;
    }
}

/// The first video track of `mp4`.
pub(crate) fn video_track(mp4: &Mp4) -> Result<&re_mp4::Track, PreprocessError> {
    mp4.tracks()
        .iter()
        .find(|(_, t)| t.kind == Some(TrackKind::Video))
        .map(|(_, track)| track)
        .ok_or_else(|| PreprocessError::Decode("mp4 has no video track".to_owned()))
}

/// The raw `avcC` payload of `track`'s `avc1` sample entry.
fn avcc_raw(track: &re_mp4::Track, mp4: &Mp4) -> Result<Vec<u8>, PreprocessError> {
    match &track.trak(mp4).mdia.minf.stbl.stsd.contents {
        StsdBoxContent::Avc1(avc1) => Ok(avc1.avcc.raw.clone()),
        other => Err(PreprocessError::UnsupportedVideoCodec(format!(
            "video codec is not H.264/avc1: {other:?}"
        ))),
    }
}

/// The demuxed H.264 video track of `mp4`: the track itself plus the Annex-B
/// SPS/PPS header and the AVCC NAL length-prefix size its samples need.
#[cfg(test)]
fn h264_track(mp4: &Mp4) -> Result<(&re_mp4::Track, Vec<u8>, usize), PreprocessError> {
    let track = video_track(mp4)?;
    let cfg = parse_avcc(&avcc_raw(track, mp4)?)?;
    Ok((track, annexb_header(&cfg), cfg.length_size))
}

/// SPS/PPS as Annex-B, prepended wherever a decoder (re)starts.
fn annexb_header(cfg: &AvcConfig) -> Vec<u8> {
    let mut header = Vec::new();
    for nal in cfg.sps.iter().chain(&cfg.pps) {
        header.extend_from_slice(&[0, 0, 0, 1]);
        header.extend_from_slice(nal);
    }
    header
}

/// Decodes the contiguous sample run `start..=end` with a fresh decoder,
/// handing each emitted frame — in presentation order, with its 0-based
/// emission index — to `keep`, and returns how many frames were emitted.
///
/// Streaming through `keep` instead of collecting bounds retained memory to
/// the frames the caller actually wants: a sparse-keyframe clip coalesces its
/// sampled frames into one run spanning most of the track, and collecting
/// that run would retain every decoded RGB frame of the clip at once (a
/// decompression bomb from a small payload). Each frame's CODED dimensions
/// (the SPS, which the container's `stsd` dims need not match and which are
/// what the decoder actually allocates) are checked against
/// [`crate::MAX_IMAGE_PIXELS`] before conversion.
///
/// `start` must be a sync sample (or sample 0, matching the decode-all path's
/// first packet). For a B-frame-free run an IDR resets the reference lists,
/// so decoding from the governing keyframe reproduces the frames a
/// from-the-start decode would produce — the equality test pins that. A
/// reordered stream must pass the WHOLE track (`0..=len-1`): the decoder's
/// reorder buffer then emits frames in display order, pinned byte-exact to
/// `PyAV` by the reference test.
///
/// Parameter sets go before EVERY keyframe, not just the run's first sample.
/// Prepending only once works for a run with a single IDR, but as soon as one
/// sample fails mid-stream the decoder drops its parameter sets and every
/// later sample fails with dsNoParamSets (native 16), losing the rest of the
/// run. Measured: concert.mp4 decoded 9 of 2178 frames with a
/// first-sample-only header.
///
/// Decode must NOT force-flush mid-stream (the `openh264` crate's default):
/// while the decoder is withholding pictures for display reordering, the
/// crate's after-decode `FlushFrame` yanks them out prematurely, which
/// starves the DPB (dsOutOfMemory, native 16384) and then loses the
/// parameter sets for the rest of the stream — the same 9-frame failure as
/// above, measured per-packet on the B-frame fixture. With `Flush::NoFlush`,
/// `Ok(None)` just means the decoder is holding the picture back (display
/// reordering, or a trailing frame on some short clips) and the end-of-stream
/// `flush_remaining` drains it, while a real per-packet failure surfaces as
/// an error instead of being swallowed.
fn decode_run(
    bytes: &[u8],
    track: &re_mp4::Track,
    header: &[u8],
    length_size: usize,
    start: usize,
    end: usize,
    mut keep: impl FnMut(usize, &openh264::decoder::DecodedYUV<'_>),
) -> Result<usize, PreprocessError> {
    let mut decoder = Decoder::new()
        .map_err(|e| PreprocessError::Backend(format!("opening h264 decoder: {e}")))?;
    let mut emitted = 0usize;
    for (offset, sample) in track.samples[start..=end].iter().enumerate() {
        let data = bytes.get(sample.byte_range()).ok_or_else(|| {
            PreprocessError::Decode("mp4 sample byte range out of bounds".to_owned())
        })?;
        let mut packet = Vec::with_capacity(data.len() + header.len() + 16);
        if offset == 0 || sample.is_sync {
            packet.extend_from_slice(header);
        }
        avcc_to_annexb(data, length_size, &mut packet);
        let options = DecodeOptions::new().flush_after_decode(Flush::NoFlush);
        match decoder.decode_with_options(&packet, options) {
            Ok(Some(yuv)) => {
                check_coded_dims(&yuv)?;
                keep(emitted, &yuv);
                emitted += 1;
            }
            Ok(None) => {}
            Err(e) => {
                return Err(PreprocessError::Decode(format!(
                    "decoding h264 sample {}: {e}",
                    start + offset
                )));
            }
        }
    }
    let remaining = decoder
        .flush_remaining()
        .map_err(|e| PreprocessError::Decode(format!("draining buffered h264 frames: {e}")))?;
    for yuv in remaining {
        check_coded_dims(&yuv)?;
        keep(emitted, &yuv);
        emitted += 1;
    }
    Ok(emitted)
}

/// Rejects a decoded frame whose CODED dimensions exceed
/// [`crate::MAX_IMAGE_PIXELS`]. The pre-decode cap runs on the container's
/// `stsd` dims, but the decoder allocates from the bitstream's SPS dims,
/// which a crafted file can declare independently.
fn check_coded_dims(yuv: &openh264::decoder::DecodedYUV<'_>) -> Result<(), PreprocessError> {
    let (width, height) = yuv.dimensions();
    if (width as u64) * (height as u64) > crate::MAX_IMAGE_PIXELS {
        return Err(PreprocessError::TooLarge(format!(
            "decoded frame is {width}x{height} ({} pixels), over the {}-pixel limit",
            (width as u64) * (height as u64),
            crate::MAX_IMAGE_PIXELS,
        )));
    }
    Ok(())
}

/// Demuxes MP4 bytes, converting `re_mp4` panics into typed errors.
///
/// `re_mp4` 0.5.1 panics rather than returning `Err` on internally
/// inconsistent sample tables — a bare `panic!` when a track has neither
/// `stco` nor `co64`, and unchecked `Vec` indexing on `stsc`/`stts`/`ctts`
/// entries against `stsz`'s sample count (verified in the vendored source).
/// The shared metadata parser (the router gate) only reads `stsz`, so such a
/// file arrives here looking valid; an uncaught unwind would take down a
/// media-pool worker.
pub(crate) fn read_mp4(bytes: &[u8]) -> Result<Mp4, PreprocessError> {
    std::panic::catch_unwind(|| Mp4::read_bytes(bytes))
        .map_err(|_| {
            PreprocessError::Decode("mp4 sample tables are internally inconsistent".to_owned())
        })?
        .map_err(|e| PreprocessError::Decode(format!("demuxing mp4: {e}")))
}

/// Whether decode order differs from display order anywhere in the track —
/// the sample-table view of "this stream has B-frames". `re_mp4` normalizes
/// timestamps so a track without composition offsets has equal decode and
/// composition timestamps on every sample.
fn has_reordered_samples(samples: &[re_mp4::Sample]) -> bool {
    samples
        .iter()
        .any(|s| s.composition_timestamp != s.decode_timestamp)
}

/// The governing keyframe: the nearest sync sample at or before `target`, or
/// 0 (the decode-all path's starting point) when the table marks none.
fn keyframe_before(samples: &[re_mp4::Sample], target: usize) -> usize {
    (0..=target)
        .rev()
        .find(|&i| samples[i].is_sync)
        .unwrap_or(0)
}

/// A demuxed MP4 whose video track is H.264: the container plus the
/// parameter sets every decode run starts from.
pub(crate) struct H264Demux<'a> {
    bytes: &'a [u8],
    mp4: Mp4,
    header: Vec<u8>,
    length_size: usize,
    sps: Vec<Vec<u8>>,
}

impl<'a> H264Demux<'a> {
    /// Demuxes `bytes` and reads its `avcC`.
    ///
    /// # Errors
    ///
    /// [`PreprocessError::Decode`] for a container `re_mp4` cannot read or one
    /// without a video track, and [`PreprocessError::UnsupportedVideoCodec`]
    /// for a video track that is not `avc1`.
    pub(crate) fn open(bytes: &'a [u8]) -> Result<Self, PreprocessError> {
        let mp4 = read_mp4(bytes)?;
        let cfg = parse_avcc(&avcc_raw(video_track(&mp4)?, &mp4)?)?;
        Ok(Self {
            bytes,
            header: annexb_header(&cfg),
            length_size: cfg.length_size,
            sps: cfg.sps,
            mp4,
        })
    }

    /// The `avcC`'s sequence parameter sets, NAL header included.
    pub(crate) fn sps(&self) -> &[Vec<u8>] {
        &self.sps
    }

    /// Decodes only the sampled frames, in presentation order, seeking by
    /// keyframe instead of decoding the whole clip, and hands `sink` each
    /// sampled frame once per entry of `indices` (a repeated index repeats
    /// the frame).
    ///
    /// `indices` must be ascending (the shape `sample_frame_indices` produces),
    /// and they are DISPLAY-order positions.
    ///
    /// B-frame-free clips seek: each sampled frame is reached by decoding from
    /// its governing keyframe (the nearest preceding sync sample); consecutive
    /// sampled frames governed by the same keyframe share one decode run, and
    /// the run between two sampled frames is skipped entirely when a later
    /// keyframe allows it. A 2178-frame clip sampled to 32 no longer decodes
    /// 2178 frames.
    ///
    /// Reordered (B-frame) clips decode start-to-end instead: the container
    /// hands samples in DECODE order, so the seek path's run arithmetic --
    /// which treats a sample's position as its display position -- does not
    /// apply. The full decode emits frames in display order (the decoder's
    /// reorder buffer, pinned byte-exact to `PyAV`), so the sampled indices
    /// map straight in.
    ///
    /// The declared-count invariant survives the seek: the demuxed sample
    /// count must equal `declared_count` (the `stsz` count the router laid
    /// placeholders out against), and every decode run must produce exactly
    /// its sample count, so a frame can never silently shift within a run,
    /// and a clip whose data ends before its sample table does is refused.
    pub(crate) fn decode_sampled(
        &self,
        declared_count: usize,
        indices: &[usize],
        mut sink: impl FnMut(&openh264::decoder::DecodedYUV<'_>),
    ) -> Result<(), PreprocessError> {
        let track = video_track(&self.mp4)?;
        for run in plan_decode_runs(&track.samples, declared_count, indices)? {
            self.decode_planned(track, &run, &mut sink)?;
        }
        Ok(())
    }

    /// Decodes `run` and hands `sink` each of its targets in order.
    fn decode_planned(
        &self,
        track: &re_mp4::Track,
        run: &DecodeRun,
        sink: &mut impl FnMut(&openh264::decoder::DecodedYUV<'_>),
    ) -> Result<(), PreprocessError> {
        // Emitted frame `i` is display position `run.start + i`: a run starts
        // a B-frame-free stretch, a closed GOP, or the whole track, and each
        // emits its own display positions in order.
        let mut want = run.targets.iter().copied().peekable();
        let emitted = decode_run(
            self.bytes,
            track,
            &self.header,
            self.length_size,
            run.start,
            run.end,
            |i, yuv| {
                while want.peek() == Some(&(run.start + i)) {
                    sink(yuv);
                    want.next();
                }
            },
        )?;
        run.check(emitted, want.peek().copied())
    }

    /// Decodes the sampled frames as [`Self::decode_sampled`] does, but splits
    /// a reordered track at its closed GOPs and decodes up to
    /// [`PARALLEL_DECODE_RUNS`] runs at once, one thread each, ahead of
    /// `sink`. `sink` gets the same frames in the same order, on the calling
    /// thread.
    ///
    /// A run starts at most [`LOOKAHEAD_RUNS`] runs past the one `sink` is
    /// reading, and holds at most [`RUN_HANDOFF_FRAMES`] decoded targets
    /// until `sink` reaches it.
    pub(crate) fn decode_sampled_parallel(
        &self,
        declared_count: usize,
        indices: &[usize],
        mut sink: impl FnMut(&dyn YUVSource),
    ) -> Result<(), PreprocessError> {
        let track = video_track(&self.mp4)?;
        let runs = plan_decode_runs(&track.samples, declared_count, indices)?;
        let runs = split_closed_gops(&track.samples, runs, |i| {
            self.bytes
                .get(track.samples[i].byte_range())
                .is_some_and(|data| is_idr(data, self.length_size))
        });
        let (sends, receives): (Vec<_>, Vec<_>) = runs
            .iter()
            .map(|run| {
                let (send, receive) = sync_channel(run.targets.len().min(RUN_HANDOFF_FRAMES));
                (Mutex::new(Some(send)), receive)
            })
            .unzip();
        let next = AtomicUsize::new(0);
        let reading = (Mutex::new(0usize), Condvar::new());
        let read_up_to = |run: usize| {
            *reading.0.lock().unwrap_or_else(PoisonError::into_inner) = run;
            reading.1.notify_all();
        };
        std::thread::scope(|scope| {
            let decoders: Vec<_> = (0..PARALLEL_DECODE_RUNS.min(runs.len()))
                .map(|_| {
                    scope.spawn(|| -> Result<(), PreprocessError> {
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(run) = runs.get(i) else {
                                return Ok(());
                            };
                            let mut read = reading.0.lock().unwrap_or_else(PoisonError::into_inner);
                            while i >= read.saturating_add(LOOKAHEAD_RUNS) {
                                read = reading.1.wait(read).unwrap_or_else(PoisonError::into_inner);
                            }
                            if *read == usize::MAX {
                                return Ok(());
                            }
                            drop(read);
                            let Some(send) = sends[i]
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .take()
                            else {
                                return Ok(());
                            };
                            // A send fails only once the reader has stopped,
                            // which a failed run reports.
                            self.decode_planned(track, run, &mut |yuv| {
                                let _ = send.send(OwnedYuv::copy(yuv));
                            })?;
                        }
                    })
                })
                .collect();
            for (i, (run, receive)) in runs.iter().zip(receives).enumerate() {
                let complete = run
                    .targets
                    .iter()
                    .all(|_| receive.recv().map(|frame| sink(&frame)).is_ok());
                if !complete {
                    break;
                }
                read_up_to(i + 1);
            }
            // Releases the decoders still waiting to start a run once the
            // reader stops early; its remaining receivers are gone already.
            read_up_to(usize::MAX);
            decoders.into_iter().try_for_each(|decoder| {
                decoder
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
        })
    }
}

/// One decoder run of a sampled decode: samples `start..=end` from a fresh
/// decoder, keeping the emitted frames at the display positions in
/// `targets` (ascending, a repeat meaning the frame is handed over twice).
pub(crate) struct DecodeRun {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) targets: Vec<usize>,
    /// The run is the whole reordered track rather than a keyframe seek.
    whole_track: bool,
}

impl DecodeRun {
    /// Checks a finished run: it emitted one frame per sample it covers, and
    /// `missing` (the first target the run never reached) is `None`.
    pub(crate) fn check(
        &self,
        emitted: usize,
        missing: Option<usize>,
    ) -> Result<(), PreprocessError> {
        let (start, end) = (self.start, self.end);
        if emitted != end - start + 1 {
            return Err(PreprocessError::Decode(if self.whole_track {
                format!(
                    "decoded {emitted} frames but the container's sample table \
                     declares {}; the router laid out placeholders against the \
                     declared count",
                    end + 1,
                )
            } else {
                format!(
                    "decoded {emitted} frames for samples {start}..={end} but the \
                     container's sample table declares {}; the router laid out \
                     placeholders against the declared count",
                    end - start + 1,
                )
            }));
        }
        if let Some(missing) = missing {
            return Err(PreprocessError::Decode(format!(
                "sampled frame {missing} is missing"
            )));
        }
        Ok(())
    }
}

/// Plans the decoder runs that produce the sampled display positions
/// `indices` (ascending, as `sample_frame_indices` returns them), for any
/// decoder that emits frames in display order.
///
/// Reordered (B-frame) tracks are one run over the whole track: the container
/// hands samples in DECODE order, so a sample's position is not its display
/// position and no seek arithmetic applies. B-frame-free tracks seek: each
/// sampled frame is reached from its governing keyframe (the nearest
/// preceding sync sample); consecutive sampled frames governed by the same
/// keyframe share one run, and the stretch between two sampled frames is
/// skipped entirely when a later keyframe allows it.
///
/// The demuxed sample count must equal `declared_count`, the `stsz` count
/// the router laid placeholders out against, and every target must lie in
/// the track.
pub(crate) fn plan_decode_runs(
    samples: &[re_mp4::Sample],
    declared_count: usize,
    indices: &[usize],
) -> Result<Vec<DecodeRun>, PreprocessError> {
    if samples.len() != declared_count {
        return Err(PreprocessError::Decode(format!(
            "demuxed {} samples but the container's sample table declares {}; \
             the router laid out placeholders against the declared count",
            samples.len(),
            declared_count,
        )));
    }
    if has_reordered_samples(samples) {
        // A target past the track surfaces as missing once the run ends.
        return Ok(vec![DecodeRun {
            start: 0,
            end: samples.len() - 1,
            targets: indices.to_vec(),
            whole_track: true,
        }]);
    }
    let mut runs = Vec::new();
    let mut pending = indices.iter().copied().peekable();
    while let Some(first) = pending.next() {
        if first >= samples.len() {
            return Err(PreprocessError::Decode(format!(
                "sampled frame {first} is missing"
            )));
        }
        let start = keyframe_before(samples, first);
        // Everything this run covers: every later sampled frame whose
        // governing keyframe is not past the frames we must decode anyway.
        let mut targets = vec![first];
        while let Some(&next) = pending.peek() {
            if next >= samples.len() {
                return Err(PreprocessError::Decode(format!(
                    "sampled frame {next} is missing"
                )));
            }
            if keyframe_before(samples, next) > targets[targets.len() - 1] {
                break; // a later keyframe lets the next run skip ahead
            }
            targets.push(next);
            pending.next();
        }
        runs.push(DecodeRun {
            start,
            end: targets[targets.len() - 1],
            targets,
            whole_track: false,
        });
    }
    Ok(runs)
}

/// The most decode runs one clip decodes at once.
const PARALLEL_DECODE_RUNS: usize = 8;

/// Runs a decoder may start past the one the sink is reading.
const LOOKAHEAD_RUNS: usize = 12;

/// The most decoded targets of one run that wait for the sink: with
/// [`LOOKAHEAD_RUNS`], at most about 600 MB of 1080p planes per clip.
const RUN_HANDOFF_FRAMES: usize = 16;

/// `nal_unit_type` of an IDR picture's slice.
const IDR_NAL_TYPE: u8 = 5;

/// Whether the AVCC sample `data` holds an IDR slice.
fn is_idr(data: &[u8], length_size: usize) -> bool {
    let mut at = 0usize;
    while at + length_size < data.len() {
        let len = data[at..at + length_size]
            .iter()
            .fold(0usize, |len, &byte| len << 8 | usize::from(byte));
        at += length_size;
        if data[at] & 0x1f == IDR_NAL_TYPE {
            return true;
        }
        at = at.saturating_add(len);
    }
    false
}

/// Splits a reordered track's whole-track run into one run per closed GOP
/// that holds a target, and returns any other plan unchanged.
///
/// A GOP starts at an IDR sync sample (`is_idr` of its sample index), which
/// no later sample references past, and must display exactly its own
/// decode positions, so a fresh decoder emits its display positions in
/// order. When any GOP does not, the track keeps its whole-track run.
fn split_closed_gops(
    samples: &[re_mp4::Sample],
    runs: Vec<DecodeRun>,
    is_idr: impl Fn(usize) -> bool,
) -> Vec<DecodeRun> {
    let [run] = runs.as_slice() else {
        return runs;
    };
    if !run.whole_track {
        return runs;
    }
    let mut display: Vec<usize> = (0..samples.len()).collect();
    display.sort_by_key(|&i| (samples[i].composition_timestamp, i));
    let mut rank = vec![0; samples.len()];
    for (position, &sample) in display.iter().enumerate() {
        rank[sample] = position;
    }
    let starts: Vec<usize> = (0..samples.len())
        .filter(|&i| i == 0 || samples[i].is_sync && is_idr(i))
        .collect();
    let mut targets = run.targets.iter().copied().peekable();
    let mut split = Vec::new();
    for (k, &start) in starts.iter().enumerate() {
        let end = starts.get(k + 1).map_or(samples.len(), |&next| next) - 1;
        let shown = &rank[start..=end];
        if shown.iter().min() != Some(&start) || shown.iter().max() != Some(&end) {
            return runs;
        }
        let mut gop = Vec::new();
        while let Some(target) = targets.next_if(|&target| target <= end) {
            gop.push(target);
        }
        if !gop.is_empty() {
            split.push(DecodeRun {
                start,
                end,
                targets: gop,
                whole_track: false,
            });
        }
    }
    // A target past the track stays in the whole-track run, which reports
    // it missing.
    if targets.peek().is_some() {
        return runs;
    }
    split
}

/// A decoded frame's planes, copied out of the decoder that produced them.
struct OwnedYuv {
    dimensions: (usize, usize),
    strides: (usize, usize, usize),
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

impl OwnedYuv {
    fn copy(yuv: &impl YUVSource) -> Self {
        Self {
            dimensions: yuv.dimensions(),
            strides: yuv.strides(),
            y: yuv.y().to_vec(),
            u: yuv.u().to_vec(),
            v: yuv.v().to_vec(),
        }
    }
}

impl YUVSource for OwnedYuv {
    fn dimensions(&self) -> (usize, usize) {
        self.dimensions
    }

    fn strides(&self) -> (usize, usize, usize) {
        self.strides
    }

    fn y(&self) -> &[u8] {
        &self.y
    }

    fn u(&self) -> &[u8] {
        &self.u
    }

    fn v(&self) -> &[u8] {
        &self.v
    }
}

/// Decodes only the sampled frames of an MP4/H.264 payload to RGB, in
/// presentation order; see [`H264Demux::decode_sampled`].
pub(crate) fn decode_sampled_frames(
    bytes: &[u8],
    declared_count: usize,
    indices: &[usize],
) -> Result<Vec<image::RgbImage>, PreprocessError> {
    let mut out = Vec::with_capacity(indices.len());
    H264Demux::open(bytes)?.decode_sampled(declared_count, indices, |yuv| {
        out.push(yuv_to_rgb(yuv));
    })?;
    if out.is_empty() {
        return Err(PreprocessError::Decode(
            "video produced no decodable frames".to_owned(),
        ));
    }
    Ok(out)
}

/// Decodes every frame of an MP4/H.264 payload into RGB, in presentation
/// order. Test-only reference: the seek path above must produce byte-identical
/// sampled frames to this.
#[cfg(test)]
fn decode_all_frames(bytes: &[u8]) -> Result<Vec<image::RgbImage>, PreprocessError> {
    let mp4 = Mp4::read_bytes(bytes)
        .map_err(|e| PreprocessError::Decode(format!("demuxing mp4: {e}")))?;
    let (track, header, length_size) = h264_track(&mp4)?;
    if track.samples.is_empty() {
        return Err(PreprocessError::Decode(
            "video produced no decodable frames".to_owned(),
        ));
    }
    let mut frames = Vec::with_capacity(track.samples.len());
    decode_run(
        bytes,
        track,
        &header,
        length_size,
        0,
        track.samples.len() - 1,
        |_, yuv| frames.push(yuv_to_rgb(yuv)),
    )?;
    Ok(frames)
}

/// Converts a decoded YUV frame to interleaved RGB8.
#[allow(
    clippy::cast_possible_truncation,
    reason = "decoder frame dimensions are bounded by the H.264 level, far below u32::MAX"
)]
fn yuv_to_rgb(yuv: &openh264::decoder::DecodedYUV<'_>) -> image::RgbImage {
    let (width, height) = yuv.dimensions();
    let mut pixels = vec![0u8; width * height * 3];
    yuv.write_rgb8(&mut pixels);
    // Dimensions come from the decoder, so the buffer is exactly sized.
    image::RgbImage::from_raw(width as u32, height as u32, pixels)
        .expect("decoder dimensions match the buffer length")
}

impl Preprocessor {
    /// Decodes an MP4/H.264 clip and patchifies its uniformly sampled frames.
    ///
    /// `num_frames` is how many to sample (0 selects the shared default). The
    /// returned frames are in presentation order, one [`SampledFrame`] each
    /// (the patchified frame plus its sample-table source index), so the
    /// caller can treat them as consecutive image-like spans while keying
    /// each frame's cache entry on the source frame it actually shows.
    ///
    /// The preprocessor must be bound to the VIDEO profile — a frame's
    /// soft-token budget is a quarter of a still image's, so running frames
    /// through the image profile would produce four times the embeddings the
    /// router spliced placeholders for.
    ///
    /// # Errors
    ///
    /// Returns [`PreprocessError`] when the payload exceeds the model's video
    /// byte cap, when the container is not MP4/H.264, when the declared or
    /// coded dimensions exceed [`crate::MAX_IMAGE_PIXELS`], when no frame
    /// decodes, or when the decoded frame count disagrees with the container's
    /// sample count (which is the number the router laid out against).
    pub fn preprocess_video(
        &self,
        bytes: &[u8],
        num_frames: usize,
    ) -> Result<Vec<SampledFrame>, PreprocessError> {
        let plan = self.plan_video(bytes, num_frames)?;
        self.prepare_video(bytes, &plan)
    }

    /// Plans sampling and frame sizing without decoding pixels.
    ///
    /// # Errors
    /// Rejects oversized clips, unsupported codecs and invalid metadata.
    pub fn plan_video(
        &self,
        bytes: &[u8],
        num_frames: usize,
    ) -> Result<FrameClipPlan, PreprocessError> {
        let byte_cap = self.profile.max_video_bytes();
        if byte_cap != 0 && bytes.len() as u64 > byte_cap {
            return Err(PreprocessError::TooLarge(format!(
                "video payload is {} bytes, over the {byte_cap}-byte cap",
                bytes.len(),
            )));
        }
        let meta: Mp4Metadata = multimodal::parse_mp4_metadata(bytes)
            .map_err(|e| PreprocessError::Decode(e.to_string()))?;
        if !meta.is_h264() {
            return Err(PreprocessError::UnsupportedVideoCodec(format!(
                "video codec {:?} is not H.264",
                core::str::from_utf8(&meta.codec).unwrap_or("????"),
            )));
        }
        let num_frames = if num_frames == 0 {
            multimodal::DEFAULT_NUM_FRAMES
        } else {
            num_frames
        };

        // Every frame resizes to a target derived from the source dimensions,
        // so one plan covers the clip. Planned BEFORE any decode: this is
        // where the MAX_IMAGE_PIXELS cap runs, and it must reject a bomb's
        // declared dimensions before the decoder allocates for them (the
        // image path guards the same way). Frames whose coded (SPS) dims
        // disagree with these declared dims are caught per-frame in
        // decode_run.
        let plan = self.plan_from_dims(meta.width, meta.height, None)?;

        // The router sampled against the sample-table count, so the engine must
        // too; decode_sampled_frames re-checks that count against the demuxed
        // samples and each decode run, which is what keeps a shifted-by-one
        // clip from being silently embedded.
        let indices = sample_frame_indices(meta.frame_count as usize, num_frames);
        Ok(FrameClipPlan {
            metadata: meta,
            indices,
            plan,
        })
    }

    /// Decodes exactly the indices and resize chosen by `plan_video`.
    ///
    /// # Errors
    /// Rejects damaged containers or frames that disagree with the plan.
    pub fn prepare_video(
        &self,
        bytes: &[u8],
        plan: &FrameClipPlan,
    ) -> Result<Vec<SampledFrame>, PreprocessError> {
        let frames =
            decode_sampled_frames(bytes, plan.metadata.frame_count as usize, &plan.indices)?;
        let mut out = Vec::with_capacity(frames.len());
        for (frame, &source_index) in frames.into_iter().zip(&plan.indices) {
            out.push(SampledFrame {
                source_index,
                image: self.preprocess_decoded(frame, &plan.plan)?,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PreprocessConfig;

    /// The same 16-frame, 8 fps, 64x64 H.264 fixture the multimodal crate
    /// embeds, generated with `PyAV` — the decoder `MAX` uses.
    const TINY: &[u8] = include_bytes!("../../multimodal/testdata/tiny_16f_8fps_64x64.mp4");

    /// The same clip encoded WITHOUT B-frames, which is what the in-engine
    /// decoder can actually handle. Single keyframe (sample 0 only).
    const BASELINE: &[u8] = include_bytes!("../testdata/tiny_16f_8fps_64x64_nobframes.mp4");

    /// A MULTI-KEYFRAME, B-frame-free clip: 32 frames, keyframe every 4
    /// (`stss` marks samples 0, 4, 8, ... 28), per-frame-distinct gradients.
    /// Generated with `PyAV` (libx264, `bf=0 g=4 keyint_min=4 sc_threshold=0
    /// profile=baseline`), so the keyframe-seek decode path has real runs to
    /// skip. The single-keyframe BASELINE cannot exercise that.
    const KEYED: &[u8] = include_bytes!("../testdata/tiny_32f_g4_8fps_64x64_nobframes.mp4");

    fn video_preprocessor() -> Preprocessor {
        let cfg: PreprocessConfig = serde_json::from_str("{}").unwrap();
        Preprocessor::new_video(multimodal::profile("gemma4").unwrap(), cfg)
            .expect("gemma4 serves video")
    }

    /// End to end: demux, decode, sample, patchify. 16 frames is fewer than the
    /// 32 requested, so every frame comes back.
    #[test]
    fn decodes_and_patchifies_every_frame_of_a_short_clip() {
        let frames = video_preprocessor().preprocess_video(BASELINE, 0).unwrap();
        assert_eq!(frames.len(), 16);
        for (i, f) in frames.iter().enumerate() {
            assert_eq!(f.source_index, i, "full sampling is the identity");
            // 64x64 upscales into the 70-token video budget at 64 soft tokens.
            assert_eq!(f.image.num_soft_tokens, 64);
            assert_eq!(f.image.num_patches, 64 * 9);
            assert_eq!(f.image.patch_dim, 3 * 16 * 16);
            assert_eq!(
                f.image.patches.len(),
                f.image.num_patches * f.image.patch_dim * 2
            );
        }
    }

    /// Sampling fewer frames must pick the reference's indices, not the first N,
    /// and each frame must report the source index its pixels came from.
    #[test]
    fn samples_the_reference_indices() {
        let frames = video_preprocessor().preprocess_video(BASELINE, 4).unwrap();
        assert_eq!(frames.len(), 4);
        // Frames differ in content, so distinct indices give distinct patches;
        // taking the first 4 would not.
        let all = video_preprocessor().preprocess_video(BASELINE, 0).unwrap();
        for (got, want_idx) in frames.iter().zip([0usize, 5, 10, 15]) {
            assert_eq!(got.source_index, want_idx);
            assert_eq!(
                got.image.patches, all[want_idx].image.patches,
                "sampled frame should be index {want_idx}"
            );
        }
    }

    /// A frame must cost a quarter of what the same pixels cost as a still
    /// image, or the engine would emit embeddings the router never spliced
    /// placeholders for.
    #[test]
    fn a_frame_is_cheaper_than_the_same_image() {
        let frame = &video_preprocessor().preprocess_video(BASELINE, 1).unwrap()[0].image;
        let cfg: PreprocessConfig = serde_json::from_str("{}").unwrap();
        let image_pre = Preprocessor::new(multimodal::profile("gemma4").unwrap(), cfg);
        let plan_tokens = image_pre
            .plan_from_dims(64, 64, None)
            .unwrap()
            .num_soft_tokens;
        assert_eq!(frame.num_soft_tokens, 64);
        assert_eq!(plan_tokens, 256);
    }

    /// Diagnostic: how many frames `OpenH264` actually returns versus what the
    /// container declares, on real files. Ignored by default; needs media:
    /// `VISION_VIDEO_DIR=/path cargo test -p vision-preprocess -- --ignored --nocapture`
    #[test]
    #[ignore = "needs real MP4s; set VISION_VIDEO_DIR"]
    fn decoded_frame_count_matches_the_container_on_real_media() {
        let Ok(dir) = std::env::var("VISION_VIDEO_DIR") else {
            return;
        };
        for entry in std::fs::read_dir(dir).expect("read dir").flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("mp4") {
                continue;
            }
            let bytes = std::fs::read(&path).expect("read");
            let meta = multimodal::parse_mp4_metadata(&bytes).expect("metadata");
            let decoded = decode_all_frames(&bytes).map(|f| f.len());
            println!(
                "{}: declared={} decoded={:?}",
                path.file_name().unwrap().to_string_lossy(),
                meta.frame_count,
                decoded
            );
        }
    }

    /// Real-corpus evidence for reordered decode. For each MP4 under
    /// `VISION_VIDEO_DIR`, decodes the whole clip with the production
    /// packetization and compares (a) the emitted frame count against the
    /// container's `stsz` count and `PyAV`'s decoded count, and (b) 8
    /// linspace-sampled frames' yuv420p planes byte-for-byte against `PyAV`.
    /// All clips are reported before the test fails, so one divergent clip
    /// does not hide the rest. Needs a Python with `av` + `numpy` on
    /// `PYAV_PYTHON` (default `python3`):
    /// `VISION_VIDEO_DIR=/path PYAV_PYTHON=... cargo test -p vision-preprocess -- --ignored --nocapture`
    ///
    /// Measured 2026-08-11 on three `VideoMMMU` clips: frame counts match
    /// `stsz` and `PyAV` on all three, but `OpenH264` is NOT byte-exact
    /// against libavcodec on this corpus — silent pixel drift (maxabs ~11-64)
    /// that always starts at a 3-consecutive-B run (x264 b-pyramid) and
    /// propagates through prediction until an I-frame heals it. `new_Art_1`:
    /// 9772/11006 frames differ; `new_History_10`: 79/17006;
    /// `new_Literature_1`: 239/21984.
    #[test]
    #[ignore = "needs real MP4s; set VISION_VIDEO_DIR (and optionally PYAV_PYTHON)"]
    fn reordered_real_media_is_byte_identical_to_pyav() {
        let Ok(dir) = std::env::var("VISION_VIDEO_DIR") else {
            return;
        };
        let mut failures: Vec<String> = Vec::new();
        let python = std::env::var("PYAV_PYTHON").unwrap_or_else(|_| "python3".to_owned());
        let script = r#"
import sys
import av

path, out, idx_csv = sys.argv[1], sys.argv[2], sys.argv[3]
wanted = {int(x) for x in idx_csv.split(",")}
n = 0
chunks = {}
with av.open(path) as container:
    for frame in container.decode(container.streams.video[0]):
        if n in wanted:
            chunks[n] = frame.reformat(format="yuv420p").to_ndarray().tobytes()
        n += 1
with open(out, "wb") as fh:
    for i in sorted(chunks):
        fh.write(chunks[i])
print(n)
"#;
        for entry in std::fs::read_dir(dir).expect("read dir").flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("mp4") {
                continue;
            }
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if name.starts_with("._") {
                continue; // AppleDouble junk in the VideoMMMU zips.
            }
            let bytes = std::fs::read(&path).expect("read");
            let meta = multimodal::parse_mp4_metadata(&bytes).expect("metadata");
            let declared = meta.frame_count as usize;
            let indices = sample_frame_indices(declared, 8);
            let mut kept: Vec<(usize, Vec<u8>)> = Vec::new();
            let emitted = walk_decoded(&bytes, |i, yuv| {
                if indices.contains(&i) {
                    kept.push((i, tight_i420(yuv)));
                }
            });
            let out = std::env::temp_dir().join(format!("pyav_ref_{name}.i420"));
            let output = std::process::Command::new(&python)
                .arg("-c")
                .arg(script)
                .arg(&path)
                .arg(&out)
                .arg(
                    indices
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(","),
                )
                .output()
                .expect("running the PyAV reference decode");
            assert!(
                output.status.success(),
                "{name}: PyAV failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let pyav_count: usize = String::from_utf8_lossy(&output.stdout)
                .trim()
                .parse()
                .expect("PyAV frame count");
            let reference = std::fs::read(&out).expect("PyAV reference planes");
            let _ = std::fs::remove_file(&out);
            println!(
                "{name}: reordered={} declared(stsz)={declared} decoded={emitted} \
                 pyav={pyav_count}",
                meta.has_reordering
            );
            if emitted != declared {
                failures.push(format!("{name}: decoded {emitted} != stsz {declared}"));
            }
            if emitted != pyav_count {
                failures.push(format!("{name}: decoded {emitted} != PyAV {pyav_count}"));
            }
            assert_eq!(reference.len() % kept.len(), 0, "{name}: reference size");
            let frame_len = reference.len() / kept.len();
            let mut differing = Vec::new();
            for (n, (idx, got)) in kept.iter().enumerate() {
                assert_eq!(got.len(), frame_len, "{name}: frame {idx} plane size");
                if got[..] != reference[n * frame_len..(n + 1) * frame_len] {
                    differing.push(*idx);
                }
            }
            if differing.is_empty() {
                println!(
                    "{name}: {} sampled frames byte-identical to PyAV",
                    kept.len()
                );
            } else {
                println!("{name}: sampled frames {differing:?} differ from PyAV");
                failures.push(format!("{name}: frames {differing:?} differ from PyAV"));
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// THE correctness bar for keyframe seeking: on a multi-keyframe,
    /// B-frame-free clip, every sampled frame from the seek path must be
    /// BYTE-IDENTICAL to the same frame from the naive decode-all reference,
    /// across sample counts that share runs (32), split them (8, 5), and skip
    /// whole GOPs (4, 3, 1).
    #[test]
    fn seek_decode_is_byte_identical_to_decode_all() {
        let meta = multimodal::parse_mp4_metadata(KEYED).unwrap();
        assert_eq!(meta.frame_count, 32);
        assert!(!meta.has_reordering, "fixture must be B-frame free");
        let all = decode_all_frames(KEYED).unwrap();
        assert_eq!(all.len(), 32);
        for num_frames in [1usize, 3, 4, 5, 8, 32] {
            let indices = sample_frame_indices(32, num_frames);
            let seek = decode_sampled_frames(KEYED, 32, &indices).unwrap();
            assert_eq!(seek.len(), indices.len(), "num_frames={num_frames}");
            for (frame, &idx) in seek.iter().zip(&indices) {
                assert_eq!(frame.dimensions(), all[idx].dimensions());
                assert!(
                    frame.as_raw() == all[idx].as_raw(),
                    "num_frames={num_frames}: sampled frame {idx} differs \
                     between the seek path and the decode-all reference"
                );
            }
        }
    }

    /// The single-keyframe clip degenerates to one run from sample 0 — the
    /// old decode-all behavior — and must stay byte-identical too.
    #[test]
    fn seek_decode_matches_on_a_single_keyframe_clip() {
        let all = decode_all_frames(BASELINE).unwrap();
        let indices = sample_frame_indices(16, 4);
        let seek = decode_sampled_frames(BASELINE, 16, &indices).unwrap();
        for (frame, &idx) in seek.iter().zip(&indices) {
            assert!(frame.as_raw() == all[idx].as_raw(), "frame {idx} differs");
        }
    }

    /// The declared-count invariant survives the seek path: a sample-table
    /// count that disagrees with the demuxed samples is a clean error naming
    /// the declared count, never a silently shifted clip.
    #[test]
    fn seek_decode_enforces_the_declared_count() {
        let err = decode_sampled_frames(BASELINE, 17, &[0]).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("declares 17"), "{msg}");
    }

    /// A reordered (B-frame) clip flows through the full entry point.
    /// Sampling must pick the reference indices against DISPLAY-order frames
    /// (the decode itself is pinned byte-exact to `PyAV` by the tests below).
    #[test]
    fn preprocesses_b_frame_streams_end_to_end() {
        let meta = multimodal::parse_mp4_metadata(TINY).unwrap();
        assert!(meta.has_reordering, "fixture must be a reordered stream");
        let all = video_preprocessor().preprocess_video(TINY, 0).unwrap();
        assert_eq!(all.len(), 16);
        for (i, f) in all.iter().enumerate() {
            assert_eq!(f.source_index, i, "full sampling is the identity");
            assert_eq!(f.image.num_soft_tokens, 64);
        }
        let sampled = video_preprocessor().preprocess_video(TINY, 4).unwrap();
        for (got, want_idx) in sampled.iter().zip([0usize, 5, 10, 15]) {
            assert_eq!(got.source_index, want_idx);
            assert_eq!(
                got.image.patches, all[want_idx].image.patches,
                "sampled frame should be display-order index {want_idx}"
            );
        }
    }

    /// A multi-keyframe REORDERED clip: 32 frames, keyframe every 4, bf=2,
    /// per-frame-distinct gradients. Generated with `PyAV` by
    /// `parity/video_bframe_reference.py`, alongside the `.i420` references.
    const BF2: &[u8] = include_bytes!("../testdata/tiny_32f_g4_bf2_8fps_64x64.mp4");

    /// `PyAV`'s decode of the fixtures above, in display order, as concatenated
    /// tightly-packed yuv420p planes (the byte-exact reference — H.264 decode
    /// is bit-exact per spec).
    const TINY_I420: &[u8] = include_bytes!("../testdata/tiny_16f_8fps_64x64.i420");
    const BF2_I420: &[u8] = include_bytes!("../testdata/tiny_32f_g4_bf2_8fps_64x64.i420");

    /// The decoded frame's planes, tightly packed as yuv420p (no row padding).
    fn tight_i420(yuv: &(impl YUVSource + ?Sized)) -> Vec<u8> {
        let (w, h) = yuv.dimensions();
        let (sy, su, sv) = yuv.strides();
        let (cw, ch) = (w / 2, h.div_ceil(2));
        let mut out = Vec::with_capacity(w * h + 2 * cw * ch);
        for r in 0..h {
            out.extend_from_slice(&yuv.y()[r * sy..r * sy + w]);
        }
        for r in 0..ch {
            out.extend_from_slice(&yuv.u()[r * su..r * su + cw]);
        }
        for r in 0..ch {
            out.extend_from_slice(&yuv.v()[r * sv..r * sv + cw]);
        }
        out
    }

    /// Decodes every sample with the production packetization (SPS/PPS before
    /// sample 0 and every sync sample, `Flush::NoFlush`, one end-of-stream
    /// drain) and hands each emitted frame — display order — to `keep`.
    /// Returns the emitted count.
    fn walk_decoded(
        bytes: &[u8],
        mut keep: impl FnMut(usize, &openh264::decoder::DecodedYUV<'_>),
    ) -> usize {
        let mp4 = Mp4::read_bytes(bytes).unwrap();
        let (track, header, length_size) = h264_track(&mp4).unwrap();
        let mut decoder = Decoder::new().unwrap();
        let mut emitted = 0usize;
        for (offset, sample) in track.samples.iter().enumerate() {
            let data = bytes.get(sample.byte_range()).unwrap();
            let mut packet = Vec::with_capacity(data.len() + header.len() + 16);
            if offset == 0 || sample.is_sync {
                packet.extend_from_slice(&header);
            }
            avcc_to_annexb(data, length_size, &mut packet);
            let options = DecodeOptions::new().flush_after_decode(Flush::NoFlush);
            match decoder.decode_with_options(&packet, options) {
                Ok(Some(yuv)) => {
                    keep(emitted, &yuv);
                    emitted += 1;
                }
                Ok(None) => {}
                Err(e) => panic!("decoding sample {offset}: {e}"),
            }
        }
        for yuv in decoder.flush_remaining().expect("end-of-stream drain") {
            keep(emitted, &yuv);
            emitted += 1;
        }
        emitted
    }

    /// THE correctness bar for reordered decode: on B-frame fixtures the
    /// decoder must emit EVERY frame, in display order, with yuv420p planes
    /// byte-identical to `PyAV`'s decode of the same file. Before the
    /// `Flush::NoFlush` fix, the crate's default mid-stream force-flush
    /// starved the DPB at packet 9 (dsOutOfMemory) and then lost the
    /// parameter sets (dsNoParamSets), decoding 9 of 16 here — the phase-4
    /// failure attributed to a decoder capability gap.
    #[test]
    fn reordered_decode_is_byte_identical_to_pyav() {
        for (name, mp4, i420) in [
            ("tiny_16f", TINY, TINY_I420),
            ("tiny_32f_bf2", BF2, BF2_I420),
        ] {
            let frame_len = 64 * 64 * 3 / 2;
            let mut mismatches = Vec::new();
            let emitted = walk_decoded(mp4, |i, yuv| {
                let got = tight_i420(yuv);
                assert_eq!(got.len(), frame_len, "{name}: frame {i} plane size");
                if got[..] != i420[i * frame_len..(i + 1) * frame_len] {
                    mismatches.push(i);
                }
            });
            assert_eq!(emitted, i420.len() / frame_len, "{name}: frame count");
            assert!(
                mismatches.is_empty(),
                "{name}: frames {mismatches:?} differ from PyAV"
            );
        }
    }

    /// The sampled-decode entry point routes reordered clips through the
    /// decode-all path and returns DISPLAY-order frames: every sampled frame
    /// must match the display-order reference (itself pinned byte-exact to
    /// `PyAV` by the test above), across index sets that a decode-position
    /// interpretation would get wrong.
    #[test]
    fn reordered_sampled_decode_returns_display_order_frames() {
        let meta = multimodal::parse_mp4_metadata(BF2).unwrap();
        assert!(meta.has_reordering, "fixture must be a reordered stream");
        assert_eq!(meta.frame_count, 32);
        let mut reference = Vec::new();
        let emitted = walk_decoded(BF2, |_, yuv| reference.push(yuv_to_rgb(yuv)));
        assert_eq!(emitted, 32);
        for num_frames in [1usize, 3, 4, 5, 8, 32] {
            let indices = sample_frame_indices(32, num_frames);
            let got = decode_sampled_frames(BF2, 32, &indices).unwrap();
            assert_eq!(got.len(), indices.len(), "num_frames={num_frames}");
            for (frame, &idx) in got.iter().zip(&indices) {
                assert!(
                    frame.as_raw() == reference[idx].as_raw(),
                    "num_frames={num_frames}: sampled frame {idx} is not the \
                     display-order frame"
                );
            }
        }
    }

    /// The parallel decode hands over the frames the sequential decode does,
    /// in the same order, on reordered and B-frame-free clips alike.
    #[test]
    fn parallel_decode_matches_the_sequential_decode() {
        for (name, bytes, count) in [
            ("tiny_16f", TINY, 16),
            ("bf2", BF2, 32),
            ("keyed", KEYED, 32),
        ] {
            let demux = H264Demux::open(bytes).unwrap();
            for num_frames in [1usize, 3, 5, 8, count] {
                let mut indices = sample_frame_indices(count, num_frames);
                indices.push(*indices.last().unwrap());
                let (mut sequential, mut parallel) = (Vec::new(), Vec::new());
                demux
                    .decode_sampled(count, &indices, |yuv| sequential.push(tight_i420(yuv)))
                    .unwrap();
                demux
                    .decode_sampled_parallel(count, &indices, |yuv| parallel.push(tight_i420(yuv)))
                    .unwrap();
                assert_eq!(
                    sequential.len(),
                    indices.len(),
                    "{name} num_frames={num_frames}"
                );
                assert!(sequential == parallel, "{name} num_frames={num_frames}");
            }
        }
    }

    /// A reordered clip whose keyframes are IDRs splits into one run per GOP
    /// that holds a target; one whose GOPs are not closed keeps its
    /// whole-track run.
    #[test]
    fn reordered_clips_split_at_closed_gops() {
        let demux = H264Demux::open(BF2).unwrap();
        let track = video_track(&demux.mp4).unwrap();
        let idr = |i: usize| is_idr(&BF2[track.samples[i].byte_range()], demux.length_size);
        let plan = || plan_decode_runs(&track.samples, 32, &[1, 2, 13, 31]).unwrap();
        let runs = split_closed_gops(&track.samples, plan(), idr);
        let spans: Vec<_> = runs
            .iter()
            .map(|run| (run.start, run.end, run.targets.clone()))
            .collect();
        assert_eq!(
            spans,
            [(0, 3, vec![1, 2]), (12, 15, vec![13]), (28, 31, vec![31])]
        );
        let unsplit = split_closed_gops(&track.samples, plan(), |_| false);
        let spans: Vec<_> = unsplit.iter().map(|run| (run.start, run.end)).collect();
        assert_eq!(spans, [(0, 31)]);
    }

    /// The parallel decode hands over the sequential decode's frames on real
    /// reordered clips, at a sampling rate that leaves GOPs to skip.
    #[test]
    #[ignore = "needs real MP4s; set VISION_VIDEO_DIR"]
    fn parallel_decode_matches_the_sequential_decode_on_real_media() {
        let Ok(dir) = std::env::var("VISION_VIDEO_DIR") else {
            return;
        };
        for entry in std::fs::read_dir(dir).expect("read dir").flatten() {
            let path = entry.path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if path.extension().and_then(|e| e.to_str()) != Some("mp4") || name.starts_with("._") {
                continue;
            }
            let bytes = std::fs::read(&path).expect("read");
            let count = multimodal::parse_mp4_metadata(&bytes)
                .expect("metadata")
                .frame_count as usize;
            let indices = sample_frame_indices(count, count.div_ceil(300).max(1) * 4);
            let demux = H264Demux::open(&bytes).unwrap();
            let (mut sequential, mut parallel) = (Vec::new(), Vec::new());
            demux
                .decode_sampled(count, &indices, |yuv| sequential.push(tight_i420(yuv)))
                .unwrap();
            demux
                .decode_sampled_parallel(count, &indices, |yuv| parallel.push(tight_i420(yuv)))
                .unwrap();
            assert_eq!(parallel.len(), indices.len(), "{name}");
            assert!(sequential == parallel, "{name}");
        }
    }

    /// Routing: reordered clips take the decode-all path, B-frame-free clips
    /// keep the keyframe-seek path. The predicate is the sample table's
    /// decode-vs-composition timestamps, which is the same signal as the
    /// metadata `ctts` check.
    #[test]
    fn reordering_routes_to_decode_all_and_seek_stays_for_the_rest() {
        for (name, bytes, want) in [
            ("tiny_16f (B-frames)", TINY, true),
            ("tiny_32f_bf2 (B-frames)", BF2, true),
            ("baseline (no B-frames)", BASELINE, false),
            ("keyed (no B-frames)", KEYED, false),
        ] {
            let mp4 = Mp4::read_bytes(bytes).unwrap();
            let (track, _, _) = h264_track(&mp4).unwrap();
            assert_eq!(has_reordered_samples(&track.samples), want, "{name}");
        }
    }

    /// A real mid-run decode failure surfaces as an error naming the sample,
    /// instead of being swallowed. The swallow is what turned the reorder
    /// failure into silently missing frames.
    #[test]
    fn decode_errors_surface_instead_of_being_swallowed() {
        let mp4 = Mp4::read_bytes(BASELINE).unwrap();
        let (track, _, _) = h264_track(&mp4).unwrap();
        // Garble sample 1's NAL payload (keep the AVCC length prefix intact).
        let mut bytes = BASELINE.to_vec();
        let range = track.samples[1].byte_range();
        for b in &mut bytes[range.start + 4..range.end] {
            *b = !*b;
        }
        let err = decode_all_frames(&bytes).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("sample"), "{msg}");
    }

    /// Returns the fixture with its `stsd` visual-sample-entry dimensions
    /// rewritten. The `avc1` fourcc also appears in the `ftyp` brands, so the
    /// LAST occurrence is the sample entry; width and height are two `u16` at
    /// offset 24 of the entry's payload (28 from the fourcc).
    fn with_stsd_dims(bytes: &[u8], w: u16, h: u16) -> Vec<u8> {
        let pos = bytes
            .windows(4)
            .rposition(|win| win == b"avc1")
            .expect("fixture has an avc1 sample entry");
        let mut out = bytes.to_vec();
        out[pos + 28..pos + 30].copy_from_slice(&w.to_be_bytes());
        out[pos + 30..pos + 32].copy_from_slice(&h.to_be_bytes());
        out
    }

    /// The decompression-bomb guard must run BEFORE any decode: a payload
    /// declaring over-cap dimensions is rejected as `TooLarge` even when its
    /// samples are garbage that would make a decode fail differently — which
    /// is exactly what distinguishes check-then-decode from decode-then-check.
    #[test]
    fn oversized_declared_dims_are_rejected_before_decode() {
        let mut bomb = with_stsd_dims(BASELINE, 0xFFFF, 0xFFFF);
        let meta = multimodal::parse_mp4_metadata(&bomb).unwrap();
        assert_eq!((meta.width, meta.height), (0xFFFF, 0xFFFF));
        // Garble every sample so any attempted decode errors instead.
        let mp4 = Mp4::read_bytes(BASELINE).unwrap();
        let (track, _, _) = h264_track(&mp4).unwrap();
        for sample in &track.samples {
            for b in &mut bomb[sample.byte_range()] {
                *b = !*b;
            }
        }
        let err = video_preprocessor().preprocess_video(&bomb, 0).unwrap_err();
        assert!(
            matches!(err, PreprocessError::TooLarge(_)),
            "expected the pre-decode pixel cap, got {err:?}"
        );
    }

    /// The per-model video byte cap runs before anything touches the payload.
    #[test]
    fn oversized_video_payload_is_rejected_by_the_byte_cap() {
        let cap = multimodal::profile("gemma4").unwrap().max_video_bytes();
        assert_ne!(cap, 0, "gemma4 must carry a video byte cap");
        let too_big = vec![0u8; usize::try_from(cap).unwrap() + 1];
        let err = video_preprocessor()
            .preprocess_video(&too_big, 0)
            .unwrap_err();
        assert!(
            matches!(err, PreprocessError::TooLarge(_)),
            "expected the byte cap, got {err:?}"
        );
    }

    /// Internally inconsistent sample tables must be a typed error, not a
    /// panic. `re_mp4` builds the sample list with unchecked indexing driven
    /// by `stsz`'s sample count (`stsc.entries[..]`, `stts.entries[..]`), so
    /// an EMPTY `stsc` with a nonzero sample count panics; the shared
    /// metadata parser only reads `stsz`, so such a file passes the router
    /// gate and reaches the engine demux, which must catch the unwind.
    #[test]
    fn inconsistent_sample_tables_error_rather_than_panicking() {
        let pos = BASELINE
            .windows(4)
            .position(|w| w == b"stsc")
            .expect("fixture has an stsc box");
        let mut bad = BASELINE.to_vec();
        // Box layout: [fourcc][version+flags u32][entry_count u32]; declare
        // zero entries while stsz still declares 16 samples.
        bad[pos + 8..pos + 12].copy_from_slice(&0u32.to_be_bytes());
        assert!(
            multimodal::parse_mp4_metadata(&bad).is_ok(),
            "the router gate must still accept the file for this test to \
             exercise the engine-side demux"
        );
        let err = video_preprocessor().preprocess_video(&bad, 0).unwrap_err();
        assert!(
            matches!(err, PreprocessError::Decode(_)),
            "expected a typed decode error, got {err:?}"
        );
    }

    #[test]
    fn rejects_non_mp4_payloads() {
        for bad in [&b""[..], b"not a video", &[0x89, b'P', b'N', b'G'][..]] {
            assert!(video_preprocessor().preprocess_video(bad, 0).is_err());
        }
    }

    /// Truncation must be a clean error, never a panic in the demuxer. This
    /// only exercises clean-EOF cuts of a well-formed file; internally
    /// inconsistent sample tables are covered by
    /// `inconsistent_sample_tables_error_rather_than_panicking`.
    #[test]
    fn truncated_input_errors_rather_than_panicking() {
        for cut in [16usize, 128, 512, 1024, 2000] {
            let _ = video_preprocessor().preprocess_video(&BASELINE[..cut.min(BASELINE.len())], 0);
        }
    }
}
