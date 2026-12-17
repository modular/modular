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
//! A video track's timing tables (`mvhd`, `mdhd`, `elst`, `stts`, `ctts`,
//! `stsz`), read straight from the MP4 boxes, and the rule that decides
//! whether a frame picked by display-order index is the frame MAX picks by
//! presentation time.
//!
//! MAX's MiniMax-M3 video path probes a clip with `PyAV` and then selects each
//! sampled frame by its presentation timestamp, after libavformat has applied
//! the edit list. The two pick the same frames when the post-edit
//! presentation times are exactly `k * d` for `k` in `0..n`, which
//! [`TrackTiming::regular`] proves from the tables (design D2), and the
//! engine then selects by display-order index. Any other clip (a variable
//! frame rate, B-frames without an edit list, a leading empty edit) has its
//! presentation timeline rebuilt by [`TrackTiming::presentation`], and
//! [`Presentation::select`] ports MAX's timestamp selection onto it.
//!
//! # `PyAV`'s probe from the tables
//!
//! libavformat's MP4 demuxer (`mov_read_stts`, `mov_read_header`) sets
//!
//! - `nb_frames` (`PyAV` `stream.frames`, MAX's `total_frames`) to the `stts`
//!   sample total, not the `stsz` count;
//! - `avg_frame_rate` (`stream.average_rate`) to
//!   `av_reduce(timescale * N, sum(count * delta), INT_MAX)` over the `stts`
//!   entries, independent of the edit list.
//!
//! For a constant `stts` with delta `d` the rate is `timescale / d` in lowest
//! terms, exact while both fit `i32` (which [`TrackTiming::regular`] requires;
//! libavformat replaces a media timescale past `i32::MAX`). MAX converts it
//! with `float(Fraction)`, a correctly rounded division that `f64` division of
//! the two exact integers reproduces ([`RegularTiming::native_fps`]).
//!
//! Checked against `PyAV` 17.0.1 (`FFmpeg` 8.0.1, MAX's pin) on every fixture
//! clip and on rewritten tables: a constant `stts` split in two entries (24),
//! a longer last delta (`5760/241`), `stts` totals above and below `stsz`
//! (`stream.frames` follows `stts`), timescale 12289 (`12289/512`), a delta
//! past `i32::MAX` (`4096/715827883`), a timescale of 0 or past `i32::MAX`
//! (replaced), and an edit list removed or split (rate unchanged).
//!
//! Mach-only: the router's box walker is private to the mammoth-synced
//! `video.rs`, so this module reads the boxes itself and picks the same track
//! `parse_mp4_metadata` does.

use std::fmt;

use crate::video::VideoError;

/// One edit-list (`elst`) entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edit {
    /// Presentation length, in the movie (`mvhd`) timescale.
    pub segment_duration: u64,
    /// Media time the edit starts at, in the media (`mdhd`) timescale. `-1`
    /// is an empty edit (a pause).
    pub media_time: i64,
    /// `media_rate_integer` and `media_rate_fraction` as one 16.16 value;
    /// `0x0001_0000` plays at normal speed.
    pub media_rate: i32,
}

/// The video track's timing tables, borrowed from the container bytes.
#[derive(Clone, Copy, Debug)]
pub struct TrackTiming<'a> {
    /// `mvhd` timescale (`0` when the movie header is missing).
    pub movie_timescale: u32,
    /// `mdhd` timescale.
    pub media_timescale: u32,
    /// `stsz` sample count.
    pub sample_count: u32,
    /// `elst` entries: the version byte and the packed entries.
    edits: Option<(u8, &'a [u8])>,
    /// `stts` packed entries.
    time_to_sample: Option<&'a [u8]>,
    /// `ctts` packed entries.
    composition_offsets: Option<&'a [u8]>,
    /// `stss` packed entries (1-based sync sample numbers); `None` when every
    /// sample is a sync sample.
    sync_samples: Option<&'a [u8]>,
    /// The track has a `sync` sample group (`sgpd`), which libavformat reads
    /// as open-GOP keyframes it may refuse to seek to.
    sync_sample_groups: bool,
    /// The track has a partial sync sample table (`stps`), whose samples
    /// libavformat also indexes as keyframes.
    partial_sync_samples: bool,
}

/// Facts about a clip whose frames are regular: `frame_count` frames of
/// `frame_duration` ticks each, presented in order from time 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegularTiming {
    /// Frames in the clip, `PyAV`'s `stream.frames`.
    pub frame_count: u32,
    /// Ticks per frame, the constant `stts` delta.
    pub frame_duration: u32,
    /// Ticks per second, the `mdhd` timescale.
    pub timescale: u32,
}

impl RegularTiming {
    /// `PyAV`'s `stream.average_rate` as `(numerator, denominator)` in lowest
    /// terms.
    #[must_use]
    pub fn average_rate(&self) -> (u32, u32) {
        let g = gcd(self.timescale, self.frame_duration);
        (self.timescale / g, self.frame_duration / g)
    }

    /// MAX's `native_fps`, `float(stream.average_rate)`.
    #[must_use]
    pub fn native_fps(&self) -> f64 {
        let (num, den) = self.average_rate();
        f64::from(num) / f64::from(den)
    }
}

/// Why a clip's frames cannot be selected by display-order index the way MAX
/// selects them by presentation time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrregularTiming {
    /// The track declares no frame durations (`stts` missing or empty).
    NoTimeToSample,
    /// A frame lasts zero ticks.
    ZeroFrameDuration,
    /// Frame durations vary: a variable frame rate.
    VariableFrameDuration {
        /// The first duration, in ticks.
        first: u32,
        /// A later, different duration.
        other: u32,
    },
    /// `stts` and `stsz` count different frames, so `PyAV`'s frame count
    /// (`stts`) is not the decoder's.
    SampleCountMismatch {
        /// The `stts` sample total.
        time_to_sample: u64,
        /// The `stsz` sample count.
        sample_size: u32,
    },
    /// `ctts` covers a different number of frames than `stts`.
    CompositionTableMismatch {
        /// The `ctts` sample total.
        composition: u64,
        /// The `stts` sample total.
        frames: u64,
    },
    /// A presentation time is off the frame grid or outside the clip's span,
    /// so presentation order is not a reordering of `n` evenly spaced frames.
    IrregularCompositionTimes,
    /// No edit list, but the first frame is presented after time 0: B-frames
    /// muxed without the compensating edit (`-use_editlist 0`).
    UncompensatedCompositionOffset {
        /// The first frame's composition offset, in ticks.
        offset: i64,
    },
    /// More than one edit.
    MultipleEdits(u32),
    /// The edit does not start at the first frame's composition time (an
    /// empty edit, `-1`, included).
    EditStart {
        /// The edit's media time.
        media_time: i64,
        /// The first frame's composition offset.
        first_composition_offset: i64,
    },
    /// The edit plays at a rate other than 1 (16.16 fixed point).
    EditRate(i32),
    /// The edit ends before the last frame is presented, so libavformat
    /// discards frames the tables count.
    EditEndsEarly,
    /// A keyframe has frames decoded after it but presented before it (an
    /// open GOP), and the caller could not say which of those a decoder
    /// drops after a seek (HEVC's RASL pictures; H.264 has no such marking).
    OpenGop,
    /// The track has `sync` sample groups, which change where libavformat
    /// seeks.
    SyncSampleGroups,
    /// The sync sample table is not 1-based and strictly ascending, or the
    /// track marks partial sync samples (`stps`), which libavformat indexes
    /// in ways this does not model.
    SyncTable,
    /// A media timescale of 0 or past `i32::MAX`, an edit list under a zero
    /// movie timescale, a frame duration past `i32::MAX`, or more than
    /// `i32::MAX` frames: values libavformat does not report exactly.
    UnsupportedTiming,
}

impl fmt::Display for IrregularTiming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("video frame timing is not regular: ")?;
        match self {
            Self::NoTimeToSample => f.write_str("the track declares no frame durations"),
            Self::ZeroFrameDuration => f.write_str("a frame lasts zero ticks"),
            Self::VariableFrameDuration { first, other } => write!(
                f,
                "variable frame rate (frames last {first} and {other} ticks)"
            ),
            Self::SampleCountMismatch {
                time_to_sample,
                sample_size,
            } => write!(
                f,
                "the timing table counts {time_to_sample} frames but the size table {sample_size}"
            ),
            Self::CompositionTableMismatch {
                composition,
                frames,
            } => write!(
                f,
                "composition offsets cover {composition} frames of {frames}"
            ),
            Self::IrregularCompositionTimes => {
                f.write_str("presentation times are not evenly spaced")
            }
            Self::UncompensatedCompositionOffset { offset } => write!(
                f,
                "the first frame is presented at {offset} ticks with no edit list to compensate"
            ),
            Self::MultipleEdits(n) => write!(f, "the edit list has {n} entries"),
            Self::EditStart {
                media_time,
                first_composition_offset,
            } => write!(
                f,
                "the edit starts at {media_time} ticks, not at the first frame's {first_composition_offset}"
            ),
            Self::EditRate(rate) => write!(f, "the edit plays at rate {rate:#x} (16.16)"),
            Self::EditEndsEarly => f.write_str("the edit ends before the last frame"),
            Self::OpenGop => {
                f.write_str("a keyframe has frames decoded after it but presented before it")
            }
            Self::SyncSampleGroups => f.write_str("the track has sync sample groups"),
            Self::SyncTable => {
                f.write_str("the sync sample table is not one libavformat reads plainly")
            }
            Self::UnsupportedTiming => f.write_str("timescale or frame count out of range"),
        }
    }
}

impl std::error::Error for IrregularTiming {}

impl<'a> TrackTiming<'a> {
    /// The `elst` entries, in order.
    pub fn edits(&self) -> impl Iterator<Item = Edit> + 'a {
        let (version, entries) = self.edits.unwrap_or((0, &[]));
        let size = if version == 1 { 20 } else { 12 };
        entries.chunks_exact(size).map(move |e| {
            let (duration, time, rate) = if version == 1 {
                (u64_at(e, 0), u64_at(e, 8) as i64, &e[16..20])
            } else {
                (
                    u64::from(u32_at(e, 0)),
                    i64::from(u32_at(e, 4) as i32),
                    &e[8..12],
                )
            };
            Edit {
                segment_duration: duration,
                media_time: time,
                media_rate: u32_at(rate, 0) as i32,
            }
        })
    }

    /// The `stts` entries as `(sample_count, sample_delta)`.
    pub fn time_to_sample(&self) -> impl Iterator<Item = (u32, u32)> + 'a {
        pairs(self.time_to_sample)
    }

    /// The `ctts` entries as `(sample_count, sample_offset)`. Offsets are read
    /// as signed in both box versions, as libavformat reads them.
    pub fn composition_offsets(&self) -> impl Iterator<Item = (u32, i32)> + 'a {
        pairs(self.composition_offsets).map(|(count, offset)| (count, offset as i32))
    }

    /// The frame timing, when display-order index selection picks the frames
    /// MAX's timestamp selection picks.
    ///
    /// Regular means: one frame duration `d` throughout `stts`, and either no
    /// edit list with the first frame's composition offset 0, or a single
    /// edit, at rate 1, whose `media_time` is the first frame's composition
    /// offset (the B-frame delay x264 and `FFmpeg` write) and which lasts past
    /// the last frame's presentation. Every composition time must then sit on
    /// the frame grid inside the clip, so the post-edit presentation times
    /// are a reordering of `0, d, ..., (n - 1) d`. `stts` and `stsz` must
    /// count the same frames, and the values must be ones libavformat reports
    /// exactly.
    ///
    /// # Errors
    ///
    /// The first [`IrregularTiming`] the tables show.
    pub fn regular(&self) -> Result<RegularTiming, IrregularTiming> {
        let timescale = self.media_timescale;
        if timescale == 0 || timescale > I32_MAX {
            return Err(IrregularTiming::UnsupportedTiming);
        }
        let mut frames: u64 = 0;
        let mut duration = None;
        for (count, delta) in self.time_to_sample().filter(|&(count, _)| count > 0) {
            if delta == 0 {
                return Err(IrregularTiming::ZeroFrameDuration);
            }
            match duration {
                None => duration = Some(delta),
                Some(first) if first != delta => {
                    return Err(IrregularTiming::VariableFrameDuration {
                        first,
                        other: delta,
                    });
                }
                Some(_) => {}
            }
            frames += u64::from(count);
        }
        let Some(d) = duration else {
            return Err(IrregularTiming::NoTimeToSample);
        };
        if d > I32_MAX || frames > u64::from(I32_MAX) {
            return Err(IrregularTiming::UnsupportedTiming);
        }
        if frames != u64::from(self.sample_count) {
            return Err(IrregularTiming::SampleCountMismatch {
                time_to_sample: frames,
                sample_size: self.sample_count,
            });
        }

        let offsets = || self.composition_offsets().filter(|&(count, _)| count > 0);
        let first_offset = offsets().next().map_or(0, |(_, offset)| i64::from(offset));
        if self.composition_offsets.is_some() {
            let composition: u64 = offsets().map(|(count, _)| u64::from(count)).sum();
            if composition != frames {
                return Err(IrregularTiming::CompositionTableMismatch {
                    composition,
                    frames,
                });
            }
        }

        let mut edits = self.edits();
        match (edits.next(), edits.next()) {
            (None, _) => {
                if first_offset != 0 {
                    return Err(IrregularTiming::UncompensatedCompositionOffset {
                        offset: first_offset,
                    });
                }
            }
            (Some(edit), None) => self.check_edit(edit, first_offset, frames, d)?,
            (Some(_), Some(_)) => {
                let n = self.edits().count();
                return Err(IrregularTiming::MultipleEdits(
                    u32::try_from(n).unwrap_or(u32::MAX),
                ));
            }
        }

        // Each run of samples [start, start + count) shares one offset, so
        // its composition times are start * d + offset upward in steps of d:
        // checking the run's ends and the offset's residue covers every frame.
        let span = (i128::from(frames) - 1) * i128::from(d);
        let mut start: i128 = 0;
        for (count, offset) in offsets() {
            let shift = i128::from(offset) - i128::from(first_offset);
            let first = start * i128::from(d) + shift;
            let last = first + (i128::from(count) - 1) * i128::from(d);
            if shift.rem_euclid(i128::from(d)) != 0 || first < 0 || last > span {
                return Err(IrregularTiming::IrregularCompositionTimes);
            }
            start += i128::from(count);
        }

        Ok(RegularTiming {
            frame_count: frames as u32,
            frame_duration: d,
            timescale,
        })
    }

    /// The single-edit half of [`regular`](Self::regular).
    fn check_edit(
        &self,
        edit: Edit,
        first_offset: i64,
        frames: u64,
        d: u32,
    ) -> Result<(), IrregularTiming> {
        if edit.media_rate != 1 << 16 {
            return Err(IrregularTiming::EditRate(edit.media_rate));
        }
        if edit.media_time < 0 || edit.media_time != first_offset {
            return Err(IrregularTiming::EditStart {
                media_time: edit.media_time,
                first_composition_offset: first_offset,
            });
        }
        if self.movie_timescale == 0 {
            return Err(IrregularTiming::UnsupportedTiming);
        }
        // libavformat rescales the edit to the media timescale rounding half
        // away from zero (`av_rescale`) and discards a frame presented at or
        // past the edit's end.
        let movie = u128::from(self.movie_timescale);
        let length = (u128::from(edit.segment_duration) * u128::from(self.media_timescale)
            + movie / 2)
            / movie;
        let last_start = u128::from(frames - 1) * u128::from(d);
        if last_start >= length {
            return Err(IrregularTiming::EditEndsEarly);
        }
        Ok(())
    }

    /// The clip's frames as libavformat presents and seeks them
    /// (`mov_build_index`, `mov_fix_index`, `mov_seek_stream` in `FFmpeg` 8.0),
    /// for clips whose frames MAX can only be matched on by timestamp: a
    /// variable frame rate, B-frames muxed without an edit list, or a leading
    /// empty edit.
    ///
    /// Frame `k`'s decode time `dts` is the sum of the `stts` deltas before it
    /// and its composition time `cts` adds its `ctts` offset. With no edit
    /// list libavformat presents frames at `cts`. With one edit at rate 1,
    /// optionally after an empty edit (`media_time` -1) lasting `E` media
    /// ticks once rescaled (`av_rescale`, half away from zero), it presents
    /// them at `E + cts - min(cts)` and indexes them for seeking at
    /// `E + dts`, against a requested time offset by `min(cts)`.
    ///
    /// Refused, because libavformat would then drop, discard or seek around
    /// frames in ways the tables alone do not settle: negative composition
    /// offsets; an edit starting after the first composition time, ending
    /// at or before the last, or one libavformat would start indexing at a
    /// keyframe other than the first; `sync` sample groups; a sync sample
    /// table that is not 1-based and ascending, or a partial one (`stps`);
    /// two frames at one time; more than 2^21 frames; or times past 2^53
    /// ticks. Open GOPs are laid out; [`Presentation::select`] needs to know
    /// which of their leading frames a decoder drops.
    ///
    /// # Errors
    ///
    /// The [`IrregularTiming`] naming the first table fact outside that
    /// shape.
    pub fn presentation(&self) -> Result<Presentation, IrregularTiming> {
        let timescale = self.media_timescale;
        if timescale == 0 || timescale > I32_MAX {
            return Err(IrregularTiming::UnsupportedTiming);
        }
        let mut frames: u64 = 0;
        let mut ticks: u128 = 0;
        for (count, delta) in self.time_to_sample() {
            if count > 0 && delta == 0 {
                return Err(IrregularTiming::ZeroFrameDuration);
            }
            if delta > I32_MAX {
                return Err(IrregularTiming::UnsupportedTiming);
            }
            frames += u64::from(count);
            ticks += u128::from(count) * u128::from(delta);
        }
        if frames == 0 {
            return Err(IrregularTiming::NoTimeToSample);
        }
        if frames > MAX_PRESENTED_FRAMES {
            return Err(IrregularTiming::UnsupportedTiming);
        }
        if frames != u64::from(self.sample_count) {
            return Err(IrregularTiming::SampleCountMismatch {
                time_to_sample: frames,
                sample_size: self.sample_count,
            });
        }
        if self.composition_offsets.is_some() {
            let composition: u64 = self
                .composition_offsets()
                .map(|(count, _)| u64::from(count))
                .sum();
            if composition != frames {
                return Err(IrregularTiming::CompositionTableMismatch {
                    composition,
                    frames,
                });
            }
        }
        if self.sync_sample_groups {
            return Err(IrregularTiming::SyncSampleGroups);
        }
        if self.partial_sync_samples {
            return Err(IrregularTiming::SyncTable);
        }

        let n = frames as usize;
        let (dts, cts) = self.decode_and_composition_times(n)?;
        let sync = self.sync_flags(n)?;
        let (empty, shift) = self.edit_timing(&dts, &cts, &sync)?;
        let at = |t: i64, by: i64| {
            t.checked_add(by)
                .filter(|t| t.unsigned_abs() <= MAX_EXACT_TICKS)
                .ok_or(IrregularTiming::UnsupportedTiming)
        };
        let presented = cts
            .iter()
            .map(|&t| at(t, shift))
            .collect::<Result<Vec<_>, _>>()?;
        let seek_ticks = dts
            .iter()
            .map(|&t| at(t, empty))
            .collect::<Result<Vec<_>, _>>()?;

        // An open GOP: a keyframe with frames decoded after it but presented
        // before it, its leading frames.
        let mut later = i64::MAX;
        let mut open_gop = false;
        for k in (0..n).rev() {
            open_gop |= sync[k] && later < presented[k];
            later = later.min(presented[k]);
        }

        let mut order: Vec<u32> = (0..frames as u32).collect();
        order.sort_by_key(|&k| presented[k as usize]);
        let pts: Vec<i64> = order.iter().map(|&k| presented[k as usize]).collect();
        if pts.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(IrregularTiming::IrregularCompositionTimes);
        }

        Ok(Presentation {
            frame_count: frames as u32,
            timescale,
            average_rate: average_rate(timescale, frames, ticks)?,
            pts,
            decode_order: order,
            presented,
            seek_ticks,
            sync,
            open_gop,
        })
    }

    /// Each of the `n` samples' decode and composition times, in decode
    /// order. Both tables cover exactly `n` samples, at most 2^21 of at most
    /// 2^31 ticks each, so the times stay below 2^53.
    fn decode_and_composition_times(
        &self,
        n: usize,
    ) -> Result<(Vec<i64>, Vec<i64>), IrregularTiming> {
        let mut offsets = self
            .composition_offsets()
            .flat_map(|(count, offset)| std::iter::repeat_n(i64::from(offset), count as usize));
        let mut dts = Vec::with_capacity(n);
        let mut cts = Vec::with_capacity(n);
        let mut clock: i64 = 0;
        for (count, delta) in self.time_to_sample() {
            for _ in 0..count {
                let offset = offsets.next().unwrap_or(0);
                if offset < 0 {
                    return Err(IrregularTiming::IrregularCompositionTimes);
                }
                dts.push(clock);
                cts.push(clock + offset);
                clock += i64::from(delta);
            }
        }
        Ok((dts, cts))
    }

    /// Which of `n` samples, in decode order, are sync samples (`stss`; every
    /// sample when the table is absent). The table must be 1-based and
    /// strictly ascending: libavformat reads a table starting at 0 as
    /// 0-based and matches entries in order, neither of which this models.
    fn sync_flags(&self, n: usize) -> Result<Vec<bool>, IrregularTiming> {
        let Some(entries) = self.sync_samples else {
            return Ok(vec![true; n]);
        };
        let mut sync = vec![false; n];
        let mut previous = 0;
        for entry in entries.as_chunks::<4>().0 {
            let sample = u32_at(entry, 0);
            if sample <= previous {
                return Err(IrregularTiming::SyncTable);
            }
            previous = sample;
            if let Some(flag) = sync.get_mut(sample as usize - 1) {
                *flag = true;
            }
        }
        Ok(sync)
    }

    /// `(E, presented - cts)`: the empty edit's length in media ticks, which
    /// the seek index adds to every decode time, and what libavformat adds
    /// to a composition time to present it ([`presentation`](Self::presentation)).
    fn edit_timing(
        &self,
        dts: &[i64],
        cts: &[i64],
        sync: &[bool],
    ) -> Result<(i64, i64), IrregularTiming> {
        let edits: Vec<Edit> = self.edits().collect();
        let (empty, edit) = match edits.as_slice() {
            [] => return Ok((0, 0)),
            [edit] => (0, *edit),
            [empty, edit] if empty.media_time == -1 => {
                (self.rescale_movie_time(empty.segment_duration)?, *edit)
            }
            _ => {
                return Err(IrregularTiming::MultipleEdits(
                    u32::try_from(edits.len()).unwrap_or(u32::MAX),
                ));
            }
        };
        let (first, last) = cts
            .iter()
            .fold((i64::MAX, i64::MIN), |(lo, hi), &t| (lo.min(t), hi.max(t)));
        if edit.media_rate != 1 << 16 {
            return Err(IrregularTiming::EditRate(edit.media_rate));
        }
        // libavformat starts the index at the last keyframe at or before the
        // edit's start by both decode and composition time; anything but the
        // first sample would drop frames from the index.
        let starts_late = (1..dts.len())
            .any(|k| sync[k] && dts[k] <= edit.media_time && cts[k] <= edit.media_time);
        if edit.media_time < 0 || edit.media_time > first || starts_late {
            return Err(IrregularTiming::EditStart {
                media_time: edit.media_time,
                first_composition_offset: first,
            });
        }
        let length = self.rescale_movie_time(edit.segment_duration)?;
        if last - edit.media_time >= length {
            return Err(IrregularTiming::EditEndsEarly);
        }
        Ok((empty, empty - first))
    }

    /// The display-order frame MAX decodes for each sampled index.
    ///
    /// A regular clip's frames are its indices, unless it has open GOPs and
    /// `rasl` says which frames a decoder drops after seeking to a keyframe:
    /// MAX's seeks then lose those, and [`Presentation::select`] models it.
    /// Any other clip goes through [`Presentation::select`]. `rasl` marks, in
    /// decode order, the samples that are HEVC RASL pictures; `None` when
    /// the codec has no such marking (H.264), where a regular clip keeps its
    /// indices and an irregular open-GOP clip is refused.
    ///
    /// # Errors
    ///
    /// [`presentation`](Self::presentation)'s and [`Presentation::select`]'s,
    /// when the clip is not regular.
    pub fn frame_selection(
        &self,
        indices: &[u32],
        rasl: Option<&[bool]>,
    ) -> Result<Vec<u32>, IrregularTiming> {
        self.frame_selection_in_chunks(indices, rasl, indices.len().clamp(1, MAX_DECODE_THREADS))
    }

    /// [`frame_selection`](Self::frame_selection) for a decoder that splits
    /// the targets into `chunks` spans ([`Presentation::select_in_chunks`]).
    ///
    /// # Errors
    ///
    /// As [`frame_selection`](Self::frame_selection).
    pub fn frame_selection_in_chunks(
        &self,
        indices: &[u32],
        rasl: Option<&[bool]>,
        chunks: usize,
    ) -> Result<Vec<u32>, IrregularTiming> {
        if self.regular().is_ok() {
            return match self.presentation() {
                Ok(presented) if presented.open_gop && rasl.is_some() => {
                    presented.select_in_chunks(indices, rasl, chunks)
                }
                _ => Ok(indices.to_vec()),
            };
        }
        self.presentation()?.select_in_chunks(indices, rasl, chunks)
    }

    /// A movie-timescale duration in media ticks, as libavformat's
    /// `av_rescale` rounds it (half away from zero), refused past 2^53.
    fn rescale_movie_time(&self, duration: u64) -> Result<i64, IrregularTiming> {
        if self.movie_timescale == 0 {
            return Err(IrregularTiming::UnsupportedTiming);
        }
        let movie = u128::from(self.movie_timescale);
        let ticks = (u128::from(duration) * u128::from(self.media_timescale) + movie / 2) / movie;
        i64::try_from(ticks)
            .ok()
            .filter(|&t| t.unsigned_abs() <= MAX_EXACT_TICKS)
            .ok_or(IrregularTiming::UnsupportedTiming)
    }
}

/// libavformat's `avg_frame_rate`, `timescale * frames / ticks` in lowest
/// terms, when it is exact.
fn average_rate(timescale: u32, frames: u64, ticks: u128) -> Result<(u32, u32), IrregularTiming> {
    let num = u128::from(timescale) * u128::from(frames);
    let g = gcd_u128(num, ticks);
    match (u32::try_from(num / g), u32::try_from(ticks / g)) {
        (Ok(num), Ok(den)) if num <= I32_MAX && den <= I32_MAX => Ok((num, den)),
        _ => Err(IrregularTiming::UnsupportedTiming),
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

const I32_MAX: u32 = i32::MAX as u32;

/// The most frames [`TrackTiming::presentation`] lays out, so a tiny `stts`
/// declaring billions of frames cannot make it allocate their timestamps:
/// 2^21 frames is over 19 hours at 30 fps, and 16 MiB of timestamps.
const MAX_PRESENTED_FRAMES: u64 = 1 << 21;

/// The largest tick count kept, so that every tick count converts to `f64`
/// exactly, as Python's `float(Fraction)` needs it to.
const MAX_EXACT_TICKS: u64 = 1 << 53;

/// The most decode threads MAX splits a clip's targets across:
/// `_DEFAULT_VIDEO_DECODE_THREADS`, what `video_preprocessing.py` uses unless
/// `MODULAR_VIDEO_DECODE_THREADS` overrides it. Nothing in the repo sets that
/// variable; a deployment that did would select different frames on
/// variable-frame-rate clips than this models.
const MAX_DECODE_THREADS: usize = 16;

/// A clip's frames as libavformat presents and seeks them
/// ([`TrackTiming::presentation`]): what MAX's timestamp selection runs on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Presentation {
    /// Frames in the clip, `PyAV`'s `stream.frames`.
    pub frame_count: u32,
    /// Ticks per second, the `mdhd` timescale (`stream.time_base`).
    pub timescale: u32,
    /// `stream.average_rate` as `(numerator, denominator)` in lowest terms.
    pub average_rate: (u32, u32),
    /// Each frame's presentation time in ticks (`frame.pts`), ascending:
    /// entry `k` is display-order frame `k`.
    pub pts: Vec<i64>,
    /// Display-order frame `k`'s position in decode order.
    decode_order: Vec<u32>,
    /// Each sample's presentation time, in decode order.
    presented: Vec<i64>,
    /// Each sample's seek-index time, in decode order (ascending).
    seek_ticks: Vec<i64>,
    /// Whether each sample, in decode order, is a keyframe.
    sync: Vec<bool>,
    /// Some keyframe has leading frames: decoded after it, presented before.
    open_gop: bool,
}

impl Presentation {
    /// Whether some keyframe has leading frames (decoded after it, presented
    /// before it), whose RASL pictures [`select`](Self::select) needs marked.
    #[must_use]
    pub fn has_open_gops(&self) -> bool {
        self.open_gop
    }

    /// MAX's `native_fps`, `float(stream.average_rate)`.
    #[must_use]
    pub fn native_fps(&self) -> f64 {
        f64::from(self.average_rate.0) / f64::from(self.average_rate.1)
    }

    /// The display-order frame MAX decodes for each sampled index, as
    /// `video_preprocessing.py` `_decode_frames_sampled` picks it at its
    /// default 16 decode threads.
    ///
    /// Index `i` targets time `i / native_fps`. MAX splits the targets into
    /// `min(16, n)` contiguous chunks of `ceil(n / threads)`, and each chunk
    /// opens a fresh decoder, seeks backward to its first target when that
    /// is past 0 (`container.seek(int(target / time_base))`), and walks the
    /// frames it then decodes in presentation order, taking for each target
    /// the first frame at or after half a frame interval before it
    /// (`t >= target - 0.5 / native_fps`, in `f64` as Python computes it).
    /// The seek lands on the last keyframe whose seek-index time is at or
    /// before the requested time, so a chunk never sees the frames decoded
    /// before it: on a variable-frame-rate clip, where frames can sit much
    /// closer than the average interval, that is not always the frame a
    /// single walk would take. Targets past the chunk's last frame take that
    /// frame, as MAX substitutes the last decoded frame for them.
    ///
    /// A decoder that starts at a keyframe drops its RASL leading pictures
    /// (HEVC; `rasl`, in decode order), so a chunk that seeks to an open-GOP
    /// keyframe never sees them either; RADL leading pictures decode.
    ///
    /// This is MAX's selection when libavcodec decodes on one thread, the
    /// deterministic case. MAX also stops decoding non-reference frames
    /// (`skip_frame = "NONREF"`) while the next target is more than `lead`
    /// away, but under frame threading about a thread count's worth of
    /// packets are already in flight, so the skip can drop the B-frame it
    /// then wants: production MAX, at 16 frame threads, can shift some
    /// sampled frames by one or two, by core count. That nondeterminism is
    /// MAX's, and predates this on H.264 B-frame clips; it is not modelled.
    ///
    /// # Errors
    ///
    /// [`IrregularTiming::OpenGop`] for a clip with open GOPs and no `rasl`,
    /// and [`IrregularTiming::UnsupportedTiming`] for a `rasl` that does not
    /// cover every frame.
    pub fn select(
        &self,
        indices: &[u32],
        rasl: Option<&[bool]>,
    ) -> Result<Vec<u32>, IrregularTiming> {
        self.select_in_chunks(indices, rasl, indices.len().clamp(1, MAX_DECODE_THREADS))
    }

    /// [`select`](Self::select) with the decode split into `chunks` spans, as
    /// MAX's decoder splits a clip's targets across `chunks` workers, each of
    /// which seeks to its own first target.
    ///
    /// # Errors
    ///
    /// As [`select`](Self::select).
    pub fn select_in_chunks(
        &self,
        indices: &[u32],
        rasl: Option<&[bool]>,
        chunks: usize,
    ) -> Result<Vec<u32>, IrregularTiming> {
        let rasl = match rasl {
            Some(flags) if flags.len() != self.pts.len() => {
                return Err(IrregularTiming::UnsupportedTiming);
            }
            Some(flags) => flags,
            None if self.open_gop => return Err(IrregularTiming::OpenGop),
            None => &[],
        };
        let native_fps = self.native_fps();
        let half = 0.5 / native_fps;
        let tick = 1.0 / f64::from(self.timescale);
        let per_chunk = indices.len().div_ceil(chunks.max(1));
        let mut out = Vec::with_capacity(indices.len());
        for chunk in indices.chunks(per_chunk.max(1)) {
            let targets: Vec<f64> = chunk.iter().map(|&i| f64::from(i) / native_fps).collect();
            let start = if targets[0] > 0.0 {
                self.seek(targets[0] / tick)
            } else {
                0
            };
            self.walk(start, rasl, &targets, half, &mut out);
        }
        Ok(out)
    }

    /// The decode-order sample a backward seek to `ticks` (truncated, as
    /// Python's `int()` truncates) starts decoding at: the last keyframe at
    /// or before it in the seek index, or the first sample when there is
    /// none (libavformat's fallback, or MAX decoding from the start when the
    /// seek fails).
    fn seek(&self, ticks: f64) -> usize {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "Python's int() truncates; a saturated value still compares past every sample"
        )]
        let wanted = ticks.trunc() as i64;
        let after = self.seek_ticks.partition_point(|&t| t <= wanted);
        (0..after).rev().find(|&k| self.sync[k]).unwrap_or(0)
    }

    /// One chunk's walk over the frames a decode from sample `start` emits
    /// (none decoded before it, nor its RASL leading pictures), appending the
    /// display-order frame taken for each target.
    fn walk(&self, start: usize, rasl: &[bool], targets: &[f64], half: f64, out: &mut Vec<u32>) {
        let first = out.len();
        let mut want = 0;
        let mut last = None;
        let start_pts = self.presented[start];
        for (position, (&pts, &decoded)) in self.pts.iter().zip(&self.decode_order).enumerate() {
            let decoded = decoded as usize;
            let dropped = decoded > start && pts < start_pts && rasl.get(decoded) == Some(&true);
            if decoded < start || dropped {
                continue;
            }
            #[allow(
                clippy::cast_precision_loss,
                reason = "ticks are at most 2^53, so the division is Python's correctly \
                          rounded float(Fraction)"
            )]
            let t = pts as f64 / f64::from(self.timescale);
            let position = u32::try_from(position).unwrap_or(u32::MAX);
            last = Some(position);
            while want < targets.len() && t >= targets[want] - half {
                out.push(position);
                want += 1;
            }
            if want == targets.len() {
                return;
            }
        }
        let fill = last.unwrap_or_else(|| u32::try_from(self.pts.len() - 1).unwrap_or(u32::MAX));
        out.resize(first + targets.len(), fill);
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_be_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

fn pairs(entries: Option<&[u8]>) -> impl Iterator<Item = (u32, u32)> + '_ {
    entries
        .unwrap_or(&[])
        .as_chunks::<8>()
        .0
        .iter()
        .map(|e| (u32_at(e, 0), u32_at(e, 4)))
}

/// Reads a video track's timing tables without decoding any pixels. The track
/// is the one `parse_mp4_metadata` describes: the first `trak` with a `vide`
/// handler and readable `mdhd`, `stsz` and `stsd` boxes.
///
/// # Errors
///
/// [`VideoError::NotMp4`] when there is no `moov`, [`VideoError::NoVideoTrack`]
/// when no track qualifies, and [`VideoError::Truncated`] when a box, or a
/// timing table's declared entry count, runs past its payload.
pub fn parse_track_timing(data: &[u8]) -> Result<TrackTiming<'_>, VideoError> {
    let moov = find(data, *b"moov").ok_or(VideoError::NotMp4)?;
    let movie_timescale = find(moov, *b"mvhd")
        .and_then(|p| {
            let at = if *p.first()? == 1 { 20 } else { 12 };
            p.get(at..at + 4).map(|b| u32_at(b, 0))
        })
        .unwrap_or(0);

    let mut at = 0;
    while at + 8 <= moov.len() {
        let (kind, trak, end) = read_box(moov, at)?;
        at = end;
        if &kind != b"trak" {
            continue;
        }
        if let Some(timing) = video_track(trak, movie_timescale)? {
            return Ok(timing);
        }
    }
    Err(VideoError::NoVideoTrack)
}

/// The timing of `trak` when it is the video track `parse_mp4_metadata`
/// would pick, `None` when it is not.
fn video_track(trak: &[u8], movie_timescale: u32) -> Result<Option<TrackTiming<'_>>, VideoError> {
    let Some(mdia) = find(trak, *b"mdia") else {
        return Ok(None);
    };
    let is_video = find(mdia, *b"hdlr")
        .and_then(|h| h.get(8..12))
        .is_some_and(|t| t == b"vide");
    // `parse_mdhd`'s reads: timescale then duration, 32 or 64 bits by version.
    let media_timescale = find(mdia, *b"mdhd").and_then(|p| {
        let (at, end) = if *p.first()? == 1 { (20, 32) } else { (12, 20) };
        p.get(at..end).map(|b| u32_at(b, 0))
    });
    let stbl = find(mdia, *b"minf").and_then(|minf| find(minf, *b"stbl"));
    let (Some(media_timescale), Some(stbl), true) = (media_timescale, stbl, is_video) else {
        return Ok(None);
    };
    let sample_count = find(stbl, *b"stsz")
        .and_then(|p| p.get(8..12))
        .map(|b| u32_at(b, 0));
    let visual = find(stbl, *b"stsd").is_some_and(has_visual_entry);
    let (Some(sample_count), true) = (sample_count, visual) else {
        return Ok(None);
    };
    let edits = find(trak, *b"edts")
        .and_then(|edts| find(edts, *b"elst"))
        .map(|p| {
            let version = *p.first().ok_or(VideoError::Truncated)?;
            let size = if version == 1 { 20 } else { 12 };
            Ok((version, table(p, size)?))
        })
        .transpose()?;
    Ok(Some(TrackTiming {
        movie_timescale,
        media_timescale,
        sample_count,
        edits,
        time_to_sample: find(stbl, *b"stts").map(|p| table(p, 8)).transpose()?,
        composition_offsets: find(stbl, *b"ctts").map(|p| table(p, 8)).transpose()?,
        sync_samples: find(stbl, *b"stss").map(|p| table(p, 4)).transpose()?,
        sync_sample_groups: children(stbl)
            .any(|(kind, payload)| &kind == b"sgpd" && payload.get(4..8) == Some(b"sync")),
        partial_sync_samples: find(stbl, *b"stps").is_some(),
    }))
}

/// The direct children of `data`, stopping at the first damaged one.
fn children(data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut at = 0;
    std::iter::from_fn(move || {
        if at + 8 > data.len() {
            return None;
        }
        let (kind, payload, end) = read_box(data, at).ok()?;
        at = end;
        Some((kind, payload))
    })
}

/// A full box's `entry_count` entries of `size` bytes, after the version,
/// flags and count words.
fn table(payload: &[u8], size: usize) -> Result<&[u8], VideoError> {
    let count = payload.get(4..8).ok_or(VideoError::Truncated)?;
    let count = usize::try_from(u32_at(count, 0)).map_err(|_| VideoError::Truncated)?;
    let len = count.checked_mul(size).ok_or(VideoError::Truncated)?;
    payload.get(8..8 + len).ok_or(VideoError::Truncated)
}

/// Whether `stsd` holds a visual sample entry with dimensions, the condition
/// under which `parse_mp4_metadata` accepts the track.
fn has_visual_entry(stsd: &[u8]) -> bool {
    stsd.get(4..)
        .and_then(|entries| read_box(entries, 4).ok())
        .is_some_and(|(_, payload, _)| payload.len() >= 28)
}

/// The box at `at`: its fourcc, its payload and the offset just past it.
fn read_box(data: &[u8], at: usize) -> Result<([u8; 4], &[u8], usize), VideoError> {
    let hdr = data.get(at..at + 8).ok_or(VideoError::Truncated)?;
    let kind = [hdr[4], hdr[5], hdr[6], hdr[7]];
    let (body, size) = match u32_at(hdr, 0) {
        1 => {
            let large = data.get(at + 8..at + 16).ok_or(VideoError::Truncated)?;
            let large = usize::try_from(u64_at(large, 0)).map_err(|_| VideoError::Truncated)?;
            (at + 16, large)
        }
        0 => (at + 8, data.len() - at),
        size => (at + 8, size as usize),
    };
    let end = at.checked_add(size).ok_or(VideoError::Truncated)?;
    if size < body - at || end > data.len() {
        return Err(VideoError::Truncated);
    }
    Ok((kind, &data[body..end], end))
}

/// The first direct child of `data` with `kind`; `None` when there is none or
/// the child list is damaged, as `video.rs`'s `find` behaves.
fn find(data: &[u8], kind: [u8; 4]) -> Option<&[u8]> {
    let mut at = 0;
    while at + 8 <= data.len() {
        let (k, payload, end) = read_box(data, at).ok()?;
        if k == kind {
            return Some(payload);
        }
        at = end;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::parse_mp4_metadata;

    /// A box: big-endian size, fourcc, payload.
    fn mp4_box(kind: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = u32::try_from(payload.len() + 8)
            .unwrap()
            .to_be_bytes()
            .to_vec();
        out.extend_from_slice(&kind);
        out.extend_from_slice(payload);
        out
    }

    fn full(version: u8, body: &[u8]) -> Vec<u8> {
        let mut out = vec![version, 0, 0, 0];
        out.extend_from_slice(body);
        out
    }

    fn entries(rows: &[(u32, u32)]) -> Vec<u8> {
        let mut out = u32::try_from(rows.len()).unwrap().to_be_bytes().to_vec();
        for &(a, b) in rows {
            out.extend_from_slice(&a.to_be_bytes());
            out.extend_from_slice(&b.to_be_bytes());
        }
        out
    }

    /// The tables of one synthetic video track. `edits` are
    /// `(segment_duration, media_time, rate)`.
    struct Track {
        movie_timescale: u32,
        timescale: u32,
        stts: Vec<(u32, u32)>,
        ctts: Option<Vec<(u32, i32)>>,
        edits: Option<Vec<(u32, i32, u32)>>,
        stsz: u32,
    }

    impl Track {
        /// `n` frames of `d` ticks at timescale `ts`, no B-frames, and the
        /// edit list `FFmpeg` writes for such a clip.
        fn plain(n: u32, d: u32, ts: u32) -> Self {
            let millis = u32::try_from(u64::from(n) * u64::from(d) * 1000 / u64::from(ts)).unwrap();
            Track {
                movie_timescale: 1000,
                timescale: ts,
                stts: vec![(n, d)],
                ctts: None,
                edits: Some(vec![(millis, 0, 1 << 16)]),
                stsz: n,
            }
        }

        /// `plain`, reordered as x264 does with two B-frames (I P B B ...)
        /// and the standard edit, which starts at the two-frame delay.
        fn bframes(n: u32, d: u32, ts: u32) -> Self {
            assert_eq!(n % 3, 1, "I then whole P B B groups");
            let mut t = Track::plain(n, d, ts);
            let delay = i32::try_from(2 * d).unwrap();
            let mut ctts = vec![(1, delay)];
            for _ in 0..(n - 1) / 3 {
                // Decode order P(k+3) B(k+1) B(k+2) against dts k, k+1, k+2.
                let d = i32::try_from(d).unwrap();
                ctts.extend([(1, delay + 2 * d), (1, delay - d), (1, delay - d)]);
            }
            t.ctts = Some(ctts);
            t.edits.as_mut().unwrap()[0].1 = delay;
            t
        }

        fn mp4(&self) -> Vec<u8> {
            let media_header = full(
                0,
                &[
                    &[0; 8][..],
                    &self.timescale.to_be_bytes(),
                    &1000u32.to_be_bytes(),
                    &[0; 4],
                ]
                .concat(),
            );
            let hdlr = full(0, &[&[0; 4][..], b"vide", &[0; 13]].concat());
            let mut visual = vec![0; 28];
            visual[24..26].copy_from_slice(&320u16.to_be_bytes());
            visual[26..28].copy_from_slice(&240u16.to_be_bytes());
            let stsd = full(
                0,
                &[&1u32.to_be_bytes()[..], &mp4_box(*b"avc1", &visual)].concat(),
            );
            let mut stbl = [
                mp4_box(*b"stsd", &stsd),
                mp4_box(*b"stts", &full(0, &entries(&self.stts))),
                mp4_box(
                    *b"stsz",
                    &full(0, &[[0; 4], self.stsz.to_be_bytes()].concat()),
                ),
            ]
            .concat();
            if let Some(ctts) = &self.ctts {
                let rows: Vec<(u32, u32)> = ctts.iter().map(|&(c, o)| (c, o as u32)).collect();
                stbl.extend(mp4_box(*b"ctts", &full(1, &entries(&rows))));
            }
            let minf = mp4_box(*b"minf", &mp4_box(*b"stbl", &stbl));
            let mdia = mp4_box(
                *b"mdia",
                &[
                    mp4_box(*b"mdhd", &media_header),
                    mp4_box(*b"hdlr", &hdlr),
                    minf,
                ]
                .concat(),
            );
            let mut trak = Vec::new();
            if let Some(edits) = &self.edits {
                let mut elst = u32::try_from(edits.len()).unwrap().to_be_bytes().to_vec();
                for &(duration, time, rate) in edits {
                    elst.extend(duration.to_be_bytes());
                    elst.extend(time.to_be_bytes());
                    elst.extend(rate.to_be_bytes());
                }
                trak.extend(mp4_box(*b"edts", &mp4_box(*b"elst", &full(0, &elst))));
            }
            trak.extend(mdia);
            let movie_header = full(
                0,
                &[&[0; 8][..], &self.movie_timescale.to_be_bytes(), &[0; 4]].concat(),
            );
            mp4_box(
                *b"moov",
                &[mp4_box(*b"mvhd", &movie_header), mp4_box(*b"trak", &trak)].concat(),
            )
        }

        fn regular(&self) -> Result<RegularTiming, IrregularTiming> {
            parse_track_timing(&self.mp4()).unwrap().regular()
        }
    }

    #[test]
    fn plain_and_compensated_bframe_clips_are_regular() {
        for track in [
            Track::plain(240, 512, 12288),
            Track::bframes(241, 512, 12288),
        ] {
            let mp4 = track.mp4();
            assert_eq!(parse_mp4_metadata(&mp4).unwrap().frame_count, track.stsz);
            let timing = track.regular().unwrap();
            assert_eq!(timing.frame_count, track.stsz);
            assert_eq!(timing.average_rate(), (24, 1));
        }
        // NTSC keeps its reduced fraction; MAX's float is the f64 quotient.
        let ntsc = Track::bframes(301, 1001, 30000).regular().unwrap();
        assert_eq!(ntsc.average_rate(), (30000, 1001));
        assert_eq!(
            ntsc.native_fps().to_bits(),
            (30000.0_f64 / 1001.0).to_bits()
        );
        // No edit list is fine when nothing is delayed.
        let mut bare = Track::plain(10, 512, 12288);
        bare.edits = None;
        assert!(bare.regular().is_ok());
        // An empty elst box is no edit list.
        bare.edits = Some(Vec::new());
        assert!(bare.regular().is_ok());
    }

    #[test]
    fn frame_durations_must_be_constant_and_positive() {
        let mut t = Track::plain(240, 512, 12288);
        t.stts = vec![(100, 512), (0, 7), (140, 512)];
        assert!(t.regular().is_ok(), "a split constant table is constant");
        t.stts = vec![(239, 512), (1, 1024)];
        assert_eq!(
            t.regular(),
            Err(IrregularTiming::VariableFrameDuration {
                first: 512,
                other: 1024
            })
        );
        t.stts = vec![(240, 0)];
        assert_eq!(t.regular(), Err(IrregularTiming::ZeroFrameDuration));
        t.stts = vec![];
        assert_eq!(t.regular(), Err(IrregularTiming::NoTimeToSample));
    }

    #[test]
    fn stts_and_stsz_must_count_the_same_frames() {
        let mut t = Track::plain(240, 512, 12288);
        t.stts = vec![(239, 512)];
        assert_eq!(
            t.regular(),
            Err(IrregularTiming::SampleCountMismatch {
                time_to_sample: 239,
                sample_size: 240
            })
        );
    }

    #[test]
    fn bframes_need_the_edit_that_compensates_their_delay() {
        let mut t = Track::bframes(241, 512, 12288);
        t.edits = None;
        assert_eq!(
            t.regular(),
            Err(IrregularTiming::UncompensatedCompositionOffset { offset: 1024 })
        );
        let mut t = Track::bframes(241, 512, 12288);
        t.edits.as_mut().unwrap()[0].1 = 512;
        assert!(matches!(
            t.regular(),
            Err(IrregularTiming::EditStart { .. })
        ));
        let mut t = Track::plain(10, 512, 12288);
        t.edits.as_mut().unwrap()[0].1 = -1;
        assert!(matches!(
            t.regular(),
            Err(IrregularTiming::EditStart { .. })
        ));
    }

    #[test]
    fn only_one_plain_edit_covering_every_frame_is_accepted() {
        let mut t = Track::plain(240, 512, 12288);
        t.edits = Some(vec![(5000, 0, 1 << 16), (5000, 61440, 1 << 16)]);
        assert_eq!(t.regular(), Err(IrregularTiming::MultipleEdits(2)));

        let mut t = Track::plain(240, 512, 12288);
        t.edits.as_mut().unwrap()[0].2 = 2 << 16;
        assert_eq!(t.regular(), Err(IrregularTiming::EditRate(2 << 16)));

        // The last frame starts at 239 * 512 ticks = 9958.33 ms.
        let mut t = Track::plain(240, 512, 12288);
        t.edits.as_mut().unwrap()[0].0 = 9959;
        assert!(t.regular().is_ok());
        t.edits.as_mut().unwrap()[0].0 = 9958;
        assert_eq!(t.regular(), Err(IrregularTiming::EditEndsEarly));

        let mut t = Track::plain(240, 512, 12288);
        t.movie_timescale = 0;
        assert_eq!(t.regular(), Err(IrregularTiming::UnsupportedTiming));
    }

    #[test]
    fn composition_times_must_reorder_the_frame_grid() {
        let base = Track::bframes(241, 512, 12288);
        let ctts = base.ctts.clone().unwrap();

        // Off the grid by a tick.
        let mut t = Track::bframes(241, 512, 12288);
        t.ctts.as_mut().unwrap()[1].1 += 1;
        assert_eq!(t.regular(), Err(IrregularTiming::IrregularCompositionTimes));

        // A frame presented before the edit's start.
        let mut t = Track::bframes(241, 512, 12288);
        t.ctts.as_mut().unwrap()[2].1 -= 2048;
        assert_eq!(t.regular(), Err(IrregularTiming::IrregularCompositionTimes));

        // A frame presented past the last slot.
        let mut t = Track::bframes(241, 512, 12288);
        let last = t.ctts.as_ref().unwrap().len() - 3;
        t.ctts.as_mut().unwrap()[last].1 += 512;
        assert_eq!(t.regular(), Err(IrregularTiming::IrregularCompositionTimes));

        // ctts must cover exactly the frames.
        let mut t = Track::bframes(241, 512, 12288);
        t.ctts = Some(ctts[..ctts.len() - 1].to_vec());
        assert_eq!(
            t.regular(),
            Err(IrregularTiming::CompositionTableMismatch {
                composition: 240,
                frames: 241
            })
        );
    }

    #[test]
    fn timing_libavformat_does_not_report_exactly_is_refused() {
        for (ts, d, n) in [
            (0, 512, 10),
            (0x8000_0000, 512, 10),
            (12288, 0x8000_0001, 10),
        ] {
            let mut t = Track::plain(n, 512, 12288);
            t.timescale = ts;
            t.stts = vec![(n, d)];
            t.edits = None;
            assert_eq!(
                t.regular(),
                Err(IrregularTiming::UnsupportedTiming),
                "{ts} {d}"
            );
        }
    }

    #[test]
    fn a_table_whose_count_overruns_its_box_is_truncated() {
        let mut mp4 = Track::plain(240, 512, 12288).mp4();
        let at = mp4.windows(4).position(|w| w == b"stts").unwrap() + 8;
        mp4[at..at + 4].copy_from_slice(&2u32.to_be_bytes());
        assert!(matches!(
            parse_track_timing(&mp4),
            Err(VideoError::Truncated)
        ));
        assert!(matches!(
            parse_track_timing(b"not an mp4"),
            Err(VideoError::NotMp4)
        ));
    }

    /// The crate's own `PyAV`-made fixture: B-frames with the standard edit.
    #[test]
    fn the_crate_fixture_is_a_regular_bframe_clip() {
        let mp4 = include_bytes!("../testdata/tiny_16f_8fps_64x64.mp4");
        let timing = parse_track_timing(mp4).unwrap();
        assert_eq!(timing.edits().count(), 1);
        let regular = timing.regular().unwrap();
        assert_eq!((regular.frame_count, regular.average_rate()), (16, (8, 1)));
    }

    /// A track built straight from table bytes, for shapes the box builder
    /// above cannot write: version-1 edits and sync sample tables.
    fn timing<'a>(
        movie_timescale: u32,
        stts: &'a [u8],
        edits: Option<(u8, &'a [u8])>,
        sync_table: Option<&'a [u8]>,
    ) -> TrackTiming<'a> {
        TrackTiming {
            movie_timescale,
            media_timescale: 1000,
            sample_count: 4,
            edits,
            time_to_sample: Some(stts),
            composition_offsets: None,
            sync_samples: sync_table,
            sync_sample_groups: false,
            partial_sync_samples: false,
        }
    }

    /// Four frames of 10, 10, 30 and 10 ticks: a variable frame rate.
    const VFR_STTS: [u8; 24] = [
        0, 0, 0, 2, 0, 0, 0, 10, 0, 0, 0, 1, 0, 0, 0, 30, 0, 0, 0, 1, 0, 0, 0, 10,
    ];

    /// A version-1 edit list: an empty edit of `empty` movie ticks, then one
    /// at media time 0 lasting `length`.
    fn v1_edits(empty: u64, length: u64) -> Vec<u8> {
        let mut out = Vec::new();
        for (duration, media_time) in [(empty, -1i64), (length, 0)] {
            out.extend_from_slice(&duration.to_be_bytes());
            out.extend_from_slice(&media_time.to_be_bytes());
            out.extend_from_slice(&(1u32 << 16).to_be_bytes());
        }
        out
    }

    /// Absurd edit lengths are refused, never overflowed: an empty edit of
    /// 2^63 - 1 movie ticks (equal timescales, so the same in media ticks)
    /// and one of `u64::MAX`.
    #[test]
    fn absurd_edit_lengths_are_refused_not_overflowed() {
        for empty in [0x7FFF_FFFF_FFFF_FFFF, u64::MAX, 1 << 53] {
            let edits = v1_edits(empty, 100);
            let t = timing(1000, &VFR_STTS, Some((1, &edits)), None);
            assert_eq!(
                t.presentation().map(|_| ()),
                Err(IrregularTiming::UnsupportedTiming),
                "{empty:#x}"
            );
        }
        let edits = v1_edits(5, u64::MAX);
        let t = timing(1000, &VFR_STTS, Some((1, &edits)), None);
        assert_eq!(
            t.presentation().map(|_| ()),
            Err(IrregularTiming::UnsupportedTiming)
        );
        // A sane empty edit shifts every frame by its length.
        let edits = v1_edits(5, 100);
        let t = timing(1000, &VFR_STTS, Some((1, &edits)), None);
        assert_eq!(t.presentation().unwrap().pts, [5, 15, 25, 55]);
    }

    /// A chunk's backward seek lands on the last keyframe at or before its
    /// first target, and the chunk never sees the frames before it.
    #[test]
    fn a_chunk_seek_hides_the_frames_before_its_keyframe() {
        // Frames at 0, 10, 26 and 28 ms lasting 10, 16, 2 and 12: 40 ms for
        // 4 frames, 100 fps, so index 3 targets 30 ms and half an interval
        // is 5 ms. Keyframes are frames 0 and 3 (`stss` 1 and 4).
        let stts = [
            0, 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 1, 0, 0, 0, 16, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1,
            0, 0, 0, 12,
        ];
        let sync_table = [0, 0, 0, 1, 0, 0, 0, 4];
        let presented = timing(1000, &stts, None, Some(&sync_table))
            .presentation()
            .unwrap();
        assert_eq!(presented.pts, [0, 10, 26, 28]);
        assert_eq!(presented.average_rate, (100, 1));
        // Index 3 starts a chunk of its own: the seek to 30 ms lands on
        // keyframe 3, so frame 2 (at 26 ms, within 5 ms of the target) is
        // never decoded and frame 3 is taken.
        assert_eq!(presented.select(&[0, 3], None), Ok(vec![0, 3]));
        // Eighteen targets make chunks of two; in the last, [0, 3], nothing
        // seeks, so the walk from frame 0 takes frame 2 for index 3.
        let mut indices = vec![0; 16];
        indices.extend([0, 3]);
        assert_eq!(presented.select(&indices, None).unwrap()[17], 2);
    }

    /// A keyframe with later-decoded frames presented before it is an open
    /// GOP. It lays out, and selection needs to know which leading frames a
    /// decoder drops after a seek: without that it is refused, and with it a
    /// chunk that seeks to the keyframe skips the dropped ones.
    #[test]
    fn open_gops_select_without_their_rasl_frames() {
        // Decode order I, K, L1, L2 at 0, 10, 20 and 30 ms; K is a keyframe
        // presented at 40 ms after its leading frames L1 (20 ms) and L2
        // (30 ms). 100 fps, so index 3 targets 30 ms, half an interval 5 ms.
        let stts = [0, 0, 0, 4, 0, 0, 0, 10];
        let ctts = [
            0, 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 1, 0, 0, 0, 30, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1,
            0, 0, 0, 0,
        ];
        let sync_table = [0, 0, 0, 1, 0, 0, 0, 2];
        let t = TrackTiming {
            composition_offsets: Some(&ctts),
            ..timing(1000, &stts, None, Some(&sync_table))
        };
        let presented = t.presentation().unwrap();
        assert_eq!(presented.pts, [10, 20, 30, 40]);
        assert_eq!(
            presented.select(&[0, 3], None),
            Err(IrregularTiming::OpenGop)
        );
        // Index 3's chunk seeks to K (dts 10 <= 30 ms). As RADL frames L1
        // and L2 decode and L2, at 30 ms, is taken; as RASL they are dropped
        // and K is.
        let all_decoded = [false; 4];
        let leading_dropped = [false, false, true, true];
        assert_eq!(
            presented.select(&[0, 3], Some(&all_decoded)),
            Ok(vec![0, 2])
        );
        assert_eq!(
            presented.select(&[0, 3], Some(&leading_dropped)),
            Ok(vec![0, 3])
        );
        assert_eq!(
            presented.select(&[0, 3], Some(&leading_dropped[..3])),
            Err(IrregularTiming::UnsupportedTiming)
        );
    }

    /// Sync tables libavformat reads differently are refused: one starting
    /// at 0 (read 0-based), one out of order, and a partial one (`stps`).
    #[test]
    fn unusual_sync_tables_are_refused() {
        for table in [[0u8, 0, 0, 0, 0, 0, 0, 2], [0, 0, 0, 3, 0, 0, 0, 1]] {
            let t = timing(1000, &VFR_STTS, None, Some(&table));
            assert_eq!(
                t.presentation().map(|_| ()),
                Err(IrregularTiming::SyncTable),
                "{table:?}"
            );
        }
        let partial = TrackTiming {
            partial_sync_samples: true,
            ..timing(1000, &VFR_STTS, None, None)
        };
        assert_eq!(
            partial.presentation().map(|_| ()),
            Err(IrregularTiming::SyncTable)
        );
    }
}
