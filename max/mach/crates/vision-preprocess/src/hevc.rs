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
//! H.265/HEVC decode of MP4 clips (`hvc1` and `hev1` sample entries) through
//! `FFmpeg`'s libavcodec, the decoder MAX's `PyAV` runs, to the RGB frames
//! `PyAV`'s `to_ndarray(format="rgb24")` returns.
//!
//! The container side is the H.264 path's: `re_mp4` demuxes, the `hvcC`
//! record goes to the decoder as extradata (libavcodec reads its parameter
//! sets and NAL length size, and `hev1` streams carry theirs in band too),
//! samples go in as length-prefixed packets, and [`plan_decode_runs`] decides
//! which samples each fresh decoder sees. HEVC decode is bit-exact per spec,
//! so the planes match `PyAV`'s whatever the `FFmpeg` version.
//!
//! Colour comes from the decoded frame. `FFmpeg` 8.0's HEVC decoder sets the
//! range and matrix from the active SPS alone (`export_stream_params` in
//! `libavcodec/hevc/hevcdec.c`: limited range and an unspecified matrix
//! without a VUI), overwriting what the MP4 `colr` box put in the codec
//! context, so the frame's tags are what `PyAV` converts with. The
//! conversion then follows the frame's format, as swscale does:
//!
//! - 8-bit 4:2:0 (`yuv420p`, `yuvj420p`): [`YuvToRgb`], the port of
//!   swscale's unscaled x86 converter the H.264 path already matches `PyAV`
//!   with bit for bit.
//! - Anything else (Main 10, 4:2:2, 4:4:4, monochrome): libswscale itself,
//!   called as `PyAV` 17 calls it (`sws_scale_frame`, bilinear). Matches
//!   `PyAV` byte for byte on the checked-in Main 10 clip with libswscale 9
//!   and 10 on x86-64 and arm64; libswscale before 9 (`FFmpeg` before 8.0)
//!   takes a different path and is refused for these formats.

use std::{
    ffi::{CStr, c_int},
    marker::PhantomData,
    ptr,
};

use ffmpeg_sys_next as ff;
use re_mp4::{Mp4, StsdBoxContent};

use crate::{
    MAX_IMAGE_PIXELS, PreprocessError,
    video::{plan_decode_runs, read_mp4, video_track},
    yuv_rgb::YuvToRgb,
};

/// swscale's `SWS_BILINEAR`, `PyAV`'s default interpolation. Spelled as its
/// value because `FFmpeg` 8 turned the flag macros into an enum.
const SWS_BILINEAR: i32 = 2;

/// libavcodec threads per clip decode. Frame threading holds a picture per
/// thread on top of the HEVC reference buffer, so the count bounds a large
/// clip's memory as well as its CPU; the frames are the same at any count.
const DECODE_THREADS: c_int = 4;

/// A decoded frame converted to interleaved RGB8.
pub(crate) struct RgbFrame {
    /// `width * height * 3` bytes, row-major.
    pub(crate) pixels: Vec<u8>,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

/// A demuxed MP4 whose video track is HEVC.
pub(crate) struct HevcDemux<'a> {
    bytes: &'a [u8],
    mp4: Mp4,
    /// The raw `hvcC` record, from `configurationVersion` on.
    hvcc: Vec<u8>,
    /// An `hev1` sample entry: parameter sets may also arrive, and be
    /// redefined, in band.
    in_band_parameter_sets: bool,
}

impl<'a> HevcDemux<'a> {
    /// Demuxes `bytes` and reads its `hvcC`.
    ///
    /// # Errors
    ///
    /// [`PreprocessError::Decode`] for a container `re_mp4` cannot read or one
    /// without a video track, and [`PreprocessError::UnsupportedVideoCodec`]
    /// for a video track that is not `hvc1` or `hev1`.
    pub(crate) fn open(bytes: &'a [u8]) -> Result<Self, PreprocessError> {
        let mp4 = read_mp4(bytes)?;
        let contents = &video_track(&mp4)?.trak(&mp4).mdia.minf.stbl.stsd.contents;
        let in_band_parameter_sets = matches!(contents, StsdBoxContent::Hev1(_));
        let hvcc = match contents {
            StsdBoxContent::Hvc1(entry) | StsdBoxContent::Hev1(entry) => entry.hvcc.raw.clone(),
            other => {
                return Err(PreprocessError::UnsupportedVideoCodec(format!(
                    "video codec is not H.265/hvc1 or hev1: {other:?}"
                )));
            }
        };
        Ok(Self {
            bytes,
            mp4,
            hvcc,
            in_band_parameter_sets,
        })
    }

    /// Decodes the sampled display positions `indices` (ascending) and hands
    /// `sink` each one's RGB frame, once per entry of `indices`, in order.
    ///
    /// The same contract as the H.264 path's `decode_sampled`: the demuxed
    /// sample count must equal `declared_count`, and every decoder run must
    /// emit one frame per sample it covers.
    ///
    /// # Errors
    ///
    /// [`PreprocessError::Decode`] for a bitstream libavcodec refuses or a
    /// run that emits the wrong number of frames,
    /// [`PreprocessError::TooLarge`] for a frame over [`MAX_IMAGE_PIXELS`],
    /// [`PreprocessError::UnsupportedVideoCodec`] for a frame `PyAV` could
    /// not convert to RGB either, [`PreprocessError::Backend`] for a decoder
    /// or scaler that could not be opened, and whatever `sink` returns.
    pub(crate) fn decode_sampled(
        &self,
        declared_count: usize,
        indices: &[usize],
        mut sink: impl FnMut(&RgbFrame) -> Result<(), PreprocessError>,
    ) -> Result<(), PreprocessError> {
        let track = video_track(&self.mp4)?;
        // One decoder and one scaler serve every run of an `hvc1` clip: a
        // flush leaves the decoder as a fresh one would be, since its
        // parameter sets are the hvcC's. An `hev1` stream can redefine a
        // parameter set in band, which a flush keeps, so each of its runs
        // opens a fresh decoder, as each of MAX's chunks does.
        let mut decoder = Decoder::open(&self.hvcc)?;
        let mut scaler = Scaler::default();
        for (n, run) in plan_decode_runs(&track.samples, declared_count, indices)?
            .into_iter()
            .enumerate()
        {
            if self.in_band_parameter_sets && n > 0 {
                decoder = Decoder::open(&self.hvcc)?;
            } else {
                decoder.flush();
            }
            let mut want = run.targets.iter().copied().peekable();
            let emitted =
                self.decode_run(&mut decoder, track, run.start, run.end, |i, frame| {
                    if want.peek() != Some(&(run.start + i)) {
                        return Ok(());
                    }
                    // Converted once however many times it was sampled.
                    let rgb = frame.to_rgb(&mut scaler)?;
                    while want.peek() == Some(&(run.start + i)) {
                        sink(&rgb)?;
                        want.next();
                    }
                    Ok(())
                })?;
            run.check(emitted, want.peek().copied())?;
        }
        Ok(())
    }

    /// Decodes samples `start..=end` with a flushed `decoder`, handing each
    /// emitted frame, in display order with its 0-based emission index, to
    /// `keep`, and returns how many frames were emitted.
    fn decode_run(
        &self,
        decoder: &mut Decoder,
        track: &re_mp4::Track,
        start: usize,
        end: usize,
        mut keep: impl FnMut(usize, &Frame<'_>) -> Result<(), PreprocessError>,
    ) -> Result<usize, PreprocessError> {
        let mut emitted = 0usize;
        let mut drain = |decoder: &mut Decoder| -> Result<(), PreprocessError> {
            while let Some(frame) = decoder.receive()? {
                frame.check_dims()?;
                keep(emitted, &frame)?;
                emitted += 1;
            }
            Ok(())
        };
        for (offset, sample) in track.samples[start..=end].iter().enumerate() {
            let data = self.bytes.get(sample.byte_range()).ok_or_else(|| {
                PreprocessError::Decode("mp4 sample byte range out of bounds".to_owned())
            })?;
            decoder
                .send(Some(data))
                .map_err(|e| e.context(&format!("decoding hevc sample {}", start + offset)))?;
            drain(decoder)?;
        }
        decoder
            .send(None)
            .map_err(|e| e.context("draining buffered hevc frames"))?;
        drain(decoder)?;
        Ok(emitted)
    }
}

/// An open libavcodec HEVC decoder and its packet and frame buffers.
struct Decoder {
    ctx: *mut ff::AVCodecContext,
    packet: *mut ff::AVPacket,
    frame: *mut ff::AVFrame,
}

impl Decoder {
    /// Opens a decoder configured from the `hvcC` record, frame- and
    /// slice-threaded as `PyAV` runs it for MAX (`thread_type = "AUTO"`) but
    /// on [`DECODE_THREADS`] threads, which changes how fast frames
    /// come out but not which frames or their pixels.
    fn open(hvcc: &[u8]) -> Result<Self, PreprocessError> {
        // libavcodec logs bitstream errors to stderr; the request's error
        // already carries them, and a client's damaged clip should not
        // write to the engine's log. `PyAV` silences them the same way.
        static QUIET: std::sync::Once = std::sync::Once::new();
        // SAFETY: sets libavutil's global log level.
        QUIET.call_once(|| unsafe { ff::av_log_set_level(ff::AV_LOG_QUIET) });
        let fail =
            |what: &str| PreprocessError::Backend(format!("opening the hevc decoder: {what}"));
        let extradata_size = c_int::try_from(hvcc.len()).map_err(|_| {
            PreprocessError::Decode("opening the hevc decoder: hvcC is too large".to_owned())
        })?;
        // SAFETY: plain libavcodec allocation calls. Every pointer is checked
        // before use, and `Drop` frees whatever was allocated, including on
        // the early returns below (the struct is built before any of them).
        unsafe {
            let codec = ff::avcodec_find_decoder(ff::AVCodecID::AV_CODEC_ID_HEVC);
            if codec.is_null() {
                return Err(fail("libavcodec has no HEVC decoder"));
            }
            let decoder = Self {
                ctx: ff::avcodec_alloc_context3(codec),
                packet: ff::av_packet_alloc(),
                frame: ff::av_frame_alloc(),
            };
            if decoder.ctx.is_null() || decoder.packet.is_null() || decoder.frame.is_null() {
                return Err(fail("out of memory"));
            }
            let padded = hvcc.len() + ff::AV_INPUT_BUFFER_PADDING_SIZE as usize;
            // The context owns this buffer and `avcodec_free_context` frees
            // it; libavcodec requires the zeroed padding.
            let extradata = ff::av_mallocz(padded).cast::<u8>();
            if extradata.is_null() {
                return Err(fail("out of memory"));
            }
            ptr::copy_nonoverlapping(hvcc.as_ptr(), extradata, hvcc.len());
            (*decoder.ctx).extradata = extradata;
            (*decoder.ctx).extradata_size = extradata_size;
            (*decoder.ctx).thread_count = DECODE_THREADS;
            (*decoder.ctx).thread_type = ff::FF_THREAD_FRAME | ff::FF_THREAD_SLICE;
            // Refuses bitstream dimensions over the cap before allocating
            // for them; `Frame::check_dims` re-checks what comes out.
            (*decoder.ctx).max_pixels = MAX_IMAGE_PIXELS.cast_signed();
            let ret = ff::avcodec_open2(decoder.ctx, codec, ptr::null_mut());
            // The decoder parses the clip's hvcC as it opens: a record it
            // refuses is the clip's fault, any other failure the server's.
            if ret == ff::AVERROR_INVALIDDATA {
                return Err(PreprocessError::Decode(format!(
                    "opening the hevc decoder: {}",
                    av_error(ret)
                )));
            }
            if ret < 0 {
                return Err(fail(&av_error(ret)));
            }
            Ok(decoder)
        }
    }

    /// Drops every buffered frame and the end-of-stream state, so the next
    /// sample starts a new run.
    fn flush(&mut self) {
        // SAFETY: `ctx` is an open decoder for the decoder's life.
        unsafe { ff::avcodec_flush_buffers(self.ctx) };
    }

    /// Sends one sample, or the end-of-stream flush for `None`.
    fn send(&mut self, data: Option<&[u8]>) -> Result<(), CodecError> {
        // SAFETY: `ctx` and `packet` are valid for the decoder's life.
        // `av_new_packet` allocates `len` bytes plus zeroed padding, which
        // the copy fills, and the packet is unreffed before reuse.
        let ret = unsafe {
            match data {
                Some(data) => {
                    if data.is_empty() {
                        return Err(CodecError::Data("a 0-byte sample".to_owned()));
                    }
                    let len = c_int::try_from(data.len()).map_err(|_| {
                        CodecError::Data(format!("a {}-byte sample is too large", data.len()))
                    })?;
                    ff::av_packet_unref(self.packet);
                    let ret = ff::av_new_packet(self.packet, len);
                    if ret < 0 {
                        return Err(CodecError::Server(av_error(ret)));
                    }
                    ptr::copy_nonoverlapping(data.as_ptr(), (*self.packet).data, data.len());
                    ff::avcodec_send_packet(self.ctx, self.packet)
                }
                None => ff::avcodec_send_packet(self.ctx, ptr::null()),
            }
        };
        // Every frame is drained after each send, so the decoder never
        // reports EAGAIN here; a second flush reports EOF, which is benign.
        if ret < 0 && ret != ff::AVERROR_EOF {
            return Err(CodecError::of(ret));
        }
        Ok(())
    }

    /// The next decoded frame, or `None` when the decoder needs more input
    /// or has drained.
    fn receive(&mut self) -> Result<Option<Frame<'_>>, PreprocessError> {
        // SAFETY: `ctx` and `frame` are valid; `avcodec_receive_frame`
        // unrefs the frame before writing into it.
        let ret = unsafe { ff::avcodec_receive_frame(self.ctx, self.frame) };
        if ret == ff::AVERROR(ff::EAGAIN) || ret == ff::AVERROR_EOF {
            return Ok(None);
        }
        if ret < 0 {
            return Err(CodecError::of(ret).context("decoding hevc"));
        }
        Ok(Some(Frame {
            raw: self.frame,
            _decoder: PhantomData,
        }))
    }
}

/// Why the decoder refused a packet or a frame: the sample's bytes, or this
/// server's decoder state or memory.
#[derive(Debug)]
enum CodecError {
    Data(String),
    Server(String),
}

impl CodecError {
    /// libavcodec's `ret`: out of memory is the server's fault, anything else
    /// the packet's, `EINVAL` included, which a client's SPS or empty sample
    /// can cause.
    fn of(ret: c_int) -> Self {
        if ret == ff::AVERROR(ff::ENOMEM) {
            Self::Server(av_error(ret))
        } else {
            Self::Data(av_error(ret))
        }
    }

    fn context(self, what: &str) -> PreprocessError {
        match self {
            Self::Data(e) => PreprocessError::Decode(format!("{what}: {e}")),
            Self::Server(e) => PreprocessError::Backend(format!("{what}: {e}")),
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: each free function accepts a null pointer and nulls the
        // pointer it frees.
        unsafe {
            ff::av_frame_free(&raw mut self.frame);
            ff::av_packet_free(&raw mut self.packet);
            ff::avcodec_free_context(&raw mut self.ctx);
        }
    }
}

/// A decoded frame, valid until the decoder's next call.
struct Frame<'d> {
    raw: *const ff::AVFrame,
    _decoder: PhantomData<&'d mut Decoder>,
}

impl Frame<'_> {
    fn dims(&self) -> (usize, usize) {
        // SAFETY: `raw` is a frame the decoder just returned.
        let (width, height) = unsafe { ((*self.raw).width, (*self.raw).height) };
        (
            usize::try_from(width).unwrap_or(0),
            usize::try_from(height).unwrap_or(0),
        )
    }

    /// Rejects a frame whose decoded size passes [`MAX_IMAGE_PIXELS`], as
    /// the H.264 path does: the pre-decode cap ran on the container's
    /// declared size, which the bitstream need not match.
    fn check_dims(&self) -> Result<(), PreprocessError> {
        let (width, height) = self.dims();
        let pixels = width as u64 * height as u64;
        if pixels > MAX_IMAGE_PIXELS {
            return Err(PreprocessError::TooLarge(format!(
                "decoded frame is {width}x{height} ({pixels} pixels), over the \
                 {MAX_IMAGE_PIXELS}-pixel limit",
            )));
        }
        Ok(())
    }

    /// The frame's tags: `(format, AVColorSpace, full range)`. Read as plain
    /// integers so a value outside the bindings' enums is never materialized
    /// as one.
    fn tags(&self) -> (c_int, c_int, bool) {
        const AVCOL_RANGE_JPEG: c_int = 2;
        // SAFETY: `raw` is valid; both enums are C ints in the frame.
        unsafe {
            let colorspace = ptr::addr_of!((*self.raw).colorspace).cast::<c_int>().read();
            let range = ptr::addr_of!((*self.raw).color_range)
                .cast::<c_int>()
                .read();
            let format = (*self.raw).format;
            (
                format,
                colorspace,
                range == AVCOL_RANGE_JPEG
                    || format == ff::AVPixelFormat::AV_PIX_FMT_YUVJ420P as c_int,
            )
        }
    }

    /// `PyAV`'s `to_ndarray(format="rgb24")` of this frame, converting
    /// through `scaler` when swscale's generic path is needed.
    fn to_rgb(&self, scaler: &mut Scaler) -> Result<RgbFrame, PreprocessError> {
        let (width, height) = self.dims();
        let (format, colorspace, full_range) = self.tags();
        let pixels = if format == ff::AVPixelFormat::AV_PIX_FMT_YUV420P as c_int
            || format == ff::AVPixelFormat::AV_PIX_FMT_YUVJ420P as c_int
        {
            let matrix = u16::try_from(colorspace).map_err(|_| {
                PreprocessError::UnsupportedVideoCodec(format!(
                    "colour matrix {colorspace} has no YUV to RGB conversion"
                ))
            })?;
            let convert = YuvToRgb::new(matrix, full_range)?;
            // SAFETY: a decoded 4:2:0 frame has three planes of `linesize`
            // bytes per row, `height` luma rows and `ceil(height / 2)` chroma
            // rows; libavcodec never hands out negative strides.
            let (planes, strides) = unsafe {
                let raw = &*self.raw;
                let stride = |i: usize| usize::try_from(raw.linesize[i]).unwrap_or(0);
                let plane = |i: usize, rows: usize| {
                    std::slice::from_raw_parts(raw.data[i].cast_const(), stride(i) * rows)
                };
                let chroma_rows = height.div_ceil(2);
                (
                    (
                        plane(0, height),
                        plane(1, chroma_rows),
                        plane(2, chroma_rows),
                    ),
                    (stride(0), stride(1), stride(2)),
                )
            };
            convert.convert(planes, strides, (width, height))
        } else {
            self.swscale_rgb(format, scaler)?
        };
        Ok(RgbFrame {
            pixels,
            width,
            height,
        })
    }

    /// Converts through libswscale as `PyAV` 17's `reformat` does for every
    /// format without the special-cased 8-bit converter: an
    /// `sws_alloc_context` with bilinear flags, then `sws_scale_frame` from
    /// the decoded frame, whose own matrix and range tags drive the
    /// conversion, into an RGB24 frame of the same size. The context is the
    /// clip's (`sws_scale_frame` re-plans when frame properties change) and
    /// single-threaded; neither changes the output.
    ///
    /// libswscale before 9 (`FFmpeg` before 8.0) converts through a
    /// different code path (the legacy scaler, which ignores frame tags) and
    /// moves values by several levels against `PyAV`, so it is refused rather
    /// than served.
    fn swscale_rgb(&self, format: c_int, scaler: &mut Scaler) -> Result<Vec<u8>, PreprocessError> {
        let (width, height) = self.dims();
        let unsupported = |why: &str| {
            PreprocessError::UnsupportedVideoCodec(format!(
                "decoded pixel format {}: {why}",
                pixel_format_name(format)
            ))
        };
        let major = swscale_major();
        if major < MIN_SWSCALE_MAJOR {
            return Err(unsupported(&format!(
                "converting it like MAX needs libswscale {MIN_SWSCALE_MAJOR} (FFmpeg 8.0) or \
                 newer, and this engine links libswscale {major}"
            )));
        }
        let (w, h) = (
            c_int::try_from(width).map_err(|_| unsupported("too wide"))?,
            c_int::try_from(height).map_err(|_| unsupported("too tall"))?,
        );
        let mut out = Vec::with_capacity(width * height * 3);
        // SAFETY: the context and destination frame are allocated and checked
        // here and freed by their guards on every path. `sws_scale_frame`
        // reads the decoded frame and writes the destination, whose buffer
        // `av_frame_get_buffer` sized for `h` rows of `linesize` bytes, each
        // at least `w * 3`.
        unsafe {
            let ctx = scaler.context()?;
            let dst = FrameGuard(ff::av_frame_alloc());
            if dst.0.is_null() {
                return Err(PreprocessError::Backend(
                    "swscale: out of memory".to_owned(),
                ));
            }
            (*dst.0).format = ff::AVPixelFormat::AV_PIX_FMT_RGB24 as c_int;
            (*dst.0).width = w;
            (*dst.0).height = h;
            let ret = ff::av_frame_get_buffer(dst.0, 0);
            if ret < 0 {
                return Err(PreprocessError::Backend(format!(
                    "swscale: allocating the RGB frame: {}",
                    av_error(ret)
                )));
            }
            let ret = ff::sws_scale_frame(ctx, dst.0, self.raw);
            if ret < 0 {
                return Err(unsupported(&av_error(ret)));
            }
            let stride = usize::try_from((*dst.0).linesize[0]).unwrap_or(0);
            let plane = std::slice::from_raw_parts((*dst.0).data[0].cast_const(), stride * height);
            for row in plane.chunks_exact(stride) {
                out.extend_from_slice(&row[..width * 3]);
            }
        }
        Ok(out)
    }
}

/// A clip's swscale context, allocated on first use and configured as
/// `PyAV` configures it.
#[derive(Default)]
struct Scaler(Option<SwsGuard>);

impl Scaler {
    /// The context, allocating it on first use.
    fn context(&mut self) -> Result<*mut ff::SwsContext, PreprocessError> {
        if let Some(ctx) = &self.0 {
            return Ok(ctx.0);
        }
        // SAFETY: a plain allocation, checked before use and freed by the
        // guard; the options exist on every libswscale this runs on.
        unsafe {
            let ctx = SwsGuard(ff::sws_alloc_context());
            if ctx.0.is_null() {
                return Err(PreprocessError::Backend(
                    "swscale: out of memory".to_owned(),
                ));
            }
            for (name, value) in [(c"sws_flags", SWS_BILINEAR), (c"threads", 1)] {
                let ret = ff::av_opt_set_int(ctx.0.cast(), name.as_ptr(), value.into(), 0);
                if ret < 0 {
                    return Err(PreprocessError::Backend(format!(
                        "swscale: setting {}: {}",
                        name.to_string_lossy(),
                        av_error(ret)
                    )));
                }
            }
            let raw = ctx.0;
            self.0 = Some(ctx);
            Ok(raw)
        }
    }
}

/// Frees an `SwsContext` on drop.
struct SwsGuard(*mut ff::SwsContext);

impl Drop for SwsGuard {
    fn drop(&mut self) {
        // SAFETY: `sws_freeContext` accepts null. (Not `sws_free_context`,
        // which FFmpeg before 7.1 lacks.)
        unsafe { ff::sws_freeContext(self.0) };
    }
}

/// Frees an `AVFrame` on drop.
struct FrameGuard(*mut ff::AVFrame);

impl Drop for FrameGuard {
    fn drop(&mut self) {
        // SAFETY: `av_frame_free` accepts null and nulls the pointer.
        unsafe { ff::av_frame_free(&raw mut self.0) };
    }
}

/// The oldest libswscale whose `sws_scale_frame` converts as `PyAV` 17's
/// bundled `FFmpeg` 8.0 does.
pub(crate) const MIN_SWSCALE_MAJOR: u32 = 9;

/// The linked libswscale's major version.
pub(crate) fn swscale_major() -> u32 {
    // SAFETY: a plain version query.
    unsafe { ff::swscale_version() >> 16 }
}

/// `FFmpeg`'s name for a pixel format, for messages.
fn pixel_format_name(format: c_int) -> String {
    if !(0..ff::AVPixelFormat::AV_PIX_FMT_NB as c_int).contains(&format) {
        return format!("#{format}");
    }
    // SAFETY: `format` is in the enum's range, so it names a variant; the
    // returned name is a static C string or null.
    let name =
        unsafe { ff::av_get_pix_fmt_name(std::mem::transmute::<c_int, ff::AVPixelFormat>(format)) };
    if name.is_null() {
        return format!("#{format}");
    }
    // SAFETY: non-null names are NUL-terminated statics.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

/// libavutil's description of an error code.
fn av_error(code: c_int) -> String {
    let mut buf = [0 as std::ffi::c_char; 128];
    // SAFETY: `av_strerror` writes at most `buf.len()` bytes, NUL included.
    let ret = unsafe { ff::av_strerror(code, buf.as_mut_ptr(), buf.len()) };
    if ret < 0 {
        return format!("error {code}");
    }
    // SAFETY: on success the buffer holds a NUL-terminated string.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests;
