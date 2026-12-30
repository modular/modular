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
//! libavcodec AAC encode and libavformat MP4 mux into a `Vec<u8>`.

use std::{
    ffi::{CStr, c_int, c_void},
    ptr,
};

use ffmpeg_sys_next as ff;

use crate::{MuxError, MuxParams, h264::EncodedVideo};

const AAC_FRAME_SAMPLES: usize = 1024;
const IO_BUFFER: usize = 64 * 1024;

fn check(op: &'static str, code: c_int) -> Result<c_int, MuxError> {
    if code >= 0 {
        return Ok(code);
    }
    let mut buf = [0u8; 128];
    // SAFETY: `buf` is writable for its stated length.
    unsafe { ff::av_strerror(code, buf.as_mut_ptr().cast(), buf.len()) };
    let text = CStr::from_bytes_until_nul(&buf).map_or_else(
        |_| String::new(),
        |text| text.to_string_lossy().into_owned(),
    );
    tracing::debug!(op, code, %text, "ffmpeg call failed");
    Err(MuxError::Ffmpeg { op, code, text })
}

fn null_err(op: &'static str) -> MuxError {
    tracing::debug!(op, "ffmpeg call returned NULL");
    MuxError::Ffmpeg {
        op,
        code: 0,
        text: "allocation or lookup returned NULL".to_owned(),
    }
}

/// Growable in-memory output the `AVIOContext` callbacks write into.
struct Sink {
    buf: Vec<u8>,
    pos: usize,
}

unsafe extern "C" fn write_cb(opaque: *mut c_void, data: *const u8, len: c_int) -> c_int {
    // SAFETY: `opaque` is the `Sink` registered in `Muxer::new`, alive for the
    // context's lifetime, and libavformat passes `len` readable bytes.
    let (sink, src) = unsafe {
        (
            &mut *opaque.cast::<Sink>(),
            std::slice::from_raw_parts(data, usize::try_from(len).unwrap_or(0)),
        )
    };
    let end = sink.pos + src.len();
    if sink.buf.len() < end {
        sink.buf.resize(end, 0);
    }
    sink.buf[sink.pos..end].copy_from_slice(src);
    sink.pos = end;
    len
}

unsafe extern "C" fn seek_cb(opaque: *mut c_void, offset: i64, whence: c_int) -> i64 {
    // SAFETY: as in `write_cb`.
    let sink = unsafe { &mut *opaque.cast::<Sink>() };
    let whence = whence & !c_int::try_from(ff::AVSEEK_FORCE).expect("FFmpeg flag fits c_int");
    let base = match whence {
        w if w == c_int::try_from(ff::AVSEEK_SIZE).expect("FFmpeg flag fits c_int") => {
            return i64::try_from(sink.buf.len()).unwrap_or(-1);
        }
        0 => Some(0_i64),
        1 => i64::try_from(sink.pos).ok(),
        2 => i64::try_from(sink.buf.len()).ok(),
        _ => return -1,
    };
    match base.and_then(|base| base.checked_add(offset)) {
        Some(pos) => match usize::try_from(pos) {
            Ok(pos_usize) => {
                sink.pos = pos_usize;
                pos
            }
            Err(_) => -1,
        },
        None => -1,
    }
}

/// An output format context writing to a [`Sink`], freed in the order
/// libavformat needs.
struct Muxer {
    oc: *mut ff::AVFormatContext,
    io: *mut ff::AVIOContext,
    sink: Box<Sink>,
}

impl Muxer {
    fn new() -> Result<Self, MuxError> {
        let sink = Box::new(Sink {
            buf: Vec::new(),
            pos: 0,
        });
        let mut oc = ptr::null_mut();
        // SAFETY: out-pointer is valid; format name is NUL-terminated.
        check("avformat_alloc_output_context2", unsafe {
            ff::avformat_alloc_output_context2(
                &raw mut oc,
                ptr::null(),
                c"mp4".as_ptr(),
                ptr::null(),
            )
        })?;
        let mut m = Self {
            oc,
            io: ptr::null_mut(),
            sink,
        };
        // SAFETY: av_malloc'd buffer is handed to the context, which owns and
        // may reallocate it; freed through `(*io).buffer` in Drop.
        let io_buf = unsafe { ff::av_malloc(IO_BUFFER) }.cast::<u8>();
        if io_buf.is_null() {
            return Err(null_err("av_malloc"));
        }
        let opaque = ptr::from_mut::<Sink>(&mut *m.sink).cast::<c_void>();
        // SAFETY: callbacks match the AVIOContext signatures; `opaque` points
        // into the boxed Sink, whose address is stable and outlives `io`.
        let io = unsafe {
            ff::avio_alloc_context(
                io_buf,
                c_int::try_from(IO_BUFFER).expect("IO buffer fits c_int"),
                1,
                opaque,
                None,
                Some(write_cb),
                Some(seek_cb),
            )
        };
        if io.is_null() {
            // SAFETY: not yet owned by a context.
            unsafe { ff::av_free(io_buf.cast()) };
            return Err(null_err("avio_alloc_context"));
        }
        m.io = io;
        // SAFETY: `oc` was just allocated. The custom IO context is owned
        // by `m` and freed separately after avformat_free_context.
        unsafe {
            (*oc).pb = io;
            (*oc).flags |=
                c_int::try_from(ff::AVFMT_FLAG_CUSTOM_IO).expect("FFmpeg flag fits c_int");
        }
        Ok(m)
    }
}

impl Drop for Muxer {
    fn drop(&mut self) {
        // SAFETY: each pointer is owned by `self` and freed once.
        unsafe {
            ff::avformat_free_context(self.oc);
            if !self.io.is_null() {
                ff::av_freep(ptr::addr_of_mut!((*self.io).buffer).cast());
                ff::avio_context_free(&raw mut self.io);
            }
        }
    }
}

struct CodecCtx(*mut ff::AVCodecContext);

impl Drop for CodecCtx {
    fn drop(&mut self) {
        // SAFETY: owned context, freed once.
        unsafe { ff::avcodec_free_context(&raw mut self.0) };
    }
}

struct Frame(*mut ff::AVFrame);

impl Drop for Frame {
    fn drop(&mut self) {
        // SAFETY: owned frame, freed once.
        unsafe { ff::av_frame_free(&raw mut self.0) };
    }
}

struct Packet(*mut ff::AVPacket);

impl Packet {
    fn new() -> Result<Self, MuxError> {
        // SAFETY: plain allocation.
        let p = unsafe { ff::av_packet_alloc() };
        if p.is_null() {
            return Err(null_err("av_packet_alloc"));
        }
        Ok(Self(p))
    }
}

impl Drop for Packet {
    fn drop(&mut self) {
        // SAFETY: owned packet, freed once.
        unsafe { ff::av_packet_free(&raw mut self.0) };
    }
}

/// A coded access unit waiting to be interleaved, timed in `tb`.
struct Coded {
    data: Vec<u8>,
    pts: i64,
    dts: i64,
    duration: i64,
    key: bool,
}

fn rational(num: u32, den: u32) -> ff::AVRational {
    ff::AVRational {
        num: c_int::try_from(num).expect("validated time base fits c_int"),
        den: c_int::try_from(den).expect("validated time base fits c_int"),
    }
}

/// Encodes `pcm` (interleaved stereo) with the native AAC encoder; returns
/// the opened encoder context and its packets, timed in `1/sample_rate`.
fn encode_audio(
    pcm: &[f32],
    params: &MuxParams,
    global_header: bool,
) -> Result<(CodecCtx, Vec<Coded>), MuxError> {
    // SAFETY: lookup by id has no preconditions.
    let codec = unsafe { ff::avcodec_find_encoder(ff::AVCodecID::AV_CODEC_ID_AAC) };
    if codec.is_null() {
        return Err(null_err("avcodec_find_encoder(aac)"));
    }
    // SAFETY: `codec` is non-null.
    let raw = unsafe { ff::avcodec_alloc_context3(codec) };
    if raw.is_null() {
        return Err(null_err("avcodec_alloc_context3"));
    }
    let ctx = CodecCtx(raw);
    // SAFETY: `raw` is a fresh context we exclusively own.
    unsafe {
        (*raw).sample_fmt = ff::AVSampleFormat::AV_SAMPLE_FMT_FLTP;
        (*raw).sample_rate =
            c_int::try_from(params.sample_rate).expect("validated sample rate fits c_int");
        (*raw).time_base = rational(1, params.sample_rate);
        if global_header {
            (*raw).flags |=
                c_int::try_from(ff::AV_CODEC_FLAG_GLOBAL_HEADER).expect("FFmpeg flag fits c_int");
        }
        ff::av_channel_layout_default(&raw mut (*raw).ch_layout, 2);
    }
    // SAFETY: configured above.
    check("avcodec_open2(aac)", unsafe {
        ff::avcodec_open2(raw, codec, ptr::null_mut())
    })?;
    // SAFETY: opened context.
    let frame_size = usize::try_from(unsafe { (*raw).frame_size })
        .ok()
        .filter(|&n| n > 0)
        .unwrap_or(AAC_FRAME_SAMPLES);
    tracing::debug!(
        frame_size,
        // SAFETY: opened context.
        bit_rate = unsafe { (*raw).bit_rate },
        "aac encoder opened"
    );

    let total = pcm.len() / 2;
    let mut out = Vec::new();
    let pkt = Packet::new()?;
    let mut start = 0;
    while start < total {
        let n = frame_size.min(total - start);
        // SAFETY: plain allocation.
        let fr = Frame(unsafe { ff::av_frame_alloc() });
        if fr.0.is_null() {
            return Err(null_err("av_frame_alloc"));
        }
        // SAFETY: `fr` is exclusively ours; get_buffer allocates two planes of
        // `n` f32 samples each, which we fill before sending.
        unsafe {
            (*fr.0).format = ff::AVSampleFormat::AV_SAMPLE_FMT_FLTP as c_int;
            (*fr.0).nb_samples = c_int::try_from(n)
                .map_err(|_| MuxError::InvalidInput("buffer size exceeds c_int".to_owned()))?;
            (*fr.0).sample_rate =
                c_int::try_from(params.sample_rate).expect("validated sample rate fits c_int");
            (*fr.0).pts = i64::try_from(start)
                .map_err(|_| MuxError::InvalidInput("audio duration exceeds i64".to_owned()))?;
            check(
                "av_channel_layout_copy",
                ff::av_channel_layout_copy(&raw mut (*fr.0).ch_layout, &raw const (*raw).ch_layout),
            )?;
            check("av_frame_get_buffer", ff::av_frame_get_buffer(fr.0, 0))?;
            for ch in 0..2 {
                // get_buffer returns av_malloc'd, SIMD-aligned planes.
                #[allow(clippy::cast_ptr_alignment)]
                let plane = std::slice::from_raw_parts_mut((*fr.0).data[ch].cast::<f32>(), n);
                for (i, s) in plane.iter_mut().enumerate() {
                    let v = pcm[(start + i) * 2 + ch];
                    *s = if v.is_finite() {
                        v.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        }
        // SAFETY: valid encoder and frame.
        check("avcodec_send_frame(aac)", unsafe {
            ff::avcodec_send_frame(raw, fr.0)
        })?;
        drain(raw, &pkt, &mut out)?;
        start += n;
    }
    // SAFETY: a NULL frame starts the flush.
    check("avcodec_send_frame(aac flush)", unsafe {
        ff::avcodec_send_frame(raw, ptr::null())
    })?;
    drain(raw, &pkt, &mut out)?;
    Ok((ctx, out))
}

fn drain(ctx: *mut ff::AVCodecContext, pkt: &Packet, out: &mut Vec<Coded>) -> Result<(), MuxError> {
    loop {
        // SAFETY: valid context and packet.
        let ret = unsafe { ff::avcodec_receive_packet(ctx, pkt.0) };
        if ret == ff::AVERROR(ff::EAGAIN) || ret == ff::AVERROR_EOF {
            return Ok(());
        }
        check("avcodec_receive_packet(aac)", ret)?;
        // SAFETY: receive_packet filled `pkt`; data is `size` bytes.
        unsafe {
            let p = &*pkt.0;
            out.push(Coded {
                data: std::slice::from_raw_parts(
                    p.data,
                    usize::try_from(p.size).map_err(|_| {
                        MuxError::InvalidInput("negative AAC packet size".to_owned())
                    })?,
                )
                .to_vec(),
                pts: p.pts,
                dts: p.dts,
                duration: p.duration,
                key: true,
            });
            ff::av_packet_unref(pkt.0);
        }
    }
}

fn write_packet(
    oc: *mut ff::AVFormatContext,
    pkt: &Packet,
    stream: usize,
    data: &[u8],
    (pts, dts, duration): (i64, i64, i64),
    key: bool,
    src_tb: ff::AVRational,
) -> Result<(), MuxError> {
    // SAFETY: `pkt` is exclusively ours; `new_packet` allocates `size` bytes
    // that we fill; the muxer takes a reference on write.
    unsafe {
        check(
            "av_new_packet",
            ff::av_new_packet(
                pkt.0,
                c_int::try_from(data.len())
                    .map_err(|_| MuxError::InvalidInput("packet size exceeds c_int".to_owned()))?,
            ),
        )?;
        ptr::copy_nonoverlapping(data.as_ptr(), (*pkt.0).data, data.len());
        let st = *(*oc).streams.add(stream);
        (*pkt.0).stream_index = c_int::try_from(stream).expect("two streams fit c_int");
        (*pkt.0).pts = pts;
        (*pkt.0).dts = dts;
        (*pkt.0).duration = duration;
        (*pkt.0).flags = if key {
            c_int::try_from(ff::AV_PKT_FLAG_KEY).expect("FFmpeg flag fits c_int")
        } else {
            0
        };
        ff::av_packet_rescale_ts(pkt.0, src_tb, (*st).time_base);
        let ret = ff::av_interleaved_write_frame(oc, pkt.0);
        ff::av_packet_unref(pkt.0);
        check("av_interleaved_write_frame", ret)?;
    }
    Ok(())
}

/// Muxes the encoded video and `pcm` into an mp4 held in memory.
pub(crate) fn mux(
    video: &EncodedVideo,
    pcm: &[f32],
    params: &MuxParams,
) -> Result<Vec<u8>, MuxError> {
    let mut m = Muxer::new()?;
    let oc = m.oc;
    // SAFETY: `oc` is a valid output context with a non-null `oformat`.
    let global_header = unsafe { (*(*oc).oformat).flags }
        & c_int::try_from(ff::AVFMT_GLOBALHEADER).expect("FFmpeg flag fits c_int")
        != 0;

    let (audio_ctx, audio) = encode_audio(pcm, params, global_header)?;
    let audio_tb = rational(1, params.sample_rate);
    let video_tb = rational(1, params.fps);

    // SAFETY: streams are created on a context we own; codecpar is allocated
    // by libavformat, and extradata must be av_malloc'd with padding.
    unsafe {
        let vs = ff::avformat_new_stream(oc, ptr::null());
        if vs.is_null() {
            return Err(null_err("avformat_new_stream(video)"));
        }
        (*vs).time_base = video_tb;
        (*vs).avg_frame_rate = rational(params.fps, 1);
        let par = (*vs).codecpar;
        (*par).codec_type = ff::AVMediaType::AVMEDIA_TYPE_VIDEO;
        (*par).codec_id = ff::AVCodecID::AV_CODEC_ID_H264;
        (*par).format = ff::AVPixelFormat::AV_PIX_FMT_YUV420P as c_int;
        (*par).width = c_int::try_from(params.width).expect("validated width fits c_int");
        (*par).height = c_int::try_from(params.height).expect("validated height fits c_int");
        let n = video.extradata.len();
        let buf = ff::av_mallocz(
            n + usize::try_from(ff::AV_INPUT_BUFFER_PADDING_SIZE).expect("padding size fits usize"),
        )
        .cast::<u8>();
        if buf.is_null() {
            return Err(null_err("av_mallocz(extradata)"));
        }
        ptr::copy_nonoverlapping(video.extradata.as_ptr(), buf, n);
        (*par).extradata = buf;
        (*par).extradata_size = c_int::try_from(n)
            .map_err(|_| MuxError::InvalidInput("buffer size exceeds c_int".to_owned()))?;

        let a_stream = ff::avformat_new_stream(oc, ptr::null());
        if a_stream.is_null() {
            return Err(null_err("avformat_new_stream(audio)"));
        }
        (*a_stream).time_base = audio_tb;
        check(
            "avcodec_parameters_from_context",
            ff::avcodec_parameters_from_context((*a_stream).codecpar, audio_ctx.0),
        )?;
        check(
            "avformat_write_header",
            ff::avformat_write_header(oc, ptr::null_mut()),
        )?;
    }

    let pkt = Packet::new()?;
    let mut audio_iter = audio.iter().peekable();
    for (i, v) in video.packets.iter().enumerate() {
        let ts = i64::try_from(i)
            .map_err(|_| MuxError::InvalidInput("video duration exceeds i64".to_owned()))?;
        while let Some(a) = audio_iter.peek() {
            // SAFETY: pure arithmetic.
            if unsafe { ff::av_compare_ts(a.dts, audio_tb, ts, video_tb) } > 0 {
                break;
            }
            write_packet(
                oc,
                &pkt,
                1,
                &a.data,
                (a.pts, a.dts, a.duration),
                a.key,
                audio_tb,
            )?;
            audio_iter.next();
        }
        write_packet(oc, &pkt, 0, &v.data, (ts, ts, 1), v.keyframe, video_tb)?;
    }
    for a in audio_iter {
        write_packet(
            oc,
            &pkt,
            1,
            &a.data,
            (a.pts, a.dts, a.duration),
            a.key,
            audio_tb,
        )?;
    }
    // SAFETY: header written; flushes the interleave queue and patches moov.
    check("av_write_trailer", unsafe { ff::av_write_trailer(oc) })?;
    Ok(std::mem::take(&mut m.sink.buf))
}
