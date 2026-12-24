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
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "test dimensions, sample counts and sample values are small"
)]

use std::f32::consts::TAU;

use openh264::{
    decoder::{DecodeOptions, Decoder, Flush},
    formats::YUVSource,
};
use re_mp4::{Mp4, StsdBoxContent, TrackKind};

use super::*;

const FPS: u32 = 24;
const RATE: u32 = 32_000;

fn synth_frames(w: u32, h: u32, n: u32) -> Vec<RgbFrame> {
    (0..n)
        .map(|t| {
            let mut data = Vec::with_capacity((w * h * 3) as usize);
            for y in 0..h {
                for x in 0..w {
                    // Moving gradient plus diagonal stripes.
                    let gx = ((x + 4 * t) * 255 / w) as u8;
                    let gy = (y * 255 / h) as u8;
                    let stripe = if (x + y + 8 * t) % 48 < 6 { 40 } else { 0 };
                    data.extend_from_slice(&[
                        gx.saturating_add(stripe),
                        gy,
                        (gx / 2 + gy / 2).saturating_add(stripe),
                    ]);
                }
            }
            RgbFrame { data }
        })
        .collect()
}

fn sine_pcm(seconds: u32) -> Vec<f32> {
    (0..RATE * seconds)
        .flat_map(|i| {
            let s = 0.5 * (TAU * 440.0 * i as f32 / RATE as f32).sin();
            [s, s]
        })
        .collect()
}

fn params(w: u32, h: u32) -> MuxParams {
    MuxParams::new(w, h, FPS, RATE)
}

/// Decodes every sample of the video track to RGB8, in decode order.
fn decode_video(bytes: &[u8], mp4: &Mp4) -> Vec<Vec<u8>> {
    let track = mp4
        .tracks()
        .values()
        .find(|t| t.kind == Some(TrackKind::Video))
        .expect("video track");
    let StsdBoxContent::Avc1(avc1) = &track.trak(mp4).mdia.minf.stbl.stsd.contents else {
        panic!("video is not avc1");
    };
    let raw = &avc1.avcc.raw;
    let length_size = (raw[4] & 3) as usize + 1;
    let mut header = Vec::new();
    let mut i = 6;
    let mut sets = (raw[5] & 0x1f) as usize;
    let mut reading_pps = false;
    while sets > 0 || !reading_pps {
        if sets == 0 {
            sets = raw[i] as usize;
            i += 1;
            reading_pps = true;
            continue;
        }
        let len = ((raw[i] as usize) << 8) | raw[i + 1] as usize;
        header.extend_from_slice(&[0, 0, 0, 1]);
        header.extend_from_slice(&raw[i + 2..i + 2 + len]);
        i += 2 + len;
        sets -= 1;
    }

    let mut decoder = Decoder::new().unwrap();
    let mut out = Vec::new();
    let mut push = |yuv: &openh264::decoder::DecodedYUV<'_>| {
        let (w, h) = yuv.dimensions();
        let mut rgb = vec![0u8; w * h * 3];
        yuv.write_rgb8(&mut rgb);
        out.push(rgb);
    };
    for sample in &track.samples {
        let mut packet = header.clone();
        let data = &bytes[sample.byte_range()];
        let mut j = 0;
        while j + length_size <= data.len() {
            let n = data[j..j + length_size]
                .iter()
                .fold(0usize, |a, &b| (a << 8) | b as usize);
            j += length_size;
            packet.extend_from_slice(&[0, 0, 0, 1]);
            packet.extend_from_slice(&data[j..j + n]);
            j += n;
        }
        let opts = DecodeOptions::new().flush_after_decode(Flush::NoFlush);
        if let Some(yuv) = decoder.decode_with_options(&packet, opts).unwrap() {
            push(&yuv);
        }
    }
    for yuv in decoder.flush_remaining().unwrap() {
        push(&yuv);
    }
    out
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let mse = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x.abs_diff(y)).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    10.0 * (255.0_f64 * 255.0 / mse.max(1e-9)).log10()
}

fn check_clip(w: u32, h: u32) -> usize {
    let frames = synth_frames(w, h, FPS);
    let inputs: Vec<Vec<u8>> = frames.iter().map(|f| f.data.clone()).collect();
    let mp4_bytes = mux_av(frames.into_iter(), &sine_pcm(1), &params(w, h)).unwrap();
    let mp4 = Mp4::read_bytes(&mp4_bytes).unwrap();

    assert_eq!(mp4.tracks().len(), 2);
    let video = mp4
        .tracks()
        .values()
        .find(|t| t.kind == Some(TrackKind::Video))
        .unwrap();
    assert_eq!((u32::from(video.width), u32::from(video.height)), (w, h));
    let v_secs = video.duration as f64 / video.timescale as f64;
    assert!((v_secs - 1.0).abs() < 0.01, "video duration {v_secs}");
    assert_eq!(video.samples.len(), FPS as usize);
    assert!(video.samples[0].is_sync);

    let audio = mp4
        .tracks()
        .values()
        .find(|t| t.kind == Some(TrackKind::Audio))
        .expect("audio track");
    let StsdBoxContent::Mp4a(mp4a) = &audio.trak(&mp4).mdia.minf.stbl.stsd.contents else {
        panic!("audio is not mp4a");
    };
    assert_eq!(mp4a.samplerate.value(), 32_000);
    assert_eq!(mp4a.channelcount, 2);
    // AAC priming (1024 samples) and the encoder's last frame move this a little.
    let a_secs = audio.duration as f64 / audio.timescale as f64;
    assert!((a_secs - 1.0).abs() < 0.1, "audio duration {a_secs}");

    let decoded = decode_video(&mp4_bytes, &mp4);
    assert_eq!(decoded.len(), FPS as usize);
    for (i, (got, want)) in decoded.iter().zip(&inputs).enumerate() {
        assert_eq!(got.len(), want.len());
        let p = psnr(got, want);
        assert!(p > 30.0, "frame {i} PSNR {p:.1} dB");
    }
    mp4_bytes.len()
}

#[test]
fn roundtrip_320x192() {
    let size = check_clip(320, 192);
    println!("av-mux size 320x192 1s synthetic: {size} bytes");
}

#[test]
fn roundtrip_1344x768() {
    let size = check_clip(1344, 768);
    println!(
        "av-mux size 1344x768 1s synthetic: {size} bytes (15s ~ {} bytes; synthetic, not representative)",
        size * 15
    );
}

#[test]
fn mux_succeeds_with_non_finite_and_out_of_range_samples() {
    let mut pcm = sine_pcm(1);
    pcm[10] = f32::NAN;
    pcm[11] = f32::INFINITY;
    pcm[12] = 7.0;
    let out = mux_av(synth_frames(64, 64, 4).into_iter(), &pcm, &params(64, 64)).unwrap();
    assert!(Mp4::read_bytes(&out).is_ok());
}

#[test]
fn partial_last_audio_frame_and_short_audio() {
    let pcm: Vec<f32> = sine_pcm(1).into_iter().take(2 * 1500).collect();
    let out = mux_av(synth_frames(64, 64, 2).into_iter(), &pcm, &params(64, 64)).unwrap();
    assert_eq!(Mp4::read_bytes(&out).unwrap().tracks().len(), 2);
}

fn invalid(r: Result<Vec<u8>, MuxError>) {
    let e = r.expect_err("input must be rejected");
    assert!(matches!(e, MuxError::InvalidInput(_)), "{e:?}");
}

#[test]
fn rejects_bad_inputs() {
    let pcm = sine_pcm(1);
    let one = || synth_frames(64, 64, 1).into_iter();

    invalid(mux_av(
        synth_frames(63, 64, 1).into_iter(),
        &pcm,
        &params(63, 64),
    ));
    invalid(mux_av(
        synth_frames(64, 63, 1).into_iter(),
        &pcm,
        &params(64, 63),
    ));
    invalid(mux_av(one(), &pcm, &params(0, 64)));
    let mut p = params(64, 64);
    p.channels = 1;
    invalid(mux_av(one(), &pcm, &p));
    let mut p = params(64, 64);
    p.fps = 0;
    invalid(mux_av(one(), &pcm, &p));
    let mut p = params(64, 64);
    p.sample_rate = 0;
    invalid(mux_av(one(), &pcm, &p));
    let mut p = params(64, 64);
    p.qp = 52;
    invalid(mux_av(one(), &pcm, &p));
    invalid(mux_av(one(), &[], &params(64, 64)));
    invalid(mux_av(one(), &pcm[..pcm.len() - 1], &params(64, 64)));
    invalid(mux_av(std::iter::empty(), &pcm, &params(64, 64)));
    let short = RgbFrame {
        data: vec![0; 64 * 64 * 3 - 1],
    };
    invalid(mux_av(std::iter::once(short), &pcm, &params(64, 64)));
}
