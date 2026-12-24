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
//! Microbenchmark: the media pool's cost per image, each family's exported
//! `vision_preprocess` graph, PNG decode included.
//!
//! For each size and family it prints one caller's median latency, then the
//! images per second `BENCH_THREADS` concurrent workers reach (default 8, the
//! media pool's default), and how many runners the graph had loaded by then.
//! Every worker is served from one preprocessor, as the media pool's workers
//! share the engine's: a [`GraphImagePreprocessor`] over a test artifact, so
//! its workers check runners out of its pool, wait for one, or load one when
//! every runner is busy. Each throughput run starts from a freshly booted pool
//! of one runner, and each worker runs one image before the clock starts, so
//! first-touch costs and most loads stay out of the figure. `BENCH_SIZES`
//! (default `1024x768,3000x2000`), `BENCH_FAMILIES` and `BENCH_PER` (images
//! per worker, default 8) narrow or lengthen a run.
//!
//! Every graph run shares the process's one MAX CPU kernel pool, so the graph's
//! throughput depends on the host's core count.
//!
//! `cargo test --release -p engine-rt --test it -- vision_preprocess_bench::
//! --ignored --nocapture` (about 20 s on a 96-core Xeon), after
//! `./bazelw build --config=cache --config=release //max/mach:native_deps
//! //max/mach:test_mefs`.
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

mod common;

use std::{
    io::Cursor,
    path::PathBuf,
    sync::Barrier,
    time::{Duration, Instant},
};

use engine_core::{ImageItemPreprocessor, vision_plan::test_plans};
use engine_rt::vision_preprocess_graph::GraphImagePreprocessor;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use multimodal::minimax_m3::LayoutHint;

/// The MEF families.
const FAMILIES: [&str; 3] = ["gemma4", "qwen3_5", "minimax_m3"];

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

/// Smooth gradients under per-pixel noise, which PNG compresses about as
/// poorly as a photo, so decode costs what it would.
fn photo_png(w: u32, h: u32) -> Vec<u8> {
    let image = RgbImage::from_fn(w, h, |x, y| {
        let noise = (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503)) % 23;
        Rgb([
            (x * 255 / w + noise) as u8,
            (y * 255 / h + noise) as u8,
            ((x + y) * 127 / (w + h) + noise) as u8,
        ])
    });
    let mut png = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(image)
        .write_to(&mut png, ImageFormat::Png)
        .expect("PNG encodes");
    png.into_inner()
}

/// `family`'s graph, served from a test artifact as the engine serves an
/// artifact's, with a pool of one runner. The pool loads more runners from
/// the artifact's MEF, so the artifact lives as long as the graph.
struct ArtifactGraph {
    graph: GraphImagePreprocessor,
    dir: PathBuf,
}

impl ArtifactGraph {
    fn new(family: &str) -> Self {
        let dir = common::temp_artifact(&format!("vision-preprocess-bench-{family}"));
        let graph = GraphImagePreprocessor::for_artifact(
            &common::preprocess_artifact(&dir, family),
            &test_plans::plan(family, 8),
        )
        .expect("the graph serves")
        .expect("the artifact has a graph");
        Self { graph, dir }
    }
}

impl Drop for ArtifactGraph {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl ArtifactGraph {
    fn prepare(&self, bytes: &[u8]) {
        std::hint::black_box(
            self.graph
                .prepare_image(bytes, LayoutHint::NONE)
                .expect("the image preprocesses"),
        );
    }
}

fn median_ms(mut samples: Vec<Duration>) -> f64 {
    samples.sort();
    samples[samples.len() / 2].as_secs_f64() * 1e3
}

/// One caller's median latency, in ms.
fn latency_ms(family: &str, bytes: &[u8]) -> f64 {
    let graph = ArtifactGraph::new(family);
    for _ in 0..2 {
        graph.prepare(bytes);
    }
    median_ms(
        (0..7)
            .map(|_| {
                let start = Instant::now();
                graph.prepare(bytes);
                start.elapsed()
            })
            .collect(),
    )
}

/// Images per second from `workers` concurrent callers sharing one
/// preprocessor, `per` images each, and the runners loaded at the end.
fn throughput(family: &str, bytes: &[u8], workers: usize, per: usize) -> (f64, usize) {
    let graph = ArtifactGraph::new(family);
    let ready = Barrier::new(workers + 1);
    let elapsed = std::thread::scope(|s| {
        for _ in 0..workers {
            let (graph, ready) = (&graph, &ready);
            s.spawn(move || {
                graph.prepare(bytes);
                ready.wait();
                for _ in 0..per {
                    graph.prepare(bytes);
                }
            });
        }
        ready.wait();
        Instant::now()
    })
    .elapsed();
    (
        (workers * per) as f64 / elapsed.as_secs_f64(),
        graph.graph.runners_loaded(),
    )
}

#[test]
#[ignore = "benchmark; run with --release --ignored --nocapture"]
fn graph_preprocessing_per_image() {
    let workers = env_usize("BENCH_THREADS", 8);
    let per = env_usize("BENCH_PER", 8);
    let families = env_or("BENCH_FAMILIES", "gemma4,qwen3_5,minimax_m3");
    println!(
        "{:<10} {:<11} {:>9} {:>13} {:>8}",
        "image",
        "family",
        "graph ms",
        format!("graph img/s@{workers}"),
        "runners"
    );
    for size in env_or("BENCH_SIZES", "1024x768,3000x2000").split(',') {
        let (w, h) = size.split_once('x').expect("BENCH_SIZES holds WxH");
        let bytes = photo_png(w.parse().expect("a width"), h.parse().expect("a height"));
        for family in FAMILIES {
            if !families.split(',').any(|f| f == family) {
                continue;
            }
            let (rate, runners) = throughput(family, &bytes, workers, per);
            println!(
                "{size:<10} {family:<11} {:>9.1} {rate:>13.1} {runners:>8}",
                latency_ms(family, &bytes),
            );
        }
    }
}
