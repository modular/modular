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
//! `vision_preprocess` graph against the Rust preprocessor it replaces, PNG
//! decode included.
//!
//! For each size and family it prints one caller's median latency, then the
//! images per second `BENCH_THREADS` concurrent workers reach (default 8, the
//! media pool's default), and how many runners the graph had loaded by then.
//! Both arms serve every worker from one preprocessor, as the media pool's
//! workers share the engine's: the graph's is a [`GraphImagePreprocessor`]
//! over a test artifact, so its workers check runners out of its pool, wait
//! for one, or load one when every runner is busy. Each throughput run starts
//! from a freshly booted pool of one runner, and each worker runs one image
//! before the clock starts, so first-touch costs and most loads stay out of
//! the figure. `BENCH_SIZES` (default `1024x768,3000x2000`), `BENCH_FAMILIES`
//! and `BENCH_PER` (images per worker, default 8) narrow or lengthen a run.
//!
//! Every graph run shares the process's one MAX CPU kernel pool, so the graph's
//! throughput depends on the host's core count far more than the Rust path's.
//!
//! `cargo test --release -p engine-rt --test vision_preprocess_bench --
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

use engine_core::{
    ImageItemPreprocessor, media_ingest::QwenImagePreprocessor, vision_plan::test_plans,
};
use engine_rt::vision_preprocess_graph::GraphImagePreprocessor;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use multimodal::minimax_m3::LayoutHint;
use vision_preprocess::{MiniMaxM3Preprocessor, PreprocessConfig, Preprocessor, QwenPreprocessor};

/// `(MEF family, layout profile)`.
const FAMILIES: [(&str, &str); 3] = [
    ("gemma4", "gemma4"),
    ("qwen3_5", "qwen3_5"),
    ("minimax_m3", "minimax-m3"),
];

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

/// `family`'s Rust preprocessor, configured as the goldens' checkpoints are.
fn rust_preprocessor(
    family: &str,
    profile: &'static multimodal::Profile,
) -> Box<dyn ImageItemPreprocessor> {
    match family {
        "gemma4" => Box::new(Preprocessor::new(
            profile,
            serde_json::from_str("{}").expect("the default config"),
        )),
        "qwen3_5" => {
            let cfg: PreprocessConfig = serde_json::from_str(
                r#"{"patch_size": 16, "pooling_kernel_size": 2, "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5], "do_normalize": true}"#,
            )
            .expect("a qwen config");
            Box::new(QwenImagePreprocessor::new(
                QwenPreprocessor::new(profile, cfg, 2304, 2).expect("a qwen preprocessor"),
                2,
            ))
        }
        _ => Box::new(MiniMaxM3Preprocessor::new(profile).expect("an M3 preprocessor")),
    }
}

/// The graph or the Rust path, preparing images as a media worker does.
enum Arm {
    Graph(ArtifactGraph),
    Rust(Box<dyn ImageItemPreprocessor>),
}

impl Arm {
    fn new(graph: bool, family: &str, profile: &'static multimodal::Profile) -> Self {
        if graph {
            Self::Graph(ArtifactGraph::new(family))
        } else {
            Self::Rust(rust_preprocessor(family, profile))
        }
    }

    fn preprocessor(&self) -> &dyn ImageItemPreprocessor {
        match self {
            Self::Graph(artifact) => &artifact.graph,
            Self::Rust(rust) => rust.as_ref(),
        }
    }

    fn prepare(&self, bytes: &[u8]) {
        std::hint::black_box(
            self.preprocessor()
                .prepare_image(bytes, LayoutHint::NONE)
                .expect("the image preprocesses"),
        );
    }

    /// Runners the graph has loaded; the Rust path has none.
    fn runners(&self) -> usize {
        match self {
            Self::Graph(artifact) => artifact.graph.runners_loaded(),
            Self::Rust(_) => 0,
        }
    }
}

fn median_ms(mut samples: Vec<Duration>) -> f64 {
    samples.sort();
    samples[samples.len() / 2].as_secs_f64() * 1e3
}

/// One caller's median latency, in ms.
fn latency_ms(
    graph: bool,
    family: &str,
    profile: &'static multimodal::Profile,
    bytes: &[u8],
) -> f64 {
    let arm = Arm::new(graph, family, profile);
    for _ in 0..2 {
        arm.prepare(bytes);
    }
    median_ms(
        (0..7)
            .map(|_| {
                let start = Instant::now();
                arm.prepare(bytes);
                start.elapsed()
            })
            .collect(),
    )
}

/// Images per second from `workers` concurrent callers sharing one
/// preprocessor, `per` images each, and the runners loaded at the end.
fn throughput(
    graph: bool,
    family: &str,
    profile: &'static multimodal::Profile,
    bytes: &[u8],
    workers: usize,
    per: usize,
) -> (f64, usize) {
    let arm = Arm::new(graph, family, profile);
    let ready = Barrier::new(workers + 1);
    let elapsed = std::thread::scope(|s| {
        for _ in 0..workers {
            let (arm, ready) = (&arm, &ready);
            s.spawn(move || {
                arm.prepare(bytes);
                ready.wait();
                for _ in 0..per {
                    arm.prepare(bytes);
                }
            });
        }
        ready.wait();
        Instant::now()
    })
    .elapsed();
    (
        (workers * per) as f64 / elapsed.as_secs_f64(),
        arm.runners(),
    )
}

#[test]
#[ignore = "benchmark; run with --release --ignored --nocapture"]
fn graph_and_rust_preprocessing_per_image() {
    let workers = env_usize("BENCH_THREADS", 8);
    let per = env_usize("BENCH_PER", 8);
    let families = env_or("BENCH_FAMILIES", "gemma4,qwen3_5,minimax_m3");
    println!(
        "{:<10} {:<11} {:>9} {:>8} {:>13} {:>12} {:>8}",
        "image",
        "family",
        "graph ms",
        "rust ms",
        format!("graph img/s@{workers}"),
        format!("rust img/s@{workers}"),
        "runners"
    );
    for size in env_or("BENCH_SIZES", "1024x768,3000x2000").split(',') {
        let (w, h) = size.split_once('x').expect("BENCH_SIZES holds WxH");
        let bytes = photo_png(w.parse().expect("a width"), h.parse().expect("a height"));
        for (family, profile) in FAMILIES {
            if !families.split(',').any(|f| f == family) {
                continue;
            }
            let profile = multimodal::profile(profile).expect("a profile");
            let (graph_rate, runners) = throughput(true, family, profile, &bytes, workers, per);
            let (rust_rate, _) = throughput(false, family, profile, &bytes, workers, per);
            println!(
                "{size:<10} {family:<11} {:>9.1} {:>8.1} {graph_rate:>13.1} {rust_rate:>12.1} \
                 {runners:>8}",
                latency_ms(true, family, profile, &bytes),
                latency_ms(false, family, profile, &bytes),
            );
        }
    }
}
