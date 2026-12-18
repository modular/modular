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
//! Helpers the vision preprocess graph tests share.

use std::path::Path;

use engine_core::{
    Dtype,
    vision_plan::{HostInput, HostTensor, test_plans},
};
use engine_rt::{cpu_graph::CpuGraphRunner, vision_preprocess_graph::GraphVideoPreprocessor};
use vision_preprocess::prepare_graph_image;

use super::common::preprocess_artifact;

/// Runs `bytes` through the graph at the size `profile` lays the image out
/// at, as the host sizes each item.
pub fn run_graph(
    runner: &mut CpuGraphRunner,
    profile: &str,
    bytes: &[u8],
    max_long_side: Option<i64>,
) -> Vec<HostTensor> {
    let profile = multimodal::profile(profile).expect("a profile");
    let image = prepare_graph_image(profile, bytes, max_long_side).expect("the image decodes");
    let (width, height) = image.rgba.dimensions();
    let shape = [1, height as usize, width as usize, 4];
    let pixels = image_input(Dtype::Uint8, &shape, image.rgba.as_raw());
    let size = HostTensor::new(vec![2], &image.size);
    runner.run(&[pixels, size.view()]).expect("the graph runs")
}

pub fn image_input<'a>(dtype: Dtype, shape: &'a [usize], bytes: &'a [u8]) -> HostInput<'a> {
    HostInput {
        dtype,
        shape,
        bytes,
    }
}

pub fn clip(file: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vision-preprocess/testdata")
            .join(file),
    )
    .expect("a clip")
}

/// The checked-in H.264 clips: one keyframe, a keyframe every four frames,
/// and B-frames.
pub const CLIPS: [&str; 3] = [
    "tiny_16f_8fps_64x64_nobframes.mp4",
    "tiny_32f_g4_8fps_64x64_nobframes.mp4",
    "tiny_32f_g4_bf2_8fps_64x64.mp4",
];

pub fn video_graph(dir: &Path, family: &str, width: usize) -> GraphVideoPreprocessor {
    let artifact = preprocess_artifact(dir, family);
    GraphVideoPreprocessor::for_artifact(&artifact, &test_plans::plan(family, width), None)
        .expect("the graph serves")
        .expect("the artifact serves video")
}
