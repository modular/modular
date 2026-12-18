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
//! Pixel-preprocessing parameters: the pixel-level knobs (rescale,
//! normalize, resample) and the patch/pooling geometry, kept separate from
//! the routing/layout config in [`multimodal::Profile`]. Callers build them
//! from their own source (the diffusion manifest, a capture's config files).

/// Resampling filter for the resize step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resample {
    /// Bilinear interpolation.
    Bilinear,
    /// Bicubic interpolation (Catmull-Rom, `a = -0.5`).
    Bicubic,
    /// Lanczos (a = 3) with torch's int16 adaptive-precision taps; served
    /// only by the artifact's `vision_preprocess` graph. The shared resize
    /// path refuses Lanczos to preserve pixel parity.
    Lanczos,
}

/// Pixel-preprocessing parameters for one model. The geometry fields
/// (`patch_size`, `pooling_kernel_size`) are cross-checked against the bound
/// [`multimodal::Profile`] when preprocessing, so a config that disagrees
/// with the routing layer is rejected rather than silently producing a
/// mismatched patch count.
#[derive(Clone, Debug)]
pub struct PreprocessConfig {
    /// Patch size in pixels.
    pub patch_size: u32,
    /// Spatial pooling kernel; `merge_size` in the profile.
    pub pooling_kernel_size: u32,
    /// Whether to resize to the layout target. When false the image is
    /// patchified at its decoded size.
    pub do_resize: bool,
    /// Whether to apply the `rescale_factor` scale.
    pub do_rescale: bool,
    /// Per-channel mean subtracted when `do_normalize`, RGB order.
    pub image_mean: [f32; 3],
    /// Per-channel standard deviation divided when `do_normalize`, RGB order.
    pub image_std: [f32; 3],
    /// Scalar applied to every pixel when `do_rescale`.
    pub rescale_factor: f32,
    /// Whether to apply mean/std normalization after rescaling.
    pub do_normalize: bool,
    /// Resampling filter for the resize.
    pub resample: Resample,
}
