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
//! Pixel-preprocessing parameters read from a checkpoint's
//! `processor_config.json` (MAX gemma4 convention) or
//! `preprocessor_config.json` (Hugging Face convention, Qwen-VL family).
//!
//! These are the *pixel-level* knobs (rescale, normalize, resample) and the
//! patch/pooling geometry, kept separate from the *routing/layout* config in
//! [`multimodal::Profile`]. Reading them from JSON is what keeps the crate
//! model-generic: a new checkpoint of an aspect-ratio-preserving family needs
//! no code change. For `processor_config.json`, absent keys fall back to the
//! documented defaults of MAX's `Gemma4ImageProcessor.__init__`
//! (`gemma4/image_processor.py`), which are the standard uint8-image
//! conventions (rescale `1/255`, identity normalization), so an empty `{}`
//! still yields a working config. The two conventions get separate schemas
//! because their defaults disagree where it hurts: HF fast processors default
//! `do_normalize` to *true* and name the pooling key `merge_size`, so parsing
//! an HF file under the gemma4 schema would silently skip normalization and
//! default the pooling to 3 — plausible-looking, wrong embeddings.

use std::{fmt, fs, path::Path};

use serde::{
    Deserialize,
    de::{self, Deserializer, Visitor},
};

use crate::PreprocessError;

/// Resampling filter for the resize step.
///
/// Deserializes from either a Pillow resample integer (`2` = bilinear, `3` =
/// bicubic, the form Hugging Face processor configs serialize) or a
/// case-insensitive string (`"bilinear"` / `"bicubic"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resample {
    /// Bilinear interpolation.
    Bilinear,
    /// Bicubic interpolation (Catmull-Rom, `a = -0.5`); the gemma4 default.
    Bicubic,
    /// Lanczos (a = 3) with torch's int16 adaptive-precision taps; the muse
    /// default, served only by the artifact's `vision_preprocess` graph. The
    /// shared resize path refuses Lanczos to preserve pixel parity.
    Lanczos,
}

impl<'de> Deserialize<'de> for Resample {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ResampleVisitor;

        impl Visitor<'_> for ResampleVisitor {
            type Value = Resample;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(
                    "a Pillow resample int (1 = lanczos, 2 = bilinear, 3 = \
                     bicubic) or the string \"lanczos\"/\"bilinear\"/\"bicubic\"",
                )
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Resample, E> {
                match v {
                    1 => Ok(Resample::Lanczos),
                    2 => Ok(Resample::Bilinear),
                    3 => Ok(Resample::Bicubic),
                    other => Err(E::custom(format!(
                        "unsupported Pillow resample {other} \
                         (expected 1 = lanczos, 2 = bilinear or 3 = bicubic)"
                    ))),
                }
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Resample, E> {
                let v =
                    u64::try_from(v).map_err(|_| E::custom(format!("negative resample {v}")))?;
                self.visit_u64(v)
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Resample, E> {
                match v.to_ascii_lowercase().as_str() {
                    "lanczos" => Ok(Resample::Lanczos),
                    "bilinear" => Ok(Resample::Bilinear),
                    "bicubic" => Ok(Resample::Bicubic),
                    other => Err(E::custom(format!("unsupported resample \"{other}\""))),
                }
            }
        }

        deserializer.deserialize_any(ResampleVisitor)
    }
}

/// Pixel-preprocessing parameters for one model, read from
/// `processor_config.json`.
///
/// Every field has a fallback matching `Gemma4ImageProcessor.__init__`, so a
/// sparse or empty config still parses; any key present in the JSON overrides
/// the fallback. The geometry fields (`patch_size`, `pooling_kernel_size`) are
/// cross-checked against the bound [`multimodal::Profile`] when preprocessing,
/// so a config that disagrees with the routing layer is rejected rather than
/// silently producing a mismatched patch count.
#[derive(Clone, Debug, Deserialize)]
pub struct PreprocessConfig {
    /// Patch size in pixels (gemma4: 16).
    #[serde(default = "default_patch_size")]
    pub patch_size: u32,
    /// Spatial pooling kernel; `merge_size` in the profile (gemma4: 3).
    #[serde(default = "default_pooling_kernel_size")]
    pub pooling_kernel_size: u32,
    /// Whether to resize to the layout target (default true; gemma4 always
    /// resizes). When false the image is patchified at its decoded size.
    #[serde(default = "default_true")]
    pub do_resize: bool,
    /// Whether to apply the `rescale_factor` scale (default true).
    #[serde(default = "default_true")]
    pub do_rescale: bool,
    /// Per-channel mean subtracted when `do_normalize`, RGB order.
    #[serde(default = "default_image_mean")]
    pub image_mean: [f32; 3],
    /// Per-channel standard deviation divided when `do_normalize`, RGB order.
    #[serde(default = "default_image_std", deserialize_with = "f32s_via_f64")]
    pub image_std: [f32; 3],
    /// Scalar applied to every pixel when `do_rescale` (gemma4: `1/255`).
    #[serde(default = "default_rescale_factor")]
    pub rescale_factor: f32,
    /// Whether to apply mean/std normalization after rescaling.
    #[serde(default)]
    pub do_normalize: bool,
    /// Resampling filter for the resize (gemma4: bicubic).
    ///
    /// Parity note: MAX's gemma4 aspect-ratio-preserving path hardcodes
    /// bicubic and ignores any `resample` in `processor_config.json`
    /// (`processing_utils.py`; the key is swallowed into `**unused_kwargs`).
    /// The resize slice must therefore force bicubic for that strategy; this
    /// field applies only to strategies that honor it.
    #[serde(default = "default_resample")]
    pub resample: Resample,
}

fn default_patch_size() -> u32 {
    16
}

fn default_pooling_kernel_size() -> u32 {
    3
}

fn default_true() -> bool {
    true
}

fn default_image_mean() -> [f32; 3] {
    [0.0, 0.0, 0.0]
}

fn default_image_std() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

/// Reads through f64 so an entry past f32 range becomes infinite, which the
/// preprocessor then rejects, instead of a parse error under `float_roundtrip`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "overflow to inf is intended"
)]
fn f32s_via_f64<'de, D: serde::Deserializer<'de>>(de: D) -> Result<[f32; 3], D::Error> {
    let wide = <[f64; 3]>::deserialize(de)?;
    Ok(wide.map(|v| v as f32))
}

fn default_rescale_factor() -> f32 {
    1.0 / 255.0
}

fn default_resample() -> Resample {
    Resample::Bicubic
}

/// A Hugging Face `preprocessor_config.json` (Qwen-VL family): the same pixel
/// knobs under HF's field names and HF's *fast-processor* defaults. The
/// geometry and normalization tensors are required, not defaulted — a family
/// that ships this file normalizes (mean/std 0.5) and pools by `merge_size`,
/// so a missing key is a broken checkpoint to reject at load, not a value to
/// guess (the profile geometry cross-check in `preprocess` would only catch
/// the guess per request, after a successful boot).
#[derive(Debug, Deserialize)]
struct HfPreprocessorConfig {
    patch_size: u32,
    merge_size: u32,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    #[serde(default = "default_true")]
    do_resize: bool,
    #[serde(default = "default_true")]
    do_rescale: bool,
    /// HF's `BaseImageProcessorFast` default, unlike the gemma4 schema's false.
    #[serde(default = "default_true")]
    do_normalize: bool,
    #[serde(default = "default_rescale_factor")]
    rescale_factor: f32,
    /// `Qwen2VLImageProcessorFast` defaults to bicubic, matching MAX's
    /// `qwen3vl_image_preprocessing` hardcoded `Image.Resampling.BICUBIC`.
    #[serde(default = "default_resample")]
    resample: Resample,
}

impl PreprocessConfig {
    /// Reads and parses a `processor_config.json` file.
    ///
    /// # Errors
    ///
    /// Returns [`PreprocessError::Config`] if the file cannot be read or the
    /// JSON cannot be parsed into a [`PreprocessConfig`].
    pub fn from_processor_json(path: &Path) -> Result<Self, PreprocessError> {
        let bytes = fs::read(path)
            .map_err(|e| PreprocessError::Config(format!("read {}: {e}", path.display())))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| PreprocessError::Config(format!("parse {}: {e}", path.display())))
    }

    /// Reads and parses a Hugging Face `preprocessor_config.json` file
    /// (Qwen-VL convention; see [`HfPreprocessorConfig`] for which keys are
    /// required rather than defaulted).
    ///
    /// # Errors
    ///
    /// Returns [`PreprocessError::Config`] if the file cannot be read, the
    /// JSON cannot be parsed, or a required key (`patch_size`, `merge_size`,
    /// `image_mean`, `image_std`) is missing.
    pub fn from_hf_preprocessor_json(path: &Path) -> Result<Self, PreprocessError> {
        let bytes = fs::read(path)
            .map_err(|e| PreprocessError::Config(format!("read {}: {e}", path.display())))?;
        let hf: HfPreprocessorConfig = serde_json::from_slice(&bytes)
            .map_err(|e| PreprocessError::Config(format!("parse {}: {e}", path.display())))?;
        Ok(Self {
            patch_size: hf.patch_size,
            pooling_kernel_size: hf.merge_size,
            do_resize: hf.do_resize,
            do_rescale: hf.do_rescale,
            image_mean: hf.image_mean,
            image_std: hf.image_std,
            rescale_factor: hf.rescale_factor,
            do_normalize: hf.do_normalize,
            resample: hf.resample,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::float_cmp)] // Default/config values are exact in f32.
    fn parses_a_full_config() {
        let json = r#"{
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.25, 0.25, 0.25],
            "rescale_factor": 0.00392156862745098,
            "do_normalize": true,
            "resample": 3
        }"#;
        let cfg: PreprocessConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.pooling_kernel_size, 3);
        assert_eq!(cfg.image_mean, [0.5, 0.5, 0.5]);
        assert_eq!(cfg.image_std, [0.25, 0.25, 0.25]);
        assert!(cfg.do_normalize);
        assert_eq!(cfg.resample, Resample::Bicubic);
    }

    #[test]
    #[allow(clippy::float_cmp)] // Default values are exact in f32.
    fn empty_config_uses_processor_defaults() {
        let cfg: PreprocessConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.pooling_kernel_size, 3);
        assert_eq!(cfg.image_mean, [0.0, 0.0, 0.0]);
        assert_eq!(cfg.image_std, [1.0, 1.0, 1.0]);
        assert!((cfg.rescale_factor - 1.0 / 255.0).abs() < f32::EPSILON);
        // do_resize / do_rescale default true; do_normalize false — matching
        // Gemma4ImageProcessor.__init__.
        assert!(cfg.do_resize);
        assert!(cfg.do_rescale);
        assert!(!cfg.do_normalize);
        assert_eq!(cfg.resample, Resample::Bicubic);
    }

    #[test]
    fn resize_and_rescale_gates_are_overridable() {
        let cfg: PreprocessConfig =
            serde_json::from_str(r#"{"do_resize": false, "do_rescale": false}"#).unwrap();
        assert!(!cfg.do_resize);
        assert!(!cfg.do_rescale);
    }

    #[test]
    fn resample_accepts_pillow_int_and_string() {
        // Pillow enum ints: 2 = bilinear, 3 = bicubic.
        assert_eq!(
            serde_json::from_str::<PreprocessConfig>(r#"{"resample": 2}"#)
                .unwrap()
                .resample,
            Resample::Bilinear
        );
        // Case-insensitive strings.
        assert_eq!(
            serde_json::from_str::<PreprocessConfig>(r#"{"resample": "BICUBIC"}"#)
                .unwrap()
                .resample,
            Resample::Bicubic
        );
        assert_eq!(
            serde_json::from_str::<PreprocessConfig>(r#"{"resample": "bilinear"}"#)
                .unwrap()
                .resample,
            Resample::Bilinear
        );
    }

    #[test]
    fn rejects_unsupported_resample() {
        assert!(serde_json::from_str::<PreprocessConfig>(r#"{"resample": 0}"#).is_err());
        assert!(serde_json::from_str::<PreprocessConfig>(r#"{"resample": "nearest"}"#).is_err());
    }

    /// Muse Glimmer's `processor_config.json` carries Pillow's LANCZOS int
    /// (1); the string form is accepted case-insensitively like the others.
    #[test]
    fn resample_accepts_lanczos() {
        assert_eq!(
            serde_json::from_str::<PreprocessConfig>(r#"{"resample": 1}"#)
                .unwrap()
                .resample,
            Resample::Lanczos
        );
        assert_eq!(
            serde_json::from_str::<PreprocessConfig>(r#"{"resample": "LANCZOS"}"#)
                .unwrap()
                .resample,
            Resample::Lanczos
        );
    }

    #[test]
    fn from_processor_json_reads_a_file() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "vp_processor_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        fs::write(&path, r#"{"patch_size": 14, "pooling_kernel_size": 2}"#).unwrap();
        let cfg = PreprocessConfig::from_processor_json(&path).unwrap();
        assert_eq!(cfg.patch_size, 14);
        assert_eq!(cfg.pooling_kernel_size, 2);
        let _ = fs::remove_file(&path);
    }

    /// The Qwen3.5 checkpoint's `preprocessor_config.json`, verbatim shape:
    /// no `do_normalize`/`do_rescale`/`resample` keys, `merge_size` naming,
    /// and the extra keys (`size`, `temporal_patch_size`, ...) HF ships.
    #[test]
    #[allow(clippy::float_cmp)] // Config values are exact in f32.
    fn hf_preprocessor_json_parses_the_qwen3_5_shape() {
        let json = r#"{
            "size": {"longest_edge": 16777216, "shortest_edge": 65536},
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "processor_class": "Qwen3VLProcessor",
            "image_processor_type": "Qwen2VLImageProcessorFast"
        }"#;
        let path = std::env::temp_dir().join(format!(
            "vp_hf_preprocessor_{}_{:?}.json",
            std::process::id(),
            std::thread::current().id(),
        ));
        fs::write(&path, json).unwrap();
        let cfg = PreprocessConfig::from_hf_preprocessor_json(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.pooling_kernel_size, 2);
        assert_eq!(cfg.image_mean, [0.5, 0.5, 0.5]);
        assert_eq!(cfg.image_std, [0.5, 0.5, 0.5]);
        // The HF defaults the gemma4 schema must NOT be applied to this file:
        // normalization is on, and the resample matches MAX's hardcoded bicubic.
        assert!(cfg.do_normalize);
        assert!(cfg.do_rescale);
        assert!(cfg.do_resize);
        assert!((cfg.rescale_factor - 1.0 / 255.0).abs() < f32::EPSILON);
        assert_eq!(cfg.resample, Resample::Bicubic);
    }

    /// A required key missing from an HF file is a loud load error naming the
    /// field, never a silent family-foreign default.
    #[test]
    fn hf_preprocessor_json_requires_geometry_and_normalization_keys() {
        for (json, missing) in [
            (
                r#"{"merge_size": 2, "image_mean": [0.5,0.5,0.5], "image_std": [0.5,0.5,0.5]}"#,
                "patch_size",
            ),
            (
                r#"{"patch_size": 16, "image_mean": [0.5,0.5,0.5], "image_std": [0.5,0.5,0.5]}"#,
                "merge_size",
            ),
            (
                r#"{"patch_size": 16, "merge_size": 2, "image_std": [0.5,0.5,0.5]}"#,
                "image_mean",
            ),
            (
                r#"{"patch_size": 16, "merge_size": 2, "image_mean": [0.5,0.5,0.5]}"#,
                "image_std",
            ),
        ] {
            let path = std::env::temp_dir().join(format!(
                "vp_hf_missing_{missing}_{}_{:?}.json",
                std::process::id(),
                std::thread::current().id(),
            ));
            fs::write(&path, json).unwrap();
            let err = PreprocessConfig::from_hf_preprocessor_json(&path).unwrap_err();
            let _ = fs::remove_file(&path);
            let PreprocessError::Config(msg) = &err else {
                panic!("{err:?}");
            };
            assert!(msg.contains(missing), "{msg}");
        }
    }

    #[test]
    fn missing_file_is_a_config_error() {
        let err =
            PreprocessConfig::from_processor_json(Path::new("/nonexistent/does-not-exist.json"))
                .unwrap_err();
        assert!(matches!(err, PreprocessError::Config(_)));
    }
}
