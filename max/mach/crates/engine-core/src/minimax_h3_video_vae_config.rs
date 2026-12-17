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
//! MiniMax-H3 visual VAE ("f16 t4 d24") geometry, parsed from the original
//! `<partition>/video_vae/` layout the serving deployment loads: the wrapper
//! `config.json` (decode windowing, latent statistics) and
//! `source/config.json` (the `AutoencoderKLLegacy` model, including the `ViT3D`
//! decoder's `vit_decoder_kwargs`). `FL2VA` and `Ref2VA` ship identical files.
//!
//! The decoder forward, its weights and its architecture checks belong to
//! the MAX `vae_decode` component
//! (`max_private/minimax_h3/components/video_vae_decoder.py`).
//! This side validates only what the host computes around that per-window
//! graph: the rotary tables it feeds, the temporal windows and spatial tiles
//! it dispatches and stitches, and the latent and pixel normalization on
//! either side. Every field is parsed so `deny_unknown_fields` holds.

use std::path::Path;

use serde::Deserialize;

/// `_class_name` of the wrapper `video_vae/config.json`.
pub const WRAPPER_CLASS_NAME: &str = "MiniMaxH3VideoVAE";
/// `_class_name` of `video_vae/source/config.json`.
pub const SOURCE_CLASS_NAME: &str = "AutoencoderKLLegacy";
/// Learned register tokens appended after the latent tokens (`ViT3DDecoder`
/// default; the checkpoint's `decoder.register_tokens` is `[1, 4, width]`).
pub const NUM_REGISTER_TOKENS: usize = 4;
/// Register tokens plus one all-zero `cls` token, appended in that order.
pub const NUM_SUFFIX_TOKENS: usize = NUM_REGISTER_TOKENS + 1;
/// Rotary axes (time, height, width).
pub const ROPE_AXES: usize = 3;
/// `pixel_norm_type` `"imagenet"`: the decoder emits RGB normalized by these,
/// so frames are `clamp(x * std + mean, 0, 1)`.
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
/// See [`IMAGENET_MEAN`].
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Field-for-field image of `video_vae/config.json`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MiniMaxH3VideoVaeWrapperConfig {
    #[serde(rename = "_class_name")]
    pub class_name: String,
    #[serde(rename = "_diffusers_version")]
    pub diffusers_version: String,
    pub mode: String,
    pub auto_map: serde_json::Map<String, serde_json::Value>,
    pub source_path: String,
    pub source_class_name: String,
    pub vae_clip_length: usize,
    pub vae_token_drop: usize,
    pub vae_encoder_tiling: u8,
    pub vae_decoder_tiling: u8,
    pub vae_parallel_tiling: u8,
    pub vae_tile_size: usize,
    pub vae_tile_overlap_min: usize,
    pub vae_encoder_parallel: u8,
    pub vae_decoder_parallel: u8,
    pub vae_chunk_dim: i64,
    pub source_safetensors_path: String,
    pub latent_channels: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

/// Field-for-field image of `video_vae/source/config.json`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)] // Mirrors the checkpoint file.
pub struct MiniMaxH3VideoVaeSourceConfig {
    #[serde(rename = "_class_name")]
    pub class_name: String,
    #[serde(rename = "_diffusers_version")]
    pub diffusers_version: String,
    pub causal_decoder: bool,
    pub causal_encoder: bool,
    pub ch: usize,
    pub ch_mult: Vec<usize>,
    pub embed_dim: usize,
    pub in_channels: usize,
    pub num_res_blocks: usize,
    pub num_res_blocks_decoder: Option<usize>,
    pub out_ch: usize,
    pub padding_mode: String,
    pub padding_mode_t: Option<String>,
    pub pixel_norm_type: String,
    pub scaling_factor: f64,
    pub shift_factor: f64,
    pub space_down: Vec<usize>,
    pub space_up: Vec<usize>,
    pub time_down: Vec<usize>,
    pub time_up: Option<Vec<usize>>,
    pub use_3d_conv: bool,
    pub use_t_isolated_gn: bool,
    pub use_vit_decoder: bool,
    pub vae_ratio: usize,
    pub vae_ratio_t: usize,
    pub vit_decoder_kwargs: VitDecoderKwargs,
    pub z_channels: usize,
    pub zq_ch_decoder: Option<usize>,
    pub zq_ch_encoder: Option<usize>,
}

/// `vit_decoder_kwargs` of the source config.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VitDecoderKwargs {
    pub dim_head: usize,
    pub ffn_activation_fn: String,
    pub ffn_use_gated: bool,
    pub heads: usize,
    pub norm_affine: bool,
    pub norm_type: String,
    pub num_layers: usize,
    pub qk_norm_affine: bool,
    pub qk_norm_type: String,
    pub rope_dim_ratio: f64,
    pub rope_theta: f64,
}

/// Both files of one `video_vae/` directory, validated together.
#[derive(Clone, Debug, PartialEq)]
pub struct MiniMaxH3VideoVaeConfig {
    pub wrapper: MiniMaxH3VideoVaeWrapperConfig,
    pub source: MiniMaxH3VideoVaeSourceConfig,
}

impl MiniMaxH3VideoVaeConfig {
    /// Parses and validates the two config bodies.
    ///
    /// # Errors
    /// Malformed JSON, an unknown or missing key in either file, or a failed
    /// [`Self::validate`].
    pub fn from_json_strs(wrapper: &str, source: &str) -> Result<Self, String> {
        let wrapper = serde_json::from_str(wrapper)
            .map_err(|e| format!("invalid MiniMax-H3 video VAE config.json: {e}"))?;
        let source = serde_json::from_str(source)
            .map_err(|e| format!("invalid MiniMax-H3 video VAE source/config.json: {e}"))?;
        let config = Self { wrapper, source };
        config.validate()?;
        Ok(config)
    }

    /// Reads `<dir>/config.json` and `<dir>/<source_path>/config.json`, where
    /// `dir` is a partition's `video_vae/` directory.
    ///
    /// # Errors
    /// An unreadable file, or as [`Self::from_json_strs`].
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let read = |path: &Path| {
            let raw = std::fs::read_to_string(path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            tracing::debug!(path = %path.display(), bytes = raw.len(), "read MiniMax-H3 video VAE config");
            Ok::<_, String>(raw)
        };
        let wrapper_raw = read(&dir.join("config.json"))?;
        let wrapper: MiniMaxH3VideoVaeWrapperConfig = serde_json::from_str(&wrapper_raw)
            .map_err(|e| format!("{}: invalid config: {e}", dir.join("config.json").display()))?;
        let source_raw = read(&dir.join(&wrapper.source_path).join("config.json"))?;
        Self::from_json_strs(&wrapper_raw, &source_raw)
            .map_err(|e| format!("{}: {e}", dir.display()))
    }

    /// Head dims the rotary embedding rotates (`int(dim_head *
    /// rope_dim_ratio)`); the rest pass through.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn rope_dim(&self) -> usize {
        let k = &self.source.vit_decoder_kwargs;
        (k.dim_head as f64 * k.rope_dim_ratio) as usize
    }

    /// Rotary frequencies per axis; each pairs head dim `i` with `i +
    /// rope_dim / 2` (rotate-half layout).
    #[must_use]
    pub fn rope_freqs_per_axis(&self) -> usize {
        self.rope_dim() / (2 * ROPE_AXES)
    }

    /// Spatial pixels per latent along height and width (`prod(space_down)`).
    #[must_use]
    pub fn patch_size(&self) -> usize {
        self.source.space_down.iter().product()
    }

    /// Frames per latent along time (`prod(time_down)`).
    #[must_use]
    pub fn patch_size_t(&self) -> usize {
        self.source.time_down.iter().product()
    }

    /// Checks the relations and fixed choices the host side relies on.
    ///
    /// # Errors
    /// Every violated relation, in one message.
    #[allow(clippy::too_many_lines)]
    pub fn validate(&self) -> Result<(), String> {
        let w = &self.wrapper;
        let s = &self.source;
        let k = &s.vit_decoder_kwargs;
        let mut problems = Vec::new();
        let mut expect = |ok: bool, what: String| {
            if !ok {
                problems.push(what);
            }
        };
        expect(
            w.class_name == WRAPPER_CLASS_NAME,
            format!(
                "_class_name is {:?}, expected {WRAPPER_CLASS_NAME:?}",
                w.class_name
            ),
        );
        expect(
            w.source_class_name == SOURCE_CLASS_NAME && s.class_name == SOURCE_CLASS_NAME,
            format!(
                "source class is {:?} / {:?}, expected {SOURCE_CLASS_NAME:?}",
                w.source_class_name, s.class_name
            ),
        );
        for (key, value) in [
            ("latent_channels", w.latent_channels),
            ("z_channels", s.z_channels),
            ("out_ch", s.out_ch),
            ("dim_head", k.dim_head),
            ("vae_clip_length", w.vae_clip_length),
            ("vae_tile_size", w.vae_tile_size),
        ] {
            expect(value > 0, format!("{key} must be positive"));
        }
        expect(
            w.latent_channels == s.z_channels && s.embed_dim == s.z_channels,
            format!(
                "latent_channels {}, embed_dim {} and z_channels {} must agree",
                w.latent_channels, s.embed_dim, s.z_channels
            ),
        );
        for (key, stats) in [
            ("latents_mean", &w.latents_mean),
            ("latents_std", &w.latents_std),
        ] {
            expect(
                stats.len() == w.latent_channels && stats.iter().all(|v| v.is_finite()),
                format!(
                    "{key} has {} finite entries, expected latent_channels {}",
                    stats.len(),
                    w.latent_channels
                ),
            );
        }
        expect(
            w.latents_std.iter().all(|v| *v > 0.0),
            "latents_std must be positive".to_owned(),
        );
        expect(
            self.patch_size_t() > 0,
            "prod(time_down) must be positive".to_owned(),
        );
        expect(
            s.vae_ratio == self.patch_size() && s.vae_ratio_t == self.patch_size_t(),
            format!(
                "vae_ratio {} / vae_ratio_t {} disagree with prod(space_down) {} / prod(time_down) {}",
                s.vae_ratio,
                s.vae_ratio_t,
                self.patch_size(),
                self.patch_size_t()
            ),
        );
        expect(
            s.scaling_factor.to_bits() == 1f64.to_bits() && s.shift_factor == 0.0,
            format!(
                "scaling_factor {} / shift_factor {}: latents are normalized by \
                 latents_mean/latents_std only",
                s.scaling_factor, s.shift_factor
            ),
        );
        expect(
            s.pixel_norm_type == "imagenet",
            format!(
                "pixel_norm_type is {:?}, expected \"imagenet\"",
                s.pixel_norm_type
            ),
        );
        expect(
            k.rope_theta.is_finite() && k.rope_theta > 0.0,
            format!("rope_theta is {}, expected a positive number", k.rope_theta),
        );
        let rope_dim = self.rope_dim();
        expect(
            rope_dim > 0 && rope_dim <= k.dim_head && rope_dim.is_multiple_of(2 * ROPE_AXES),
            format!(
                "rope_dim {rope_dim} (dim_head {} x rope_dim_ratio {}) must be a positive \
                 multiple of {} no larger than dim_head",
                k.dim_head,
                k.rope_dim_ratio,
                2 * ROPE_AXES
            ),
        );
        expect(
            w.vae_tile_overlap_min < w.vae_tile_size
                && w.vae_tile_size.is_multiple_of(self.patch_size())
                && w.vae_tile_overlap_min.is_multiple_of(self.patch_size()),
            format!(
                "tile size {} / overlap {} must be multiples of patch_size {} with overlap < size",
                w.vae_tile_size,
                w.vae_tile_overlap_min,
                self.patch_size()
            ),
        );
        expect(
            w.vae_decoder_tiling == 1,
            "vae_decoder_tiling must be 1 (the host plans a tiled decode)".to_owned(),
        );
        expect(
            w.vae_decoder_parallel == 0,
            "vae_decoder_parallel must be 0 (single-device decode)".to_owned(),
        );
        if problems.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "MiniMax-H3 video VAE config is inconsistent: {}",
                problems.join("; ")
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    /// `FL2VA/video_vae/config.json` at `MiniMaxAI/MiniMax-H3@0919fb68`,
    /// sha256 `3edd2cdd1ebc823c868be55ef917e1b3b8a398fde4d3150dae44a3bf05d9f627`.
    const WRAPPER: &str = include_str!("../tests/testdata/minimax_h3_video_vae_config.json");
    /// `FL2VA/video_vae/source/config.json`, same revision,
    /// sha256 `66c68f541e6578ce613ce7a0fc985eb59097038829e49f7535e6d08e6d95ab12`.
    const SOURCE: &str = include_str!("../tests/testdata/minimax_h3_video_vae_source_config.json");

    fn real() -> MiniMaxH3VideoVaeConfig {
        MiniMaxH3VideoVaeConfig::from_json_strs(WRAPPER, SOURCE)
            .expect("the checkpoint's config parses")
    }

    fn with_source(path: &[&str], value: Value) -> Result<MiniMaxH3VideoVaeConfig, String> {
        let mut config: Value = serde_json::from_str(SOURCE).unwrap();
        let mut at = &mut config;
        for key in &path[..path.len() - 1] {
            at = &mut at[*key];
        }
        at[path[path.len() - 1]] = value;
        MiniMaxH3VideoVaeConfig::from_json_strs(WRAPPER, &config.to_string())
    }

    fn with_wrapper(key: &str, value: Value) -> Result<MiniMaxH3VideoVaeConfig, String> {
        let mut config: Value = serde_json::from_str(WRAPPER).unwrap();
        config[key] = value;
        MiniMaxH3VideoVaeConfig::from_json_strs(&config.to_string(), SOURCE)
    }

    #[test]
    fn the_checkpoint_configs_parse_field_for_field() {
        let c = real();
        let w = &c.wrapper;
        assert_eq!(w.class_name, "MiniMaxH3VideoVAE");
        assert_eq!(w.source_path, "source");
        assert_eq!(w.source_safetensors_path, "model.safetensors");
        assert_eq!((w.vae_clip_length, w.vae_token_drop), (17, 3));
        assert_eq!((w.vae_tile_size, w.vae_tile_overlap_min), (256, 64));
        assert_eq!((w.vae_decoder_tiling, w.vae_decoder_parallel), (1, 0));
        assert_eq!(w.latent_channels, 24);
        assert_eq!(w.latents_mean.len(), 24);
        assert_eq!(w.latents_mean[0].to_bits(), 0.858_090_34_f32.to_bits());
        assert_eq!(w.latents_std[23].to_bits(), 2.612_784_4_f32.to_bits());

        let s = &c.source;
        assert!(!s.causal_decoder && s.causal_encoder);
        assert_eq!((s.z_channels, s.embed_dim, s.out_ch), (24, 24, 3));
        assert_eq!(s.space_down, [2, 2, 2, 2, 1, 1]);
        assert_eq!(s.time_down, [1, 2, 2, 1, 1, 1]);
        assert_eq!((s.vae_ratio, s.vae_ratio_t), (16, 4));
        assert_eq!(s.time_up, None);
        let k = &s.vit_decoder_kwargs;
        assert_eq!((k.num_layers, k.heads, k.dim_head), (36, 32, 64));
        assert_eq!(k.rope_theta.to_bits(), 100f64.to_bits());
        assert_eq!(k.rope_dim_ratio.to_bits(), 0.75f64.to_bits());
    }

    #[test]
    fn derived_geometry_matches_the_model() {
        let c = real();
        assert_eq!(c.rope_dim(), 48);
        assert_eq!(c.rope_freqs_per_axis(), 8);
        assert_eq!((c.patch_size_t(), c.patch_size()), (4, 16));
    }

    #[test]
    fn from_dir_reads_both_files() {
        let dir = std::env::temp_dir().join(format!("h3-video-vae-cfg-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("source")).unwrap();
        std::fs::write(dir.join("config.json"), WRAPPER).unwrap();
        let err = MiniMaxH3VideoVaeConfig::from_dir(&dir).unwrap_err();
        assert!(err.contains("cannot read"), "{err}");
        std::fs::write(dir.join("source/config.json"), SOURCE).unwrap();
        assert_eq!(MiniMaxH3VideoVaeConfig::from_dir(&dir), Ok(real()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn inconsistent_configs_are_refused() {
        for (result, needle) in [
            (with_source(&["z_channels"], json!(16)), "must agree"),
            (with_source(&["vae_ratio"], json!(8)), "vae_ratio"),
            (
                with_source(&["pixel_norm_type"], json!("simple")),
                "pixel_norm_type",
            ),
            (
                with_source(&["scaling_factor"], json!(0.5)),
                "scaling_factor",
            ),
            (
                with_source(&["vit_decoder_kwargs", "rope_dim_ratio"], json!(0.5)),
                "rope_dim 32",
            ),
            (
                with_wrapper("latents_std", json!(vec![1.0; 23])),
                "latents_std has 23",
            ),
            (with_wrapper("vae_tile_overlap_min", json!(72)), "tile size"),
            (
                with_wrapper("vae_decoder_parallel", json!(1)),
                "vae_decoder_parallel",
            ),
            (with_wrapper("_class_name", json!("Other")), "_class_name"),
        ] {
            let err = result.unwrap_err();
            assert!(err.contains(needle), "{needle}: {err}");
        }
    }

    #[test]
    fn unknown_and_missing_keys_are_refused() {
        let err = with_wrapper("isolated_first_frame", json!(true)).unwrap_err();
        assert!(err.contains("unknown field"), "{err}");
        let err =
            with_source(&["vit_decoder_kwargs", "num_register_tokens"], json!(4)).unwrap_err();
        assert!(err.contains("unknown field"), "{err}");
        let mut config: Value = serde_json::from_str(SOURCE).unwrap();
        config.as_object_mut().unwrap().remove("time_down");
        let err =
            MiniMaxH3VideoVaeConfig::from_json_strs(WRAPPER, &config.to_string()).unwrap_err();
        assert!(err.contains("missing field"), "{err}");
    }
}
