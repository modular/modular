# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""The diffusion bundle manifest: writer dataclasses, schema constants and the
on-disk validator.

Mirrors ``engine_core::diffusion::BundleManifest`` (schema v1, text-to-image)
and its v2 extension (audio-video bundles with named latent streams,
placeholder stages and an output contract). This module is stdlib-only on
purpose: the schema and validator tests run without the MAX wheel.

The engine rejects unknown manifest fields, so the writer emits exactly the
engine's keys; v2-only keys are omitted when unset, which keeps v1 output
byte-identical to what the engine has always read.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from itertools import pairwise
from pathlib import Path
from typing import Literal, TypeVar

_Entry = TypeVar("_Entry")

BUNDLE_MANIFEST_NAME = "bundle.json"
SCHEMA_V1 = 1
SCHEMA_V2 = 2
MAX_DIFFUSION_STEPS = 1_000
_F32_EPSILON = 2.0**-23
SUPPORTED_SCHEMA_VERSIONS = (SCHEMA_V1, SCHEMA_V2)
# Stage placements (engine_core::diffusion::StagePlacement, serde lowercase).
# ``primary`` runs on devices.ordinals[0]; ``mesh`` runs on every registered
# ordinal (one multi-device MEF) and therefore needs two or more of them.
PLACEMENT_PRIMARY = "primary"
PLACEMENT_MESH = "mesh"
PLACEMENTS = (PLACEMENT_PRIMARY, PLACEMENT_MESH)
# Directory (and naming convention) for constant stage inputs: a
# ``kind: const`` input named N reads ``const/N.bin``.
CONST_DIR = "const"
# The engine's runtime bridge requires a main model with a weights DIRECTORY
# at boot; the diffusion boot points it at a weight-free stage MEF plus this
# empty registry (see max/mach/docs/diffusion.md), so every bundle ships it.
MAIN_WEIGHTS_DIR = "main_weights"

# Input kinds the engine's stage interpreter understands
# (engine_core::diffusion::StageInputKind, serde snake_case).
KIND_TOKEN_IDS = "token_ids"
KIND_ATTENTION_MASK = "attention_mask"
KIND_LATENTS = "latents"
KIND_TEXT_EMBEDS = "text_embeds"
KIND_TIMESTEP = "timestep"
KIND_DT = "dt"
KIND_GUIDANCE = "guidance"
KIND_PREV_OUTPUT = "prev_output"
KIND_CONST = "const"
# v2-only kinds. The stream kinds carry the flowing state of one latent
# stream; the rest are per-step or per-request tensors the engine builds.
KIND_VIDEO_LATENTS = "video_latents"
KIND_AUDIO_LATENTS = "audio_latents"
# The DiT's image rows: keyframe condition rows, then the video state rows.
KIND_VIDEO_IMG_ROWS = "video_img_rows"
KIND_VIDEO_TIMESTEP = "video_timestep"
KIND_AUDIO_TIMESTEP = "audio_timestep"
KIND_VIDEO_SIGMA_RATIO = "video_sigma_ratio"
KIND_AUDIO_SIGMA_RATIO = "audio_sigma_ratio"
KIND_TIMESTEP_TABLE = "timestep_table"
KIND_TIMESTEP_INDEX = "timestep_index"
KIND_ADALN_INDEX = "adaln_index"
KIND_ROW_SOURCE = "row_source"
KIND_ROPE_COS = "rope_cos"
KIND_ROPE_SIN = "rope_sin"
KIND_CU_SEQLENS = "cu_seqlens"
KIND_MAX_SEQ_LEN = "max_seq_len"
KIND_VIDEO_TARGET_ROWS = "video_target_rows"
KIND_AUDIO_ROW_INDEX = "audio_row_index"
KIND_VAE_ROPE_COS = "vae_rope_cos"
KIND_VAE_ROPE_SIN = "vae_rope_sin"
# The per-window vae_decode stitch inputs (built once per resolution).
KIND_VAE_TILE_ROWS = "vae_tile_rows"
KIND_VAE_TILE_COLS = "vae_tile_cols"
KIND_VAE_ROW_C = "vae_row_c"
KIND_VAE_ROW_U = "vae_row_u"
KIND_VAE_COL_C = "vae_col_c"
KIND_VAE_COL_L = "vae_col_l"
KIND_VAE_WY = "vae_wy"
KIND_VAE_WX = "vae_wx"
KIND_VAE_PREV_TAIL = "vae_prev_tail"
KIND_VAE_TEMPORAL_RAMP = "vae_temporal_ramp"
_VAE_STITCH_KINDS = frozenset(
    {
        KIND_VAE_TILE_ROWS,
        KIND_VAE_TILE_COLS,
        KIND_VAE_ROW_C,
        KIND_VAE_ROW_U,
        KIND_VAE_COL_C,
        KIND_VAE_COL_L,
        KIND_VAE_WY,
        KIND_VAE_WX,
        KIND_VAE_PREV_TAIL,
        KIND_VAE_TEMPORAL_RAMP,
    }
)
# The text encoder's request-time inputs beyond tokens and the mask: host
# MRoPE positions, and the vision tower's rows and their token positions.
KIND_MROPE_POSITION_IDS = "mrope_position_ids"
KIND_IMAGE_EMBEDS = "image_embeds"
KIND_IMAGE_TOKEN_INDEX = "image_token_index"
KIND_DEEPSTACK_EMBEDS = "deepstack_embeds"
# The image encoder's (`h3_vision_encoder`) request-time inputs: the Qwen
# image processor's packed patches and position tables, one kind per graph
# input so the engine's enum stays closed. Named after the H3 graph rather
# than reusing the LLM `vision_plan` group kinds, which live in the pipeline
# artifact, not in the bundle.
KIND_PIXEL_VALUES = "pixel_values"
KIND_VISION_POS_WEIGHTS = "vision_pos_weights"
KIND_VISION_POS_INDICES = "vision_pos_indices"
KIND_VISION_ROT_POS_IDS = "vision_rot_pos_ids"
KIND_VISION_MAX_GRID_SIZE = "vision_max_grid_size"
KIND_IMAGE_GRID_THW = "image_grid_thw"
KIND_VISION_CU_SEQLENS = "vision_cu_seqlens"
KIND_VISION_MAX_SEQLEN = "vision_max_seqlen"
_VISION_PREFILL_KINDS = frozenset(
    {
        KIND_PIXEL_VALUES,
        KIND_VISION_POS_WEIGHTS,
        KIND_VISION_POS_INDICES,
        KIND_VISION_ROT_POS_IDS,
        KIND_VISION_MAX_GRID_SIZE,
        KIND_IMAGE_GRID_THW,
        KIND_VISION_CU_SEQLENS,
        KIND_VISION_MAX_SEQLEN,
    }
)
# The keyframe encoder's (`vae_encode_image`) request-time inputs, prefill
# only: the uint8 canvas and the posterior noise the reference samples with.
# Everything else the graph needs -- the stitch tables at the bundle's
# geometry, the checkpoint's latent statistics -- is baked in at export time,
# and its output is the clean condition rows, which no stage consumes.
KIND_KEYFRAME_IMAGE = "keyframe_image"
KIND_KEYFRAME_EPS = "keyframe_eps"
_KEYFRAME_PREFILL_KINDS = frozenset({KIND_KEYFRAME_IMAGE, KIND_KEYFRAME_EPS})
# The text encoder's vision-row inputs. In a bundle that declares the image
# encoder they name its outputs as `source`.
_IMAGE_ROW_KINDS = frozenset({KIND_IMAGE_EMBEDS, KIND_DEEPSTACK_EMBEDS})
# Inputs allowed to name a producing stage.
_SOURCE_KINDS = _IMAGE_ROW_KINDS | {KIND_PREV_OUTPUT}

INPUT_KINDS_V1 = frozenset(
    {
        KIND_TOKEN_IDS,
        KIND_ATTENTION_MASK,
        KIND_LATENTS,
        KIND_TEXT_EMBEDS,
        KIND_TIMESTEP,
        KIND_DT,
        KIND_GUIDANCE,
        KIND_PREV_OUTPUT,
        KIND_CONST,
    }
)
_V1_ONLY_KINDS = frozenset({KIND_LATENTS, KIND_TIMESTEP, KIND_DT})
_V2_ONLY_KINDS = frozenset(
    {
        KIND_VIDEO_LATENTS,
        KIND_AUDIO_LATENTS,
        KIND_VIDEO_IMG_ROWS,
        KIND_VIDEO_TIMESTEP,
        KIND_AUDIO_TIMESTEP,
        KIND_VIDEO_SIGMA_RATIO,
        KIND_AUDIO_SIGMA_RATIO,
        KIND_TIMESTEP_TABLE,
        KIND_TIMESTEP_INDEX,
        KIND_ADALN_INDEX,
        KIND_ROW_SOURCE,
        KIND_ROPE_COS,
        KIND_ROPE_SIN,
        KIND_CU_SEQLENS,
        KIND_MAX_SEQ_LEN,
        KIND_VIDEO_TARGET_ROWS,
        KIND_AUDIO_ROW_INDEX,
        KIND_VAE_ROPE_COS,
        KIND_VAE_ROPE_SIN,
        KIND_MROPE_POSITION_IDS,
        KIND_IMAGE_EMBEDS,
        KIND_IMAGE_TOKEN_INDEX,
        KIND_DEEPSTACK_EMBEDS,
    }
    | _VAE_STITCH_KINDS
    | _VISION_PREFILL_KINDS
    | _KEYFRAME_PREFILL_KINDS
)
INPUT_KINDS_V2 = (INPUT_KINDS_V1 - _V1_ONLY_KINDS) | _V2_ONLY_KINDS

_V1_STEP_KINDS = frozenset({KIND_TIMESTEP, KIND_DT, KIND_PREV_OUTPUT})
# A v2 stage consuming any of these runs once per step.
_V2_STEP_KINDS = frozenset(
    {
        KIND_PREV_OUTPUT,
        KIND_VIDEO_TIMESTEP,
        KIND_AUDIO_TIMESTEP,
        KIND_VIDEO_SIGMA_RATIO,
        KIND_AUDIO_SIGMA_RATIO,
        KIND_TIMESTEP_TABLE,
        KIND_TIMESTEP_INDEX,
        KIND_ADALN_INDEX,
    }
)
_V2_STEP_ONLY_KINDS = _V2_STEP_KINDS | {
    KIND_ROW_SOURCE,
    KIND_ROPE_COS,
    KIND_ROPE_SIN,
    KIND_CU_SEQLENS,
    KIND_MAX_SEQ_LEN,
    KIND_VIDEO_TARGET_ROWS,
    KIND_VIDEO_IMG_ROWS,
    KIND_AUDIO_ROW_INDEX,
    KIND_TEXT_EMBEDS,
}
_V2_FINAL_ONLY_KINDS = (
    frozenset({KIND_VAE_ROPE_COS, KIND_VAE_ROPE_SIN}) | _VAE_STITCH_KINDS
)
_V2_PREFILL_ONLY_KINDS = (
    frozenset(
        {
            KIND_MROPE_POSITION_IDS,
            KIND_IMAGE_EMBEDS,
            KIND_IMAGE_TOKEN_INDEX,
            KIND_DEEPSTACK_EMBEDS,
        }
    )
    | _VISION_PREFILL_KINDS
    | _KEYFRAME_PREFILL_KINDS
)
# Inputs that carry a stream's rows; the image rows share the video state's
# dtype and row width.
_STREAM_KINDS = {
    KIND_VIDEO_LATENTS: "video",
    KIND_VIDEO_IMG_ROWS: "video",
    KIND_AUDIO_LATENTS: "audio",
}

# Manifest dtype strings. The manifest carries dtypes as strings and the
# engine's diffusion executor owns the mapping; these are the spellings it
# accepts. Weight registries may additionally carry int8 (Apple W8A8), but
# weights ride raw through safetensors and never appear as stage I/O dtypes.
MANIFEST_DTYPES = frozenset(
    {"float32", "bfloat16", "int64", "int32", "uint32", "uint8"}
)
STREAM_DTYPES = frozenset({"float32", "bfloat16"})

VIDEO_FORMAT_F32_UNIT_BCTHW = "f32_unit_bcthw"
AUDIO_FORMAT_F32_PLANAR = "f32_planar"
CONTAINER_MP4 = "mp4"

_I32_MAX = 2**31 - 1

# H3 stage set, in manifest order, and the graph each stage's component
# compiles under. A stage the exporter did not compile is written as a
# placeholder.
H3_STAGE_ORDER = (
    "h3_vision_encoder",
    "h3_text_encoder",
    "h3_keyframe_vae_encoder",
    "denoise_compute",
    "denoise_predict",
    "vae_decode",
    "audio_vae_decode",
)
H3_GRAPH_TO_STAGE: Mapping[str, str] = {
    "h3_vision_encoder": "h3_vision_encoder",
    "h3_text_encoder": "h3_text_encoder",
    # The component names the graph `vae_encode_image` (as `vae_decode`); the
    # stage is named for the encoder it holds, like the others.
    "vae_encode_image": "h3_keyframe_vae_encoder",
    "denoise_compute": "denoise_compute",
    "denoise_predict": "denoise_predict",
    "vae_decode": "vae_decode",
    "audio_vae_decode": "audio_vae_decode",
}


@dataclass
class OutputRef:
    """A stage's declared output, by stage name and output name
    (``output0``, ``output1``, ... in MEF declaration order)."""

    stage: str
    output: str

    def to_json(self) -> dict[str, object]:
        return {"stage": self.stage, "output": self.output}


@dataclass
class StageInput:
    """One graph input slot, in MEF declaration order."""

    name: str
    kind: str
    dtype: str
    shape: list[int]
    # Graph input declared host-resident (the VAE's shape carriers); the
    # engine places it on the host instead of the accelerator.
    host: bool = False
    # v2 only, on ``prev_output``: which earlier stage output it chains.
    source: OutputRef | None = None

    def to_json(self) -> dict[str, object]:
        doc: dict[str, object] = {
            "name": self.name,
            "kind": self.kind,
            "dtype": self.dtype,
            "shape": self.shape,
            "host": self.host,
        }
        if self.source is not None:
            doc["source"] = self.source.to_json()
        return doc


@dataclass
class Stage:
    """One stage: its signature plus, unless it is a placeholder, the MEF,
    hash binding and weights.

    A placeholder declares the signature of a stage whose graph does not
    exist yet: ``mef``, ``mef_sha256`` and ``weights`` are all absent. There
    is no status field; absence of the artifact triple is the state.
    """

    name: str
    inputs: list[StageInput]
    # MEF output names, in declaration order.
    outputs: list[str]
    # primary | mesh: which of the bundle's devices the graph runs on.
    placement: str = PLACEMENT_PRIMARY
    mef: str | None = None
    mef_sha256: str | None = None
    # Bundle-relative safetensors registry; weight-free compiled stages
    # carry an empty registry file.
    weights: str | None = None
    # The registry names the compiled graph looks up, in capture order,
    # recorded before the writer collapses ``<name>._shard.<i>`` copies to
    # ``<name>``: the loader aliases each per-rank name to its stored entry.
    external_weights: list[str] = dataclass_field(default_factory=list)
    output_streams: dict[str, Literal["video", "audio"]] = dataclass_field(
        default_factory=dict
    )

    def to_json(self) -> dict[str, object]:
        doc: dict[str, object] = {"name": self.name}
        doc["placement"] = self.placement
        if self.mef is not None:
            doc["mef"] = self.mef
        if self.mef_sha256 is not None:
            doc["mef_sha256"] = self.mef_sha256
        if self.weights is not None:
            doc["weights"] = self.weights
        if self.external_weights:
            doc["external_weights"] = list(self.external_weights)
        doc["inputs"] = [i.to_json() for i in self.inputs]
        doc["outputs"] = self.outputs
        if self.output_streams:
            doc["output_streams"] = self.output_streams
        return doc


@dataclass
class LatentStream:
    """One latent stream of an audio-video bundle."""

    dtype: str
    # Seed and decoder layout; exactly one -1, the time axis.
    latent_shape: list[int]
    # Row layout the step stages see; -1 is the row count.
    state_shape: list[int]
    # The step output that becomes this stream's next state.
    next_state: OutputRef

    def to_json(self) -> dict[str, object]:
        return {
            "dtype": self.dtype,
            "latent_shape": self.latent_shape,
            "state_shape": self.state_shape,
            "next_state": self.next_state.to_json(),
        }


@dataclass
class AudioVideoGeometry:
    min_duration_s: float
    max_duration_s: float
    video: LatentStream
    audio: LatentStream

    def to_json(self) -> dict[str, object]:
        return {
            "min_duration_s": self.min_duration_s,
            "max_duration_s": self.max_duration_s,
            "video": self.video.to_json(),
            "audio": self.audio.to_json(),
        }


@dataclass
class Geometry:
    """The bundle's compiled request geometry; the engine rejects requests
    that disagree with it."""

    width: int
    height: int
    batch_size: int
    max_prompt_tokens: int
    # Required in v1, forbidden in v2 (the streams replace it).
    latent_shape: list[int] | None
    pad_token_id: int
    vocab_size: int
    audio_video: AudioVideoGeometry | None = None

    def to_json(self) -> dict[str, object]:
        doc: dict[str, object] = {
            "width": self.width,
            "height": self.height,
            "batch_size": self.batch_size,
            "max_prompt_tokens": self.max_prompt_tokens,
        }
        if self.latent_shape is not None:
            doc["latent_shape"] = self.latent_shape
        doc["pad_token_id"] = self.pad_token_id
        doc["vocab_size"] = self.vocab_size
        if self.audio_video is not None:
            doc["audio_video"] = self.audio_video.to_json()
        return doc


@dataclass
class ShiftStream:
    name: str
    shift: float

    def to_json(self) -> dict[str, object]:
        return {"name": self.name, "shift": self.shift}


@dataclass
class Schedule:
    """Step bounds plus the sigma-schedule mode flags. The schedule itself is
    computed host-side by the engine; the mu-fit and shift constants live in
    that code, not in the manifest."""

    default_steps: int
    min_steps: int
    max_steps: int
    default_guidance: float
    use_empirical_mu: bool
    shift_terminal: float | None = None
    # v2 only: one fixed shift per latent stream.
    shift_streams: list[ShiftStream] | None = None

    def to_json(self) -> dict[str, object]:
        doc: dict[str, object] = {
            "default_steps": self.default_steps,
            "min_steps": self.min_steps,
            "max_steps": self.max_steps,
            "default_guidance": self.default_guidance,
            "use_empirical_mu": self.use_empirical_mu,
            "shift_terminal": self.shift_terminal,
        }
        if self.shift_streams is not None:
            doc["shift_streams"] = [s.to_json() for s in self.shift_streams]
        return doc


@dataclass
class VideoOut:
    source: OutputRef
    format: str
    fps: int

    def to_json(self) -> dict[str, object]:
        return {
            "source": self.source.to_json(),
            "format": self.format,
            "fps": self.fps,
        }


@dataclass
class AudioOut:
    source: OutputRef
    format: str
    sample_rate: int
    samples_per_latent: int

    def to_json(self) -> dict[str, object]:
        return {
            "source": self.source.to_json(),
            "format": self.format,
            "sample_rate": self.sample_rate,
            "samples_per_latent": self.samples_per_latent,
        }


@dataclass
class AvOutput:
    video: VideoOut
    audio: AudioOut
    container: str

    def to_json(self) -> dict[str, object]:
        return {
            "video": self.video.to_json(),
            "audio": self.audio.to_json(),
            "container": self.container,
        }


@dataclass(frozen=True)
class VaeHostPlan:
    """Windowing, tiling and rotary constants of the per-window
    ``vae_decode`` graph (``engine_core::diffusion::VaeHostPlan``)."""

    clip_frames: int
    token_drop: int
    temporal_stride: int
    spatial_stride: int
    tile_px: int
    tile_overlap_min_px: int
    rope_dim: int
    rope_theta: float
    suffix_tokens: int

    def to_json(self) -> dict[str, object]:
        return {
            "clip_frames": self.clip_frames,
            "token_drop": self.token_drop,
            "temporal_stride": self.temporal_stride,
            "spatial_stride": self.spatial_stride,
            "tile_px": self.tile_px,
            "tile_overlap_min_px": self.tile_overlap_min_px,
            "rope_dim": self.rope_dim,
            "rope_theta": self.rope_theta,
            "suffix_tokens": self.suffix_tokens,
        }


@dataclass(frozen=True)
class HostPlan:
    """Model constants the engine's host-side input plans read
    (``engine_core::diffusion::HostPlan``). The exporter fills it from the
    component configs, so the engine parses no model config."""

    dit_rope_theta: float
    # SGLang's `imgvid_cond_noise_aug_for_inference`: the keyframe condition
    # rows' blend weight and their timestep floor. Bundle-scoped, 0 < aug <= 1.
    imgvid_cond_noise_aug: float
    vae: VaeHostPlan

    def to_json(self) -> dict[str, object]:
        return {
            "dit_rope_theta": self.dit_rope_theta,
            "imgvid_cond_noise_aug": self.imgvid_cond_noise_aug,
            "vae": self.vae.to_json(),
        }


# The longest H3 prompt the engine serves, below the text encoder's 262144
# positions. Each prompt token joins the 15 s DiT sequence (~110k rows), whose
# largest buffer is ~168 KB per row, and the encoder's [S, S] f32 bias adds
# 4 * S^2 bytes: measured live peak ~141.4 GiB + ~0.6 MiB per token. 4096 keeps
# a 15 s request at 143.4 GiB, under 90% of the 160.75 GiB budget on one B200;
# max/mach/docs/diffusion.md has the measured table.
H3_MAX_PROMPT_TOKENS = 4096


# The released FL2VA checkpoint's values, for tests and the tiny bundle.
H3_HOST_PLAN = HostPlan(
    dit_rope_theta=10000.0,
    imgvid_cond_noise_aug=0.999,
    vae=VaeHostPlan(
        clip_frames=17,
        token_drop=3,
        temporal_stride=4,
        spatial_stride=16,
        tile_px=256,
        tile_overlap_min_px=64,
        rope_dim=48,
        rope_theta=100.0,
        suffix_tokens=5,
    ),
)


@dataclass(frozen=True)
class ImagePresentation:
    """How an image-conditioned prompt presents each image to the text
    encoder (``engine_core::diffusion::ImagePresentation``): image ``k``
    (1-based) is ``labels[k - 1]``, then ``block_start_id``,
    ``pads_per_image`` copies of ``pad_id`` and ``block_end_id``. The
    exporter reads the ids from the checkpoint tokenizer, so the engine
    needs no tokenizer. ``pads_per_image`` is fixed because every image is
    prepared onto the bundle's canvas."""

    block_start_id: int
    pad_id: int
    block_end_id: int
    # One entry per image ordinal the bundle accepts.
    labels: list[list[int]]
    pads_per_image: int

    def to_json(self) -> dict[str, object]:
        return {
            "block_start_id": self.block_start_id,
            "pad_id": self.pad_id,
            "block_end_id": self.block_end_id,
            "labels": [list(label) for label in self.labels],
            "pads_per_image": self.pads_per_image,
        }


# The released FL2VA checkpoint's values (tokenizer and processor at rev
# 0919fb68, 1344x768 canvas), for tests.
H3_IMAGE_PRESENTATION = ImagePresentation(
    block_start_id=151652,
    pad_id=151655,
    block_end_id=151653,
    labels=[
        [21604, 3826, 220, 16, 26818, 220],
        [21604, 3826, 220, 17, 26818, 220],
    ],
    pads_per_image=1008,
)


@dataclass(frozen=True)
class ImagePreprocess:
    """How the executor prepares each image for the vision stage
    (``engine_core::diffusion::ImagePreprocess``). ``profile`` names the
    preprocessor, which fixes the pixel path; the numbers are the
    checkpoint's image processor and vision configs'. Written with
    :class:`ImagePresentation` and only with it."""

    profile: str
    patch_size: int
    merge_size: int
    temporal_patch_size: int
    min_pixels: int
    max_pixels: int
    num_position_embeddings: int
    # RGB order.
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    rescale_factor: float

    def to_json(self) -> dict[str, object]:
        return {
            "profile": self.profile,
            "patch_size": self.patch_size,
            "merge_size": self.merge_size,
            "temporal_patch_size": self.temporal_patch_size,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
            "num_position_embeddings": self.num_position_embeddings,
            "image_mean": list(self.image_mean),
            "image_std": list(self.image_std),
            "rescale_factor": self.rescale_factor,
        }


#: The ``image_preprocess.profile`` values the engine binds a preprocessor for.
IMAGE_PREPROCESS_PROFILES = frozenset({"minimax_h3"})

#: ``ImagePreprocess``'s integer fields and the largest value each one's Rust
#: type (``u32`` or ``u64``) holds.
_IMAGE_PREPROCESS_INTS = {
    "patch_size": 2**32 - 1,
    "merge_size": 2**32 - 1,
    "temporal_patch_size": 2**32 - 1,
    "num_position_embeddings": 2**32 - 1,
    "min_pixels": 2**64 - 1,
    "max_pixels": 2**64 - 1,
}
_IMAGE_PREPROCESS_KEYS = frozenset(
    {"profile", "image_mean", "image_std", "rescale_factor"}
    | _IMAGE_PREPROCESS_INTS.keys()
)


# The released FL2VA checkpoint's values (``processor/preprocessor_config.json``
# and ``text_encoder/config.json`` ``vision_config``), for tests.
H3_IMAGE_PREPROCESS = ImagePreprocess(
    profile="minimax_h3",
    patch_size=16,
    merge_size=2,
    temporal_patch_size=2,
    min_pixels=65536,
    max_pixels=16777216,
    num_position_embeddings=2304,
    image_mean=(0.5, 0.5, 0.5),
    image_std=(0.5, 0.5, 0.5),
    rescale_factor=1 / 255,
)


@dataclass
class Devices:
    """Devices the bundle was exported for. MEF device bindings are
    compile-fixed; the engine refuses a bundle whose API family or ordinal
    list does not match the serving host, in order
    (``DiffusionParams::validate``).

    ``ordinals`` is the full registration list the context must open, the
    primary device first; it is non-empty and has no repeats. ``api`` is
    ``cuda``, ``hip``, or ``metal`` for servable bundles. ``cpu`` appears only
    in the CPU-exported test fixture, which the engine never loads.
    """

    api: str
    ordinals: list[int]

    def to_json(self) -> dict[str, object]:
        return {"api": self.api, "ordinals": list(self.ordinals)}


@dataclass
class BundleManifest:
    """The full ``bundle.json`` document
    (``engine_core::diffusion::BundleManifest``; unknown fields are rejected
    by the engine, so this writer emits exactly the engine's schema)."""

    model_id: str
    stages: list[Stage]
    geometry: Geometry
    schedule: Schedule
    encoding: str
    devices: Devices
    # v2 only.
    output: AvOutput | None = None
    host_plan: HostPlan | None = None
    image_presentation: ImagePresentation | None = None
    image_preprocess: ImagePreprocess | None = None
    schema_version: int = SCHEMA_V1

    def to_json(self) -> dict[str, object]:
        doc: dict[str, object] = {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "stages": [s.to_json() for s in self.stages],
            "geometry": self.geometry.to_json(),
            "schedule": self.schedule.to_json(),
        }
        if self.output is not None:
            doc["output"] = self.output.to_json()
        if self.host_plan is not None:
            doc["host_plan"] = self.host_plan.to_json()
        if self.image_presentation is not None:
            doc["image_presentation"] = self.image_presentation.to_json()
        if self.image_preprocess is not None:
            doc["image_preprocess"] = self.image_preprocess.to_json()
        doc["encoding"] = self.encoding
        doc["devices"] = self.devices.to_json()
        return doc

    def write(self, bundle_dir: Path) -> Path:
        path = bundle_dir / BUNDLE_MANIFEST_NAME
        path.write_text(json.dumps(self.to_json(), indent=2) + "\n")
        return path


_EXTERNAL_OP = "mo.constant.external"
_NAME_ATTR = re.compile(r'\bname = "([^"]*)"')
# A placeholder constant is a subgraph-relative name the compiler resolves
# through the call's ``prefix``; the registry never holds that spelling, so a
# receipt that listed it would accuse a correct bundle. Printed camelCase in
# the custom form, snake_case in the generic one.
_PLACEHOLDER = ("isPlaceholder = true", "is_placeholder = true")


def external_weight_names(mlir_text: str) -> tuple[str, ...]:
    """The weight names a graph declares as external constants, in order.

    Every weight a compiled graph takes from a registry is a
    ``mo.constant.external`` op carrying its registry name, and the MEF
    keeps that name: it is what the runtime looks a weight up by when it
    binds a registry to the compiled model. Reading the names off the traced
    graph (its printed assembly) is therefore a view of the artifact's own
    declaration, not of what the exporter wrote -- which is what makes it
    usable as the expected side of a name check.

    Text, not the op objects, so this module stays stdlib-only and its tests
    run without the MAX wheel.

    Counting lines rather than finding attribute-block closers keeps this
    independent of which syntax the printer picked: the compiler prints the
    op with its own assembly format,

    .. code-block:: text

        %1 = mo.constant.external [name = "a.b", align = 1, ...] : !mo.tensor

    while a MEF or a test fixture may carry the generic form,
    ``"mo.constant.external"() <{name = "a.b", ...}>``. Both spell the name on
    the op's own line, and no other op carries one.

    Placeholder constants are skipped: their name is relative to the subgraph
    they sit in and the compiler resolves it through the call's prefix, so
    ``adaln_proj.linear.weight`` never reaches a registry -- the DiT graph
    declares 44 of them and the registry holds 31 weight names, which is what
    the MEF looks up.

    Args:
        mlir_text: The printed MLIR assembly of the graph's module.

    Returns:
        The names, in first-declaration order, deduplicated (two external
        constants with the same name are the same weight); empty for a
        weight-free graph. A name the parse misses is caught downstream: the
        caller compares this list with the weights file it writes, so a short
        list fails the export instead of shipping an unchecked bundle.
    """
    names: dict[str, None] = {}
    for line in mlir_text.splitlines():
        if _EXTERNAL_OP not in line:
            continue
        if any(marker in line for marker in _PLACEHOLDER):
            continue
        match = _NAME_ATTR.search(line)
        if match is not None:
            names.setdefault(match.group(1), None)
    return tuple(names)


def safetensors_header(path: Path) -> dict[str, object]:
    """The JSON header of a safetensors file, without reading the payload.

    The format is an 8-byte little-endian header length, then that many
    bytes of JSON: tensor name -> ``{"dtype", "shape", "data_offsets"}``,
    plus an optional ``__metadata__`` entry.

    Args:
        path: The safetensors file.

    Returns:
        The parsed header.

    Raises:
        ValueError: If the file is too short or its header is not JSON.
    """
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path} is shorter than a safetensors header")
        (length,) = struct.unpack("<Q", raw)
        body = f.read(length)
    if len(body) != length:
        raise ValueError(
            f"{path} declares a {length}-byte header but holds {len(body)}"
        )
    try:
        header = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"{path} has an unparsable safetensors header"
        ) from exc
    if not isinstance(header, dict):
        raise ValueError(f"{path} has a non-object safetensors header")
    return header


def safetensors_layout(
    path: Path,
) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
    """A safetensors file's tensor layout: sorted ``(name, dtype, shape)``.

    Two files with equal layouts hold the same tensors at the same shapes and
    dtypes; the exporter uses it to decide whether a re-compiled stage can
    reuse the base bundle's weights file instead of writing a copy. Offsets
    and payload are deliberately excluded.

    Args:
        path: The safetensors file.

    Returns:
        The sorted layout.

    Raises:
        ValueError: If the header is malformed.
    """
    header = safetensors_header(path)
    layout = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: tensor {name!r} is not an object")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        if not isinstance(dtype, str) or not isinstance(shape, list):
            raise ValueError(
                f"{path}: tensor {name!r} lacks a dtype or a shape"
            )
        layout.append((name, dtype, tuple(int(d) for d in shape)))
    return tuple(sorted(layout))


def sha256_file(path: Path) -> str:
    """Hex sha256 of ``path``, read in chunks (MEFs run to tens of MB)."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Audio-video stage table, shared by the H3 exporter and the tiny AV bundle.
# One parametrised builder keeps the real and tiny signatures from drifting.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AvDims:
    """Every size an audio-video manifest depends on."""

    width: int
    height: int
    max_prompt_tokens: int
    pad_token_id: int
    vocab_size: int
    text_dim: int
    text_dtype: str
    video_channels: int
    audio_channels: int
    audio_cols: int
    rope_width: int
    vae_rope_width: int
    min_duration_s: float
    max_duration_s: float
    fps: int
    sample_rate: int
    samples_per_latent: int
    default_steps: int
    min_steps: int
    max_steps: int
    video_shift: float
    audio_shift: float
    # Qwen3-VL DeepStack: one vision-row tensor per tapped vision layer.
    deepstack_layers: int
    # The image encoder's packed patch width: channels * temporal_patch_size
    # * patch_size^2 (3 * 2 * 16 * 16).
    vision_patch_dim: int = 1536
    # vae_decode window: latents per call, and frames held for the next
    # call's temporal crossfade (the component's WindowLayout).
    vae_window_latents: int = 7
    vae_tail_frames: int = 5

    @property
    def video_state_cols(self) -> int:
        # Patch 1x2x2: column c*4 + ph*2 + pw.
        return self.video_channels * 4


# TODO(bojiang): source pad_token_id from encoder metadata; v2 requests are not padded.
H3_DIMS = AvDims(
    width=1344,
    height=768,
    max_prompt_tokens=H3_MAX_PROMPT_TOKENS,
    pad_token_id=151643,
    vocab_size=151936,
    text_dim=5120,
    text_dtype="bfloat16",
    video_channels=24,
    audio_channels=2,
    audio_cols=32,
    rope_width=48,
    vae_rope_width=48,
    min_duration_s=4.0,
    max_duration_s=15.0,
    fps=24,
    sample_rate=32000,
    samples_per_latent=800,
    default_steps=50,
    min_steps=1,
    max_steps=50,
    video_shift=12.0,
    audio_shift=3.0,
    deepstack_layers=3,
)


def h3_dims_for_encoder(encoder_config: Mapping[str, object]) -> AvDims:
    """:data:`H3_DIMS` with the DeepStack tap count and the prompt bound of
    the checkpoint's text encoder, read from its ``config.json``.

    The encoder graph takes one DeepStack input per
    ``vision_config.deepstack_visual_indexes`` entry, and a depth-reduced
    fixture ships fewer taps than the full model. The prompt cap is 4096,
    bounded by ``text_config.max_position_embeddings``.
    """
    vision = encoder_config["vision_config"]
    assert isinstance(vision, Mapping)
    taps = vision["deepstack_visual_indexes"]
    assert isinstance(taps, list)
    text = encoder_config["text_config"]
    assert isinstance(text, Mapping)
    max_positions = text["max_position_embeddings"]
    assert isinstance(max_positions, int)
    return replace(
        H3_DIMS,
        deepstack_layers=len(taps),
        max_prompt_tokens=min(H3_MAX_PROMPT_TOKENS, max_positions),
    )


def av_stage_files(stage: str) -> tuple[str, str]:
    """Bundle-relative MEF and weights names of a compiled AV stage."""
    return f"{stage}.mef", f"{stage}.weights.safetensors"


def av_stage_signatures(
    d: AvDims,
) -> dict[str, tuple[list[StageInput], list[str]]]:
    """(inputs, outputs) per stage, keyed by ``H3_STAGE_ORDER`` names."""
    f32, i64, i32, u32 = "float32", "int64", "int32", "uint32"
    vcols, acols = d.video_state_cols, d.audio_cols
    rows: tuple[str, list[int]] = (d.text_dtype, [-1, d.text_dim])

    def inp(
        name: str,
        kind: str,
        dtype: str,
        shape: list[int],
        *,
        host: bool = False,
        source: OutputRef | None = None,
    ) -> StageInput:
        return StageInput(name, kind, dtype, shape, host=host, source=source)

    return {
        "h3_vision_encoder": (
            [
                inp(
                    "pixel_values",
                    KIND_PIXEL_VALUES,
                    f32,
                    [-1, d.vision_patch_dim],
                ),
                inp("pos_weights", KIND_VISION_POS_WEIGHTS, f32, [4, -1, 1]),
                inp("pos_indices", KIND_VISION_POS_INDICES, i64, [4, -1]),
                inp("rot_pos_ids", KIND_VISION_ROT_POS_IDS, i32, [-1, 2]),
                inp(
                    "max_grid_size",
                    KIND_VISION_MAX_GRID_SIZE,
                    i32,
                    [],
                    host=True,
                ),
                inp("grid_thw", KIND_IMAGE_GRID_THW, i64, [-1, 3]),
                inp("cu_seqlens", KIND_VISION_CU_SEQLENS, u32, [-1]),
                inp("max_seqlen", KIND_VISION_MAX_SEQLEN, u32, [1], host=True),
            ],
            # image_embeds, then one DeepStack row tensor per tapped layer.
            [f"output{n}" for n in range(1 + d.deepstack_layers)],
        ),
        "h3_text_encoder": (
            [
                inp("token_ids", KIND_TOKEN_IDS, i64, [-1]),
                inp("attention_bias", KIND_ATTENTION_MASK, f32, [1, 1, -1, -1]),
                inp(
                    "position_ids",
                    KIND_MROPE_POSITION_IDS,
                    i64,
                    [3, -1],
                    host=True,
                ),
                inp(
                    "image_embeds",
                    KIND_IMAGE_EMBEDS,
                    *rows,
                    source=OutputRef("h3_vision_encoder", "output0"),
                ),
                inp("image_token_indices", KIND_IMAGE_TOKEN_INDEX, i32, [-1]),
                *(
                    inp(
                        f"deepstack_embeds_{n}",
                        KIND_DEEPSTACK_EMBEDS,
                        *rows,
                        source=OutputRef("h3_vision_encoder", f"output{n + 1}"),
                    )
                    for n in range(d.deepstack_layers)
                ),
            ],
            ["output0"],
        ),
        "h3_keyframe_vae_encoder": (
            [
                # The canvas and its posterior noise; the stitch tables and
                # the checkpoint's latent statistics are baked in, and the
                # output is the clean condition rows (no consumer).
                inp(
                    "image",
                    KIND_KEYFRAME_IMAGE,
                    "uint8",
                    [d.height, d.width, 3],
                ),
                inp(
                    "eps",
                    KIND_KEYFRAME_EPS,
                    f32,
                    [d.video_channels, d.height // 16, d.width // 16],
                ),
            ],
            ["output0"],
        ),
        "denoise_compute": (
            [
                inp("video_rows", KIND_VIDEO_IMG_ROWS, f32, [-1, vcols]),
                inp("audio_rows", KIND_AUDIO_LATENTS, f32, [-1, acols]),
                inp(
                    "prompt_embeds",
                    KIND_TEXT_EMBEDS,
                    d.text_dtype,
                    [-1, d.text_dim],
                ),
                inp("row_source", KIND_ROW_SOURCE, i64, [-1]),
                inp("rope_cos", KIND_ROPE_COS, f32, [-1, d.rope_width]),
                inp("rope_sin", KIND_ROPE_SIN, f32, [-1, d.rope_width]),
                inp("combined_indices", KIND_ADALN_INDEX, i64, [-1]),
                inp("inverse_indices", KIND_TIMESTEP_INDEX, i64, [-1]),
                inp("timesteps", KIND_TIMESTEP_TABLE, f32, [-1]),
                inp("cu_seqlens", KIND_CU_SEQLENS, u32, [-1]),
                inp("max_seq_len", KIND_MAX_SEQ_LEN, u32, [1], host=True),
                inp("video_target_rows", KIND_VIDEO_TARGET_ROWS, i64, [-1]),
                inp("audio_rows_index", KIND_AUDIO_ROW_INDEX, i64, [-1]),
            ],
            ["output0", "output1"],
        ),
        "denoise_predict": (
            [
                inp("latents_video", KIND_VIDEO_LATENTS, f32, [-1, vcols]),
                inp("latents_audio", KIND_AUDIO_LATENTS, f32, [-1, acols]),
                inp(
                    "pred_video",
                    KIND_PREV_OUTPUT,
                    f32,
                    [-1, vcols],
                    source=OutputRef("denoise_compute", "output0"),
                ),
                inp(
                    "pred_audio",
                    KIND_PREV_OUTPUT,
                    f32,
                    [-1, acols],
                    source=OutputRef("denoise_compute", "output1"),
                ),
                inp("timestep_video", KIND_VIDEO_TIMESTEP, f32, [1]),
                inp("timestep_audio", KIND_AUDIO_TIMESTEP, f32, [1]),
                inp("sigma_ratio_video", KIND_VIDEO_SIGMA_RATIO, f32, [1]),
                inp("sigma_ratio_audio", KIND_AUDIO_SIGMA_RATIO, f32, [1]),
            ],
            ["output0", "output1"],
        ),
        "vae_decode": (
            [
                inp(
                    "latents",
                    KIND_VIDEO_LATENTS,
                    f32,
                    [1, d.video_channels, d.vae_window_latents, -1, -1],
                ),
                inp("tile_rows", KIND_VAE_TILE_ROWS, i64, [-1, -1]),
                inp("tile_cols", KIND_VAE_TILE_COLS, i64, [-1, -1]),
                inp("rope_cos", KIND_VAE_ROPE_COS, f32, [-1, d.vae_rope_width]),
                inp("rope_sin", KIND_VAE_ROPE_SIN, f32, [-1, d.vae_rope_width]),
                inp("row_c", KIND_VAE_ROW_C, i64, [-1]),
                inp("row_u", KIND_VAE_ROW_U, i64, [-1]),
                inp("col_c", KIND_VAE_COL_C, i64, [-1]),
                inp("col_l", KIND_VAE_COL_L, i64, [-1]),
                inp("wy", KIND_VAE_WY, f32, [-1]),
                inp("wx", KIND_VAE_WX, f32, [-1]),
                inp(
                    "prev_tail",
                    KIND_VAE_PREV_TAIL,
                    f32,
                    [1, 3, d.vae_tail_frames, -1, -1],
                ),
                inp(
                    "temporal_ramp",
                    KIND_VAE_TEMPORAL_RAMP,
                    f32,
                    [d.vae_tail_frames],
                ),
            ],
            # frames, tail (the next window's prev_tail), tail_frames.
            ["output0", "output1", "output2"],
        ),
        "audio_vae_decode": (
            [
                inp(
                    "latents",
                    KIND_AUDIO_LATENTS,
                    f32,
                    [d.audio_channels, acols, -1],
                )
            ],
            ["output0"],
        ),
    }


def h3_placeholders_for_stages(selected: Sequence[str]) -> frozenset[str]:
    """Declares omissions from the CLI selection, independently of capture.

    The text encoder component compiles both text and vision graphs, so
    selecting it requires both captures.

    Raises:
        ValueError: If the selection contains unknown or duplicate components.
    """
    expected = set(selected)
    unknown = expected - (set(H3_STAGE_ORDER) - {"h3_vision_encoder"})
    if unknown:
        raise ValueError(f"unknown H3 components: {sorted(unknown)}")
    if len(expected) != len(selected):
        raise ValueError("duplicate H3 components in --stages")
    if "h3_text_encoder" in expected:
        expected.add("h3_vision_encoder")
    return frozenset(H3_STAGE_ORDER) - expected


def build_av_manifest(
    model_id: str,
    d: AvDims,
    mef_hashes: Mapping[str, str],
    devices: Devices,
    host_plan: HostPlan,
    encoding: str = "bf16",
    *,
    placeholders: frozenset[str] = frozenset(),
    placements: Mapping[str, str] | None = None,
    external_weights: Mapping[str, Sequence[str]] | None = None,
    image_presentation: ImagePresentation | None = None,
    image_preprocess: ImagePreprocess | None = None,
) -> BundleManifest:
    """Builds a v2 AV manifest, requiring explicitly declared placeholders.

    ``placements`` overrides the default ``primary`` placement per stage name.
    ``external_weights`` carries each compiled stage's captured registry
    names (see ``Stage.external_weights``).

    Raises:
        ValueError: If a stage is missing, unknown, or both compiled and a placeholder.
    """
    expected = set(H3_STAGE_ORDER)
    if (
        set(mef_hashes) & placeholders
        or set(mef_hashes) | placeholders != expected
    ):
        raise ValueError(
            "compiled stages and explicit placeholders must partition H3 stages; "
            f"missing={sorted(expected - (set(mef_hashes) | placeholders))}, "
            f"extra={sorted((set(mef_hashes) | placeholders) - expected)}, "
            f"overlap={sorted(set(mef_hashes) & placeholders)}"
        )
    external_weights = external_weights or {}
    uncompiled = set(external_weights) - set(mef_hashes)
    if uncompiled:
        raise ValueError(
            f"external_weights names stages that are not compiled: "
            f"{sorted(uncompiled)}"
        )
    placements = placements or {}
    unknown = set(placements) - set(H3_STAGE_ORDER)
    if unknown:
        raise SystemExit(
            f"placements names unknown stages {sorted(unknown)}; "
            f"known {list(H3_STAGE_ORDER)}"
        )
    for stage_name, placement in placements.items():
        if placement not in PLACEMENTS:
            raise SystemExit(
                f"stage {stage_name!r} placement {placement!r} is not one of "
                f"{list(PLACEMENTS)}"
            )
    stages: list[Stage] = []
    signatures = av_stage_signatures(d)
    video_next = OutputRef("denoise_predict", "output0")
    audio_next = OutputRef("denoise_predict", "output1")
    video_output = OutputRef("vae_decode", "output0")
    audio_output = OutputRef("audio_vae_decode", "output0")
    binding_refs: tuple[tuple[OutputRef, Literal["video", "audio"]], ...] = (
        (video_next, "video"),
        (audio_next, "audio"),
        (video_output, "video"),
        (audio_output, "audio"),
    )
    bindings: dict[str, dict[str, Literal["video", "audio"]]] = {}
    for ref, stream in binding_refs:
        bindings.setdefault(ref.stage, {})[ref.output] = stream
    for name in H3_STAGE_ORDER:
        inputs, outputs = signatures[name]
        stage = Stage(
            name=name,
            inputs=inputs,
            outputs=outputs,
            placement=placements.get(name, PLACEMENT_PRIMARY),
            output_streams=bindings.get(name, {}),
        )
        if name in mef_hashes:
            stage.mef, stage.weights = av_stage_files(name)
            stage.mef_sha256 = mef_hashes[name]
            stage.external_weights = list(external_weights.get(name, ()))
        stages.append(stage)
    lat_h, lat_w = d.height // 16, d.width // 16
    return BundleManifest(
        schema_version=SCHEMA_V2,
        model_id=model_id,
        stages=stages,
        geometry=Geometry(
            width=d.width,
            height=d.height,
            batch_size=1,
            max_prompt_tokens=d.max_prompt_tokens,
            latent_shape=None,
            pad_token_id=d.pad_token_id,
            vocab_size=d.vocab_size,
            audio_video=AudioVideoGeometry(
                min_duration_s=d.min_duration_s,
                max_duration_s=d.max_duration_s,
                video=LatentStream(
                    dtype="float32",
                    latent_shape=[d.video_channels, -1, lat_h, lat_w],
                    state_shape=[-1, d.video_state_cols],
                    next_state=video_next,
                ),
                audio=LatentStream(
                    dtype="float32",
                    latent_shape=[d.audio_channels, d.audio_cols, -1],
                    state_shape=[-1, d.audio_cols],
                    next_state=audio_next,
                ),
            ),
        ),
        schedule=Schedule(
            default_steps=d.default_steps,
            min_steps=d.min_steps,
            max_steps=d.max_steps,
            default_guidance=0.0,
            use_empirical_mu=False,
            shift_streams=[
                ShiftStream("video", d.video_shift),
                ShiftStream("audio", d.audio_shift),
            ],
        ),
        output=AvOutput(
            video=VideoOut(
                source=video_output,
                format=VIDEO_FORMAT_F32_UNIT_BCTHW,
                fps=d.fps,
            ),
            audio=AudioOut(
                source=audio_output,
                format=AUDIO_FORMAT_F32_PLANAR,
                sample_rate=d.sample_rate,
                samples_per_latent=d.samples_per_latent,
            ),
            container=CONTAINER_MP4,
        ),
        host_plan=host_plan,
        image_presentation=image_presentation,
        image_preprocess=image_preprocess,
        encoding=encoding,
        devices=devices,
    )


def overlay_stage_manifest(
    base: Mapping[str, object],
    *,
    stage: str,
    mef_sha256: str,
    devices: Devices,
    external_weights: Sequence[str] = (),
) -> dict[str, object]:
    """The ``bundle.json`` of a one-stage overlay of ``base``.

    An overlay re-compiles ONE stage of an existing bundle (the SP-N
    denoise_compute over a complete 1-device bundle) and shares every other
    file with it. Only three things in the manifest change:

    * ``devices`` becomes the overlay's registration list (``ordinals`` =
      the ranks the stage was compiled for);
    * the overlaid stage's ``mef_sha256`` becomes the new MEF's;
    * the overlaid stage's placement: ``mesh`` only for ``denoise_compute``
      over two or more ordinals (the one stage compiled as SP), ``primary``
      otherwise. Every retained stage keeps its base placement.

    The retained MEFs were compiled against the base's device bindings, so
    the overlay must keep the base's primary ordinal first, and a retained
    ``mesh`` stage needs the base's exact ordinal list. Extra ordinals for
    the SP stage are fine. Ordinals are the logical ones the manifest stores.

    A stage the base bundle leaves as a placeholder gains the conventional
    ``mef``/``weights`` names for its new files.

    Args:
        base: The base bundle's parsed ``bundle.json``.
        stage: The stage being overlaid; must be one of
            :data:`H3_STAGE_ORDER`.
        mef_sha256: The new MEF's hex sha256.
        devices: The overlay's devices.
        external_weights: The overlaid stage's captured weight names; empty
            leaves the base's record (if any) in place.

    Returns:
        A new document; ``base`` is not modified.

    Raises:
        ValueError: If ``stage`` is not an H3 stage, the base bundle does
            not declare it, the base is not a schema v2 bundle, or
            ``devices`` is incompatible with the base's retained MEFs.
    """
    if stage not in H3_STAGE_ORDER:
        raise ValueError(
            f"stage {stage!r} is not one of {list(H3_STAGE_ORDER)}"
        )
    if base.get("schema_version") != SCHEMA_V2:
        raise ValueError(
            f"an overlay needs a schema v2 bundle, got "
            f"{base.get('schema_version')!r}"
        )
    base_devices = bundle_devices(base)
    if base_devices.api != devices.api:
        raise ValueError(
            f"the base bundle's devices are {base_devices.api}, the overlay "
            f"compiles for {devices.api}"
        )
    doc = json.loads(json.dumps(base))
    # The overlaid bundle names the device set; the single-device field a
    # pre-device-set base carries is what it replaces.
    doc.pop("device", None)
    ranks = list(devices.ordinals)
    if not ranks:
        raise ValueError("a bundle must register at least one device")
    base_ranks = list(base_devices.ordinals)
    if not base_ranks:
        raise ValueError("the base bundle registers no device ordinal")
    if ranks[0] != base_ranks[0]:
        raise ValueError(
            f"the overlay's primary ordinal {ranks[0]} differs from the base "
            f"bundle's {base_ranks[0]}; the retained MEFs are bound to it"
        )
    placement = (
        PLACEMENT_MESH
        if stage == "denoise_compute" and len(ranks) > 1
        else PLACEMENT_PRIMARY
    )
    mef_name, weights_name = av_stage_files(stage)
    found = False
    for entry in _as_list(doc["stages"], "stages"):
        st = _as_dict(entry, "stage")
        name = _as_str(st["name"], "stage name")
        if name == stage:
            found = True
            st["mef"] = st.get("mef") or mef_name
            st["weights"] = st.get("weights") or weights_name
            st["mef_sha256"] = mef_sha256
            if external_weights:
                st["external_weights"] = list(external_weights)
            st["placement"] = placement
        else:
            retained = st.setdefault("placement", PLACEMENT_PRIMARY)
            if retained == PLACEMENT_MESH and ranks != base_ranks:
                raise ValueError(
                    f"retained stage {name!r} is a mesh stage over "
                    f"{base_ranks}; the overlay registers {ranks}"
                )
    if not found:
        raise ValueError(f"the base bundle does not declare stage {stage!r}")
    doc["devices"] = devices.to_json()
    return doc


def bundle_devices(doc: Mapping[str, object]) -> Devices:
    """The device registration a ``bundle.json`` declares.

    Accepts both spellings: the mesh-era ``devices`` object (``api`` plus the
    ordinal list) and the single-device ``device`` object (``api`` plus
    ``ordinal``) that every bundle exported before the device set existed
    carries. The old form is what the bundles already on disk hold, and an
    overlay upgrades them in place; a bundle is only servable once it names
    the set, since the engine's manifest requires it.

    Args:
        doc: The parsed manifest.

    Returns:
        The devices, with a one-element ordinal list for the old form.

    Raises:
        ValueError: If the document names neither field.
    """
    raw = doc.get("devices")
    if raw is not None:
        devices = _as_dict(raw, "devices")
        return Devices(
            api=_as_str(devices["api"], "devices.api"),
            ordinals=_int_list(devices.get("ordinals")) or [],
        )
    legacy = doc.get("device")
    if legacy is None:
        raise ValueError("the manifest declares neither devices nor device")
    single = _as_dict(legacy, "device")
    ordinal = single.get("ordinal")
    return Devices(
        api=_as_str(single["api"], "device.api"),
        ordinals=(
            [ordinal]
            if isinstance(ordinal, int) and not isinstance(ordinal, bool)
            else []
        ),
    )


# ---------------------------------------------------------------------------
# Bundle validation, shared by the export tools (self-check after writing)
# and the CPU tests. V2.n tags are local diagnostic groups, not engine rule numbers.
# ---------------------------------------------------------------------------


def _as_dict(value: object, what: str) -> dict[str, object]:
    assert isinstance(value, dict), (
        f"{what} must be an object, got {type(value)}"
    )
    return value


def _as_list(value: object, what: str) -> list[object]:
    assert isinstance(value, list), (
        f"{what} must be an array, got {type(value)}"
    )
    return value


def _as_str(value: object, what: str) -> str:
    assert isinstance(value, str), f"{what} must be a string, got {type(value)}"
    return value


def _stage_input_dicts(stage: dict[str, object]) -> list[dict[str, object]]:
    return [
        _as_dict(i, "stage input")
        for i in _as_list(stage["inputs"], "stage inputs")
    ]


def _stage_kinds(stage: dict[str, object]) -> set[str]:
    return {_as_str(i["kind"], "input kind") for i in _stage_input_dicts(stage)}


def _stage_phase(stage: dict[str, object], version: int) -> str:
    """Phase derivation the engine uses: a stage consuming tokens, the image
    encoder's patch tables or the keyframe encoder's canvas runs at prefill;
    one consuming step tensors or a chained output runs per step; anything
    else runs once after the last step (the decode tail)."""
    kinds = _stage_kinds(stage)
    if kinds & {KIND_TOKEN_IDS, KIND_ATTENTION_MASK}:
        return "prefill"
    if version == SCHEMA_V2 and kinds & (
        _VISION_PREFILL_KINDS | _KEYFRAME_PREFILL_KINDS
    ):
        return "prefill"
    step_kinds = _V1_STEP_KINDS if version == SCHEMA_V1 else _V2_STEP_KINDS
    if kinds & step_kinds:
        return "step"
    return "final"


def _int_list(value: object) -> list[int] | None:
    if isinstance(value, list) and all(
        isinstance(v, int) and not isinstance(v, bool) for v in value
    ):
        return [int(v) for v in value]
    return None


def validate_bundle_dir(bundle_dir: Path) -> list[str]:
    """Structural validation of an on-disk bundle. Returns problems, empty
    when the bundle is well-formed. Mirrors the checks the engine applies at
    boot (schema fields, sha binding, const-by-convention files, the phase
    partition) so a bad export fails at export time, not at serving time."""
    problems: list[str] = []
    manifest_path = bundle_dir / BUNDLE_MANIFEST_NAME
    if not manifest_path.is_file():
        return [f"missing {BUNDLE_MANIFEST_NAME}"]
    doc = _as_dict(json.loads(manifest_path.read_text()), "manifest")

    required = (
        "schema_version",
        "model_id",
        "stages",
        "geometry",
        "schedule",
        "encoding",
        "devices",
    )
    problems.extend(
        f"manifest missing {key!r}" for key in required if key not in doc
    )
    if problems:
        return problems
    version = doc["schema_version"]
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        return [
            f"schema_version {version} is not one of "
            f"{list(SUPPORTED_SCHEMA_VERSIONS)}"
        ]
    assert isinstance(version, int)
    v2 = version == SCHEMA_V2
    if doc["encoding"] not in ("bf16", "int8_w8a8"):
        problems.append(f"unknown encoding {doc['encoding']!r}")
    if not (bundle_dir / MAIN_WEIGHTS_DIR / "empty.safetensors").is_file():
        problems.append(
            f"missing {MAIN_WEIGHTS_DIR}/empty.safetensors (the boot shim)"
        )
    if not v2 and doc.get("output") is not None:
        problems.append("output requires schema_version 2")
    if v2 and doc.get("output") is None:
        problems.append("V2.1: output is required")
    if not v2 and doc.get("host_plan") is not None:
        problems.append("host_plan requires schema_version 2")
    if v2 and doc.get("host_plan") is None:
        problems.append("V2.1: host_plan is required")
    if not v2 and doc.get("image_presentation") is not None:
        problems.append("image_presentation requires schema_version 2")
    if not v2 and doc.get("image_preprocess") is not None:
        problems.append("image_preprocess requires schema_version 2")

    stages = [_as_dict(s, "stage") for s in _as_list(doc["stages"], "stages")]
    if not stages:
        problems.append("no stages")
    stage_names = [s.get("name") for s in stages]
    for name in sorted(
        {n for n in stage_names if stage_names.count(n) > 1}, key=str
    ):
        problems.append(f"duplicate stage name {name!r}")
    ordinals = _check_devices(_as_dict(doc["devices"], "devices"), problems)
    phases = [_stage_phase(s, version) for s in stages]
    for stage, phase in zip(stages, phases, strict=True):
        _check_stage(bundle_dir, stage, phase, version, len(ordinals), problems)

    # Phase partition: prefill stages first, then step stages, then the
    # final tail — the order the interpreter dispatches in.
    tag = "V2.4: " if v2 else ""
    order = {"prefill": 0, "step": 1, "final": 2}
    ranks = [order[p] for p in phases]
    if ranks != sorted(ranks):
        named = [(s["name"], p) for s, p in zip(stages, phases, strict=True)]
        problems.append(f"{tag}stages out of phase order: {named}")
    # Exactly one text prefill stage and at least one final stage: the
    # engine's stage interpreter asserts the same, so a two-encoder or
    # tail-less export must fail here, not at boot. A v2 bundle may add one
    # image-encode prefill, dispatched before the text encoder, and one
    # keyframe-encode prefill, dispatched after it.
    text_prefill = [
        i
        for i, stage in enumerate(stages)
        if _stage_kinds(stage) & {KIND_TOKEN_IDS, KIND_ATTENTION_MASK}
    ]
    vision_prefill = [
        i
        for i, stage in enumerate(stages)
        if _stage_kinds(stage) & _VISION_PREFILL_KINDS
    ]
    if len(text_prefill) != 1:
        problems.append(
            f"{tag}bundle needs exactly one prefill (text-encode) stage, got "
            f"{len(text_prefill)}"
        )
    if len(vision_prefill) > 1:
        problems.append(
            f"{tag}bundle declares {len(vision_prefill)} image-encode (vision "
            "prefill) stages; at most one is served"
        )
    if (
        len(vision_prefill) == 1
        and text_prefill
        and vision_prefill[0] >= text_prefill[0]
    ):
        problems.append(
            f"{tag}the image-encode stage "
            f"{stages[vision_prefill[0]]['name']!r} must be listed before the "
            f"text-encode stage {stages[text_prefill[0]]['name']!r}, since it "
            "is dispatched first"
        )
    # A v2 bundle may add one keyframe-encode prefill, dispatched after the
    # text encoder once per keyframe.
    keyframe_prefill = [
        i
        for i, stage in enumerate(stages)
        if _stage_kinds(stage) & _KEYFRAME_PREFILL_KINDS
    ]
    if len(keyframe_prefill) > 1:
        problems.append(
            f"{tag}bundle declares {len(keyframe_prefill)} keyframe-encode "
            "(prefill) stages; at most one is served"
        )
    if (
        len(keyframe_prefill) == 1
        and text_prefill
        and keyframe_prefill[0] <= text_prefill[0]
    ):
        problems.append(
            f"{tag}the keyframe-encode stage "
            f"{stages[keyframe_prefill[0]]['name']!r} must be listed after the "
            f"text-encode stage {stages[text_prefill[0]]['name']!r}, since it "
            "is dispatched after it"
        )
    if phases.count("step") == 0:
        problems.append(f"{tag}bundle needs at least one denoise (step) stage")
    if phases.count("final") == 0:
        problems.append(f"{tag}bundle needs at least one final (decode) stage")

    geometry = _as_dict(doc["geometry"], "geometry")
    for key in ("width", "height", "max_prompt_tokens", "vocab_size"):
        value = geometry.get(key)
        if not (isinstance(value, int) and value > 0):
            problems.append(f"geometry.{key} must be a positive integer")
    if v2:
        _check_v2_geometry_shape(geometry, problems)
    else:
        _check_v1_geometry(geometry, problems)
    if geometry["batch_size"] != 1:
        problems.append("bundles are batch_size 1")

    schedule = _as_dict(doc["schedule"], "schedule")
    _check_schedule(schedule, problems)
    if not v2 and schedule.get("shift_streams") is not None:
        problems.append("schedule.shift_streams requires schema_version 2")
    if v2:
        _check_v2(doc, stages, phases, geometry, schedule, problems)
    return problems


# The infix the MAX capture puts on a per-device copy of a replicated weight
# (``max.tensor.tensor.external_shard_names``): ``<name>._shard.<i>``.
SHARD_INFIX = "._shard."


def shard_base(name: str) -> str | None:
    """``name``'s base name when it is a per-device shard entry, else None."""
    base, infix, index = name.rpartition(SHARD_INFIX)
    if not infix or not base or not index.isdigit():
        return None
    return base


def collapse_replicated_shards(
    stage: str, entries: Mapping[str, _Entry]
) -> dict[str, _Entry]:
    """Stores each replicated weight once, under its base name.

    A graph that replicates a weight on every device declares it once per
    device, ``<name>._shard.<i>``; the engine's mesh loader expands a single
    on-disk ``<name>`` back into those N names, all aliasing one host buffer
    (2026-11-12T10:59Z ruling: one copy on disk, N copies in neither the
    bundle nor RAM). This is the exporter half of that contract.

    ``entries`` maps a tensor name to whatever the caller stores; this module
    never looks inside a value, it only compares the copies byte for byte.

    Raises:
        SystemExit: If a group's shards are not byte-identical, do not number
            ``0..N-1``, or collide with a tensor of the base name.
    """
    groups: dict[str, dict[int, _Entry]] = {}
    out: dict[str, _Entry] = {}
    for name, value in entries.items():
        base = shard_base(name)
        if base is None:
            out[name] = value
            continue
        index = int(name.rpartition(SHARD_INFIX)[2])
        groups.setdefault(base, {})[index] = value
    for base, shards in groups.items():
        if base in out:
            raise SystemExit(
                f"stage {stage!r}: weights {base!r} and its per-device "
                f"copies {base}{SHARD_INFIX}* are both present"
            )
        devices = sorted(shards)
        if devices != list(range(len(devices))):
            raise SystemExit(
                f"stage {stage!r}: {base!r} has device copies {devices}, "
                f"which do not number 0..{len(devices) - 1}"
            )
        first = devices[0]
        reference = shards[first]
        for device in devices[1:]:
            if shards[device] != reference:
                raise SystemExit(
                    f"stage {stage!r}: {base!r} differs between device "
                    f"{first} and device {device}; only a replicated (byte-"
                    f"identical) weight can be stored once, and a genuinely "
                    f"sharded tensor is not supported yet"
                )
        out[base] = reference
    return out


def _check_devices(
    devices: dict[str, object], problems: list[str]
) -> list[int]:
    """Checks ``devices`` and returns the ordinal list it names (empty when
    malformed, so downstream placement checks stay quiet)."""
    api = devices.get("api")
    if api not in ("cuda", "hip", "metal", "cpu"):
        problems.append(
            f"devices.api must be 'cuda', 'hip', or 'metal' "
            f"(or 'cpu' for fixtures; got {api!r})"
        )
    ordinals = _int_list(devices.get("ordinals"))
    if not ordinals:
        problems.append("devices.ordinals must be a non-empty list of integers")
        return []
    if any(o < 0 for o in ordinals):
        problems.append(f"devices.ordinals {ordinals} names a negative ordinal")
    if len(set(ordinals)) != len(ordinals):
        problems.append(f"devices.ordinals {ordinals} repeats an ordinal")
    return ordinals


def _check_stage(
    bundle_dir: Path,
    stage: dict[str, object],
    phase: str,
    version: int,
    n_devices: int,
    problems: list[str],
) -> None:
    v2 = version == SCHEMA_V2
    name = _as_str(stage["name"], "stage name")
    placement = stage.get("placement")
    if placement not in PLACEMENTS:
        problems.append(
            f"{name}: placement must be one of {list(PLACEMENTS)} "
            f"(got {placement!r})"
        )
    elif placement == PLACEMENT_MESH and n_devices < 2:
        problems.append(
            f"{name}: placement 'mesh' needs two or more devices; the "
            f"bundle registers {n_devices}"
        )
    artifacts = [stage.get(k) for k in ("mef", "mef_sha256", "weights")]
    present = [a is not None for a in artifacts]
    if present[1]:
        digest = stage["mef_sha256"]
        if not (
            isinstance(digest, str)
            and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest)
        ):
            problems.append(
                f"{name}: mef_sha256 must be 64 lowercase hex characters"
            )
    if all(present):
        mef_rel = _as_str(stage["mef"], "stage mef")
        mef = bundle_dir / mef_rel
        if not mef.is_file():
            problems.append(f"{name}: missing MEF {mef_rel}")
        elif sha256_file(mef) != stage["mef_sha256"]:
            problems.append(f"{name}: mef_sha256 does not match {mef_rel}")
        weights = _as_str(stage["weights"], "stage weights")
        if not (bundle_dir / weights).is_file():
            problems.append(f"{name}: missing weights {weights}")
    elif not v2:
        problems.append(
            f"{name}: a placeholder stage requires schema_version 2"
        )
    elif any(present):
        problems.append(f"V2.2: stage '{name}' declares a partial artifact")
    bindings = stage.get("output_streams", {})
    if not isinstance(bindings, dict):
        problems.append(f"{name}: output_streams must be an object")
    else:
        if bindings and not v2:
            problems.append(f"{name}: output_streams requires schema_version 2")
        for output, stream in bindings.items():
            if output not in _as_list(stage["outputs"], "stage outputs"):
                problems.append(
                    f"{name}: output_streams names undeclared output {output!r}"
                )
            if stream not in ("video", "audio"):
                problems.append(
                    f"{name}: output_streams[{output!r}] = {stream!r} must be video or audio"
                )
    for inp in _stage_input_dicts(stage):
        _check_input(bundle_dir, name, phase, inp, version, problems)
    if not _as_list(stage["outputs"], "stage outputs"):
        problems.append(f"{name}: no outputs")


def _check_input(
    bundle_dir: Path,
    stage: str,
    phase: str,
    inp: dict[str, object],
    version: int,
    problems: list[str],
) -> None:
    v2 = version == SCHEMA_V2
    kind = _as_str(inp["kind"], "input kind")
    input_name = _as_str(inp["name"], "input name")
    where = f"{stage}.{input_name}"
    if kind not in (INPUT_KINDS_V2 if v2 else INPUT_KINDS_V1):
        if kind in (_V1_ONLY_KINDS if v2 else _V2_ONLY_KINDS):
            suffix = (
                "is not allowed under schema_version 2"
                if v2
                else "requires schema_version 2"
            )
            problems.append(f"{where}: input kind {kind!r} {suffix}")
        else:
            problems.append(f"{stage}: unknown input kind {kind!r}")
    if inp["dtype"] not in MANIFEST_DTYPES:
        problems.append(f"{stage}: unknown dtype {inp['dtype']!r}")
    if kind == KIND_CONST:
        data = bundle_dir / CONST_DIR / f"{input_name}.bin"
        if not data.is_file():
            problems.append(
                f"{stage}: const input {input_name!r} has no "
                f"{CONST_DIR}/{input_name}.bin"
            )

    shape = _int_list(inp["shape"])
    if shape is None:
        problems.append(f"{where}: shape must be a list of integers")
        shape = []
    if math.prod(d for d in shape if d >= 0) > _I32_MAX:
        problems.append(f"{where}: static dims overflow i32")
    if v2:
        if any(d < -1 for d in shape):
            problems.append(f"V2.3: {where}: shape {shape} has a dim < -1")
        if kind == KIND_CONST and -1 in shape:
            problems.append(f"V2.3: {where}: const input has a dynamic dim")
        if kind == KIND_PREV_OUTPUT and inp.get("source") is None:
            problems.append(f"V2.6: {where}: prev_output has no source")
        if kind not in _SOURCE_KINDS and inp.get("source") is not None:
            problems.append(
                f"V2.6: {where}: source is only allowed on prev_output, "
                "image_embeds and deepstack_embeds"
            )
        if kind in _V2_STEP_ONLY_KINDS and phase != "step":
            problems.append(
                f"V2.5: {where}: {kind} is legal in step stages only"
            )
        if kind in _V2_FINAL_ONLY_KINDS and phase != "final":
            problems.append(
                f"V2.5: {where}: {kind} is legal in final stages only"
            )
        if kind in _V2_PREFILL_ONLY_KINDS and phase != "prefill":
            problems.append(
                f"V2.5: {where}: {kind} is legal in prefill stages only"
            )
        if kind in _STREAM_KINDS and phase == "prefill":
            problems.append(f"V2.5: {where}: {kind} is not legal at prefill")
    else:
        if any(d < 0 for d in shape):
            problems.append(f"{where}: negative dim requires schema_version 2")
        if inp.get("source") is not None:
            problems.append(f"{where}: source requires schema_version 2")


def _check_v1_geometry(
    geometry: dict[str, object], problems: list[str]
) -> None:
    if geometry.get("audio_video") is not None:
        problems.append("geometry.audio_video requires schema_version 2")
    latent_shape = geometry.get("latent_shape")
    if latent_shape is None:
        problems.append("geometry.latent_shape is required in schema_version 1")
        return
    latent_shape = _as_list(latent_shape, "latent_shape")
    if any(type(d) is not int or d <= 0 for d in latent_shape):
        problems.append("latent_shape dimensions must be positive integers")
    if len(latent_shape) != 3 or latent_shape[0] != geometry["batch_size"]:
        problems.append(
            f"latent_shape {latent_shape} is not [batch, seq, channels]"
        )


def _check_v2_geometry_shape(
    geometry: dict[str, object], problems: list[str]
) -> None:
    if geometry.get("latent_shape") is not None:
        problems.append(
            "V2.1: geometry.latent_shape is not allowed under schema_version 2"
        )
    if geometry.get("audio_video") is None:
        problems.append("V2.1: geometry.audio_video is required")


def _check_schedule(schedule: dict[str, object], problems: list[str]) -> None:
    def step_bound(key: str) -> int:
        value = schedule[key]
        assert isinstance(value, int), f"schedule {key} must be an int"
        return value

    if not (
        0
        < step_bound("min_steps")
        <= step_bound("default_steps")
        <= step_bound("max_steps")
    ):
        problems.append("schedule step bounds are inconsistent")
    if step_bound("max_steps") > MAX_DIFFUSION_STEPS:
        problems.append(
            f"max_steps ({step_bound('max_steps')}) exceeds MAX_DIFFUSION_STEPS ({MAX_DIFFUSION_STEPS})"
        )
    guidance = schedule.get("default_guidance")
    if not (
        isinstance(guidance, (int, float))
        and not isinstance(guidance, bool)
        and math.isfinite(_f32(guidance))
    ):
        problems.append(f"default_guidance ({guidance!r}) must be finite")
    # Engine parity (DiffusionParams::validate): the terminal rescale
    # divides by (1 - last_sigma), so a terminal outside (0, 1) or a
    # one-step schedule yields NaN/inf sigmas served as garbage images.
    terminal = schedule.get("shift_terminal")
    if terminal is not None:
        assert isinstance(terminal, (int, float)), (
            "schedule shift_terminal must be a number"
        )
        if not 0.0 < terminal < 1.0:
            problems.append(
                f"shift_terminal ({terminal}) must lie strictly inside (0, 1)"
            )
        if step_bound("min_steps") < 2:
            problems.append(
                f"shift_terminal requires min_steps >= 2 (got "
                f"{step_bound('min_steps')}): a one-step schedule's "
                "terminal rescale is degenerate"
            )


def _check_ref(
    ref: object,
    what: str,
    rule: str,
    names: list[str],
    phases: list[str],
    outputs: dict[str, list[object]],
    want_phase: str,
    before: int | None,
    problems: list[str],
) -> None:
    """Resolves ``ref`` to a declared output of a ``want_phase`` stage, and
    (when ``before`` is set) of a stage strictly earlier than that index."""
    if not isinstance(ref, dict) or not all(
        isinstance(ref.get(k), str) for k in ("stage", "output")
    ):
        problems.append(f"{rule}: {what} must be {{stage, output}} strings")
        return
    stage, output = ref["stage"], ref["output"]
    if stage not in names:
        problems.append(f"{rule}: {what} names unknown stage {stage!r}")
        return
    index = names.index(stage)
    if phases[index] != want_phase:
        problems.append(
            f"{rule}: {what} stage {stage!r} is a {phases[index]} stage, "
            f"not {want_phase}"
        )
    if before is not None and index >= before:
        problems.append(
            f"{rule}: {what} stage {stage!r} is not earlier than its consumer"
        )
    if output not in outputs[stage]:
        problems.append(
            f"{rule}: {what} stage {stage!r} has no output {output!r}"
        )


def _check_v2(
    doc: dict[str, object],
    stages: list[dict[str, object]],
    phases: list[str],
    geometry: dict[str, object],
    schedule: dict[str, object],
    problems: list[str],
) -> None:
    names = [_as_str(s["name"], "stage name") for s in stages]
    outputs = {
        n: _as_list(s["outputs"], "stage outputs")
        for n, s in zip(names, stages, strict=True)
    }

    def ref(
        value: object, what: str, rule: str, phase: str, before: int | None
    ) -> None:
        _check_ref(
            value, what, rule, names, phases, outputs, phase, before, problems
        )

    # V2.6: prev_output sources.
    for index, stage in enumerate(stages):
        for inp in _stage_input_dicts(stage):
            if (
                inp["kind"] == KIND_PREV_OUTPUT
                and inp.get("source") is not None
            ):
                ref(
                    inp["source"],
                    f"{names[index]}.{inp['name']} source",
                    "V2.6",
                    "step",
                    index,
                )

    # V2.6: the image rows chain the image-encode prefill. Once a bundle
    # declares that stage every row input names it, else the encoder runs and
    # the text encoder reads zeros.
    vision = [
        i
        for i, stage in enumerate(stages)
        if _stage_kinds(stage) & _VISION_PREFILL_KINDS
    ]
    for index, stage in enumerate(stages):
        for inp in _stage_input_dicts(stage):
            if inp["kind"] not in _IMAGE_ROW_KINDS:
                continue
            where = f"{names[index]}.{inp['name']}"
            if inp.get("source") is not None:
                ref(inp["source"], f"{where} source", "V2.6", "prefill", index)
            elif vision:
                problems.append(
                    f"V2.6: {where}: the bundle declares an image-encode "
                    "stage, so every image row input names its output as "
                    "source"
                )

    streams = _check_streams(geometry, ref, problems)
    if streams is not None:
        _check_stream_consumers(stages, phases, names, streams, problems)

    _check_shift_streams(schedule, problems)

    output = doc.get("output")
    if isinstance(output, dict):
        _check_output(output, names, phases, ref, problems)
    else:
        problems.append("V2.11: output must be an object")

    av = geometry.get("audio_video")
    if isinstance(av, dict) and isinstance(output, dict):
        for key in ("video", "audio"):
            stream = av.get(key)
            section = output.get(key)
            if isinstance(stream, dict):
                _check_stream_output(
                    stream.get("next_state"),
                    key,
                    f"audio_video.{key}.next_state",
                    stages,
                    names,
                    phases,
                    problems,
                )
            if isinstance(section, dict):
                _check_stream_output(
                    section.get("source"),
                    key,
                    f"output.{key}.source",
                    stages,
                    names,
                    phases,
                    problems,
                )

    host_plan = doc.get("host_plan")
    if isinstance(host_plan, dict):
        _check_host_plan(host_plan, geometry, problems)
    elif host_plan is not None:
        problems.append("V2.12: host_plan must be an object")
    presentation = doc.get("image_presentation")
    preprocess = doc.get("image_preprocess")
    if presentation is not None and preprocess is None:
        problems.append("image_presentation requires image_preprocess")
    if preprocess is not None and presentation is None:
        problems.append("image_preprocess requires image_presentation")
    if presentation is not None:
        _check_image_presentation(presentation, geometry, problems)
    if presentation is not None and preprocess is not None:
        _check_image_preprocess(preprocess, presentation, geometry, problems)


def _check_stream_output(
    value: object,
    stream: str,
    what: str,
    stages: list[dict[str, object]],
    names: list[str],
    phases: list[str],
    problems: list[str],
) -> None:
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("output"), str)
        or value.get("stage") not in names
    ):
        return  # _check_ref reports malformed references.
    index = names.index(value["stage"])
    stage = stages[index]
    bindings = stage.get("output_streams", {})
    if (
        not isinstance(bindings, dict)
        or bindings.get(value.get("output")) != stream
    ):
        problems.append(
            f"V2.8: {what} must name an output_streams binding for {stream}"
        )
    kinds = _stage_kinds(stage)
    kind = KIND_VIDEO_LATENTS if stream == "video" else KIND_AUDIO_LATENTS
    if kind not in kinds and not (
        stream == "video"
        and phases[index] == "step"
        and KIND_VIDEO_IMG_ROWS in kinds
    ):
        problems.append(
            f"V2.8: {what} must name a consumer of the {stream} stream"
        )


def _f32(value: float) -> float:
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _check_host_plan(
    plan: dict[str, object], geometry: dict[str, object], problems: list[str]
) -> None:
    """The engine's ``validate_host_plan``."""
    aug = plan.get("imgvid_cond_noise_aug")
    if not (
        isinstance(aug, (int, float))
        and not isinstance(aug, bool)
        and math.isfinite(aug)
        and 0 < aug <= 1
        and 0 < _f32(aug) <= 1
    ):
        problems.append(
            "host_plan.imgvid_cond_noise_aug must be finite with 0 < aug <= 1 "
            "before and after f32 narrowing, "
            f"got {aug!r}"
        )
    vae = plan.get("vae")
    if not isinstance(vae, dict):
        problems.append("host_plan.vae must be an object")
        return
    for theta in (plan.get("dit_rope_theta"), vae.get("rope_theta")):
        if not (
            isinstance(theta, (int, float))
            and not isinstance(theta, bool)
            and math.isfinite(_f32(theta))
            and _f32(theta) > 0
        ):
            problems.append("host_plan rope thetas must be finite and > 0")
    ints: dict[str, int] = {}
    for key in (
        "clip_frames",
        "token_drop",
        "temporal_stride",
        "spatial_stride",
        "tile_px",
        "tile_overlap_min_px",
        "rope_dim",
        "suffix_tokens",
    ):
        value = vae.get(key)
        if not (isinstance(value, int) and value >= 0):
            problems.append(f"host_plan.vae.{key} must be an integer >= 0")
            return
        ints[key] = value
    stride = ints["spatial_stride"]
    if min(ints["clip_frames"], ints["temporal_stride"], stride) == 0:
        problems.append(
            "host_plan.vae clip_frames, temporal_stride and spatial_stride "
            "must be > 0"
        )
        return
    tokens_per_clip = (
        ints["clip_frames"] + ints["temporal_stride"] - 1
    ) // ints["temporal_stride"]
    if ints["token_drop"] >= tokens_per_clip:
        problems.append(
            f"host_plan.vae.token_drop ({ints['token_drop']}) must be below ceil(clip_frames / temporal_stride) ({tokens_per_clip})"
        )
    if ints["suffix_tokens"] != 5:
        problems.append(
            "host_plan.vae.suffix_tokens must be 5 (four registers and cls)"
        )
    tile, overlap = ints["tile_px"], ints["tile_overlap_min_px"]
    if tile == 0 or overlap >= tile or tile % stride or overlap % stride:
        problems.append(
            "host_plan.vae tile_px and tile_overlap_min_px must be multiples "
            "of spatial_stride with overlap < tile"
        )
    if ints["rope_dim"] == 0 or ints["rope_dim"] % 6:
        problems.append(
            "host_plan.vae.rope_dim must be a positive multiple of 6"
        )
    for key in ("width", "height"):
        value = geometry.get(key)
        if isinstance(value, int) and value % stride:
            problems.append(
                f"geometry.{key} is not a multiple of "
                "host_plan.vae.spatial_stride"
            )


def _check_image_presentation(
    value: object, geometry: dict[str, object], problems: list[str]
) -> None:
    """The engine's ``validate_image_presentation``."""
    if not isinstance(value, dict):
        problems.append("image_presentation must be an object")
        return
    vocab = geometry.get("vocab_size")
    max_prompt = geometry.get("max_prompt_tokens")
    if not isinstance(vocab, int) or not isinstance(max_prompt, int):
        return  # the geometry check reports these.

    def token(v: object) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and 0 <= v < vocab

    markers = [
        value.get(k) for k in ("block_start_id", "pad_id", "block_end_id")
    ]
    if not all(token(m) for m in markers):
        problems.append(
            "image_presentation block_start_id, pad_id and block_end_id must "
            f"be token ids below vocab_size ({vocab}), got {markers}"
        )
        return
    if len(set(markers)) != 3:
        problems.append(
            "image_presentation block_start_id, pad_id and block_end_id must "
            f"be distinct, got {markers}"
        )
    pads = value.get("pads_per_image")
    if not (isinstance(pads, int) and not isinstance(pads, bool) and pads > 0):
        problems.append(
            f"image_presentation.pads_per_image must be an integer > 0, got {pads!r}"
        )
        return
    labels = value.get("labels")
    if (
        not isinstance(labels, list)
        or not labels
        or not all(
            isinstance(label, list) and label and all(token(t) for t in label)
            for label in labels
        )
    ):
        problems.append(
            "image_presentation.labels must be a non-empty list of non-empty "
            f"token id lists below vocab_size ({vocab})"
        )
        return
    # A marker inside a label would make the built prompt's blocks ambiguous
    # to the executor, which finds them by these ids.
    for index, label in enumerate(labels):
        hit = next((t for t in label if t in markers), None)
        if hit is not None:
            problems.append(
                f"image_presentation.labels[{index}] holds {hit}, one of "
                f"block_start_id, pad_id and block_end_id {markers}; labels "
                "must not contain them"
            )
            break
    rows = sum(len(label) + pads + 2 for label in labels)
    if rows >= max_prompt:
        problems.append(
            f"image_presentation needs {rows} prompt rows for {len(labels)} "
            f"images, leaving no room under max_prompt_tokens ({max_prompt})"
        )


def _check_image_preprocess(
    value: object,
    presentation: object,
    geometry: dict[str, object],
    problems: list[str],
) -> None:
    """The engine's ``ImagePreprocess`` parse (``deny_unknown_fields``, field
    types), its ``validate_image_preprocess``, and the profiles its executor
    binds."""
    if not isinstance(value, dict):
        problems.append("image_preprocess must be an object")
        return
    unknown = sorted(set(value) - _IMAGE_PREPROCESS_KEYS)
    if unknown:
        problems.append(f"image_preprocess has unknown fields {unknown}")
    missing = sorted(_IMAGE_PREPROCESS_KEYS - set(value))
    if missing:
        problems.append(f"image_preprocess is missing fields {missing}")
    for key, top in _IMAGE_PREPROCESS_INTS.items():
        v = value.get(key)
        if isinstance(v, int) and not isinstance(v, bool) and v > top:
            problems.append(
                f"image_preprocess.{key} {v} does not fit its type (max {top})"
            )

    def positive(v: object) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and v > 0

    def finite(v: object) -> bool:
        return (
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
        )

    profile = value.get("profile")
    if not (isinstance(profile, str) and profile):
        problems.append("image_preprocess.profile must not be empty")
    elif profile not in IMAGE_PREPROCESS_PROFILES:
        problems.append(
            f"image_preprocess.profile {profile!r} names no image "
            f"preprocessor; known: {sorted(IMAGE_PREPROCESS_PROFILES)}"
        )
    for key in (
        "patch_size",
        "merge_size",
        "temporal_patch_size",
        "num_position_embeddings",
    ):
        if not positive(value.get(key)):
            problems.append(f"image_preprocess.{key} must be > 0")
    lo, hi = value.get("min_pixels"), value.get("max_pixels")
    if not (
        isinstance(lo, int)
        and isinstance(hi, int)
        and positive(lo)
        and lo <= hi
    ):
        problems.append(
            f"image_preprocess min_pixels {lo!r} and max_pixels {hi!r} must "
            "satisfy 0 < min_pixels <= max_pixels"
        )

    def narrowed(v: object) -> float | None:
        """``v`` as f32, if it is finite both before and after narrowing."""
        if not (isinstance(v, (int, float)) and finite(v)):
            return None
        value32 = _f32(v)
        return value32 if math.isfinite(value32) else None

    mean, std = value.get("image_mean"), value.get("image_std")
    if not (
        isinstance(mean, list)
        and len(mean) == 3
        and all(a is not None for a in map(narrowed, mean))
    ):
        problems.append(
            f"image_preprocess.image_mean {mean!r} must be 3 finite numbers"
        )
    if not (
        isinstance(std, list)
        and len(std) == 3
        and all(a is not None and a != 0 for a in map(narrowed, std))
    ):
        problems.append(
            f"image_preprocess.image_std {std!r} must be 3 finite non-zero "
            "numbers"
        )
    factor = value.get("rescale_factor")
    rescale = narrowed(factor)
    if not (rescale is not None and rescale > 0):
        problems.append(
            f"image_preprocess.rescale_factor {factor!r} must be finite and > 0"
        )
    patch, merge = value.get("patch_size"), value.get("merge_size")
    width, height = geometry.get("width"), geometry.get("height")
    if not (
        isinstance(patch, int)
        and isinstance(merge, int)
        and positive(patch)
        and positive(merge)
        and isinstance(width, int)
        and isinstance(height, int)
        and isinstance(presentation, dict)
    ):
        return  # reported above, or by the geometry and presentation checks.
    cell = patch * merge
    if width % cell or height % cell:
        problems.append(
            f"canvas {width}x{height} is not a multiple of image_preprocess's "
            f"merged patch (patch_size {patch} * merge_size {merge})"
        )
        return
    tokens = (width // cell) * (height // cell)
    pads = presentation.get("pads_per_image")
    if pads != tokens:
        problems.append(
            f"image_presentation.pads_per_image {pads!r} is not the {tokens} "
            f"merged patches image_preprocess cuts the {width}x{height} "
            "canvas into"
        )


# (ref, what, rule, want_phase, before_index) -> appends problems.
_RefCheck = Callable[[object, str, str, str, int | None], None]


@dataclass
class _Stream:
    dtype: str
    latent_shape: list[int]
    state_shape: list[int]


def _check_streams(
    geometry: dict[str, object], ref: _RefCheck, problems: list[str]
) -> dict[str, _Stream] | None:
    av = geometry.get("audio_video")
    if not isinstance(av, dict):
        return None
    lo, hi = av.get("min_duration_s"), av.get("max_duration_s")
    if not (
        isinstance(lo, (int, float))
        and isinstance(hi, (int, float))
        and not isinstance(lo, bool)
        and not isinstance(hi, bool)
        and math.isfinite(lo)
        and math.isfinite(hi)
        and 0 < lo <= hi
    ):
        problems.append(
            f"V2.10: duration bounds must be finite with 0 < min <= max, got "
            f"{lo!r}, {hi!r}"
        )

    width, height = geometry.get("width"), geometry.get("height")
    valid_canvas = all(type(v) is int and v > 0 for v in (width, height))
    if not valid_canvas:
        return None
    assert isinstance(width, int) and isinstance(height, int)
    if width % 32 or height % 32:
        problems.append(
            f"V2.7: width/height must be multiples of 32, got {width}x{height}"
        )
    streams: dict[str, _Stream] = {}
    next_states: list[tuple[str, object]] = []
    for key in ("video", "audio"):
        raw = av.get(key)
        if not isinstance(raw, dict):
            problems.append(f"V2.7: audio_video.{key} is missing")
            continue
        next_states.append((key, raw.get("next_state")))
        dtype = raw.get("dtype")
        latent = _int_list(raw.get("latent_shape"))
        state = _int_list(raw.get("state_shape"))
        if dtype not in STREAM_DTYPES:
            problems.append(
                f"V2.7: {key}.dtype {dtype!r} is not float32/bfloat16"
            )
        if latent is None or state is None:
            problems.append(f"V2.7: {key} shapes must be integer lists")
            continue
        if key == "video":
            ok = (
                len(latent) == 4
                and latent[0] > 0
                and latent[1] == -1
                and latent[2:] == [height // 16, width // 16]
            )
            if latent and latent[0] * 4 > (1 << 63) - 1:
                problems.append(
                    f"V2.7: video.latent_shape channels ({latent[0]}) overflow the patchified state width (4x)"
                )
            state_ok = len(latent) == 4 and state == [-1, 4 * latent[0]]
        else:
            ok = (
                len(latent) == 3
                and latent[0] > 0
                and latent[1] > 0
                and latent[2] == -1
            )
            state_ok = len(latent) == 3 and state == [-1, latent[1]]
        if not ok:
            problems.append(
                f"V2.7: {key}.latent_shape {latent} does not match the "
                f"canvas {width}x{height}"
            )
        if not state_ok:
            problems.append(f"V2.7: {key}.state_shape {state} is wrong")
        if isinstance(dtype, str):
            streams[key] = _Stream(dtype, latent, state)
    for key, nxt in next_states:
        ref(nxt, f"{key}.next_state", "V2.7", "step", None)
    if len(next_states) == 2 and next_states[0][1] == next_states[1][1]:
        problems.append("V2.7: the two streams share one next_state")
    return streams if len(streams) == 2 else None


def _check_stream_consumers(
    stages: list[dict[str, object]],
    phases: list[str],
    names: list[str],
    streams: dict[str, _Stream],
    problems: list[str],
) -> None:
    step_users = {"video": 0, "audio": 0}
    final_users = {"video": 0, "audio": 0}
    for name, stage, phase in zip(names, stages, phases, strict=True):
        seen: set[str] = set()
        for inp in _stage_input_dicts(stage):
            key = _STREAM_KINDS.get(_as_str(inp["kind"], "input kind"))
            shape = _int_list(inp["shape"])
            if key is None or shape is None:
                continue
            seen.add(key)
            stream = streams[key]
            where = f"{name}.{inp['name']}"
            if inp["dtype"] != stream.dtype:
                problems.append(
                    f"V2.8: {where}: dtype {inp['dtype']} != {key} stream "
                    f"dtype {stream.dtype}"
                )
            if phase == "step" and shape != stream.state_shape:
                problems.append(
                    f"V2.8: {where}: shape {shape} != state_shape "
                    f"{stream.state_shape}"
                )
            if phase == "final":
                core = list(shape)
                while len(core) > len(stream.latent_shape) and core[0] == 1:
                    core.pop(0)
                if len(core) != len(stream.latent_shape) or any(
                    -1 not in (d, s) and d != s
                    for d, s in zip(core, stream.latent_shape, strict=False)
                ):
                    problems.append(
                        f"V2.8: {where}: shape {shape} does not fit "
                        f"latent_shape {stream.latent_shape}"
                    )
        for key in seen:
            if phase == "step":
                step_users[key] += 1
            elif phase == "final":
                final_users[key] += 1
    for key in ("video", "audio"):
        if step_users[key] < 1 or final_users[key] != 1:
            problems.append(
                f"V2.8: the {key} stream needs >= 1 step consumer and exactly "
                f"one final consumer, got {step_users[key]} and "
                f"{final_users[key]}"
            )


def _shifted_rectified_flow_sigmas(shift: float, steps: int) -> list[float]:
    # Python otherwise keeps f64 intermediates that the Rust/torch grid rounds.
    delta = _f32(-1.0 / steps)
    scale, scale_minus_one = _f32(shift), _f32(shift - 1.0)
    sigmas = []
    for i in range(steps + 1):
        sigma = (
            _f32(1.0 + delta * i)
            if i < (steps + 1) // 2
            else _f32(-delta * (steps - i))
        )
        numerator = _f32(scale * sigma)
        denominator = _f32(1.0 + _f32(scale_minus_one * sigma))
        sigmas.append(
            _f32(numerator / denominator)
            if denominator != 0.0
            else math.nan
            if numerator == 0.0
            else math.inf
        )
    return sigmas


def _is_valid_rectified_flow_grid(sigmas: list[float], steps: int) -> bool:
    return (
        len(sigmas) == steps + 1
        and all(math.isfinite(s) for s in sigmas)
        and all(a > b for a, b in pairwise(sigmas))
        and 1.0 - _F32_EPSILON <= sigmas[0] <= 1.0
        and sigmas[-1] == 0.0
    )


def _check_shift_streams(
    schedule: dict[str, object], problems: list[str]
) -> None:
    raw = schedule.get("shift_streams")
    if raw is None:
        problems.append("V2.1: schedule.shift_streams is required")
        return
    lo, hi = schedule.get("min_steps"), schedule.get("max_steps")
    valid_steps = (
        type(lo) is int
        and type(hi) is int
        and 0 < lo <= hi <= MAX_DIFFUSION_STEPS
    )
    before = len(problems)
    entries = raw if isinstance(raw, list) else []
    shift_names: list[object] = []
    for entry in entries:
        entry = entry if isinstance(entry, dict) else {}
        name, shift = entry.get("name"), entry.get("shift")
        shift_names.append(name)
        if not isinstance(name, str) or not name:
            problems.append(
                "V2.9: shift stream names must be non-empty strings"
            )
        if not (
            isinstance(shift, (int, float))
            and not isinstance(shift, bool)
            and math.isfinite(shift)
            and shift > 0
        ):
            problems.append(
                f"V2.9: shift stream {name!r} shift {shift!r} is bad"
            )
    if not entries:
        problems.append("V2.9: shift_streams must be non-empty")
    if len(set(map(str, shift_names))) != len(shift_names):
        problems.append("V2.9: shift stream names must be unique")
    if set(map(str, shift_names)) != {"video", "audio"}:
        problems.append(
            f"V2.9: shift stream names {shift_names} must be exactly "
            "['video', 'audio']"
        )
    # An absent flag deserializes as true in the engine.
    if schedule.get("use_empirical_mu", True):
        problems.append("V2.9: shift_streams excludes use_empirical_mu")
    if schedule.get("shift_terminal") is not None:
        problems.append("V2.9: shift_streams excludes shift_terminal")

    if len(problems) != before or not valid_steps:
        return
    assert isinstance(lo, int) and isinstance(hi, int)
    for entry in entries:
        assert isinstance(entry, dict)
        shift = entry["shift"]
        assert isinstance(shift, (int, float))
        for steps in range(lo, hi + 1):
            sigmas = _shifted_rectified_flow_sigmas(shift, steps)
            if not _is_valid_rectified_flow_grid(sigmas, steps):
                problems.append(
                    f"V2.9: shift stream {entry['name']!r} shift {shift!r} at {steps} steps must produce exactly steps + 1 finite, strictly descending f32 sigmas starting within one f32 epsilon below 1 and ending at 0"
                )
                break


def _check_output(
    output: dict[str, object],
    names: list[str],
    phases: list[str],
    ref: _RefCheck,
    problems: list[str],
) -> None:
    if output.get("container") != CONTAINER_MP4:
        problems.append("V2.11: output.container must be mp4")
    video = output.get("video")
    audio = output.get("audio")
    sources: list[object] = []
    for key, section in (("video", video), ("audio", audio)):
        if not isinstance(section, dict):
            problems.append(f"V2.11: output.{key} is missing")
            continue
        expected_format = (
            VIDEO_FORMAT_F32_UNIT_BCTHW
            if key == "video"
            else AUDIO_FORMAT_F32_PLANAR
        )
        if section.get("format") != expected_format:
            problems.append(
                f"V2.11: output.{key}.format must be {expected_format}"
            )
        sources.append(section.get("source"))
        ref(
            section.get("source"),
            f"output.{key}.source",
            "V2.11",
            "final",
            None,
        )
        for field in (
            ("fps",)
            if key == "video"
            else ("sample_rate", "samples_per_latent")
        ):
            value = section.get(field)
            if not (isinstance(value, int) and value > 0):
                problems.append(f"V2.11: output.{key}.{field} must be > 0")
    if isinstance(audio, dict):
        rate, per = audio.get("sample_rate"), audio.get("samples_per_latent")
        if (
            isinstance(rate, int)
            and isinstance(per, int)
            and per > 0
            and rate % per
        ):
            problems.append(
                f"V2.11: sample_rate {rate} is not a multiple of "
                f"samples_per_latent {per}"
            )
    referenced = [
        s["stage"] for s in sources if isinstance(s, dict) and "stage" in s
    ]
    for name, phase in zip(names, phases, strict=True):
        if phase == "final" and referenced.count(name) != 1:
            problems.append(
                f"V2.11: final stage {name!r} must be referenced by exactly "
                f"one output source, got {referenced.count(name)}"
            )


# ---------------------------------------------------------------------------
# Graph signature check: the manifest's declared stage I/O against the graphs
# the stage MEFs were compiled from. The bundle carries no graph types, so
# only the exporter can run it, with the types it captured at compile time.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorSignature:
    """One graph input or output as the graph declares it.

    ``dtype`` uses the manifest spelling; a dim is an ``int`` when static and
    the symbol name when symbolic. ``buffer`` marks a graph input that is a
    device buffer rather than a tensor -- the per-rank signal buffers a
    sequence-parallel graph appends after its manifest inputs.
    """

    dtype: str
    shape: tuple[int | str, ...]
    host: bool
    buffer: bool = False


@dataclass(frozen=True)
class GraphSignature:
    inputs: tuple[TensorSignature, ...]
    outputs: tuple[TensorSignature, ...]


def _check_tensor(
    where: str,
    dtype: object,
    shape: list[int],
    got: TensorSignature,
    problems: list[str],
) -> None:
    if dtype != got.dtype:
        problems.append(f"SIG: {where}: dtype {dtype} != graph {got.dtype}")
    if len(shape) != len(got.shape):
        problems.append(
            f"SIG: {where}: rank {len(shape)} {shape} != graph rank "
            f"{len(got.shape)} {list(got.shape)}"
        )
        return
    for axis, (want, have) in enumerate(zip(shape, got.shape, strict=True)):
        # A static manifest dim on a symbolic graph dim binds; a dynamic
        # manifest dim on a static graph dim fails at any other size.
        if isinstance(have, int) and want != have:
            problems.append(
                f"SIG: {where}: dim {axis} is {want} but the graph's is "
                f"static {have}"
            )


def check_graph_signatures(
    bundle_dir: Path,
    signatures: Mapping[str, GraphSignature],
    only: Collection[str] | None = None,
) -> list[str]:
    """Checks every compiled stage of the bundle against its graph.

    ``signatures`` is keyed by stage name. For each compiled stage this
    compares the input count, and each input's dtype, rank, static dims and
    host placement; and the output count. An output that another stage
    chains (a ``prev_output`` source) or that a latent stream takes as its
    next state must also match that consumer's dtype and shape. Returns
    problems, empty when the graphs bind.

    ``only`` restricts the per-stage comparison to the named stages; the
    consumer checks still run against whatever ``signatures`` holds. An
    overlay re-compiles one stage of an existing bundle and passes it.
    """
    doc = _as_dict(
        json.loads((bundle_dir / BUNDLE_MANIFEST_NAME).read_text()),
        "manifest",
    )
    stages = [_as_dict(s, "stage") for s in _as_list(doc["stages"], "stages")]
    # On a CPU bundle every graph tensor is a host tensor.
    check_host = bundle_devices(doc).api != "cpu"
    problems: list[str] = []
    outputs: dict[str, list[object]] = {}
    for stage in stages:
        name = _as_str(stage["name"], "stage name")
        outputs[name] = _as_list(stage["outputs"], "stage outputs")
        if stage.get("mef") is None:
            continue
        if only is not None and name not in only:
            continue
        sig = signatures.get(name)
        if sig is None:
            problems.append(f"SIG: {name}: no captured graph signature")
            continue
        inputs = _stage_input_dicts(stage)
        # A sequence-parallel graph appends one signal buffer per rank after
        # the tensors the manifest declares; the mesh loader binds those, so
        # they are not manifest inputs. Anything else is drift.
        extra = sig.inputs[len(inputs) :]
        if len(sig.inputs) < len(inputs) or not all(b.buffer for b in extra):
            problems.append(
                f"SIG: {name}: {len(inputs)} inputs != graph "
                f"{len(sig.inputs)}"
                + (
                    f" ({len(extra)} extra "
                    f"{'buffer' if all(b.buffer for b in extra) else 'tensor'}"
                    f" input(s))"
                    if extra
                    else ""
                )
            )
        for inp, got in zip(inputs, sig.inputs, strict=False):
            where = f"{name}.{inp['name']}"
            _check_tensor(
                where,
                inp["dtype"],
                _int_list(inp["shape"]) or [],
                got,
                problems,
            )
            if check_host and bool(inp.get("host")) != got.host:
                problems.append(
                    f"SIG: {where}: host {bool(inp.get('host'))} != graph "
                    f"{got.host}"
                )
        if len(outputs[name]) != len(sig.outputs):
            problems.append(
                f"SIG: {name}: {len(outputs[name])} outputs != graph "
                f"{len(sig.outputs)}"
            )

    # (producer stage, output name) -> (consumer, dtype, shape) it must fit.
    consumers: list[tuple[object, str, object, list[int]]] = []
    for stage in stages:
        for inp in _stage_input_dicts(stage):
            if inp.get("source") is not None:
                consumers.append(
                    (
                        inp["source"],
                        f"{stage['name']}.{inp['name']}",
                        inp["dtype"],
                        _int_list(inp["shape"]) or [],
                    )
                )
    av = _as_dict(doc["geometry"], "geometry").get("audio_video")
    if isinstance(av, dict):
        for key in ("video", "audio"):
            stream = av.get(key)
            if isinstance(stream, dict):
                consumers.append(
                    (
                        stream.get("next_state"),
                        f"{key} stream state",
                        stream.get("dtype"),
                        _int_list(stream.get("state_shape")) or [],
                    )
                )
    for ref, consumer, dtype, shape in consumers:
        if not isinstance(ref, dict):
            continue
        producer, output = ref.get("stage"), ref.get("output")
        sig = signatures.get(producer) if isinstance(producer, str) else None
        if sig is None or output not in outputs.get(str(producer), []):
            continue
        index = outputs[str(producer)].index(output)
        if index < len(sig.outputs):
            _check_tensor(
                f"{producer}.{output} -> {consumer}",
                dtype,
                shape,
                sig.outputs[index],
                problems,
            )
    return problems


def check_declared_weights(
    bundle_dir: Path,
    declared: Mapping[str, Sequence[str]] | None = None,
    only: Collection[str] | None = None,
    bind_names: Callable[[str], Sequence[str]] | None = None,
) -> list[str]:
    """Checks every stage's declared weight names against its weights file.

    The CPU stand-in for a device load: for each stage that records
    ``external_weights`` (the names its MEF asks the registry for), the
    stage's safetensors file must hold those names, and the manifest's
    record must equal the names the graph declared at export. Neither needs
    a device, and together they are the check that the missing-name failure
    at init would hit -- a bundle that passes this cannot fail to look a
    weight up.

    ``bind_names`` models what the loader binds from the file's entries; it
    defaults to the entries themselves, which is what the engine binds for
    both placements. A test passes the old mesh rule (expand to
    ``<name>._shard.<i>``) to prove a bundle the loader would break on fails
    this check.

    Args:
        bundle_dir: The bundle directory.
        declared: Names the export captured per stage name, when the check
            runs in the exporting process; a stage present here must record
            exactly these names.
        only: Check just these stages (an overlay records one).
        bind_names: Maps a weights entry name to the registry names bound
            for it.

    Returns:
        Problems, empty when every declared name is satisfiable.
    """
    doc = _as_dict(
        json.loads((bundle_dir / BUNDLE_MANIFEST_NAME).read_text()),
        "manifest",
    )
    declared = declared or {}
    bind: Callable[[str], Sequence[str]] = bind_names or _bind_verbatim
    problems: list[str] = []
    stages = [_as_dict(s, "stage") for s in _as_list(doc["stages"], "stages")]
    for stage in stages:
        name = _as_str(stage["name"], "stage name")
        if only is not None and name not in only:
            continue
        captured = list(declared.get(name, ()))
        recorded = stage.get("external_weights")
        want = [str(n) for n in recorded] if isinstance(recorded, list) else []
        weights = stage.get("weights")
        if name in declared and not captured and isinstance(weights, str):
            # A weights file the graph declared no name for means the parse
            # of the graph's declaration came back empty, not that the stage
            # is weight-free: anything the exporter writes into that file is
            # a name the MEF asks for. Checked here because the bundle-only
            # reading has no way to tell the two apart.
            held = safetensors_layout(bundle_dir / weights)
            if held:
                problems.append(
                    f"DECLARED: {name}: the graph declared no weight names "
                    f"but {len(held)} tensor(s) were written to {weights}; "
                    f"the declaration was not read"
                )
                continue
        if captured:
            if recorded is None:
                problems.append(
                    f"RECORD: {name}: the graph declared {len(captured)} "
                    f"weight(s) but the manifest records none"
                )
            elif want != captured:
                problems.append(
                    f"RECORD: {name}: the manifest records "
                    f"{len(want)} weight(s), the graph declared "
                    f"{len(captured)} (first difference: "
                    f"{_first_difference(want, captured)})"
                )
                want = captured
        if not want:
            continue
        if not isinstance(weights, str):
            problems.append(
                f"WEIGHTS: {name}: declares "
                f"{len(want)} weight(s) but no weights file"
            )
            continue
        path = bundle_dir / weights
        if not path.is_file():
            problems.append(f"WEIGHTS: {name}: no weights file at {weights}")
            continue
        bound: set[str] = set()
        for entry in safetensors_layout(path):
            bound.update(bind(entry[0]))
        missing = [n for n in want if n not in bound]
        if missing:
            problems.append(
                f"WEIGHTS: {name} ({stage.get('placement')}): the weights "
                f"file {weights} cannot satisfy {len(missing)} of "
                f"{len(want)} declared weight name(s), e.g. {missing[:3]}; "
                f"the loader binds this file, so the MEF's lookup of "
                f"{missing[0]!r} would fail at init"
            )
    return problems


def _bind_verbatim(name: str) -> tuple[str, ...]:
    """The loader's binding for one weights entry: just that entry's name."""
    return (name,)


def _first_difference(want: Sequence[str], have: Sequence[str]) -> str:
    """The first name where two name lists diverge, for an error message."""
    for i, (a, b) in enumerate(zip(want, have, strict=False)):
        if a != b:
            return f"[{i}] {a!r} != {b!r}"
    if len(want) == len(have):
        return "none"
    longer = "manifest" if len(want) > len(have) else "graph"
    return f"the {longer} lists {abs(len(want) - len(have))} more name(s)"
