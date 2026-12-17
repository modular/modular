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
"""Stdlib-only tests for the diffusion bundle manifest writer and validator.

Run without the MAX wheel: ``python3 -m unittest test_diffusion_manifest``
from this directory.
"""

from __future__ import annotations

import copy
import json
import unittest
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from diffusion_manifest import (
    BUNDLE_MANIFEST_NAME,
    H3_DIMS,
    H3_GRAPH_TO_STAGE,
    H3_HOST_PLAN,
    H3_IMAGE_PREPROCESS,
    H3_IMAGE_PRESENTATION,
    H3_STAGE_ORDER,
    INPUT_KINDS_V1,
    INPUT_KINDS_V2,
    SCHEMA_V1,
    BundleManifest,
    Devices,
    Geometry,
    GraphSignature,
    ImagePreprocess,
    ImagePresentation,
    Schedule,
    Stage,
    StageInput,
    TensorSignature,
    av_stage_files,
    av_stage_signatures,
    build_av_manifest,
    bundle_devices,
    check_declared_weights,
    check_graph_signatures,
    collapse_replicated_shards,
    external_weight_names,
    h3_dims_for_encoder,
    h3_placeholders_for_stages,
    overlay_stage_manifest,
    safetensors_header,
    safetensors_layout,
    sha256_file,
    validate_bundle_dir,
)

Doc = dict[str, object]

# Pinned verbatim from the C1 spec; the engine's Rust tests pin the same
# document. HASH_* are replaced with 64 zeros before comparing.
_H3_GOLDEN = """
{
  "schema_version": 2,
  "model_id": "minimax-h3-fl2va",
  "stages": [
    {
      "name": "h3_vision_encoder",
      "placement": "primary",
      "mef": "h3_vision_encoder.mef",
      "mef_sha256": "HASH_VE",
      "weights": "h3_vision_encoder.weights.safetensors",
      "inputs": [
        {"name": "pixel_values", "kind": "pixel_values", "dtype": "float32", "shape": [-1, 1536], "host": false},
        {"name": "pos_weights", "kind": "vision_pos_weights", "dtype": "float32", "shape": [4, -1, 1], "host": false},
        {"name": "pos_indices", "kind": "vision_pos_indices", "dtype": "int64", "shape": [4, -1], "host": false},
        {"name": "rot_pos_ids", "kind": "vision_rot_pos_ids", "dtype": "int32", "shape": [-1, 2], "host": false},
        {"name": "max_grid_size", "kind": "vision_max_grid_size", "dtype": "int32", "shape": [], "host": true},
        {"name": "grid_thw", "kind": "image_grid_thw", "dtype": "int64", "shape": [-1, 3], "host": false},
        {"name": "cu_seqlens", "kind": "vision_cu_seqlens", "dtype": "uint32", "shape": [-1], "host": false},
        {"name": "max_seqlen", "kind": "vision_max_seqlen", "dtype": "uint32", "shape": [1], "host": true}
      ],
      "outputs": ["output0", "output1", "output2", "output3"]
    },
    {
      "name": "h3_text_encoder",
      "placement": "primary",
      "inputs": [
        {"name": "token_ids", "kind": "token_ids", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "attention_bias", "kind": "attention_mask", "dtype": "float32", "shape": [1, 1, -1, -1], "host": false},
        {"name": "position_ids", "kind": "mrope_position_ids", "dtype": "int64", "shape": [3, -1], "host": true},
        {"name": "image_embeds", "kind": "image_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false,
         "source": {"stage": "h3_vision_encoder", "output": "output0"}},
        {"name": "image_token_indices", "kind": "image_token_index", "dtype": "int32", "shape": [-1], "host": false},
        {"name": "deepstack_embeds_0", "kind": "deepstack_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false,
         "source": {"stage": "h3_vision_encoder", "output": "output1"}},
        {"name": "deepstack_embeds_1", "kind": "deepstack_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false,
         "source": {"stage": "h3_vision_encoder", "output": "output2"}},
        {"name": "deepstack_embeds_2", "kind": "deepstack_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false,
         "source": {"stage": "h3_vision_encoder", "output": "output3"}}
      ],
      "outputs": ["output0"]
    },
    {
      "name": "h3_keyframe_vae_encoder",
      "placement": "primary",
      "mef": "h3_keyframe_vae_encoder.mef",
      "mef_sha256": "HASH_KF",
      "weights": "h3_keyframe_vae_encoder.weights.safetensors",
      "inputs": [
        {"name": "image", "kind": "keyframe_image", "dtype": "uint8", "shape": [768, 1344, 3], "host": false},
        {"name": "eps", "kind": "keyframe_eps", "dtype": "float32", "shape": [24, 48, 84], "host": false}
      ],
      "outputs": ["output0"]
    },
    {
      "name": "denoise_compute",
      "placement": "primary",
      "mef": "denoise_compute.mef",
      "mef_sha256": "HASH_DC",
      "weights": "denoise_compute.weights.safetensors",
      "inputs": [
        {"name": "video_rows", "kind": "video_img_rows", "dtype": "float32", "shape": [-1, 96], "host": false},
        {"name": "audio_rows", "kind": "audio_latents", "dtype": "float32", "shape": [-1, 32], "host": false},
        {"name": "prompt_embeds", "kind": "text_embeds", "dtype": "bfloat16", "shape": [-1, 5120], "host": false},
        {"name": "row_source", "kind": "row_source", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "rope_cos", "kind": "rope_cos", "dtype": "float32", "shape": [-1, 48], "host": false},
        {"name": "rope_sin", "kind": "rope_sin", "dtype": "float32", "shape": [-1, 48], "host": false},
        {"name": "combined_indices", "kind": "adaln_index", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "inverse_indices", "kind": "timestep_index", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "timesteps", "kind": "timestep_table", "dtype": "float32", "shape": [-1], "host": false},
        {"name": "cu_seqlens", "kind": "cu_seqlens", "dtype": "uint32", "shape": [-1], "host": false},
        {"name": "max_seq_len", "kind": "max_seq_len", "dtype": "uint32", "shape": [1], "host": true},
        {"name": "video_target_rows", "kind": "video_target_rows", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "audio_rows_index", "kind": "audio_row_index", "dtype": "int64", "shape": [-1], "host": false}
      ],
      "outputs": ["output0", "output1"]
    },
    {
      "name": "denoise_predict",
      "placement": "primary",
      "mef": "denoise_predict.mef",
      "mef_sha256": "HASH_DP",
      "weights": "denoise_predict.weights.safetensors",
      "inputs": [
        {"name": "latents_video", "kind": "video_latents", "dtype": "float32", "shape": [-1, 96], "host": false},
        {"name": "latents_audio", "kind": "audio_latents", "dtype": "float32", "shape": [-1, 32], "host": false},
        {"name": "pred_video", "kind": "prev_output", "dtype": "float32", "shape": [-1, 96], "host": false,
         "source": {"stage": "denoise_compute", "output": "output0"}},
        {"name": "pred_audio", "kind": "prev_output", "dtype": "float32", "shape": [-1, 32], "host": false,
         "source": {"stage": "denoise_compute", "output": "output1"}},
        {"name": "timestep_video", "kind": "video_timestep", "dtype": "float32", "shape": [1], "host": false},
        {"name": "timestep_audio", "kind": "audio_timestep", "dtype": "float32", "shape": [1], "host": false},
        {"name": "sigma_ratio_video", "kind": "video_sigma_ratio", "dtype": "float32", "shape": [1], "host": false},
        {"name": "sigma_ratio_audio", "kind": "audio_sigma_ratio", "dtype": "float32", "shape": [1], "host": false}
      ],
      "outputs": ["output0", "output1"],
      "output_streams": {"output0": "video", "output1": "audio"}
    },
    {
      "name": "vae_decode",
      "placement": "primary",
      "mef": "vae_decode.mef",
      "mef_sha256": "HASH_VAE",
      "weights": "vae_decode.weights.safetensors",
      "inputs": [
        {"name": "latents", "kind": "video_latents", "dtype": "float32", "shape": [1, 24, 7, -1, -1], "host": false},
        {"name": "tile_rows", "kind": "vae_tile_rows", "dtype": "int64", "shape": [-1, -1], "host": false},
        {"name": "tile_cols", "kind": "vae_tile_cols", "dtype": "int64", "shape": [-1, -1], "host": false},
        {"name": "rope_cos", "kind": "vae_rope_cos", "dtype": "float32", "shape": [-1, 48], "host": false},
        {"name": "rope_sin", "kind": "vae_rope_sin", "dtype": "float32", "shape": [-1, 48], "host": false},
        {"name": "row_c", "kind": "vae_row_c", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "row_u", "kind": "vae_row_u", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "col_c", "kind": "vae_col_c", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "col_l", "kind": "vae_col_l", "dtype": "int64", "shape": [-1], "host": false},
        {"name": "wy", "kind": "vae_wy", "dtype": "float32", "shape": [-1], "host": false},
        {"name": "wx", "kind": "vae_wx", "dtype": "float32", "shape": [-1], "host": false},
        {"name": "prev_tail", "kind": "vae_prev_tail", "dtype": "float32", "shape": [1, 3, 5, -1, -1], "host": false},
        {"name": "temporal_ramp", "kind": "vae_temporal_ramp", "dtype": "float32", "shape": [5], "host": false}
      ],
      "outputs": ["output0", "output1", "output2"],
      "output_streams": {"output0": "video"}
    },
    {
      "name": "audio_vae_decode",
      "placement": "primary",
      "inputs": [
        {"name": "latents", "kind": "audio_latents", "dtype": "float32", "shape": [2, 32, -1], "host": false}
      ],
      "outputs": ["output0"],
      "output_streams": {"output0": "audio"}
    }
  ],
  "geometry": {
    "width": 1344,
    "height": 768,
    "batch_size": 1,
    "max_prompt_tokens": 4096,
    "pad_token_id": 151643,
    "vocab_size": 151936,
    "audio_video": {
      "min_duration_s": 4.0,
      "max_duration_s": 15.0,
      "video": {"dtype": "float32", "latent_shape": [24, -1, 48, 84], "state_shape": [-1, 96],
                "next_state": {"stage": "denoise_predict", "output": "output0"}},
      "audio": {"dtype": "float32", "latent_shape": [2, 32, -1], "state_shape": [-1, 32],
                "next_state": {"stage": "denoise_predict", "output": "output1"}}
    }
  },
  "schedule": {
    "default_steps": 50,
    "min_steps": 1,
    "max_steps": 50,
    "default_guidance": 0.0,
    "use_empirical_mu": false,
    "shift_terminal": null,
    "shift_streams": [{"name": "video", "shift": 12.0}, {"name": "audio", "shift": 3.0}]
  },
  "output": {
    "video": {"source": {"stage": "vae_decode", "output": "output0"}, "format": "f32_unit_bcthw", "fps": 24},
    "audio": {"source": {"stage": "audio_vae_decode", "output": "output0"}, "format": "f32_planar",
              "sample_rate": 32000, "samples_per_latent": 800},
    "container": "mp4"
  },
  "host_plan": {
    "dit_rope_theta": 10000.0,
    "imgvid_cond_noise_aug": 0.999,
    "vae": {"clip_frames": 17, "token_drop": 3, "temporal_stride": 4, "spatial_stride": 16,
            "tile_px": 256, "tile_overlap_min_px": 64, "rope_dim": 48, "rope_theta": 100.0,
            "suffix_tokens": 5}
  },
  "encoding": "bf16",
  "devices": {"api": "cuda", "ordinals": [0]}
}
"""

_ZERO_HASH = "0" * 64
_COMPILED = (
    "h3_vision_encoder",
    "h3_keyframe_vae_encoder",
    "denoise_compute",
    "denoise_predict",
    "vae_decode",
)
# Stages the golden leaves as placeholders.
_PLACEHOLDERS = ("h3_text_encoder", "audio_vae_decode")


def _golden_doc() -> Doc:
    text = (
        _H3_GOLDEN.replace("HASH_VE", _ZERO_HASH)
        .replace("HASH_KF", _ZERO_HASH)
        .replace("HASH_DC", _ZERO_HASH)
        .replace("HASH_DP", _ZERO_HASH)
        .replace("HASH_VAE", _ZERO_HASH)
    )
    doc = json.loads(text)
    assert isinstance(doc, dict)
    return doc


def _h3_manifest(
    hashes: dict[str, str] | None = None,
    image_presentation: ImagePresentation | None = None,
    image_preprocess: ImagePreprocess | None = None,
) -> BundleManifest:
    hashes = hashes or {name: _ZERO_HASH for name in _COMPILED}
    return build_av_manifest(
        "minimax-h3-fl2va",
        H3_DIMS,
        hashes,
        Devices(api="cuda", ordinals=[0]),
        H3_HOST_PLAN,
        placeholders=frozenset(H3_STAGE_ORDER) - hashes.keys(),
        image_presentation=image_presentation,
        image_preprocess=image_preprocess,
    )


class V1WriterTest(unittest.TestCase):
    def test_v1_json_has_no_v2_keys(self) -> None:
        manifest = BundleManifest(
            model_id="m",
            stages=[
                Stage(
                    name="s",
                    inputs=[StageInput("x", "token_ids", "int64", [4])],
                    outputs=["output0"],
                    mef="s.mef",
                    mef_sha256=_ZERO_HASH,
                    weights="s.weights.safetensors",
                )
            ],
            geometry=Geometry(
                width=64,
                height=64,
                batch_size=1,
                max_prompt_tokens=4,
                latent_shape=[1, 4, 8],
                pad_token_id=0,
                vocab_size=10,
            ),
            schedule=Schedule(4, 1, 8, 3.5, False),
            encoding="bf16",
            devices=Devices("cpu", [0]),
        )
        text = json.dumps(manifest.to_json())
        self.assertEqual(manifest.schema_version, SCHEMA_V1)
        for key in (
            "source",
            "audio_video",
            '"output"',
            "shift_streams",
            "host_plan",
        ):
            self.assertNotIn(key, text)
        for key in ("latent_shape", '"mef"', '"weights"', "shift_terminal"):
            self.assertIn(key, text)


class AvWriterTest(unittest.TestCase):
    def test_selected_stage_missing_from_capture_fails(self) -> None:
        selected = [s for s in H3_STAGE_ORDER if s != "h3_vision_encoder"]
        hashes = {s: _ZERO_HASH for s in H3_STAGE_ORDER if s != "vae_decode"}
        placeholders = h3_placeholders_for_stages(selected)
        self.assertEqual(placeholders, frozenset())
        with self.assertRaisesRegex(ValueError, "missing=.*vae_decode"):
            build_av_manifest(
                "h3",
                H3_DIMS,
                hashes,
                Devices("cpu", [0]),
                H3_HOST_PLAN,
                placeholders=placeholders,
            )

    def test_explicitly_omitted_stage_is_a_placeholder(self) -> None:
        selected = [
            s
            for s in H3_STAGE_ORDER
            if s not in {"h3_vision_encoder", "vae_decode"}
        ]
        placeholders = h3_placeholders_for_stages(selected)
        self.assertEqual(placeholders, frozenset({"vae_decode"}))
        manifest = build_av_manifest(
            "h3",
            H3_DIMS,
            {s: _ZERO_HASH for s in H3_STAGE_ORDER if s != "vae_decode"},
            Devices("cpu", [0]),
            H3_HOST_PLAN,
            placeholders=placeholders,
        )
        video = next(s for s in manifest.stages if s.name == "vae_decode")
        self.assertNotIn("mef", video.to_json())

    def test_text_selection_requires_its_vision_capture(self) -> None:
        placeholders = h3_placeholders_for_stages(["h3_text_encoder"])
        self.assertNotIn("h3_vision_encoder", placeholders)
        with self.assertRaisesRegex(ValueError, "missing=.*h3_vision_encoder"):
            build_av_manifest(
                "h3",
                H3_DIMS,
                {"h3_text_encoder": _ZERO_HASH},
                Devices("cpu", [0]),
                H3_HOST_PLAN,
                placeholders=placeholders,
            )
        self.assertEqual(
            h3_placeholders_for_stages(["vae_decode"]),
            frozenset(H3_STAGE_ORDER) - {"vae_decode"},
        )

    def test_invalid_component_selection_is_refused(self) -> None:
        for selected in (["vae_decode", "vae_decode"], ["unknown"]):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                h3_placeholders_for_stages(selected)

    def test_matches_the_engine_golden(self) -> None:
        self.assertEqual(_h3_manifest().to_json(), _golden_doc())

    def test_placeholders_carry_no_artifacts(self) -> None:
        stages = {s.name: s.to_json() for s in _h3_manifest().stages}
        for name in _PLACEHOLDERS:
            for key in ("mef", "mef_sha256", "weights"):
                self.assertNotIn(key, stages[name])

    def test_vision_signature_follows_the_graph(self) -> None:
        inputs, outputs = av_stage_signatures(H3_DIMS)["h3_vision_encoder"]
        self.assertEqual(
            [i.name for i in inputs],
            [
                "pixel_values",
                "pos_weights",
                "pos_indices",
                "rot_pos_ids",
                "max_grid_size",
                "grid_thw",
                "cu_seqlens",
                "max_seqlen",
            ],
        )
        self.assertEqual(
            [i.host for i in inputs],
            [False, False, False, False, True, False, False, True],
        )
        self.assertEqual(outputs, ["output0", "output1", "output2", "output3"])

    def test_deepstack_inputs_follow_the_encoder_config(self) -> None:
        text = {"max_position_embeddings": 262144}
        self.assertEqual(
            h3_dims_for_encoder(
                {
                    "vision_config": {"deepstack_visual_indexes": [8, 16, 24]},
                    "text_config": text,
                }
            ),
            H3_DIMS,
        )
        fixture = h3_dims_for_encoder(
            {
                "vision_config": {"deepstack_visual_indexes": [8, 16]},
                "text_config": text,
            }
        )
        inputs, _ = av_stage_signatures(fixture)["h3_text_encoder"]
        self.assertEqual(
            [i.name for i in inputs][-3:],
            ["image_token_indices", "deepstack_embeds_0", "deepstack_embeds_1"],
        )


class H3GraphMapTest(unittest.TestCase):
    def test_map_covers_the_stage_set(self) -> None:
        self.assertEqual(list(H3_GRAPH_TO_STAGE.values()), list(H3_STAGE_ORDER))
        self.assertEqual(
            [s.name for s in _h3_manifest().stages], list(H3_STAGE_ORDER)
        )

    def test_kind_sets_split_by_version(self) -> None:
        self.assertEqual(
            INPUT_KINDS_V1 - INPUT_KINDS_V2, {"latents", "timestep", "dt"}
        )
        self.assertIn("video_latents", INPUT_KINDS_V2 - INPUT_KINDS_V1)
        self.assertIn("video_img_rows", INPUT_KINDS_V2 - INPUT_KINDS_V1)


class _BundleCase(unittest.TestCase):
    """Writes a bundle with fake MEF bytes and validates mutated manifests."""

    tmp: TemporaryDirectory[str]
    bundle: Path
    compiled: tuple[str, ...] = _COMPILED

    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bundle = Path(self.tmp.name)
        (self.bundle / "main_weights").mkdir()
        (self.bundle / "main_weights" / "empty.safetensors").write_bytes(b"")
        hashes = {}
        for name in self.compiled:
            mef, weights = av_stage_files(name)
            (self.bundle / mef).write_bytes(name.encode())
            (self.bundle / weights).write_bytes(b"")
            hashes[name] = sha256_file(self.bundle / mef)
        self.doc: Doc = _h3_manifest(hashes).to_json()

    def problems(
        self, mutate: Callable[[Doc], object] | None = None
    ) -> list[str]:
        doc = copy.deepcopy(self.doc)
        if mutate is not None:
            mutate(doc)
        (self.bundle / BUNDLE_MANIFEST_NAME).write_text(json.dumps(doc))
        return validate_bundle_dir(self.bundle)

    def assertReported(
        self, needle: str, mutate: Callable[[Doc], object]
    ) -> None:
        found = self.problems(mutate)
        self.assertTrue(any(needle in p for p in found), (needle, found))


def _sub(doc: Doc, key: str) -> Doc:
    value = doc[key]
    assert isinstance(value, dict)
    return value


def _stages(doc: Doc) -> list[Doc]:
    stages = doc["stages"]
    assert isinstance(stages, list)
    return stages


def _name(stage: Doc) -> str:
    name = stage["name"]
    assert isinstance(name, str)
    return name


def _stage(doc: Doc, name: str) -> Doc:
    stages = doc["stages"]
    assert isinstance(stages, list)
    (stage,) = [s for s in stages if s["name"] == name]
    return stage


def _input(doc: Doc, stage: str, name: str) -> Doc:
    inputs = _stage(doc, stage)["inputs"]
    assert isinstance(inputs, list)
    (inp,) = [i for i in inputs if i["name"] == name]
    return inp


def _av(doc: Doc) -> Doc:
    geometry = doc["geometry"]
    assert isinstance(geometry, dict)
    av = geometry["audio_video"]
    assert isinstance(av, dict)
    return av


def _schedule(doc: Doc) -> Doc:
    schedule = doc["schedule"]
    assert isinstance(schedule, dict)
    return schedule


def _output(doc: Doc) -> Doc:
    output = doc["output"]
    assert isinstance(output, dict)
    return output


class VaeDecodePlaceholderTest(_BundleCase):
    """A partial export with ``vae_decode`` declared as a placeholder."""

    compiled = (
        "h3_vision_encoder",
        "h3_text_encoder",
        "h3_keyframe_vae_encoder",
        "denoise_compute",
        "denoise_predict",
        "audio_vae_decode",
    )

    def test_bundle_validates(self) -> None:
        self.assertEqual(self.problems(), [])

    def test_vae_decode_keeps_its_signature_without_artifacts(self) -> None:
        stage = _stage(self.doc, "vae_decode")
        for key in ("mef", "mef_sha256", "weights"):
            self.assertNotIn(key, stage)
        inputs = stage["inputs"]
        assert isinstance(inputs, list)
        self.assertEqual(len(inputs), 13)
        self.assertEqual(stage["outputs"], ["output0", "output1", "output2"])


class AvValidatorTest(_BundleCase):
    def test_non_object_output_is_rejected(self) -> None:
        values: tuple[object, ...] = ([], "invalid", 7, None)
        for value in values:
            with self.subTest(value=value):

                def set_output(doc: Doc, value: object = value) -> None:
                    doc.update(output=value)

                self.assertReported("output must be an object", set_output)

    def test_output_formats_are_closed(self) -> None:
        for section, field in (
            (None, "container"),
            ("video", "format"),
            ("audio", "format"),
        ):
            for value in (None, "unsupported"):

                def mutate(
                    doc: Doc,
                    section: str | None = section,
                    field: str = field,
                    value: str | None = value,
                ) -> None:
                    out = _sub(doc, "output")
                    target = _sub(out, section) if section else out
                    target[field] = value

                self.assertReported("must be", mutate)

    def test_bad_canvas_reports_without_raising(self) -> None:
        for field in ("width", "height"):
            for value in (None, 1344.0, "invalid"):

                def set_dimension(
                    doc: Doc, field: str = field, value: object = value
                ) -> None:
                    _sub(doc, "geometry").update({field: value})

                self.assertReported("positive integer", set_dimension)

            def remove_dimension(doc: Doc, field: str = field) -> None:
                _sub(doc, "geometry").pop(field)

            self.assertReported("positive integer", remove_dimension)

    def test_omitted_stage_is_not_an_implicit_placeholder(self) -> None:
        with self.assertRaisesRegex(ValueError, "partition"):
            build_av_manifest(
                "h3",
                H3_DIMS,
                {"denoise_compute": _ZERO_HASH},
                Devices(api="cpu", ordinals=[0]),
                H3_HOST_PLAN,
            )

    def test_valid_bundle_with_placeholders_passes(self) -> None:
        self.assertEqual(self.problems(), [])

    def test_placeholder_stages_need_no_files(self) -> None:
        # No MEF or weights exist for the two placeholders on disk.
        for name in _PLACEHOLDERS:
            mef, _ = av_stage_files(name)
            self.assertFalse((self.bundle / mef).exists())
        self.assertEqual(self.problems(), [])

    def test_corrupted_mef_is_reported(self) -> None:
        (self.bundle / "vae_decode.mef").write_bytes(b"other")
        self.assertTrue(
            any("mef_sha256" in p for p in self.problems()), self.problems()
        )

    def test_partial_artifact_is_rejected(self) -> None:
        def mutate(doc: Doc) -> None:
            del _stage(doc, "vae_decode")["weights"]

        self.assertReported(
            "V2.2: stage 'vae_decode' declares a partial", mutate
        )

    def test_unknown_schema_version_is_rejected(self) -> None:
        def mutate(doc: Doc) -> None:
            doc["schema_version"] = 3

        self.assertReported("schema_version", mutate)

    def test_v1_only_kind_under_v2_is_rejected(self) -> None:
        def mutate(doc: Doc) -> None:
            _input(doc, "denoise_predict", "timestep_video")["kind"] = (
                "timestep"
            )

        self.assertReported("not allowed under schema_version 2", mutate)

    def test_v1_only_geometry_under_v2_is_rejected(self) -> None:
        def mutate(doc: Doc) -> None:
            geometry = doc["geometry"]
            assert isinstance(geometry, dict)
            geometry["latent_shape"] = [1, 4, 8]

        self.assertReported("V2.1", mutate)

    def test_prev_output_needs_a_source(self) -> None:
        def mutate(doc: Doc) -> None:
            del _input(doc, "denoise_predict", "pred_video")["source"]

        self.assertReported("V2.6", mutate)

    def test_source_is_only_for_prev_output(self) -> None:
        def mutate(doc: Doc) -> None:
            _input(doc, "denoise_predict", "timestep_video")["source"] = {
                "stage": "denoise_compute",
                "output": "output0",
            }

        self.assertReported("V2.6", mutate)

    def test_unresolved_sources_are_rejected(self) -> None:
        bad = (
            {"stage": "nope", "output": "output0"},
            {"stage": "denoise_compute", "output": "output9"},
            {"stage": "vae_decode", "output": "output0"},
            {"stage": "denoise_predict", "output": "output0"},
        )

        def mutate(doc: Doc, ref: Doc) -> None:
            _input(doc, "denoise_predict", "pred_video")["source"] = ref

        for ref in bad:
            self.assertReported("V2.6", partial(mutate, ref=dict(ref)))

    def test_next_state_must_be_a_step_output(self) -> None:
        def mutate(doc: Doc) -> None:
            _sub(_av(doc), "video")["next_state"] = {
                "stage": "vae_decode",
                "output": "output0",
            }

        self.assertReported("V2.7", mutate)

    def test_stream_shape_must_match_its_consumers(self) -> None:
        def step_shape(doc: Doc) -> None:
            _input(doc, "denoise_predict", "latents_video")["shape"] = [-1, 95]

        def dtype(doc: Doc) -> None:
            _input(doc, "denoise_predict", "latents_video")["dtype"] = (
                "bfloat16"
            )

        def final_rank(doc: Doc) -> None:
            _input(doc, "vae_decode", "latents")["shape"] = [1, 24, -1, -1]

        def no_final(doc: Doc) -> None:
            _input(doc, "vae_decode", "latents")["kind"] = "const"

        for mutate in (step_shape, dtype, final_rank, no_final):
            self.assertReported("V2.8", mutate)

    def test_stream_geometry_must_match_the_canvas(self) -> None:
        def height(doc: Doc) -> None:
            _sub(_av(doc), "video")["latent_shape"] = [24, -1, 47, 84]

        def two_unknowns(doc: Doc) -> None:
            _sub(_av(doc), "video")["latent_shape"] = [24, -1, -1, 84]

        def state(doc: Doc) -> None:
            _sub(_av(doc), "video")["state_shape"] = [-1, 95]

        def not_32(doc: Doc) -> None:
            _sub(doc, "geometry")["height"] = 752

        for mutate in (height, two_unknowns, state, not_32):
            self.assertReported("V2.7", mutate)

    def test_leading_one_is_stripped_only_above_the_latent_rank(self) -> None:
        def latent_one(doc: Doc, shape: list[int]) -> None:
            audio = _sub(_av(doc), "audio")
            audio["latent_shape"] = [1, 32, -1]
            _input(doc, "audio_vae_decode", "latents")["shape"] = shape

        def stripped(doc: Doc) -> None:
            latent_one(doc, [1, 1, 32, -1])

        def kept(doc: Doc) -> None:
            latent_one(doc, [2, 32, -1])

        self.assertEqual(
            [p for p in self.problems(stripped) if "V2.8" in p], []
        )
        self.assertReported("does not fit", kept)

    def test_rust_parity_checks(self) -> None:
        def dup(doc: Doc) -> None:
            stages = doc["stages"]
            assert isinstance(stages, list)
            stages.append(copy.deepcopy(stages[-1]))

        def upper(doc: Doc) -> None:
            _stage(doc, "vae_decode")["mef_sha256"] = "A" * 64

        def zero(doc: Doc) -> None:
            _sub(doc, "geometry")["vocab_size"] = 0

        def nan(doc: Doc) -> None:
            _schedule(doc)["default_guidance"] = float("nan")

        def no_mu(doc: Doc) -> None:
            del _schedule(doc)["use_empirical_mu"]

        self.assertReported("duplicate stage name", dup)
        self.assertReported("lowercase hex", upper)
        self.assertReported("positive integer", zero)
        self.assertReported("default_guidance", nan)
        self.assertReported("excludes use_empirical_mu", no_mu)

    def test_dynamic_dims_are_rejected_on_const_inputs(self) -> None:
        def mutate(doc: Doc) -> None:
            inp = _input(doc, "denoise_compute", "row_source")
            inp["kind"] = "const"
            (self.bundle / "const").mkdir(exist_ok=True)
            (self.bundle / "const" / "row_source.bin").write_bytes(b"")

        self.assertReported("V2.3", mutate)

    def test_phase_order_and_kind_legality(self) -> None:
        def reorder(doc: Doc) -> None:
            stages = doc["stages"]
            assert isinstance(stages, list)
            stages[1], stages[2] = stages[2], stages[1]
            stages[0], stages[1] = stages[1], stages[0]

        def two_prefill(doc: Doc) -> None:
            _input(doc, "denoise_compute", "row_source")["kind"] = "token_ids"

        def vae_rope_in_step(doc: Doc) -> None:
            _input(doc, "denoise_compute", "rope_cos")["kind"] = "vae_rope_cos"

        self.assertReported("V2.4", reorder)
        self.assertReported("V2.4", two_prefill)
        self.assertReported("V2.5", vae_rope_in_step)

    def test_encoder_vision_kinds_are_prefill_only(self) -> None:
        def image_rows_in_step(doc: Doc) -> None:
            _input(doc, "denoise_compute", "row_source")["kind"] = (
                "image_embeds"
            )

        self.assertReported(
            "V2.5: denoise_compute.row_source: image_embeds is legal in "
            "prefill stages only",
            image_rows_in_step,
        )

    def test_vision_stage_runs_before_the_text_encoder(self) -> None:
        stages = self.doc["stages"]
        assert isinstance(stages, list)
        self.assertEqual(
            [s["name"] for s in stages][:2],
            ["h3_vision_encoder", "h3_text_encoder"],
        )
        for n, name in enumerate(
            (
                "image_embeds",
                "deepstack_embeds_0",
                "deepstack_embeds_1",
                "deepstack_embeds_2",
            )
        ):
            self.assertEqual(
                _input(self.doc, "h3_text_encoder", name)["source"],
                {"stage": "h3_vision_encoder", "output": f"output{n}"},
            )
        self.assertEqual(self.problems(), [])

    def test_only_one_vision_stage_is_served(self) -> None:
        def mutate(doc: Doc) -> None:
            stages = doc["stages"]
            assert isinstance(stages, list)
            second = copy.deepcopy(stages[0])
            second["name"] = "second_vision"
            stages.insert(1, second)

        self.assertReported("at most one is served", mutate)

    def test_the_vision_stage_must_come_first(self) -> None:
        def mutate(doc: Doc) -> None:
            stages = doc["stages"]
            assert isinstance(stages, list)
            stages[0], stages[1] = stages[1], stages[0]

        self.assertReported("must be listed before", mutate)

    def test_only_one_keyframe_stage_is_served(self) -> None:
        def mutate(doc: Doc) -> None:
            stages = doc["stages"]
            assert isinstance(stages, list)
            second = copy.deepcopy(stages[2])
            second["name"] = "second_keyframe"
            stages.insert(3, second)

        self.assertReported("at most one is served", mutate)

    def test_the_keyframe_stage_must_come_after_the_text_encoder(self) -> None:
        def mutate(doc: Doc) -> None:
            stages = doc["stages"]
            assert isinstance(stages, list)
            stages[1], stages[2] = stages[2], stages[1]

        self.assertReported(
            "must be listed after the text-encode stage", mutate
        )

    def test_image_rows_must_name_the_vision_stage(self) -> None:
        def unsourced(doc: Doc) -> None:
            del _input(doc, "h3_text_encoder", "deepstack_embeds_1")["source"]

        def to_a_step_stage(doc: Doc) -> None:
            _input(doc, "h3_text_encoder", "image_embeds")["source"] = {
                "stage": "denoise_compute",
                "output": "output0",
            }

        self.assertReported(
            "every image row input names its output as source", unsourced
        )
        self.assertReported(
            "V2.6: h3_text_encoder.image_embeds source", to_a_step_stage
        )

    def test_vision_kinds_make_a_prefill_stage(self) -> None:
        def rephase(doc: Doc) -> None:
            # Without its image kinds the stage is no longer a prefill, and
            # the prefill/step/final order breaks.
            inputs = _stage(doc, "h3_vision_encoder")["inputs"]
            assert isinstance(inputs, list)
            for inp in inputs:
                inp["kind"] = "vae_rope_cos"

        def pixel_values_in_a_step_stage(doc: Doc) -> None:
            _input(doc, "denoise_compute", "row_source")["kind"] = (
                "pixel_values"
            )

        self.assertReported("V2.4: stages out of phase order", rephase)
        # A vision kind alone makes the step stage a second prefill.
        self.assertReported(
            "V2.5: denoise_compute.video_rows: video_img_rows is not legal at "
            "prefill",
            pixel_values_in_a_step_stage,
        )

    def test_cond_row_noise_aug_bounds_are_checked(self) -> None:
        for aug in (0.0, -0.001, 1.001, float("nan"), float("inf")):

            def mutate(doc: Doc, aug: float = aug) -> None:
                _sub(doc, "host_plan")["imgvid_cond_noise_aug"] = aug

            self.assertReported("imgvid_cond_noise_aug", mutate)

    def test_image_rows_are_step_video_rows(self) -> None:
        self.assertEqual(
            _input(self.doc, "denoise_compute", "video_rows")["kind"],
            "video_img_rows",
        )
        self.assertEqual(
            _input(self.doc, "denoise_predict", "latents_video")["kind"],
            "video_latents",
        )

        def image_rows_in_decode(doc: Doc) -> None:
            _input(doc, "vae_decode", "latents")["kind"] = "video_img_rows"

        def image_rows_too_wide(doc: Doc) -> None:
            _input(doc, "denoise_compute", "video_rows")["shape"] = [-1, 97]

        self.assertReported(
            "V2.5: vae_decode.latents: video_img_rows is legal in step "
            "stages only",
            image_rows_in_decode,
        )
        self.assertReported(
            "V2.8: denoise_compute.video_rows", image_rows_too_wide
        )

    def test_shift_streams_are_validated(self) -> None:
        def names(doc: Doc) -> None:
            _schedule(doc)["shift_streams"] = [
                {"name": "video", "shift": 12.0},
                {"name": "x", "shift": 3.0},
            ]

        def bad_shift(doc: Doc) -> None:
            _schedule(doc)["shift_streams"] = [
                {"name": "video", "shift": 12.0},
                {"name": "audio", "shift": 0.0},
            ]

        def with_terminal(doc: Doc) -> None:
            _schedule(doc)["shift_terminal"] = 0.5

        def missing(doc: Doc) -> None:
            del _schedule(doc)["shift_streams"]

        for mutate in (names, bad_shift, with_terminal, missing):
            self.assertReported("V2.", mutate)
        self.assertReported("V2.9", names)

    def test_duration_bounds_are_validated(self) -> None:
        for lo, hi in ((0.0, 15.0), (16.0, 15.0), (float("nan"), 15.0)):

            def mutate(doc: Doc, lo: float = lo, hi: float = hi) -> None:
                _av(doc)["min_duration_s"] = lo
                _av(doc)["max_duration_s"] = hi

            self.assertReported("V2.10", mutate)

    def test_output_contract_is_validated(self) -> None:
        def fps(doc: Doc) -> None:
            _sub(_output(doc), "video")["fps"] = 0

        def rate(doc: Doc) -> None:
            _sub(_output(doc), "audio")["sample_rate"] = 0

        def divisibility(doc: Doc) -> None:
            _sub(_output(doc), "audio")["samples_per_latent"] = 799

        def to_step_stage(doc: Doc) -> None:
            _sub(_output(doc), "video")["source"] = {
                "stage": "denoise_predict",
                "output": "output0",
            }

        def unreferenced_final(doc: Doc) -> None:
            _sub(_output(doc), "audio")["source"] = {
                "stage": "vae_decode",
                "output": "output0",
            }

        for mutate in (
            fps,
            rate,
            divisibility,
            to_step_stage,
            unreferenced_final,
        ):
            self.assertReported("V2.11", mutate)

    def test_host_plan_is_validated(self) -> None:
        def missing(doc: Doc) -> None:
            del doc["host_plan"]

        self.assertReported("V2.1: host_plan", missing)

        def not_an_object(doc: Doc) -> None:
            doc["host_plan"] = "not-an-object"

        self.assertReported("V2.12: host_plan must be an object", not_an_object)

        def vae(doc: Doc) -> Doc:
            return _sub(_sub(doc, "host_plan"), "vae")

        mutations: list[Callable[[Doc], None]] = [
            lambda doc: vae(doc).update(rope_theta=0.0),
            lambda doc: vae(doc).update(temporal_stride=0),
            lambda doc: vae(doc).update(tile_overlap_min_px=256),
            lambda doc: vae(doc).update(rope_dim=50),
            lambda doc: vae(doc).update(spatial_stride=7),
        ]
        for mutate in mutations:
            self.assertReported("host_plan", mutate)

    def test_missing_output_is_rejected(self) -> None:
        def mutate(doc: Doc) -> None:
            del doc["output"]

        self.assertReported("V2.1", mutate)


class ImagePresentationTest(_BundleCase):
    def setUp(self) -> None:
        super().setUp()
        self.doc["image_presentation"] = H3_IMAGE_PRESENTATION.to_json()
        self.doc["image_preprocess"] = H3_IMAGE_PREPROCESS.to_json()

    def test_round_trips_through_bundle_json(self) -> None:
        manifest = _h3_manifest(image_presentation=H3_IMAGE_PRESENTATION)
        manifest.write(self.bundle)
        loaded = json.loads((self.bundle / BUNDLE_MANIFEST_NAME).read_text())
        section = loaded["image_presentation"]
        self.assertEqual(ImagePresentation(**section), H3_IMAGE_PRESENTATION)
        self.assertEqual(section["pads_per_image"], (1344 // 32) * (768 // 32))

    def test_is_omitted_without_images(self) -> None:
        self.assertNotIn("image_presentation", _h3_manifest().to_json())

    def test_valid_section_passes(self) -> None:
        self.assertEqual(self.problems(), [])

    def test_is_v2_only(self) -> None:
        def v1(doc: Doc) -> None:
            doc["schema_version"] = SCHEMA_V1

        self.assertReported("image_presentation requires schema_version 2", v1)

    def test_section_is_validated(self) -> None:
        def section(doc: Doc) -> Doc:
            return _sub(doc, "image_presentation")

        cases: list[tuple[str, Callable[[Doc], None]]] = [
            ("must be an object", lambda d: d.update(image_presentation=[])),
            ("below vocab_size", lambda d: section(d).update(pad_id=151936)),
            (
                "below vocab_size",
                lambda d: section(d).update(block_start_id=-1),
            ),
            ("distinct", lambda d: section(d).update(block_end_id=151652)),
            ("pads_per_image", lambda d: section(d).update(pads_per_image=0)),
            ("labels", lambda d: section(d).update(labels=[])),
            ("labels", lambda d: section(d).update(labels=[[1], []])),
            (
                "labels[0] holds 151652",
                lambda d: section(d).update(labels=[[151652]]),
            ),
            (
                "labels[0] holds 151655",
                lambda d: section(d).update(labels=[[151655]]),
            ),
            (
                "labels[0] holds 151653",
                lambda d: section(d).update(labels=[[151653]]),
            ),
            ("labels", lambda d: section(d).update(labels=[[151936]])),
            (
                "max_prompt_tokens",
                lambda d: section(d).update(pads_per_image=2040),
            ),
        ]
        for needle, mutate in cases:
            self.assertReported(needle, mutate)


class ImagePreprocessTest(_BundleCase):
    def setUp(self) -> None:
        super().setUp()
        self.doc["image_presentation"] = H3_IMAGE_PRESENTATION.to_json()
        self.doc["image_preprocess"] = H3_IMAGE_PREPROCESS.to_json()

    def test_round_trips_through_bundle_json(self) -> None:
        manifest = _h3_manifest(
            image_presentation=H3_IMAGE_PRESENTATION,
            image_preprocess=H3_IMAGE_PREPROCESS,
        )
        manifest.write(self.bundle)
        loaded = json.loads((self.bundle / BUNDLE_MANIFEST_NAME).read_text())
        section = loaded["image_preprocess"]
        self.assertEqual(
            ImagePreprocess(
                **{
                    **section,
                    "image_mean": tuple(section["image_mean"]),
                    "image_std": tuple(section["image_std"]),
                }
            ),
            H3_IMAGE_PREPROCESS,
        )
        self.assertEqual(section["profile"], "minimax_h3")
        self.assertEqual(section["rescale_factor"], 1 / 255)

    def test_is_omitted_without_images(self) -> None:
        self.assertNotIn("image_preprocess", _h3_manifest().to_json())

    def test_valid_section_passes(self) -> None:
        self.assertEqual(self.problems(), [])

    def test_is_v2_only(self) -> None:
        def v1(doc: Doc) -> None:
            doc["schema_version"] = SCHEMA_V1

        self.assertReported("image_preprocess requires schema_version 2", v1)

    def test_comes_with_the_presentation(self) -> None:
        self.assertReported(
            "image_presentation requires image_preprocess",
            lambda d: d.pop("image_preprocess"),
        )
        self.assertReported(
            "image_preprocess requires image_presentation",
            lambda d: d.pop("image_presentation"),
        )

    def test_section_is_validated(self) -> None:
        def section(doc: Doc) -> Doc:
            return _sub(doc, "image_preprocess")

        cases: list[tuple[str, Callable[[Doc], object]]] = [
            ("must be an object", lambda d: d.update(image_preprocess=[])),
            ("profile", lambda d: section(d).update(profile="")),
            ("patch_size", lambda d: section(d).update(patch_size=0)),
            ("merge_size", lambda d: section(d).update(merge_size=True)),
            (
                "temporal_patch_size",
                lambda d: section(d).update(temporal_patch_size=-2),
            ),
            (
                "num_position_embeddings",
                lambda d: section(d).update(num_position_embeddings=0),
            ),
            (
                "min_pixels <= max_pixels",
                lambda d: section(d).update(min_pixels=16777217),
            ),
            ("image_mean", lambda d: section(d).update(image_mean=[0.5])),
            (
                "image_mean",
                lambda d: section(d).update(image_mean=[0.5, 1e40, 0.5]),
            ),
            (
                "image_std",
                lambda d: section(d).update(image_std=[0.5, 0, 0.5]),
            ),
            (
                "image_std",
                lambda d: section(d).update(image_std=[0.5, 1e-50, 0.5]),
            ),
            (
                "rescale_factor",
                lambda d: section(d).update(rescale_factor=0),
            ),
            (
                "not a multiple of image_preprocess's merged patch",
                lambda d: section(d).update(patch_size=7),
            ),
            (
                "pads_per_image 1008 is not the 252 merged patches",
                lambda d: section(d).update(merge_size=4),
            ),
            (
                "unknown fields ['do_normalize']",
                lambda d: section(d).update(do_normalize=True),
            ),
            (
                "missing fields ['rescale_factor']",
                lambda d: section(d).pop("rescale_factor"),
            ),
            (
                "profile 'other' names no image preprocessor",
                lambda d: section(d).update(profile="other"),
            ),
            (
                "num_position_embeddings 4294967296 does not fit its type",
                lambda d: section(d).update(num_position_embeddings=2**32),
            ),
            (
                "max_pixels 18446744073709551616 does not fit its type",
                lambda d: section(d).update(max_pixels=2**64),
            ),
        ]
        for needle, mutate in cases:
            self.assertReported(needle, mutate)

    def test_the_type_limits_are_accepted(self) -> None:
        def widen(d: Doc) -> None:
            _sub(d, "image_preprocess").update(max_pixels=2**64 - 1)

        self.assertEqual(self.problems(widen), [])


def _sig(dtype: str, shape: list[int], host: bool = False) -> TensorSignature:
    return TensorSignature(
        dtype,
        tuple(f"d{n}" if d == -1 else d for n, d in enumerate(shape)),
        host,
    )


def _matching_signatures() -> dict[str, GraphSignature]:
    """Graph signatures that bind the H3 manifest exactly."""
    signatures = av_stage_signatures(H3_DIMS)
    rows = {"video": [-1, 96], "audio": [-1, 32]}
    outputs = {
        # image_embeds, then one DeepStack tensor per tap.
        "h3_vision_encoder": tuple([-1, 5120] for _ in range(4)),
        # The clean condition rows, one per latent patch.
        "h3_keyframe_vae_encoder": (rows["video"],),
        "denoise_compute": (rows["video"], rows["audio"]),
        "denoise_predict": (rows["video"], rows["audio"]),
        "vae_decode": (
            [1, 3, 17, -1, -1],
            [1, 3, 5, -1, -1],
            [1, 3, 5, -1, -1],
        ),
    }
    return {
        name: GraphSignature(
            inputs=tuple(
                _sig(i.dtype, i.shape, i.host) for i in signatures[name][0]
            ),
            outputs=tuple(
                _sig(
                    "bfloat16" if name == "h3_vision_encoder" else "float32",
                    s,
                )
                for s in outputs[name]
            ),
        )
        for name in _COMPILED
    }


class DevicesAndPlacementTest(_BundleCase):
    """``devices`` names the full registration list and every stage says
    whether it runs on the primary device or across the mesh."""

    def test_hip_device_api_is_preserved_and_accepted(self) -> None:
        devices = Devices(api="hip", ordinals=[0])
        self.assertEqual(devices.to_json(), {"api": "hip", "ordinals": [0]})
        self.assertEqual(
            self.problems(
                lambda doc: doc.__setitem__("devices", devices.to_json())
            ),
            [],
        )

    def test_unknown_device_api_is_rejected(self) -> None:
        self.assertReported(
            "devices.api must be",
            lambda doc: doc.__setitem__(
                "devices", {"api": "rocm", "ordinals": [0]}
            ),
        )

    def test_writer_emits_the_device_schema(self) -> None:
        manifest = build_av_manifest(
            "minimax-h3-fl2va",
            H3_DIMS,
            {name: _ZERO_HASH for name in _COMPILED},
            Devices(api="cuda", ordinals=[0, 1]),
            H3_HOST_PLAN,
            placeholders=frozenset(H3_STAGE_ORDER) - set(_COMPILED),
            placements={"denoise_compute": "mesh", "denoise_predict": "mesh"},
        )
        doc = manifest.to_json()
        self.assertEqual(doc["devices"], {"api": "cuda", "ordinals": [0, 1]})
        stages = doc["stages"]
        assert isinstance(stages, list)
        self.assertEqual(
            {s["name"]: s["placement"] for s in stages},
            {
                "h3_vision_encoder": "primary",
                "h3_text_encoder": "primary",
                "h3_keyframe_vae_encoder": "primary",
                "denoise_compute": "mesh",
                "denoise_predict": "mesh",
                "vae_decode": "primary",
                "audio_vae_decode": "primary",
            },
        )

    def test_unknown_placement_target_is_rejected_by_the_writer(self) -> None:
        with self.assertRaises(SystemExit):
            build_av_manifest(
                "minimax-h3-fl2va",
                H3_DIMS,
                {},
                Devices(api="cuda", ordinals=[0]),
                H3_HOST_PLAN,
                placeholders=frozenset(H3_STAGE_ORDER),
                placements={"vae_decode": "replicated"},
            )

    def test_multi_device_mesh_bundle_validates(self) -> None:
        def mutate(doc: Doc) -> None:
            doc["devices"] = {"api": "cuda", "ordinals": [0, 1]}
            for name in ("denoise_compute", "denoise_predict"):
                _stage(doc, name)["placement"] = "mesh"

        self.assertEqual(self.problems(mutate), [])

    def test_mesh_needs_a_second_device(self) -> None:
        self.assertReported(
            "needs two or more devices",
            lambda doc: _stage(doc, "denoise_compute").__setitem__(
                "placement", "mesh"
            ),
        )

    def test_empty_ordinals_are_reported(self) -> None:
        self.assertReported(
            "devices.ordinals must be a non-empty",
            lambda doc: doc.__setitem__(
                "devices", {"api": "cuda", "ordinals": []}
            ),
        )

    def test_repeated_ordinal_is_reported(self) -> None:
        self.assertReported(
            "repeats an ordinal",
            lambda doc: doc.__setitem__(
                "devices", {"api": "cuda", "ordinals": [0, 0]}
            ),
        )

    def test_unknown_placement_is_reported(self) -> None:
        self.assertReported(
            "placement must be one of",
            lambda doc: _stage(doc, "vae_decode").__setitem__(
                "placement", "mirror"
            ),
        )

    def test_missing_placement_is_reported(self) -> None:
        def mutate(doc: Doc) -> None:
            _stage(doc, "vae_decode").pop("placement")

        self.assertReported("placement must be one of", mutate)

    def test_retired_device_key_is_reported(self) -> None:
        def mutate(doc: Doc) -> None:
            doc["device"] = doc.pop("devices")

        self.assertReported("manifest missing 'devices'", mutate)


class GraphSignatureTest(_BundleCase):
    def signature_problems(
        self, edit: Callable[[dict[str, GraphSignature]], None] | None = None
    ) -> list[str]:
        self.assertEqual(self.problems(), [])
        signatures = _matching_signatures()
        if edit is not None:
            edit(signatures)
        return check_graph_signatures(self.bundle, signatures)

    def test_matching_graphs_pass(self) -> None:
        self.assertEqual(self.signature_problems(), [])

    def test_mesh_signal_buffers_are_not_manifest_inputs(self) -> None:
        """A sequence-parallel ``denoise_compute`` graph appends one signal
        buffer per rank after its 13 manifest inputs (``DenoiseComputeStep``
        docstring); the mesh loader binds those, so the check accepts them
        and nothing else."""

        def mesh(signatures: dict[str, GraphSignature]) -> None:
            dc = signatures["denoise_compute"]
            signals = tuple(
                TensorSignature("signal", (), host=False, buffer=True)
                for _ in range(2)
            )
            signatures["denoise_compute"] = GraphSignature(
                inputs=(*dc.inputs, *signals), outputs=dc.outputs
            )

        self.assertEqual(self.signature_problems(mesh), [])

    def test_an_extra_tensor_input_is_reported(self) -> None:
        def extra(signatures: dict[str, GraphSignature]) -> None:
            dc = signatures["denoise_compute"]
            signatures["denoise_compute"] = GraphSignature(
                inputs=(*dc.inputs, _sig("float32", [-1, 96])),
                outputs=dc.outputs,
            )

        found = self.signature_problems(extra)
        self.assertEqual(
            found,
            [
                "SIG: denoise_compute: 13 inputs != graph 14 (1 extra "
                "tensor input(s))"
            ],
        )

    def test_rank3_denoise_predict_is_reported(self) -> None:
        def rank3(signatures: dict[str, GraphSignature]) -> None:
            dp = signatures["denoise_predict"]
            batched = _sig("float32", [-1, -1, 96])
            signatures["denoise_predict"] = GraphSignature(
                inputs=(batched, *dp.inputs[1:]),
                outputs=(batched, dp.outputs[1]),
            )

        found = self.signature_problems(rank3)
        self.assertTrue(
            any(
                p.startswith("SIG: denoise_predict.latents_video: rank 2")
                for p in found
            ),
            found,
        )
        self.assertTrue(
            any(
                "denoise_predict.output0 -> video stream state" in p
                for p in found
            ),
            found,
        )

    def test_chained_output_dtype_is_reported(self) -> None:
        def bf16_pred(signatures: dict[str, GraphSignature]) -> None:
            dc = signatures["denoise_compute"]
            signatures["denoise_compute"] = GraphSignature(
                inputs=dc.inputs,
                outputs=(_sig("bfloat16", [-1, 96]), dc.outputs[1]),
            )

        found = self.signature_problems(bf16_pred)
        self.assertEqual(
            found,
            [
                "SIG: denoise_compute.output0 -> denoise_predict.pred_video: "
                "dtype float32 != graph bfloat16"
            ],
        )

    def test_count_static_dim_and_host_are_reported(self) -> None:
        def edit(signatures: dict[str, GraphSignature]) -> None:
            vae = signatures["vae_decode"]
            signatures["vae_decode"] = GraphSignature(
                inputs=(
                    vae.inputs[0],
                    _sig("int64", [64, -1]),
                    _sig("int64", [-1, -1], host=True),
                    vae.inputs[3],
                ),
                outputs=(),
            )

        found = self.signature_problems(edit)
        for needle in (
            "SIG: vae_decode: 13 inputs != graph 4",
            "SIG: vae_decode.tile_rows: dim 0 is -1 but the graph's is static 64",
            "SIG: vae_decode.tile_cols: host False != graph True",
            "SIG: vae_decode: 3 outputs != graph 0",
        ):
            self.assertIn(needle, found)

    def test_missing_signature_is_reported(self) -> None:
        def drop(signatures: dict[str, GraphSignature]) -> None:
            del signatures["vae_decode"]

        found = self.signature_problems(drop)
        self.assertEqual(
            found, ["SIG: vae_decode: no captured graph signature"]
        )


class V1ValidatorTest(_BundleCase):
    def test_v2_constructs_under_v1_are_rejected(self) -> None:
        def mutate(doc: Doc) -> None:
            doc["schema_version"] = SCHEMA_V1

        found = self.problems(mutate)
        for needle in (
            "requires schema_version 2",
            "input kind 'video_latents'",
            "placeholder stage",
        ):
            self.assertTrue(any(needle in p for p in found), (needle, found))


class ReplicatedWeightCollapseTest(unittest.TestCase):
    """A mesh export captures each replicated weight once per device; the
    bundle stores it once, under the base name."""

    @staticmethod
    def raw(payload: bytes) -> tuple[bytes, tuple[int, ...], str]:
        return (payload, (len(payload) // 4,), "float32")

    def test_a_replicated_weight_is_stored_once(self) -> None:
        entries = {
            "dit.w._shard.0": self.raw(b"aaaa"),
            "dit.w._shard.1": self.raw(b"aaaa"),
            "norm.g._shard.0": self.raw(b"bbbb"),
            "norm.g._shard.1": self.raw(b"bbbb"),
            "solo.b": self.raw(b"cccc"),
        }
        stored = collapse_replicated_shards("denoise_compute", entries)
        self.assertEqual(sorted(stored), ["dit.w", "norm.g", "solo.b"])
        self.assertEqual(stored["dit.w"], entries["dit.w._shard.0"])
        self.assertEqual(stored["solo.b"], entries["solo.b"])

    def test_three_devices_collapse_to_one(self) -> None:
        entries = {f"dit.w._shard.{d}": self.raw(b"aaaa") for d in range(3)}
        self.assertEqual(
            sorted(collapse_replicated_shards("s", entries)), ["dit.w"]
        )

    def test_a_non_replicated_weight_is_untouched(self) -> None:
        entries = {"dit.w": self.raw(b"aaaa")}
        self.assertEqual(collapse_replicated_shards("s", entries), entries)

    def test_differing_shards_are_refused(self) -> None:
        entries = {
            "dit.w._shard.0": self.raw(b"aaaa"),
            "dit.w._shard.1": self.raw(b"aaab"),
        }
        with self.assertRaises(SystemExit) as caught:
            collapse_replicated_shards("denoise_compute", entries)
        message = str(caught.exception)
        self.assertIn("'dit.w' differs between device 0 and device 1", message)
        self.assertIn("only a replicated", message)

    def test_shards_that_do_not_number_from_zero_are_refused(self) -> None:
        entries = {
            "dit.w._shard.0": self.raw(b"aaaa"),
            "dit.w._shard.2": self.raw(b"aaaa"),
        }
        with self.assertRaises(SystemExit) as caught:
            collapse_replicated_shards("s", entries)
        self.assertIn("do not number 0..1", str(caught.exception))

    def test_a_base_and_its_shards_together_are_refused(self) -> None:
        entries = {
            "dit.w": self.raw(b"aaaa"),
            "dit.w._shard.0": self.raw(b"aaaa"),
        }
        with self.assertRaises(SystemExit) as caught:
            collapse_replicated_shards("s", entries)
        self.assertIn("are both present", str(caught.exception))


class OverlayStageManifestTest(_BundleCase):
    """The SP-N bundle is a one-stage overlay: the base bundle's document
    with ``devices``, the overlaid stage's ``mef_sha256`` and the placements
    changed, and nothing else."""

    NEW_SHA = "ab" * 32

    def overlay(
        self, ordinals: list[int], stage: str = "denoise_compute"
    ) -> Doc:
        return overlay_stage_manifest(
            self.doc,
            stage=stage,
            mef_sha256=self.NEW_SHA,
            devices=Devices(api="cuda", ordinals=ordinals),
        )

    def test_a_two_rank_overlay_places_only_the_stage_on_the_mesh(self) -> None:
        doc = self.overlay([0, 1])
        self.assertEqual(doc["devices"], {"api": "cuda", "ordinals": [0, 1]})
        placements = {s["name"]: s["placement"] for s in _stages(doc)}
        self.assertEqual(
            placements,
            {
                "h3_vision_encoder": "primary",
                "h3_text_encoder": "primary",
                "h3_keyframe_vae_encoder": "primary",
                "denoise_compute": "mesh",
                "denoise_predict": "primary",
                "vae_decode": "primary",
                "audio_vae_decode": "primary",
            },
        )
        self.assertEqual(
            _stage(doc, "denoise_compute")["mef_sha256"], self.NEW_SHA
        )
        self.assertEqual(
            _stage(doc, "denoise_compute")["mef"], "denoise_compute.mef"
        )

    def test_a_single_rank_overlay_is_all_primary(self) -> None:
        doc = self.overlay([0])
        self.assertEqual(doc["devices"], {"api": "cuda", "ordinals": [0]})
        self.assertEqual(
            {s["placement"] for s in _stages(doc)},
            {"primary"},
        )
        self.assertEqual(
            _stage(doc, "denoise_compute")["mef_sha256"], self.NEW_SHA
        )

    def test_every_other_stage_is_unchanged(self) -> None:
        doc = self.overlay([0, 1, 2, 3])
        before = copy.deepcopy(self.doc)
        for name in [_name(s) for s in _stages(before)]:
            if name == "denoise_compute":
                continue
            stripped_before = {
                k: v
                for k, v in _stage(before, name).items()
                if k != "placement"
            }
            stripped_after = {
                k: v for k, v in _stage(doc, name).items() if k != "placement"
            }
            self.assertEqual(stripped_after, stripped_before)
        for key in ("geometry", "schedule", "encoding", "output", "host_plan"):
            self.assertEqual(doc[key], before[key], key)
        self.assertEqual(doc["schema_version"], before["schema_version"])
        self.assertEqual(doc["model_id"], before["model_id"])

    def test_the_base_document_is_not_mutated(self) -> None:
        before = copy.deepcopy(self.doc)
        self.overlay([0, 1])
        self.assertEqual(self.doc, before)

    def test_a_retained_mesh_stage_refuses_a_device_set_change(self) -> None:
        base = copy.deepcopy(self.doc)
        base["devices"] = {"api": "cuda", "ordinals": [0, 1]}
        _stage(base, "denoise_compute")["placement"] = "mesh"
        with self.assertRaises(ValueError) as caught:
            overlay_stage_manifest(
                base,
                stage="denoise_predict",
                mef_sha256=self.NEW_SHA,
                devices=Devices(api="cuda", ordinals=[0]),
            )
        self.assertIn("mesh stage", str(caught.exception))

    def test_a_placeholder_stage_gains_its_artifact_names(self) -> None:
        doc = self.overlay([0], stage="h3_text_encoder")
        stage = _stage(doc, "h3_text_encoder")
        self.assertEqual(stage["mef"], "h3_text_encoder.mef")
        self.assertEqual(
            stage["weights"], "h3_text_encoder.weights.safetensors"
        )
        self.assertEqual(stage["mef_sha256"], self.NEW_SHA)

    def test_an_unknown_stage_is_refused(self) -> None:
        with self.assertRaises(ValueError) as caught:
            self.overlay([0], stage="denoise_compute_v2")
        self.assertIn("is not one of", str(caught.exception))

    def test_a_v1_base_is_refused(self) -> None:
        base = copy.deepcopy(self.doc)
        base["schema_version"] = SCHEMA_V1
        with self.assertRaises(ValueError) as caught:
            overlay_stage_manifest(
                base,
                stage="denoise_compute",
                mef_sha256=self.NEW_SHA,
                devices=Devices(api="cuda", ordinals=[0]),
            )
        self.assertIn("schema v2", str(caught.exception))

    def test_the_overlay_bundle_validates_on_disk(self) -> None:
        """The written overlay -- new MEF + derived bundle.json + symlinked
        base files -- passes the same validator the export runs."""
        doc = self.overlay([0, 1])
        out = self.bundle / "overlay"
        out.mkdir()
        (out / "denoise_compute.mef").write_bytes(b"sp2")
        _stage(doc, "denoise_compute")["mef_sha256"] = sha256_file(
            out / "denoise_compute.mef"
        )
        for path in sorted(self.bundle.rglob("*")):
            if path.is_dir() or path.parts[-1] == "overlay":
                continue
            rel = path.relative_to(self.bundle)
            if str(rel) == "overlay":
                continue
            dest = out / rel
            if dest.exists() or dest.is_symlink():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(path)
        (out / BUNDLE_MANIFEST_NAME).write_text(json.dumps(doc))
        self.assertEqual(validate_bundle_dir(out), [])

    def test_a_legacy_device_base_is_upgraded(self) -> None:
        """A base exported before the device set existed names one ``device``
        and no placements. The overlay rewrites the document to the
        device-set schema rather than refusing the base."""
        legacy = copy.deepcopy(self.doc)
        legacy.pop("devices")
        legacy["device"] = {"api": "cuda", "ordinal": 0}
        for stage in _stages(legacy):
            stage.pop("placement")

        doc = overlay_stage_manifest(
            legacy,
            stage="denoise_compute",
            mef_sha256=self.NEW_SHA,
            devices=Devices(api="cuda", ordinals=[0, 1]),
        )
        self.assertNotIn("device", doc)
        self.assertEqual(doc["devices"], {"api": "cuda", "ordinals": [0, 1]})
        self.assertEqual(
            {s["name"]: s["placement"] for s in _stages(doc)},
            {
                "h3_vision_encoder": "primary",
                "h3_text_encoder": "primary",
                "h3_keyframe_vae_encoder": "primary",
                "denoise_compute": "mesh",
                "denoise_predict": "primary",
                "vae_decode": "primary",
                "audio_vae_decode": "primary",
            },
        )

    def test_an_api_mismatch_with_the_base_is_refused(self) -> None:
        base = copy.deepcopy(self.doc)
        base["devices"] = {"api": "cpu", "ordinals": [0]}
        with self.assertRaises(ValueError) as caught:
            overlay_stage_manifest(
                base,
                stage="denoise_compute",
                mef_sha256=self.NEW_SHA,
                devices=Devices(api="cuda", ordinals=[0, 1]),
            )
        self.assertIn("compiles for cuda", str(caught.exception))

    def test_a_stale_overlaid_hash_is_reported(self) -> None:
        doc = self.overlay([0, 1])
        (self.bundle / BUNDLE_MANIFEST_NAME).write_text(json.dumps(doc))
        problems = validate_bundle_dir(self.bundle)
        self.assertTrue(
            any("mef_sha256 does not match" in p for p in problems), problems
        )


class BundleDevicesTest(unittest.TestCase):
    """``bundle_devices`` reads both spellings of the device registration."""

    def test_the_device_set_is_read_verbatim(self) -> None:
        devices = bundle_devices(
            {"devices": {"api": "cuda", "ordinals": [0, 2]}}
        )
        self.assertEqual(devices, Devices(api="cuda", ordinals=[0, 2]))

    def test_the_single_device_form_becomes_a_one_element_set(self) -> None:
        devices = bundle_devices({"device": {"api": "cuda", "ordinal": 3}})
        self.assertEqual(devices, Devices(api="cuda", ordinals=[3]))

    def test_the_device_set_wins_over_the_single_device(self) -> None:
        devices = bundle_devices(
            {
                "device": {"api": "cpu", "ordinal": 0},
                "devices": {"api": "cuda", "ordinals": [1]},
            }
        )
        self.assertEqual(devices, Devices(api="cuda", ordinals=[1]))

    def test_a_document_with_neither_is_refused(self) -> None:
        with self.assertRaises(ValueError) as caught:
            bundle_devices({})
        self.assertIn("neither devices nor device", str(caught.exception))


class SafetensorsLayoutTest(unittest.TestCase):
    """The overlay reuses the base bundle's weights file when the collapsed
    tensors match; the layout comparison is names, dtypes and shapes only."""

    @staticmethod
    def write(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
        header = {
            name: {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [0, 0],
            }
            for name, (dtype, shape) in tensors.items()
        }
        body = json.dumps(header).encode()
        path.write_bytes(len(body).to_bytes(8, "little") + body)

    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_equal_layouts_compare_equal(self) -> None:
        one = self.dir / "one.safetensors"
        two = self.dir / "two.safetensors"
        tensors = {"dit.w": ("BF16", [4, 8]), "norm.g": ("F32", [8])}
        self.write(one, tensors)
        self.write(two, dict(reversed(list(tensors.items()))))
        self.assertEqual(safetensors_layout(one), safetensors_layout(two))
        self.assertEqual(
            safetensors_layout(one),
            (("dit.w", "BF16", (4, 8)), ("norm.g", "F32", (8,))),
        )

    def test_a_replicated_name_change_is_a_difference(self) -> None:
        base = self.dir / "base.safetensors"
        sp = self.dir / "sp.safetensors"
        self.write(base, {"dit.w": ("BF16", [4, 8])})
        self.write(sp, {"dit.w._shard.0": ("BF16", [4, 8])})
        self.assertNotEqual(safetensors_layout(base), safetensors_layout(sp))

    def test_a_shape_or_dtype_change_is_a_difference(self) -> None:
        base = self.dir / "base.safetensors"
        other = self.dir / "other.safetensors"
        self.write(base, {"dit.w": ("BF16", [4, 8])})
        self.write(other, {"dit.w": ("BF16", [8, 4])})
        self.assertNotEqual(safetensors_layout(base), safetensors_layout(other))
        self.write(other, {"dit.w": ("F32", [4, 8])})
        self.assertNotEqual(safetensors_layout(base), safetensors_layout(other))

    def test_the_metadata_entry_is_ignored(self) -> None:
        path = self.dir / "meta.safetensors"
        header = {
            "__metadata__": {"format": "pt"},
            "dit.w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]},
        }
        body = json.dumps(header).encode()
        path.write_bytes(len(body).to_bytes(8, "little") + body)
        self.assertEqual(safetensors_layout(path), (("dit.w", "BF16", (4,)),))
        self.assertIn("__metadata__", safetensors_header(path))

    def test_a_truncated_file_is_refused(self) -> None:
        path = self.dir / "short.safetensors"
        path.write_bytes(b"\x05\x00\x00\x00\x00\x00\x00\x00{}")
        with self.assertRaises(ValueError):
            safetensors_layout(path)


# The shape of the assembly a traced graph prints: each weight is a
# ``mo.constant.external`` op whose ``name`` attribute is the registry key.
_MLIR = """
module {
  func.func @stub() -> !mo.tensor<[4], bf16> {
    %0 = "mo.constant.external"() <{name = "transformer.final_layer.norm.weight", align = 64 : ui64, device = #mo.device<"cuda", 0 : i32>, has_alias = false, is_placeholder = false}> : () -> !mo.tensor<[4], bf16>
    %1 = "mo.constant.external"() <{name = "transformer.blocks.0.attn.qkv_proj.weight", align = 64 : ui64, device = #mo.device<"cuda", 0 : i32>, has_alias = false, is_placeholder = false}> : () -> !mo.tensor<[4], bf16>
    %2 = "mo.add"(%0, %1) : (!mo.tensor<[4], bf16>, !mo.tensor<[4], bf16>) -> !mo.tensor<[4], bf16>
    return %2 : !mo.tensor<[4], bf16>
  }
}
"""


# What the compiler actually prints: the op carries its own assembly format,
# so the name is an ``[name = "..."]`` attribute on the op's line rather than
# the generic ``<{...}>`` block. Captured from a real DiT export's dump.
_CUSTOM_MLIR = """
module {
  func.func @stub() -> !mo.tensor<[4], bf16> {
    %0 = mo.constant.external [name = "transformer.condition_proj.weight", align = 1, device = #M.device_ref<"cpu", 0>] : !mo.tensor<[5376, 5120], bf16>
    %1 = mo.constant.external [name = "transformer.blocks.0.attn.qkv_proj.weight", align = 1, device = #M.device_ref<"cuda", 0>] : !mo.tensor<[4], bf16>
    return %1 : !mo.tensor<[4], bf16>
  }
}
"""


class ExternalWeightNames(unittest.TestCase):
    """The declared-weight receipts the exporter records."""

    def test_names_come_out_in_declaration_order(self) -> None:
        self.assertEqual(
            external_weight_names(_MLIR),
            (
                "transformer.final_layer.norm.weight",
                "transformer.blocks.0.attn.qkv_proj.weight",
            ),
        )

    def test_a_weight_free_graph_declares_nothing(self) -> None:
        self.assertEqual(external_weight_names("module {}"), ())

    def test_the_compilers_own_printing_form_is_read(self) -> None:
        self.assertEqual(
            external_weight_names(_CUSTOM_MLIR),
            (
                "transformer.condition_proj.weight",
                "transformer.blocks.0.attn.qkv_proj.weight",
            ),
        )

    def test_a_placeholder_declaration_is_not_a_registry_name(self) -> None:
        text = (
            '    %1 = mo.constant.external [name = "adaln_proj.linear.weight", '
            'align = 1, device = #M.device_ref<"cpu", 0>, isPlaceholder = true] '
            ": !mo.tensor<[96768, 2688], bf16>"
        )
        self.assertEqual(external_weight_names(text), ())
        generic = (
            '    %1 = "mo.constant.external"() <{name = "adaln_proj.linear.weight", '
            "is_placeholder = true}> : () -> !mo.tensor<[4], bf16>"
        )
        self.assertEqual(external_weight_names(generic), ())

    def test_a_weight_named_twice_is_declared_once(self) -> None:
        once = _CUSTOM_MLIR.splitlines()[3]
        text = "\n".join([once, once])
        self.assertEqual(
            external_weight_names(text), ("transformer.condition_proj.weight",)
        )

    def test_an_op_name_is_not_mistaken_for_a_weight_name(self) -> None:
        text = 'func.func @f() { "mo.op"() <{sym_name = "not.a.weight"}> : () -> () }'
        self.assertEqual(external_weight_names(text), ())


if __name__ == "__main__":
    unittest.main()


class DeclaredWeights(unittest.TestCase):
    """``external_weights`` in the manifest, and the check that reads it."""

    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.doc = json.loads(_H3_GOLDEN)

    def write_weights(self, stage: str, names: list[str]) -> None:
        header = {
            name: {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}
            for name in names
        }
        body = json.dumps(header).encode()
        path = self.dir / f"{stage}.weights.safetensors"
        path.write_bytes(len(body).to_bytes(8, "little") + body)

    def write_manifest(self, doc: Doc | None = None) -> None:
        (self.dir / BUNDLE_MANIFEST_NAME).write_text(
            json.dumps(doc or self.doc)
        )

    def test_the_builder_records_what_each_graph_declares(self) -> None:
        manifest = build_av_manifest(
            "m",
            H3_DIMS,
            {name: "0" * 64 for name in H3_STAGE_ORDER},
            Devices(api="cuda", ordinals=[0]),
            H3_HOST_PLAN,
            external_weights={"denoise_compute": ("a.w", "b.w")},
        )
        doc = manifest.to_json()
        self.assertEqual(
            _stage(doc, "denoise_compute")["external_weights"], ["a.w", "b.w"]
        )
        self.assertNotIn("external_weights", _stage(doc, "denoise_predict"))

    def test_the_builder_refuses_an_unknown_stage(self) -> None:
        with self.assertRaises(ValueError):
            build_av_manifest(
                "m",
                H3_DIMS,
                {name: "0" * 64 for name in H3_STAGE_ORDER},
                Devices(api="cuda", ordinals=[0]),
                H3_HOST_PLAN,
                external_weights={"not_a_stage": ("a.w",)},
            )

    def test_an_overlay_records_its_own_stage_only(self) -> None:
        doc = overlay_stage_manifest(
            self.doc,
            stage="denoise_compute",
            mef_sha256="1" * 64,
            devices=Devices(api="cuda", ordinals=[0, 1]),
            external_weights=("dit.w",),
        )
        self.assertEqual(
            _stage(doc, "denoise_compute")["external_weights"], ["dit.w"]
        )
        self.assertNotIn("external_weights", _stage(doc, "vae_decode"))

    def declare(self, stage: str, names: list[str]) -> None:
        for entry in self.doc["stages"]:
            if entry["name"] == stage:
                entry["external_weights"] = names

    def test_every_declared_name_found_is_a_pass(self) -> None:
        self.declare("denoise_compute", ["dit.w", "dit.b"])
        self.write_weights("denoise_compute", ["dit.w", "dit.b"])
        self.write_manifest()
        self.assertEqual(
            check_declared_weights(
                self.dir, {"denoise_compute": ["dit.w", "dit.b"]}
            ),
            [],
        )

    def test_a_declared_name_the_file_lacks_is_reported(self) -> None:
        self.declare("denoise_compute", ["transformer.final_layer.norm.weight"])
        self.write_weights(
            "denoise_compute", ["transformer.final_layer.video_out.weight"]
        )
        self.write_manifest()
        problems = check_declared_weights(self.dir)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("WEIGHTS: denoise_compute", problems[0])
        self.assertIn("transformer.final_layer.norm.weight", problems[0])

    def test_a_declaration_read_as_empty_is_a_problem(self) -> None:
        # The parser coming back empty is indistinguishable from a
        # weight-free stage once the bundle is on disk, so the exporting
        # process -- which knows the stage wrote weights -- says so here.
        self.write_weights("denoise_compute", ["dit.w"])
        self.write_manifest()
        problems = check_declared_weights(self.dir, {"denoise_compute": []})
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("DECLARED: denoise_compute", problems[0])
        self.assertIn("the declaration was not read", problems[0])

    def test_the_manifest_record_must_match_the_capture(self) -> None:
        self.declare("denoise_compute", ["dit.w"])
        self.write_weights("denoise_compute", ["dit.w"])
        self.write_manifest()
        problems = check_declared_weights(
            self.dir, {"denoise_compute": ["dit.w", "dit.b"]}
        )
        # The record disagrees with the capture, and the file cannot satisfy
        # the graph's names: both are reported.
        self.assertEqual(len(problems), 2, problems)
        self.assertIn("RECORD: denoise_compute", problems[0])
        self.assertIn("WEIGHTS: denoise_compute", problems[1])

    def test_the_old_alias_rule_fails_where_the_loader_binds(self) -> None:
        """The regression: expanding every name to ``._shard.<i>`` must not
        satisfy a graph that declares the base name."""
        self.declare("denoise_compute", ["dit.w"])
        self.write_weights("denoise_compute", ["dit.w"])
        self.write_manifest()

        def alias(name: str) -> tuple[str, ...]:
            return (f"{name}._shard.0", f"{name}._shard.1")

        problems = check_declared_weights(self.dir, bind_names=alias)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("cannot satisfy 1 of 1", problems[0])
        self.assertEqual(check_declared_weights(self.dir), [])

    def test_only_limits_the_check_to_the_overlaid_stage(self) -> None:
        self.declare("denoise_compute", ["dit.w"])
        self.write_weights("denoise_compute", ["other.w"])
        self.write_manifest()
        self.assertEqual(
            check_declared_weights(self.dir, only={"vae_decode"}), []
        )
        self.assertEqual(len(check_declared_weights(self.dir)), 1)

    def test_a_stage_without_a_record_is_not_checked(self) -> None:
        self.write_manifest()
        self.assertEqual(check_declared_weights(self.dir), [])
