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
"""Export a FLUX.2-Klein text-to-image bundle for the Mach engine.

Produces one bundle directory per resolution: a MEF per pipeline stage
(text_encoder, denoise_compute, denoise_predict, vae_decode), a safetensors
weight registry per weighted stage, the constant graph inputs, and
``bundle.json`` — the sha256-bound manifest the engine boots a diffusion
bundle from (see ``max/mach/docs/diffusion.md``).

The tool stages the same component classes ``Flux2KleinExecutor`` serves —
``Qwen3TextEncoderKleinModel``, ``DenoiseCompute``, ``DenoisePredict``,
``VaeDecoder`` — at their native encodings on the target device, and
captures each component's compiled graph with ``diffusion_capture``, which
hooks ``InferenceSession.compile_reusing_mefs`` and ``init_all``: the
chokepoint both ``session.load(graph)`` and ModuleV3 ``Module.compile``
reach. The exported MEFs are the graphs the product compiles, one per stage.

Encodings: ``--encoding native`` exports whatever the pipeline resolves for
the device (bf16 on CUDA; int8 W8A8 on Apple silicon, where it is klein's
default). ``bf16``/``int8`` force the Apple-silicon quantization toggle;
CUDA has no int8 path, so a forced ``int8`` export fails there at load.

``--tiny`` skips the model entirely and emits the KB-scale fixture bundle
(production stage topology over stub graphs, pinned latents, golden image)
that ``engine-driver``'s ``diffusion_byte_gate`` test consumes.

Run via Bazel on a GPU machine:

    ./bazelw run //max/mach/tools/gen-mef:gen_mef_diffusion -- \\
        --output-dir ~/bundles/klein-512 --width 512 --height 512

CPU-only tiny fixture (no GPU needed): add ``--tiny --tiny-device cpu``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
from diffusion_bundle import (
    attention_bias,
    check_dimensions,
    check_forced_encoding,
    check_scheduler_matches_engine,
    check_tiny_conflicts,
    export_tiny_bundle,
    pad_tokens,
    seeded_normal_latents,
    stage_weights,
    write_const,
    write_main_weights_shim,
)
from diffusion_capture import StageCapture
from diffusion_manifest import (
    KIND_ATTENTION_MASK,
    KIND_CONST,
    KIND_DT,
    KIND_GUIDANCE,
    KIND_LATENTS,
    KIND_PREV_OUTPUT,
    KIND_TEXT_EMBEDS,
    KIND_TIMESTEP,
    KIND_TOKEN_IDS,
    BundleManifest,
    Devices,
    Geometry,
    Schedule,
    Stage,
    StageInput,
    sha256_file,
    validate_bundle_dir,
)
from max.driver import CPU, Accelerator, Buffer, Device, DeviceSpec
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import Graph
from max.graph.weights import load_weights
from max.pipelines import PIPELINE_REGISTRY, PipelineConfig
from max.pipelines.architectures.flux2.components import (
    DenoiseCompute,
    DenoisePredict,
    VaeDecoder,
)
from max.pipelines.architectures.flux2.tokenizer import Flux2Tokenizer
from max.pipelines.architectures.qwen3_common.text_encoder import (
    Qwen3TextEncoderKleinModel,
)
from max.pipelines.diffusion.schedulers import SchedulerFactory
from max.pipelines.lib import float32_array_to_buffer
from max.pipelines.lib.config.model_config import (
    _resolve_component_encoding_and_weights,
)
from max.pipelines.lib.model_manifest import ModelManifest
from max.pipelines.modeling.config_enums import supported_encoding_dtype
from max.pipelines.modeling.types import PipelineTask

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_MANIFEST_DTYPE: Mapping[DType, str] = {
    DType.float32: "float32",
    DType.bfloat16: "bfloat16",
    DType.int64: "int64",
    DType.int32: "int32",
    DType.uint32: "uint32",
    DType.uint8: "uint8",
}

# Distilled klein is trained for exactly this step count; the tokenizer
# enforces it, so the bundle pins its step bounds to it.
_DISTILLED_KLEIN_NUM_STEPS = 4
# Executor-level default for non-distilled pixel pipelines.
_DEFAULT_NUM_STEPS = 50
# Distilled-guidance transformer input; klein's serving default.
_DEFAULT_GUIDANCE = 3.5

# The tokenizer applies this scheduler override for every FLUX.2 pipeline
# (Flux2Tokenizer.__init__); the bundle must record the same scheduler the
# export ran under.
_FLUX2_SCHEDULER_OVERRIDES: Mapping[str, bool] = {"use_empirical_mu": True}

# Stage names in dispatch order, keyed by the graph names the components
# compile under.
_GRAPH_TO_STAGE: Mapping[str, str] = {
    "qwen3_text_encoder": "text_encoder",
    "denoise_compute": "denoise_compute",
    "denoise_predict": "denoise_predict",
    "vae_decode": "vae_decode",
}


def _build_text_ids(seq_len: int) -> npt.NDArray[np.int64]:
    """Text position IDs ``(T=0, H=0, W=0, L=arange)``, shape (1, S, 4) —
    the tokenizer's ``_build_text_ids`` at the graph's int64 dtype."""
    coords = np.stack(
        [
            np.zeros(seq_len, dtype=np.int64),
            np.zeros(seq_len, dtype=np.int64),
            np.zeros(seq_len, dtype=np.int64),
            np.arange(seq_len, dtype=np.int64),
        ],
        axis=-1,
    )
    return np.ascontiguousarray(coords[np.newaxis, :, :])


def _build_latent_image_ids(
    packed_h: int, packed_w: int
) -> npt.NDArray[np.int64]:
    """Latent position IDs over the packed grid, shape (1, seq, 4) — the
    tokenizer's ``_prepare_latent_image_ids`` at the graph's int64 dtype."""
    t, h, w, l = np.meshgrid(
        np.array([0], dtype=np.int64),
        np.arange(packed_h, dtype=np.int64),
        np.arange(packed_w, dtype=np.int64),
        np.array([0], dtype=np.int64),
        indexing="ij",
    )
    ids = np.stack([t, h, w, l], axis=-1).reshape(-1, 4)
    return np.ascontiguousarray(ids[np.newaxis, :, :])


def _registry_encoding(shim: StageCapture) -> str:
    """The bundle's recorded encoding, measured from the exported transformer
    registry rather than assumed from flags (Apple klein quantizes to int8
    W8A8 at load; no checkpoint carries those tensors)."""
    registry = shim.registries.get("denoise_compute", {})
    for value in registry.values():
        if getattr(value, "dtype", None) == DType.int8:
            return "int8_w8a8"
    return "bf16"


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a FLUX.2-Klein diffusion bundle for Mach"
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="Bundle output directory"
    )
    parser.add_argument(
        "--model",
        default="black-forest-labs/FLUX.2-klein-4B",
        help="HuggingFace model id or local path",
    )
    parser.add_argument(
        "--width", type=int, default=512, help="Output image width"
    )
    parser.add_argument(
        "--height", type=int, default=512, help="Output image height"
    )
    parser.add_argument(
        "--encoding",
        choices=("native", "bf16", "int8"),
        default="native",
        help="Weight encoding: the pipeline's device-native choice, or force "
        "the Apple-silicon int8-W8A8 toggle on/off",
    )
    parser.add_argument(
        "--device-id", type=int, default=0, help="Accelerator ordinal"
    )
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=512,
        help="Padded prompt length the text encoder compiles at",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for --tiny fixtures and --reference images",
    )
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="Emit the KB-scale fixture bundle (stub graphs, pinned latents, "
        "golden image) instead of exporting the model",
    )
    parser.add_argument(
        "--tiny-device",
        choices=("cpu", "accelerator"),
        default="accelerator",
        help="Device the --tiny bundle compiles for",
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="After exporting, run the denoising loop in-process from the "
        "engine's seeded latents and write reference_image.bin — the "
        "byte-identity reference for the release runbook",
    )
    parser.add_argument(
        "--reference-prompt",
        default="a red bicycle leaning on a white wall",
        help="Prompt for --reference",
    )
    args = parser.parse_args(argv)
    if args.tiny:
        # The tiny fixture reads none of the model-export flags; refuse
        # explicit ones rather than silently ignoring them. An explicit
        # default-valued pass is indistinguishable from an omission in
        # argparse, so only non-default values are caught.
        flags = {
            "--reference": "reference",
            "--encoding": "encoding",
            "--model": "model",
            "--width": "width",
            "--height": "height",
            "--max-prompt-tokens": "max_prompt_tokens",
        }
        check_tiny_conflicts(
            {flag: getattr(args, dest) for flag, dest in flags.items()},
            {flag: parser.get_default(dest) for flag, dest in flags.items()},
        )
    return args


def _export_tiny(args: argparse.Namespace) -> None:
    if args.tiny_device == "cpu":
        device: Device = CPU()
        api = "cpu"
        ordinal = 0
    else:
        device = Accelerator(args.device_id)
        api = device.api
        ordinal = args.device_id
    session = InferenceSession(devices=[device])
    manifest_path = export_tiny_bundle(
        args.output_dir,
        session,
        device,
        device_api=api,
        device_ordinal=ordinal,
        seed=args.seed,
    )
    logger.info("tiny bundle written: %s", manifest_path)


def _export_model(args: argparse.Namespace) -> None:
    if args.encoding != "native":
        # Klein's int8 W8A8 path is Apple-silicon's default, decided at
        # component build time from this toggle; CUDA ignores it.
        os.environ["APPLE_FLUX2_INT8_W8A8"] = (
            "1" if args.encoding == "int8" else "0"
        )

    bundle_dir: Path = args.output_dir
    bundle_dir.mkdir(parents=True, exist_ok=True)
    write_main_weights_shim(bundle_dir)

    spec = DeviceSpec.accelerator(id=args.device_id)
    manifest = ModelManifest.from_model_path(args.model, device_specs=[spec])
    config = PipelineConfig(models=manifest)
    arch = PIPELINE_REGISTRY.retrieve_architecture(
        config.models.main_architecture_name,
        task=PipelineTask.PIXEL_GENERATION,
    )
    found = getattr(arch and arch.pipeline_model, "__name__", "none")
    if found != "Flux2KleinExecutor":
        raise SystemExit(
            f"{args.model} does not route to Flux2KleinExecutor (found "
            f"{found}); only FLUX.2-Klein bundles are supported"
        )
    models = config.models

    tokenizer = Flux2Tokenizer(
        model_path=args.model,
        pipeline_config=config,
        subfolder="tokenizer",
        max_length=args.max_prompt_tokens,
    )
    pad_token_id = int(tokenizer.delegate.pad_token_id)

    # Geometry, exactly as Flux2KleinExecutor.prepare_inputs derives it.
    transformer_entry = models["transformer"]
    te_entry = models["text_encoder"]
    vae_config = models["vae"].huggingface_config.to_dict()
    transformer_config = transformer_entry.huggingface_config.to_dict()
    te_config = te_entry.huggingface_config.to_dict()
    vae_scale = 2 ** (len(vae_config["block_out_channels"]) - 1)
    check_dimensions(args.width, args.height, vae_scale)
    packed_h = (args.height // vae_scale) // 2
    packed_w = (args.width // vae_scale) // 2
    image_seq = packed_h * packed_w
    in_channels = int(transformer_config["in_channels"])
    joint_attention_dim = int(transformer_config["joint_attention_dim"])
    vocab_size = int(te_config["vocab_size"])
    seq_len: int = args.max_prompt_tokens
    is_distilled = bool(models.metadata.get("is_distilled", False))
    default_steps = (
        _DISTILLED_KLEIN_NUM_STEPS if is_distilled else _DEFAULT_NUM_STEPS
    )

    # The scheduler config the tokenizer serves under: the repo's scheduler
    # entry plus the FLUX.2 tokenizer override. Recorded in the manifest so
    # the engine precomputes the same schedule.
    scheduler_cfg = dict(models["scheduler"].huggingface_config.to_dict())
    scheduler_class = scheduler_cfg.get("_class_name")
    if scheduler_class != "FlowMatchEulerDiscreteScheduler":
        raise SystemExit(
            f"unsupported scheduler {scheduler_class!r}; the engine's "
            "schedule precompute ports FlowMatchEulerDiscreteScheduler only"
        )
    scheduler_cfg.update(_FLUX2_SCHEDULER_OVERRIDES)
    check_scheduler_matches_engine(scheduler_cfg)

    # Model dtype, as the executor derives it from the resolved transformer
    # encoding (Flux2KleinExecutor.__init__).
    resolved_encoding, _ = _resolve_component_encoding_and_weights(
        transformer_entry
    )
    encoding_name = resolved_encoding or "bfloat16"
    model_dtype: DType = (
        DType.bfloat16
        if encoding_name == "float4_e2m1fnx2"
        else supported_encoding_dtype(encoding_name)
    )

    device = Accelerator(args.device_id)
    session = InferenceSession(devices=[device])
    shim = StageCapture(InferenceSession, Graph, bundle_dir, _GRAPH_TO_STAGE)
    try:
        logger.info("building text encoder (Qwen3 klein, native encoding)")
        te_encoding, te_weight_paths = _resolve_component_encoding_and_weights(
            te_entry
        )
        text_encoder = Qwen3TextEncoderKleinModel(
            config=te_config,
            encoding=te_encoding or "bfloat16",
            devices=[device],
            weights=load_weights(
                te_entry.resolved_weight_paths(te_weight_paths)
            ),
            session=session,
        )
        logger.info("building denoise compute (transformer, native encoding)")
        denoise_compute = DenoiseCompute(models, session)
        logger.info("building denoise predict (compiled Euler step)")
        denoise_predict = DenoisePredict(
            models, session, dtype=model_dtype, device=device
        )
        logger.info("building vae decoder")
        vae_decoder = VaeDecoder(models, session)
    finally:
        shim.restore()

    missing = sorted(set(_GRAPH_TO_STAGE) - set(shim.mefs))
    if missing:
        raise SystemExit(f"expected graphs were not compiled: {missing}")

    # Constant graph inputs, derived from geometry the same way the
    # pipeline's context derives them.
    latent_image_ids = _build_latent_image_ids(packed_h, packed_w)
    txt_ids = _build_text_ids(seq_len)
    write_const(
        bundle_dir, "image_latents", np.zeros((1, 0, in_channels), np.float32)
    )
    write_const(bundle_dir, "latent_image_ids", latent_image_ids)
    write_const(bundle_dir, "image_latent_ids", np.zeros((1, 0, 4), np.int64))
    write_const(bundle_dir, "txt_ids", txt_ids)
    write_const(bundle_dir, "h_carrier", np.zeros(packed_h, np.float32))
    write_const(bundle_dir, "w_carrier", np.zeros(packed_w, np.float32))

    dtype_name = _MANIFEST_DTYPE[model_dtype]
    f32 = "float32"
    latent_shape = [1, image_seq, in_channels]
    stages = [
        Stage(
            name="text_encoder",
            mef=shim.mefs["qwen3_text_encoder"].name,
            mef_sha256=sha256_file(shim.mefs["qwen3_text_encoder"]),
            inputs=[
                StageInput("token_ids", KIND_TOKEN_IDS, "int64", [seq_len]),
                StageInput(
                    "attention_bias",
                    KIND_ATTENTION_MASK,
                    f32,
                    [1, 1, seq_len, seq_len],
                ),
            ],
            outputs=["output0"],
            weights=stage_weights(bundle_dir, shim, "qwen3_text_encoder"),
        ),
        Stage(
            name="denoise_compute",
            mef=shim.mefs["denoise_compute"].name,
            mef_sha256=sha256_file(shim.mefs["denoise_compute"]),
            inputs=[
                StageInput("latents", KIND_LATENTS, dtype_name, latent_shape),
                # Zero-length img2img placeholder at the transformer dtype
                # (the graph declares it at model dtype, not f32).
                StageInput(
                    "image_latents",
                    KIND_CONST,
                    dtype_name,
                    [1, 0, in_channels],
                ),
                StageInput(
                    "text_embeds",
                    KIND_TEXT_EMBEDS,
                    dtype_name,
                    [1, seq_len, joint_attention_dim],
                ),
                StageInput("timestep", KIND_TIMESTEP, f32, [1]),
                StageInput("guidance", KIND_GUIDANCE, f32, [1]),
                StageInput(
                    "latent_image_ids",
                    KIND_CONST,
                    "int64",
                    [1, image_seq, 4],
                ),
                StageInput(
                    "image_latent_ids",
                    KIND_CONST,
                    "int64",
                    [1, 0, 4],
                ),
                StageInput(
                    "txt_ids",
                    KIND_CONST,
                    "int64",
                    [1, seq_len, 4],
                ),
            ],
            outputs=["output0"],
            weights=stage_weights(bundle_dir, shim, "denoise_compute"),
        ),
        Stage(
            name="denoise_predict",
            mef=shim.mefs["denoise_predict"].name,
            mef_sha256=sha256_file(shim.mefs["denoise_predict"]),
            inputs=[
                StageInput("latents", KIND_LATENTS, dtype_name, latent_shape),
                StageInput(
                    "noise_pred", KIND_PREV_OUTPUT, dtype_name, latent_shape
                ),
                StageInput("dt", KIND_DT, f32, [1]),
            ],
            outputs=["output0"],
            weights=stage_weights(bundle_dir, shim, "denoise_predict"),
        ),
        Stage(
            name="vae_decode",
            mef=shim.mefs["vae_decode"].name,
            mef_sha256=sha256_file(shim.mefs["vae_decode"]),
            inputs=[
                StageInput("latents", KIND_LATENTS, dtype_name, latent_shape),
                StageInput(
                    "h_carrier",
                    KIND_CONST,
                    f32,
                    [packed_h],
                    host=True,
                ),
                StageInput(
                    "w_carrier",
                    KIND_CONST,
                    f32,
                    [packed_w],
                    host=True,
                ),
            ],
            outputs=["output0"],
            weights=stage_weights(bundle_dir, shim, "vae_decode"),
        ),
    ]

    measured_encoding = _registry_encoding(shim)
    check_forced_encoding(args.encoding, measured_encoding)
    bundle = BundleManifest(
        model_id=args.model,
        stages=stages,
        geometry=Geometry(
            width=args.width,
            height=args.height,
            batch_size=1,
            max_prompt_tokens=seq_len,
            latent_shape=latent_shape,
            pad_token_id=pad_token_id,
            vocab_size=vocab_size,
        ),
        schedule=Schedule(
            default_steps=default_steps,
            min_steps=default_steps if is_distilled else 1,
            max_steps=default_steps if is_distilled else _DEFAULT_NUM_STEPS,
            default_guidance=_DEFAULT_GUIDANCE,
            use_empirical_mu=bool(scheduler_cfg.get("use_empirical_mu", False)),
            shift_terminal=(
                float(scheduler_cfg["shift_terminal"])
                if scheduler_cfg.get("shift_terminal") is not None
                else None
            ),
        ),
        encoding=measured_encoding,
        devices=Devices(api=device.api, ordinals=[args.device_id]),
    )
    manifest_path = bundle.write(bundle_dir)
    problems = validate_bundle_dir(bundle_dir)
    if problems:
        raise SystemExit(f"bundle failed self-validation: {problems}")
    logger.info("bundle written: %s", manifest_path)

    if args.reference:
        _write_reference(
            args=args,
            bundle_dir=bundle_dir,
            tokenizer=tokenizer,
            scheduler_cfg=scheduler_cfg,
            text_encoder=text_encoder,
            denoise_compute=denoise_compute,
            denoise_predict=denoise_predict,
            vae_decoder=vae_decoder,
            device=device,
            model_dtype=model_dtype,
            image_seq=image_seq,
            in_channels=in_channels,
            latent_image_ids=latent_image_ids,
            txt_ids=txt_ids,
            pad_token_id=pad_token_id,
            num_steps=default_steps,
            packed_h=packed_h,
            packed_w=packed_w,
        )


def _write_reference(
    *,
    args: argparse.Namespace,
    bundle_dir: Path,
    tokenizer: Flux2Tokenizer,
    scheduler_cfg: dict[str, object],
    text_encoder: Qwen3TextEncoderKleinModel,
    denoise_compute: DenoiseCompute,
    denoise_predict: DenoisePredict,
    vae_decoder: VaeDecoder,
    device: Device,
    model_dtype: DType,
    image_seq: int,
    in_channels: int,
    latent_image_ids: npt.NDArray[np.int64],
    txt_ids: npt.NDArray[np.int64],
    pad_token_id: int,
    num_steps: int,
    packed_h: int,
    packed_w: int,
) -> None:
    """Runs the denoising loop through the exported components from the
    engine's own seeded latents, and writes ``reference_image.bin`` +
    ``reference.json``.

    The byte-identity reference for the release runbook: the same token ids,
    seed, and steps served through Mach on the same device must reproduce
    these bytes on CUDA (Metal is statistically gated; see
    ``max/mach/docs/diffusion.md``).
    """
    encode = tokenizer.encode
    token_ids_raw, _mask = asyncio.run(encode(args.reference_prompt))
    token_ids = [int(t) for t in np.asarray(token_ids_raw).reshape(-1).tolist()]
    tokens = pad_tokens(token_ids, args.max_prompt_tokens, pad_token_id)
    bias = attention_bias(len(token_ids), args.max_prompt_tokens)

    # The engine generates packed latents directly; mirror it exactly.
    latents0 = seeded_normal_latents(
        args.seed, image_seq * in_channels
    ).reshape(1, image_seq, in_channels)

    # The same scheduler the tokenizer builds, over the same config the
    # manifest records (engine-rt's golden tests pin the Rust port to it).
    scheduler = SchedulerFactory.create(
        class_name="FlowMatchEulerDiscreteScheduler", config_dict=scheduler_cfg
    )
    _, sigmas = scheduler.retrieve_timesteps_and_sigmas(image_seq, num_steps)
    timesteps = np.ascontiguousarray(sigmas[:-1])
    dts = np.ascontiguousarray(sigmas[1:] - sigmas[:-1])

    embeds = text_encoder.encode_with_bias(
        Buffer.from_dlpack(tokens).to(device),
        Buffer.from_dlpack(bias).to(device),
    )
    latents = float32_array_to_buffer(
        latents0, dtype=model_dtype, device=device
    )
    image_latents = float32_array_to_buffer(
        np.zeros((1, 0, in_channels), np.float32),
        dtype=model_dtype,
        device=device,
    )
    lat_ids = Buffer.from_dlpack(latent_image_ids).to(device)
    img_ids = Buffer.from_dlpack(np.zeros((1, 0, 4), np.int64)).to(device)
    txt = Buffer.from_dlpack(txt_ids).to(device)
    t_buf = Buffer.from_dlpack(timesteps).to(device)
    dt_buf = Buffer.from_dlpack(dts).to(device)
    guidance = Buffer.from_dlpack(np.full(1, _DEFAULT_GUIDANCE, np.float32)).to(
        device
    )
    # Shape carriers are host-resident graph inputs; they must not move.
    h_carrier = Buffer.from_dlpack(np.zeros(packed_h, np.float32))
    w_carrier = Buffer.from_dlpack(np.zeros(packed_w, np.float32))

    for i in range(num_steps):
        t0 = time.time()
        noise_pred = denoise_compute(
            latents,
            image_latents,
            embeds,
            t_buf[i : i + 1],
            guidance,
            lat_ids,
            img_ids,
            txt,
        )
        latents = denoise_predict(latents, noise_pred, dt_buf[i : i + 1])
        logger.info(
            "reference: step %d/%d (%.3fs)", i + 1, num_steps, time.time() - t0
        )
    image = vae_decoder(latents, h_carrier, w_carrier)
    image_np = np.from_dlpack(image.to(CPU()))
    (bundle_dir / "reference_image.bin").write_bytes(image_np.tobytes())
    # Raw little-endian i64 twin of reference.json's token_ids, so the
    # engine-side reference gate can read the prompt without a JSON parser.
    (bundle_dir / "reference_tokens.bin").write_bytes(
        np.asarray(token_ids, dtype=np.int64).tobytes()
    )
    reference = {
        "prompt": args.reference_prompt,
        "token_ids": token_ids,
        "seed": args.seed,
        "num_steps": num_steps,
        "guidance": _DEFAULT_GUIDANCE,
        "image": "reference_image.bin",
        "tokens": "reference_tokens.bin",
        "image_shape": list(image_np.shape),
        "image_dtype": "uint8",
    }
    (bundle_dir / "reference.json").write_text(
        json.dumps(reference, indent=2) + "\n"
    )
    logger.info("reference image written: %s", image_np.shape)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.tiny:
        _export_tiny(args)
    else:
        _export_model(args)


if __name__ == "__main__":
    main()
