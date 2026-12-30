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
"""Diffusion bundle building blocks shared by ``gen_mef_diffusion`` and its
CPU test.

A diffusion bundle is one directory serving one model at one resolution: N
stage MEFs, per-stage safetensors weight registries, constant input tensors,
and ``bundle.json`` — the manifest the engine loads a bundle by
(``engine_core::diffusion::BundleManifest``; every MEF reference is bound by
its sha256 and the engine refuses a mismatched manifest, extending the
``gen_mef --input-spec`` sidecar convention from one MEF to a stage list).
Constant stage inputs (``kind: const``) carry no path in the manifest; their
raw bytes live at ``const/<input-name>.bin`` by convention.

This module owns everything the GPU-only export binary and the CPU-only test
share: the raw safetensors writer, the seeded latents generator, the schedule
and attention-bias references, and the tiny fixture bundle (KB-scale stub
stages with the production stage topology, plus the pinned golden image the
engine byte gate compares against) and the tiny audio-video bundle. The
manifest schema and validator live in ``diffusion_manifest``; the stage-graph
capture lives in ``diffusion_capture``.

The latents generator here is the Python half of a cross-language
specification; the Rust half lives in ``engine-core``'s ``diffusion_schedule``
module and both pin the same golden vectors. It uses only IEEE-exact
operations so ``(seed, bundle)`` reproduces bit-identical latents on every
platform. Changing it invalidates every exported fixture; treat it like a
serialization format.
"""

from __future__ import annotations

import json
import logging
import struct
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol, TypedDict, runtime_checkable

import numpy as np
import numpy.typing as npt
from diffusion_capture import StageCapture
from diffusion_manifest import (
    CONST_DIR,
    H3_DIMS,
    H3_GRAPH_TO_STAGE,
    H3_HOST_PLAN,
    KIND_ATTENTION_MASK,
    KIND_CONST,
    KIND_DT,
    KIND_GUIDANCE,
    KIND_LATENTS,
    KIND_PREV_OUTPUT,
    KIND_TEXT_EMBEDS,
    KIND_TIMESTEP,
    KIND_TOKEN_IDS,
    MAIN_WEIGHTS_DIR,
    AvDims,
    BundleManifest,
    Devices,
    Geometry,
    GraphSignature,
    Schedule,
    Stage,
    StageInput,
    TensorSignature,
    av_stage_signatures,
    build_av_manifest,
    check_declared_weights,
    check_graph_signatures,
    collapse_replicated_shards,
    sha256_file,
    validate_bundle_dir,
)
from max.driver import CPU, Buffer, Device, DLPackArray
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import (
    BufferType,
    DeviceRef,
    Graph,
    StaticDim,
    TensorType,
    Weight,
    ops,
)
from max.nn import Module
from max.nn._weight_utils import _ExternalWeight
from max.support.human_readable_formatter import to_human_readable_bytes
from max.tensor import Tensor

logger = logging.getLogger(__name__)

FIXTURE_MANIFEST_NAME = "fixture.json"

_ST_DTYPE: Mapping[DType, str] = {
    DType.float32: "F32",
    DType.bfloat16: "BF16",
    DType.float16: "F16",
    DType.int64: "I64",
    DType.int32: "I32",
    # Apple-silicon native path: klein defaults the transformer to int8
    # W8A8, so quantized registries carry int8 Linears plus scales.
    DType.int8: "I8",
    DType.uint32: "U32",
    DType.uint8: "U8",
}

# FLUX.2 dynamic-shift constants (the repo's scheduler_config.json). The
# engine hardcodes the same values in its schedule precompute; the manifest
# carries only the mode flags.
FLUX2_BASE_IMAGE_SEQ_LEN = 256
FLUX2_MAX_IMAGE_SEQ_LEN = 4096
FLUX2_BASE_SHIFT = 0.5
FLUX2_MAX_SHIFT = 1.15


def write_main_weights_shim(bundle_dir: Path) -> None:
    """Writes ``main_weights/empty.safetensors``: the empty registry the
    engine's main-model weight loader reads when the diffusion boot points
    the bridge's mandatory main model at a weight-free stage MEF."""
    shim_dir = bundle_dir / MAIN_WEIGHTS_DIR
    shim_dir.mkdir(exist_ok=True)
    save_safetensors_raw(shim_dir / "empty.safetensors", {})


def save_safetensors_raw(
    path: Path, tensors: Mapping[str, tuple[bytes, list[int], DType]]
) -> None:
    """Writes a safetensors file from raw little-endian bytes.

    Hand-rolled rather than via a safetensors library so bf16 and int8
    payloads pass through byte-exact regardless of the numpy build. An empty
    mapping writes a valid empty registry (weight-free stages).
    """
    header: dict[str, object] = {}
    offset = 0
    blobs: list[bytes] = []
    for name, (blob, shape, dtype) in tensors.items():
        header[name] = {
            "dtype": _ST_DTYPE[dtype],
            "shape": shape,
            "data_offsets": [offset, offset + len(blob)],
        }
        offset += len(blob)
        blobs.append(blob)
    hjson = json.dumps(header).encode()
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for blob in blobs:
            f.write(blob)


@runtime_checkable
class _TensorValue(Protocol):
    """Structural surface shared by Weight, WeightData, and driver buffers:
    the registry values `session.load` receives are heterogeneous, so the
    writer types them by shape rather than by class."""

    @property
    def dtype(self) -> DType: ...

    @property
    def shape(self) -> Sequence[int]: ...


def raw_of(value: object) -> tuple[bytes, list[int], DType]:
    """Weight / WeightData / driver buffer / ``max.tensor`` Tensor -> raw
    little-endian bytes.

    Byte-preserving for bf16 and int8 payloads (numpy has no native bf16, so
    those round-trip through same-width integer views).
    """
    # A ModuleV3 registry holds max.tensor Tensors, which may live on the
    # accelerator; serialize their host copy.
    try:
        storage = getattr(value, "driver_tensor", None)
    except (AttributeError, TypeError, ValueError):
        storage = None
    if isinstance(storage, Buffer):
        value = storage.to(CPU())
    data_attr = getattr(value, "data", None)
    if callable(data_attr):
        value = data_attr()
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        return arr.tobytes(), list(arr.shape), DType.from_numpy(arr.dtype)
    assert isinstance(value, _TensorValue), (
        f"unsupported registry value {type(value)}"
    )
    dtype = value.dtype
    shape = [int(d) for d in value.shape]
    raw = getattr(value, "data", value)
    if isinstance(raw, np.ndarray):
        # WeightData backed by an ndarray (incl. ml_dtypes bf16): its raw
        # bytes already carry the declared dtype.
        return np.ascontiguousarray(raw).tobytes(), shape, dtype
    if isinstance(raw, memoryview):
        return raw.tobytes(), shape, dtype
    if isinstance(value, DLPackArray) and dtype != DType.bfloat16:
        arr = np.from_dlpack(value)
        return np.ascontiguousarray(arr).tobytes(), shape, dtype
    # Driver tensor/buffer: round-trip through a same-width integer view so
    # bf16 payloads survive numpy exactly.
    host = value.to(CPU()) if isinstance(value, Buffer) else value
    assert isinstance(host, Buffer), (
        f"expected a driver buffer, got {type(host)}"
    )
    if dtype == DType.bfloat16:
        bits = host.view(DType.uint16, tuple(shape)).to_numpy()
        return np.ascontiguousarray(bits).tobytes(), shape, dtype
    return np.ascontiguousarray(host.to_numpy()).tobytes(), shape, dtype


def write_const(
    bundle_dir: Path,
    name: str,
    array: npt.NDArray[np.int64] | npt.NDArray[np.float32],
) -> str:
    rel = f"{CONST_DIR}/{name}.bin"
    path = bundle_dir / rel
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(np.ascontiguousarray(array).tobytes())
    return rel


def stage_weight_entries(
    capture: StageCapture, graph_name: str
) -> dict[str, tuple[bytes, list[int], DType]]:
    """The stage's weights as the bundle stores them.

    A weight the graph replicates across devices is captured once per device
    (``<name>._shard.<i>``) but stored once, under ``<name>``: the engine's
    mesh loader binds every device's copy to that one tensor.
    """
    registry = capture.registries.get(graph_name, {})
    return collapse_replicated_shards(
        capture.graph_to_stage[graph_name],
        {k: raw_of(v) for k, v in registry.items()},
    )


def weights_layout(
    entries: Mapping[str, tuple[bytes, list[int], DType]],
) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
    """The layout of a stage's weights file, from its entries as
    :func:`stage_weight_entries` returns them.

    Compared against :func:`diffusion_manifest.safetensors_layout` of the
    base bundle's file: an overlay whose collapse yields the same names,
    dtypes and shapes reuses that file by symlink instead of writing a copy.
    """
    return tuple(
        sorted(
            (name, _ST_DTYPE[dtype], tuple(int(d) for d in shape))
            for name, (_, shape, dtype) in entries.items()
        )
    )


def stage_weights(
    bundle_dir: Path, capture: StageCapture, graph_name: str
) -> str:
    """Writes the stage's weight registry (empty for weight-free stages —
    the manifest's weights field is required) and returns its relative path.

    A weight the graph replicates across devices is captured once per device
    (``<name>._shard.<i>``) but stored once, under ``<name>``: the engine's
    mesh loader binds every device's copy to that one tensor"""
    registry = capture.registries.get(graph_name, {})
    stage = capture.graph_to_stage[graph_name]
    stored = stage_weight_entries(capture, graph_name)
    rel = f"{stage}.weights.safetensors"
    t0 = time.time()
    save_safetensors_raw(bundle_dir / rel, stored)
    logger.info(
        "%s: %d weights (%d replicated, stored once), %s in %.1fs",
        stage,
        len(stored),
        len(registry) - len(stored),
        to_human_readable_bytes((bundle_dir / rel).stat().st_size),
        time.time() - t0,
    )
    return rel


class _SplitMix64:
    """SplitMix64: the u64 stream under the latents generator."""

    _MASK = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        self._state = seed & self._MASK

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & self._MASK
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self._MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self._MASK
        return z ^ (z >> 31)

    def next_uniform(self) -> float:
        """Uniform in [0, 1) from the top 53 bits — exact in f64."""
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)


def seeded_normal_latents(
    seed: int, num_elements: int
) -> npt.NDArray[np.float32]:
    """``num_elements`` approximately-standard-normal float32 values from
    ``seed``, in element order — the engine's initial packed latents.

    Python half of the cross-language generator specification (Rust half:
    ``engine-core`` ``diffusion_schedule::seeded_normal_latents``; shared
    golden vectors pin both). Normal deviates are the sum of 12 exact-f64
    uniforms minus 6 (Irwin-Hall): additions only, so the result is
    bit-reproducible everywhere, with tails truncated at ``|z| <= 6`` —
    immaterial for diffusion noise, load-bearing for byte gates.
    """
    rng = _SplitMix64(seed)
    out = np.empty(num_elements, dtype=np.float32)
    for i in range(num_elements):
        acc = 0.0
        for _ in range(12):
            acc += rng.next_uniform()
        out[i] = np.float32(acc - 6.0)
    return out


def flow_match_sigma_schedule(
    image_seq_len: int,
    num_steps: int,
    *,
    use_empirical_mu: bool,
    shift_terminal: float | None = None,
) -> npt.NDArray[np.float32]:
    """The flow-match sigma schedule as the engine computes it: descending
    f32 linspace from 1.0 to ``1/num_steps``, the resolution-dependent
    exponential time shift (empirical or linear mu over the FLUX.2
    constants), and an appended terminal 0.0.

    Mirrors the pipeline's ``FlowMatchEulerDiscreteScheduler`` (dynamic
    shifting on) and the engine's Rust port, which is golden-pinned against
    the same values. The fixture twin uses this to reproduce the engine's
    denoise inputs exactly.
    """
    if use_empirical_mu:
        a1, b1 = 8.73809524e-05, 1.89833333
        a2, b2 = 0.00016927, 0.45666666
        if image_seq_len > 4300:
            mu = a2 * image_seq_len + b2
        else:
            m_200 = a2 * image_seq_len + b2
            m_10 = a1 * image_seq_len + b1
            a = (m_200 - m_10) / 190.0
            b = m_200 - 200.0 * a
            mu = a * num_steps + b
    else:
        slope = (FLUX2_MAX_SHIFT - FLUX2_BASE_SHIFT) / (
            FLUX2_MAX_IMAGE_SEQ_LEN - FLUX2_BASE_IMAGE_SEQ_LEN
        )
        intercept = FLUX2_BASE_SHIFT - slope * FLUX2_BASE_IMAGE_SEQ_LEN
        mu = slope * image_seq_len + intercept

    sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps, dtype=np.float32)
    t_safe = np.clip(sigmas.astype(np.float64), 1e-7, 1.0)
    sigmas = (np.exp(mu) / (np.exp(mu) + (1.0 / t_safe - 1.0))).astype(
        np.float32
    )
    if shift_terminal is not None and shift_terminal > 0:
        one_minus = np.float32(1.0) - sigmas
        scale = one_minus[-1] / np.float32(1.0 - shift_terminal)
        sigmas = (np.float32(1.0) - one_minus / scale).astype(np.float32)
    return np.append(sigmas, np.float32(0.0))


# Additive value for a masked attention position (-10000, not -inf: the
# pipeline's softmax saturates with NaNs at -inf).
ATTENTION_MASK_FILL = np.float32(-10000.0)


def attention_bias(active_len: int, padded_len: int) -> npt.NDArray[np.float32]:
    """The text encoder's additive attention bias for one padded prompt,
    shape ``(1, 1, S, S)`` float32: causal with the pad columns masked.

    Reference for the engine's host-built bias — position ``(i, j)`` is
    visible iff ``j <= i`` and ``j < active_len``.
    """
    if active_len > padded_len:
        raise ValueError(
            f"prompt ({active_len} tokens) exceeds padded length {padded_len}"
        )
    rows = np.arange(padded_len)[:, np.newaxis]
    cols = np.arange(padded_len)[np.newaxis, :]
    visible = (cols <= rows) & (cols < active_len)
    bias = np.where(visible, np.float32(0.0), ATTENTION_MASK_FILL)
    return bias[np.newaxis, np.newaxis, :, :].astype(np.float32)


def pad_tokens(
    token_ids: Sequence[int], padded_len: int, pad_token_id: int
) -> npt.NDArray[np.int64]:
    """Left-aligned prompt padded to ``padded_len`` — the engine's layout."""
    if len(token_ids) > padded_len:
        raise ValueError(
            f"prompt ({len(token_ids)} tokens) exceeds padded length {padded_len}"
        )
    out = np.full(padded_len, pad_token_id, dtype=np.int64)
    out[: len(token_ids)] = np.asarray(token_ids, dtype=np.int64)
    return out


# ---------------------------------------------------------------------------
# Tiny fixture bundle
#
# KB-scale stages with the exact production stage topology (stage names,
# input kinds, host flags, chaining, one weighted stage), so the engine's
# byte gate exercises every interpreter seam — N-MEF load, weight binding,
# token padding, bias building, per-step scalar refresh, prev_output
# chaining, host-resident inputs, the final D2H — in milliseconds. All
# arithmetic is elementwise or tiny fixed-order reductions, so the golden
# image is deterministic on every backend.
# ---------------------------------------------------------------------------

TINY_MAX_PROMPT_TOKENS = 8
TINY_IMAGE_SEQ = 4
TINY_CHANNELS = 8
TINY_WIDTH = 4
TINY_HEIGHT = 4
TINY_CARRIER_LEN = 2
TINY_PAD_TOKEN_ID = 0
TINY_VOCAB_SIZE = 2000
TINY_NUM_STEPS = 4
TINY_GUIDANCE = 3.5
# The one external weight, exercising the byte gate's weight-binding seam.
TINY_TE_SCALE_NAME = "te_scale"
TINY_TE_SCALE_VALUE = 2.0
# Deliberately shorter than TINY_MAX_PROMPT_TOKENS so the gate exercises the
# engine's padding + pad-column masking.
TINY_FIXTURE_TOKEN_IDS = [1001, 1002, 1003, 1004, 1005]

_TINY_STAGE_NAMES = (
    "text_encoder",
    "denoise_compute",
    "denoise_predict",
    "vae_decode",
)


def _tiny_graphs(device: DeviceRef) -> dict[str, Graph]:
    """The four tiny stage graphs. Every declared input feeds the output, so
    a miswired slot changes bytes instead of passing silently."""
    s = TINY_MAX_PROMPT_TOKENS
    seq = TINY_IMAGE_SEQ
    ch = TINY_CHANNELS
    cpu = DeviceRef.CPU()

    with Graph(
        "text_encoder",
        input_types=[
            TensorType(DType.int64, [s], device),
            TensorType(DType.float32, [1, 1, s, s], device),
        ],
    ) as g_te:
        tokens, bias = (v.tensor for v in g_te.inputs)
        scale = Weight(TINY_TE_SCALE_NAME, DType.float32, [1], device=device)
        tok = ops.reshape(ops.cast(tokens, DType.float32), [1, s, 1])
        tok = ops.broadcast_to(tok, [1, s, ch]) * 0.001
        bias_part = ops.reshape(bias, [1, s, s]) * 1e-5
        g_te.output((tok + bias_part) * scale.to(device))

    with Graph(
        "denoise_compute",
        input_types=[
            TensorType(DType.float32, [1, seq, ch], device),
            TensorType(DType.float32, [1, 0, ch], device),
            TensorType(DType.float32, [1, s, ch], device),
            TensorType(DType.float32, [1], device),
            TensorType(DType.float32, [1], device),
            TensorType(DType.int64, [1, seq, 4], device),
            TensorType(DType.int64, [1, 0, 4], device),
            TensorType(DType.int64, [1, s, 4], device),
        ],
    ) as g_dc:
        (
            latents,
            image_latents,
            embeds,
            timestep,
            guidance,
            latent_ids,
            image_ids,
            txt_ids,
        ) = (v.tensor for v in g_dc.inputs)
        # Zero-length img2img inputs stay live through concat with their
        # non-empty siblings, mirroring how the real graph joins them.
        lat = ops.concat([latents, image_latents], axis=1)
        all_ids = ops.concat([latent_ids, image_ids], axis=1)
        emb = ops.broadcast_to(ops.mean(embeds, axis=1), [1, seq, ch]) * 0.1
        t_part = (
            ops.broadcast_to(ops.reshape(timestep, [1, 1, 1]), [1, seq, ch])
            * 0.01
        )
        g_part = (
            ops.broadcast_to(ops.reshape(guidance, [1, 1, 1]), [1, seq, ch])
            * 0.001
        )
        ids_part = (
            ops.concat(
                [
                    ops.cast(all_ids, DType.float32),
                    ops.cast(all_ids, DType.float32),
                ],
                axis=2,
            )
            * 1e-4
        )
        txt_part = (
            ops.reshape(ops.cast(txt_ids, DType.float32), [1, seq, ch]) * 1e-5
        )
        g_dc.output(lat * -0.5 + emb + t_part + g_part + ids_part + txt_part)

    with Graph(
        "denoise_predict",
        input_types=[
            TensorType(DType.float32, [1, seq, ch], device),
            TensorType(DType.float32, [1, seq, ch], device),
            TensorType(DType.float32, [1], device),
        ],
    ) as g_dp:
        latents, noise_pred, dt = (v.tensor for v in g_dp.inputs)
        step = ops.broadcast_to(ops.reshape(dt, [1, 1, 1]), [1, seq, ch])
        g_dp.output(latents + step * noise_pred)

    with Graph(
        "vae_decode",
        input_types=[
            TensorType(DType.float32, [1, seq, ch], device),
            TensorType(DType.float32, [TINY_CARRIER_LEN], cpu),
            TensorType(DType.float32, [TINY_CARRIER_LEN], cpu),
        ],
    ) as g_vae:
        latents, h_carrier, w_carrier = (v.tensor for v in g_vae.inputs)
        base = ops.broadcast_to(
            ops.reshape(ops.mean(latents, axis=2), [1, seq, 1, 1]),
            [1, TINY_HEIGHT, TINY_WIDTH, 3],
        )
        carriers = ops.mean(
            ops.concat([h_carrier.to(device), w_carrier.to(device)], axis=0),
            axis=0,
        )
        carrier_part = ops.broadcast_to(
            ops.reshape(carriers, [1, 1, 1, 1]), [1, TINY_HEIGHT, TINY_WIDTH, 3]
        )
        y = base * 100.0 + 128.0 + carrier_part
        y = ops.min(ops.max(y, 0.0), 255.0)
        g_vae.output(ops.cast(ops.round(y), DType.uint8))

    return {
        "text_encoder": g_te,
        "denoise_compute": g_dc,
        "denoise_predict": g_dp,
        "vae_decode": g_vae,
    }


def _tiny_stage_signatures() -> dict[str, list[StageInput]]:
    """Manifest input signatures for the tiny stages, mirroring the real
    bundle's kinds and host flags. Const inputs read ``const/<name>.bin``."""
    s = TINY_MAX_PROMPT_TOKENS
    seq = TINY_IMAGE_SEQ
    ch = TINY_CHANNELS
    f32 = "float32"
    return {
        "text_encoder": [
            StageInput("token_ids", KIND_TOKEN_IDS, "int64", [s]),
            StageInput(
                "attention_bias", KIND_ATTENTION_MASK, f32, [1, 1, s, s]
            ),
        ],
        "denoise_compute": [
            StageInput("latents", KIND_LATENTS, f32, [1, seq, ch]),
            StageInput("image_latents", KIND_CONST, f32, [1, 0, ch]),
            StageInput("text_embeds", KIND_TEXT_EMBEDS, f32, [1, s, ch]),
            StageInput("timestep", KIND_TIMESTEP, f32, [1]),
            StageInput("guidance", KIND_GUIDANCE, f32, [1]),
            StageInput("latent_image_ids", KIND_CONST, "int64", [1, seq, 4]),
            StageInput("image_latent_ids", KIND_CONST, "int64", [1, 0, 4]),
            StageInput("txt_ids", KIND_CONST, "int64", [1, s, 4]),
        ],
        "denoise_predict": [
            StageInput("latents", KIND_LATENTS, f32, [1, seq, ch]),
            StageInput("noise_pred", KIND_PREV_OUTPUT, f32, [1, seq, ch]),
            StageInput("dt", KIND_DT, f32, [1]),
        ],
        "vae_decode": [
            StageInput("latents", KIND_LATENTS, f32, [1, seq, ch]),
            StageInput(
                "h_carrier", KIND_CONST, f32, [TINY_CARRIER_LEN], host=True
            ),
            StageInput(
                "w_carrier", KIND_CONST, f32, [TINY_CARRIER_LEN], host=True
            ),
        ],
    }


class _TinyConstArrays(TypedDict):
    """The tiny bundle's ``kind: const`` graph inputs, typed per key: the
    rope id tables are int64 while the tensors and shape carriers are
    float32, so a homogeneous dict would erase exactly the distinction the
    stage wiring depends on."""

    image_latents: npt.NDArray[np.float32]
    latent_image_ids: npt.NDArray[np.int64]
    image_latent_ids: npt.NDArray[np.int64]
    txt_ids: npt.NDArray[np.int64]
    h_carrier: npt.NDArray[np.float32]
    w_carrier: npt.NDArray[np.float32]


def _tiny_const_arrays() -> _TinyConstArrays:
    seq = TINY_IMAGE_SEQ
    s = TINY_MAX_PROMPT_TOKENS
    latent_ids = np.stack(
        [
            np.zeros(seq, dtype=np.int64),
            np.arange(seq, dtype=np.int64),
            np.arange(seq, dtype=np.int64),
            np.zeros(seq, dtype=np.int64),
        ],
        axis=-1,
    )[np.newaxis, :, :]
    txt_ids = np.stack(
        [
            np.zeros(s, dtype=np.int64),
            np.zeros(s, dtype=np.int64),
            np.zeros(s, dtype=np.int64),
            np.arange(s, dtype=np.int64),
        ],
        axis=-1,
    )[np.newaxis, :, :]
    return {
        "image_latents": np.zeros((1, 0, TINY_CHANNELS), dtype=np.float32),
        "latent_image_ids": np.ascontiguousarray(latent_ids),
        "image_latent_ids": np.zeros((1, 0, 4), dtype=np.int64),
        "txt_ids": np.ascontiguousarray(txt_ids),
        "h_carrier": np.zeros(TINY_CARRIER_LEN, dtype=np.float32),
        "w_carrier": np.zeros(TINY_CARRIER_LEN, dtype=np.float32),
    }


def _run_tiny_twin(
    models: Mapping[str, Model],
    device: Device,
    latents0: npt.NDArray[np.float32],
    token_ids: Sequence[int],
    num_steps: int,
    guidance: float,
) -> npt.NDArray[np.uint8]:
    """Runs the tiny stage sequence in-process — the reference the engine's
    byte gate compares against, through the same compiled artifacts and the
    same schedule/latents/bias math the engine uses."""
    consts = _tiny_const_arrays()
    tokens = pad_tokens(token_ids, TINY_MAX_PROMPT_TOKENS, TINY_PAD_TOKEN_ID)
    bias = attention_bias(len(token_ids), TINY_MAX_PROMPT_TOKENS)
    sigmas = flow_match_sigma_schedule(
        TINY_IMAGE_SEQ, num_steps, use_empirical_mu=False
    )
    timesteps = sigmas[:-1]
    dts = sigmas[1:] - sigmas[:-1]

    def dev(arr: npt.NDArray[np.int64] | npt.NDArray[np.float32]) -> Buffer:
        return Buffer.from_dlpack(np.ascontiguousarray(arr)).to(device)

    def host(arr: npt.NDArray[np.float32]) -> Buffer:
        return Buffer.from_dlpack(np.ascontiguousarray(arr))

    embeds = models["text_encoder"].execute(dev(tokens), dev(bias))[0]
    latents = dev(latents0)
    guidance_arr = np.full(1, guidance, dtype=np.float32)
    for i in range(num_steps):
        noise_pred = models["denoise_compute"].execute(
            latents,
            dev(consts["image_latents"]),
            embeds,
            dev(timesteps[i : i + 1]),
            dev(guidance_arr),
            dev(consts["latent_image_ids"]),
            dev(consts["image_latent_ids"]),
            dev(consts["txt_ids"]),
        )[0]
        latents = models["denoise_predict"].execute(
            latents, noise_pred, dev(dts[i : i + 1])
        )[0]
    image = models["vae_decode"].execute(
        latents, host(consts["h_carrier"]), host(consts["w_carrier"])
    )[0]
    image_arr = np.from_dlpack(image.to(CPU()))
    assert image_arr.dtype == np.uint8, (
        f"tiny vae_decode must output uint8 pixels, got {image_arr.dtype}"
    )
    # astype is the mypy-visible narrowing; copy=False makes it a view
    # after the assert, never a silent conversion.
    return image_arr.astype(np.uint8, copy=False)


def export_tiny_bundle(
    out_dir: Path,
    session: InferenceSession,
    device: Device,
    device_api: str,
    device_ordinal: int,
    seed: int,
) -> Path:
    """Exports the tiny fixture bundle into ``out_dir`` and returns the
    manifest path: 4 stage MEFs, weight registries (one real, three empty),
    const tensors, ``bundle.json``, and the fixture (pinned latents + golden
    image) the engine byte gate consumes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / CONST_DIR).mkdir(exist_ok=True)
    fixture_dir = out_dir / "fixture"
    fixture_dir.mkdir(exist_ok=True)
    write_main_weights_shim(out_dir)

    device_ref = (
        DeviceRef.CPU()
        if device_api == "cpu"
        else DeviceRef.GPU(device_ordinal)
    )
    graphs = _tiny_graphs(device_ref)

    te_scale = np.full(1, TINY_TE_SCALE_VALUE, dtype=np.float32)
    registries: dict[str, dict[str, npt.NDArray[np.float32]]] = {
        "text_encoder": {TINY_TE_SCALE_NAME: te_scale},
    }

    consts = _tiny_const_arrays()
    for name, arr in consts.items():
        (out_dir / CONST_DIR / f"{name}.bin").write_bytes(
            np.ascontiguousarray(arr).tobytes()
        )
    signatures = _tiny_stage_signatures()

    models: dict[str, Model] = {}
    stages: list[Stage] = []
    for name in _TINY_STAGE_NAMES:
        compiled = session.compile(graphs[name])
        mef_rel = f"{name}.mef"
        compiled.export_mef(str(out_dir / mef_rel))
        registry = registries.get(name, {})
        weights_rel = f"{name}.weights.safetensors"
        save_safetensors_raw(
            out_dir / weights_rel,
            {
                k: (
                    np.ascontiguousarray(v).tobytes(),
                    list(v.shape),
                    DType.float32,
                )
                for k, v in registry.items()
            },
        )
        model_map = session.init_all(
            compiled, weights_registry=registry or None
        )
        (models[name],) = model_map.values()
        stages.append(
            Stage(
                name=name,
                mef=mef_rel,
                mef_sha256=sha256_file(out_dir / mef_rel),
                weights=weights_rel,
                inputs=signatures[name],
                outputs=["output0"],
            )
        )

    manifest = BundleManifest(
        model_id="mach-tiny-diffusion-fixture",
        stages=stages,
        geometry=Geometry(
            width=TINY_WIDTH,
            height=TINY_HEIGHT,
            batch_size=1,
            max_prompt_tokens=TINY_MAX_PROMPT_TOKENS,
            latent_shape=[1, TINY_IMAGE_SEQ, TINY_CHANNELS],
            pad_token_id=TINY_PAD_TOKEN_ID,
            vocab_size=TINY_VOCAB_SIZE,
        ),
        schedule=Schedule(
            default_steps=TINY_NUM_STEPS,
            min_steps=1,
            max_steps=8,
            default_guidance=TINY_GUIDANCE,
            # Linear mu: the empirical fit is calibrated for real image
            # sequence lengths, not the fixture's toy geometry.
            use_empirical_mu=False,
        ),
        # The engine treats encoding as informational; the enum tracks real
        # exports (bf16 | int8_w8a8), so the f32 fixture declares bf16.
        encoding="bf16",
        devices=Devices(api=device_api, ordinals=[device_ordinal]),
    )
    manifest_path = manifest.write(out_dir)

    latents0 = seeded_normal_latents(
        seed, TINY_IMAGE_SEQ * TINY_CHANNELS
    ).reshape(1, TINY_IMAGE_SEQ, TINY_CHANNELS)
    (fixture_dir / "latents_init.bin").write_bytes(latents0.tobytes())
    image = _run_tiny_twin(
        models,
        device,
        latents0,
        TINY_FIXTURE_TOKEN_IDS,
        TINY_NUM_STEPS,
        TINY_GUIDANCE,
    )
    (fixture_dir / "golden_image.bin").write_bytes(image.tobytes())
    fixture = {
        "seed": seed,
        "token_ids": TINY_FIXTURE_TOKEN_IDS,
        "num_steps": TINY_NUM_STEPS,
        "guidance": TINY_GUIDANCE,
        "golden_image": "fixture/golden_image.bin",
        "latents_init": "fixture/latents_init.bin",
        "image_shape": list(image.shape),
        "image_dtype": "uint8",
    }
    (out_dir / FIXTURE_MANIFEST_NAME).write_text(
        json.dumps(fixture, indent=2) + "\n"
    )

    problems = validate_bundle_dir(out_dir)
    if problems:
        raise RuntimeError(f"tiny bundle failed self-validation: {problems}")
    return manifest_path


def graph_signature(graph: object) -> GraphSignature:
    """Describes a staged graph's inputs and outputs for
    :func:`check_graph_signatures`; :class:`StageCapture` calls it on every
    graph it exports."""
    assert isinstance(graph, Graph)
    return GraphSignature(
        inputs=tuple(_tensor_signature(v.type) for v in graph.inputs),
        outputs=tuple(_tensor_signature(t) for t in graph.output_types),
    )


def _tensor_signature(t: object) -> TensorSignature:
    if not isinstance(t, (TensorType, BufferType)):
        return TensorSignature(dtype=str(t), shape=(), host=False)
    return TensorSignature(
        dtype=_DTYPE_TO_MANIFEST.get(t.dtype, str(t.dtype)),
        shape=tuple(
            d.dim if isinstance(d, StaticDim) else str(d) for d in t.shape
        ),
        host=t.device.is_cpu(),
        buffer=isinstance(t, BufferType),
    )


def write_av_stage_weights(
    out_dir: Path,
    capture: StageCapture,
    graph_names: Iterable[str] | None = None,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Writes selected captured registries, releases them and returns stage
    hashes plus each stage's captured registry names.

    The names are taken before ``stage_weights`` collapses replicated
    ``<name>._shard.<i>`` copies, so the manifest keeps the names the graph
    looks up while the file stores each replicated weight once.

    With no selection, writes every captured stage.
    """
    hashes: dict[str, str] = {}
    external_weights: dict[str, list[str]] = {}
    for graph_name in capture.mefs if graph_names is None else graph_names:
        mef = capture.mefs[graph_name]
        stage = capture.stage_name(graph_name)
        external_weights[stage] = list(capture.registries.get(graph_name, {}))
        stage_weights(out_dir, capture, graph_name)
        external_weights[stage] = list(capture.registries.get(graph_name, {}))
        stage_weights(out_dir, capture, graph_name)
        # Taken above, so the H3 writer can free the registry here; the FLUX
        # exporter reads it back and calls `stage_weights` directly instead.
        capture.registries.pop(graph_name, None)
        hashes[stage] = sha256_file(mef)
    return hashes, external_weights


def check_av_export(
    out_dir: Path,
    capture: StageCapture,
    only: Collection[str] | None = None,
) -> None:
    """Self-validates a written audio-video bundle: the on-disk checks, then
    every compiled stage against the graph it was compiled from -- its
    manifest signature, and the weight names its MEF will look up in the
    registry against the names its weights file holds.

    Args:
        out_dir: The bundle directory.
        capture: What the export compiled.
        only: Check just these stages; an overlay captures one.

    Raises:
        RuntimeError: If any check finds a problem.
    """
    problems = validate_bundle_dir(out_dir)
    problems += check_graph_signatures(
        out_dir,
        {
            capture.stage_name(graph): sig
            for graph, sig in capture.signatures.items()
        },
        only,
    )
    problems += check_declared_weights(
        out_dir,
        {
            capture.stage_name(graph): names
            for graph, names in capture.externals.items()
            if names
        },
        only,
    )
    if problems:
        raise RuntimeError(
            f"{out_dir} failed self-validation:\n" + "\n".join(problems)
        )


_MANIFEST_TO_DTYPE: Mapping[str, DType] = {
    "float32": DType.float32,
    "bfloat16": DType.bfloat16,
    "int64": DType.int64,
    "int32": DType.int32,
    "uint32": DType.uint32,
    "uint8": DType.uint8,
}
_DTYPE_TO_MANIFEST = {v: k for k, v in _MANIFEST_TO_DTYPE.items()}


# ---------------------------------------------------------------------------
# Tiny audio-video bundle
#
# The H3 stage table at KB scale: all seven stages are compiled ModuleV3 stubs
# (no placeholders). Each stub folds every declared input into one scalar, so
# a miswired slot changes the output instead of passing. The compute stubs add
# it to their primary tensors; the decode stubs emit the output contract the
# executor reads: `[0, 1]` frames near mid-gray at the decoded size and
# planar PCM. There is no golden fixture: the values are not the model's.
# ---------------------------------------------------------------------------

TINY_AV_MODEL_ID = "mach-tiny-av-fixture"
TINY_AV_DIMS = replace(
    H3_DIMS,
    width=64,
    height=64,
    max_prompt_tokens=TINY_MAX_PROMPT_TOKENS,
    pad_token_id=TINY_PAD_TOKEN_ID,
    vocab_size=TINY_VOCAB_SIZE,
    text_dim=8,
    text_dtype="float32",
    # The vision stub emits its four row tensors at the text encoder's width.
    vision_patch_dim=8,
    video_channels=4,
    audio_cols=4,
    # The executor builds the DiT rope tables at the model's fixed width, so
    # only the VAE rope width can shrink.
    vae_rope_width=6,
    default_steps=4,
    min_steps=1,
    max_steps=8,
)


# Stub outputs, keyed by stage: each output is the named input plus the
# folded scalar. The text encoder widens its tokens and is built apart.
_TINY_AV_PRIMARIES: Mapping[str, Sequence[str]] = {
    "h3_vision_encoder": ("pixel_values",) * 4,
    "h3_keyframe_vae_encoder": ("image",),
    "denoise_compute": ("video_rows", "audio_rows"),
    "denoise_predict": ("latents_video", "latents_audio"),
}

# A stage compiles under the graph name it is exported as, and the keyframe
# encoder's graph keeps the component's name for it (`vae_encode_image`):
# `StageCapture` maps the graph back to the stage, so the stub has to use it
# to get a MEF and a weight registry.
_STAGE_TO_GRAPH: Mapping[str, str] = {
    stage: graph for graph, stage in H3_GRAPH_TO_STAGE.items()
}


def _tiny_av_input_types(
    inputs: Sequence[StageInput], device: DeviceRef
) -> list[TensorType]:
    """Input types from the manifest signature, so the two cannot disagree.
    Every ``-1`` dim gets its own symbol: one shared symbol would assert
    equal sizes across unrelated inputs."""
    cpu = DeviceRef.CPU()
    return [
        TensorType(
            _MANIFEST_TO_DTYPE[i.dtype],
            [f"{i.name}_{n}" if d == -1 else d for n, d in enumerate(i.shape)],
            cpu if i.host else device,
        )
        for i in inputs
    ]


def _tiny_av_fold(
    host: Sequence[bool], xs: Sequence[Tensor], device: Device
) -> Tensor:
    """A scalar that reads every input, so no input is dead in the graph."""
    folded: Tensor | None = None
    for on_host, x in zip(host, xs, strict=True):
        if on_host:
            x = x.to(device)
        x = x.cast(DType.float32)
        # A rank-0 input (the image encoder's `max_grid_size`) flattens too.
        flat = x if x.rank == 1 else x.reshape([-1])
        probe = flat.mean(axis=0) * 0.001
        folded = probe if folded is None else folded + probe
    assert folded is not None
    return folded


class _TinyAvStage(Module[..., tuple[Tensor, ...]]):
    """Stub compute stage: each output is a primary input plus the fold."""

    def __init__(
        self, inputs: Sequence[StageInput], primaries: Sequence[str]
    ) -> None:
        self.names = tuple(i.name for i in inputs)
        self.host = tuple(i.host for i in inputs)
        self.primaries = tuple(primaries)

    def forward(self, *xs: Tensor) -> tuple[Tensor, ...]:
        folded = _tiny_av_fold(self.host, xs, self.device)
        values = dict(zip(self.names, xs, strict=True))
        outs: list[Tensor] = []
        for primary in self.primaries:
            x = values[primary].cast(DType.float32)
            outs.append(x + folded.broadcast_to(x.shape))
        return tuple(outs)


class _TinyAvTextEncoder(Module[..., Tensor]):
    """Stub text encoder: widens its tokens to ``text_dim`` and scales them by
    its one weight, ``te_scale`` (the registry key is the attribute path)."""

    def __init__(
        self, inputs: Sequence[StageInput], text_dim: int, te_scale: Tensor
    ) -> None:
        self.host = tuple(i.host for i in inputs)
        self.text_dim = text_dim
        self.te_scale = te_scale

    def forward(self, token_ids: Tensor, *rest: Tensor) -> Tensor:
        folded = _tiny_av_fold(self.host, (token_ids, *rest), self.device)
        tokens = token_ids.cast(DType.float32)
        col = tokens.reshape([tokens.shape[0], 1])
        wide = col.broadcast_to([tokens.shape[0], self.text_dim])
        return (wide * 0.001 + folded.broadcast_to(wide.shape)) * self.te_scale


class _TinyAvVideoDecode(Module[..., tuple[Tensor, Tensor, Tensor]]):
    """Stub ``vae_decode``: one window's frames, the tail the next window
    blends with, and the frames that close the video, all ``[1, 3, n, H, W]``
    at the decoded size. ``prev_tail`` carries that size, so the outputs
    take their spatial dims from it."""

    def __init__(self, inputs: Sequence[StageInput], piece_frames: int) -> None:
        self.names = tuple(i.name for i in inputs)
        self.host = tuple(i.host for i in inputs)
        self.piece_frames = piece_frames

    def forward(self, *xs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # Bounded so every frame converts to an unsaturated mid-gray byte.
        gray = (
            _tiny_av_fold(self.host, xs, self.device).clip(min=-0.4, max=0.4)
            + 0.5
        )
        prev_tail = dict(zip(self.names, xs, strict=True))["prev_tail"]
        _, _, _, height, width = prev_tail.shape
        piece = gray.broadcast_to([1, 3, self.piece_frames, height, width])
        # Distinct values keep the two outputs distinct buffers.
        tail = (gray + 0.01).broadcast_to(prev_tail.shape)
        tail_frames = gray.broadcast_to(prev_tail.shape)
        return piece, tail, tail_frames


class _TinyAvAudioDecode(Module[..., Tensor]):
    """Stub ``audio_vae_decode``: ``[channels, latents * samples_per_latent]``
    planar PCM in ``[-1, 1]``."""

    def __init__(
        self, inputs: Sequence[StageInput], samples_per_latent: int
    ) -> None:
        self.host = tuple(i.host for i in inputs)
        self.samples_per_latent = samples_per_latent

    def forward(self, latents: Tensor) -> Tensor:
        level = _tiny_av_fold(self.host, (latents,), self.device).clip(
            min=-0.4, max=0.4
        )
        channels, _, latent_t = latents.shape
        return level.broadcast_to(
            [channels, latent_t * self.samples_per_latent]
        )


_TinyAvModule = (
    _TinyAvStage | _TinyAvTextEncoder | _TinyAvVideoDecode | _TinyAvAudioDecode
)
_TinyAvWeights = dict[str, npt.NDArray[np.float32]]


def _tiny_av_modules(
    d: AvDims, device: Device
) -> dict[str, tuple[_TinyAvModule, list[TensorType], _TinyAvWeights]]:
    """Stub ModuleV3 stages, their input types and weights, keyed by stage
    name."""
    device_ref = DeviceRef.from_device(device)
    modules: dict[
        str, tuple[_TinyAvModule, list[TensorType], _TinyAvWeights]
    ] = {}
    for name, (inputs, _) in av_stage_signatures(d).items():
        input_types = _tiny_av_input_types(inputs, device_ref)
        module: _TinyAvModule
        weights: _TinyAvWeights = {}
        if name == "h3_text_encoder":
            # Declared without data: a virtual device cannot hold a weight.
            te_scale = _ExternalWeight([1], DType.float32, device)
            module = _TinyAvTextEncoder(inputs, d.text_dim, te_scale)
            weights[TINY_TE_SCALE_NAME] = np.full(
                1, TINY_TE_SCALE_VALUE, dtype=np.float32
            )
        elif name == "vae_decode":
            module = _TinyAvVideoDecode(inputs, H3_HOST_PLAN.vae.clip_frames)
        elif name == "audio_vae_decode":
            module = _TinyAvAudioDecode(inputs, d.samples_per_latent)
        else:
            module = _TinyAvStage(inputs, _TINY_AV_PRIMARIES[name])
        module.device = device
        modules[name] = (module, input_types, weights)
    return modules


def export_tiny_av_bundle(
    out_dir: Path,
    session: InferenceSession,
    device_api: str,
    device_ordinal: int,
) -> Path:
    """Exports the tiny audio-video bundle into ``out_dir`` and returns the
    manifest path: one MEF per stage, weight registries (one real weight, on
    the text encoder), ``bundle.json`` and the boot shim.

    Every stage is a ModuleV3 stub compiled under its stage's graph name
    inside one :class:`StageCapture`, the path the H3 exporter takes.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / CONST_DIR).mkdir(exist_ok=True)
    write_main_weights_shim(out_dir)

    d = TINY_AV_DIMS
    device = (
        DeviceRef.CPU()
        if device_api == "cpu"
        else DeviceRef.GPU(device_ordinal)
    ).to_device()
    capture = StageCapture(
        InferenceSession, Graph, out_dir, H3_GRAPH_TO_STAGE, graph_signature
    )
    try:
        for name, (module, input_types, weights) in _tiny_av_modules(
            d, device
        ).items():
            graph = _STAGE_TO_GRAPH.get(name, name)
            module.compile(
                *input_types, weights=weights, session=session, name=graph
            )
    finally:
        capture.restore()
    hashes, external_weights = write_av_stage_weights(out_dir, capture)

    manifest = build_av_manifest(
        TINY_AV_MODEL_ID,
        d,
        hashes,
        Devices(api=device_api, ordinals=[device_ordinal]),
        replace(
            H3_HOST_PLAN,
            vae=replace(H3_HOST_PLAN.vae, rope_dim=d.vae_rope_width),
        ),
        external_weights=external_weights,
    )
    manifest_path = manifest.write(out_dir)
    check_av_export(out_dir, capture)
    return manifest_path


# ---------------------------------------------------------------------------
# Export-time refusals, shared by the gen_mef_diffusion binary and its CPU
# test (the binary is GPU-only, so its testable checks live here).
# ---------------------------------------------------------------------------


def check_dimensions(width: int, height: int, vae_scale: int) -> None:
    """Rejects a resolution the export would silently mangle.

    Non-positive sizes come first: 0 and negative multiples sail through a
    bare ``%`` gate (``0 % d == 0``, and Python's modulo of a negative
    multiple is 0). A non-divisible resolution would floor in the
    packed-grid division while the manifest records width/height verbatim,
    so the engine's expected image byte count could never match the VAE's
    output.

    Raises:
        SystemExit: On a non-positive or non-divisible width/height.
    """
    if width <= 0 or height <= 0:
        raise SystemExit(
            f"--width/--height must be positive pixel counts; got "
            f"{width}x{height}"
        )
    divisor = vae_scale * 2
    if width % divisor or height % divisor:
        raise SystemExit(
            f"--width/--height must be multiples of {divisor} "
            f"(VAE scale {vae_scale} x packing 2); got {width}x{height}"
        )


def check_forced_encoding(requested: str, measured: str) -> None:
    """Rejects an export whose measured encoding ignored a forced
    ``--encoding``.

    The int8-W8A8 toggle is honored at component build time on Apple
    silicon only; on CUDA a forced ``int8`` is silently ignored and the
    export would ship a bf16 bundle despite the explicit request.
    ``native`` accepts whatever the pipeline resolved.

    Raises:
        SystemExit: When the measured registry encoding contradicts the
            forced one.
    """
    expected = {"bf16": "bf16", "int8": "int8_w8a8"}.get(requested)
    if expected is not None and measured != expected:
        raise SystemExit(
            f"--encoding {requested} was not honored: the exported weight "
            f"registry measured {measured!r} (int8 W8A8 is an "
            "Apple-silicon-only path)"
        )


def check_tiny_conflicts(
    values: Mapping[str, object], defaults: Mapping[str, object]
) -> None:
    """Rejects ``--tiny`` combined with model-export flags, which the tiny
    fixture path reads none of; silently ignoring an explicit request is
    worse than refusing it.

    Both mappings are keyed by flag spelling: ``values`` holds the parsed
    values, ``defaults`` the parser defaults. Argparse cannot distinguish
    an explicit default-valued pass from an omission, so only non-default
    values are caught.

    Raises:
        SystemExit: Naming the conflicting flags.
    """
    conflicting = [f for f, v in values.items() if v != defaults[f]]
    if conflicting:
        raise SystemExit(
            "--tiny exports the fixture bundle and reads none of these "
            "flags; drop " + ", ".join(conflicting)
        )


# The engine hardcodes its dynamic-shift schedule parameters instead of
# reading them from the manifest (max/mach/crates/engine-rt/src/
# diffusion_schedule.rs: the FLUX2_* constants, with the executor passing
# use_dynamic_shifting as true). These mirror those values so the export
# can refuse a checkpoint that drifts from them — the engine would serve a
# schedule the checkpoint was not trained for.
ENGINE_USE_DYNAMIC_SHIFTING = True
ENGINE_SHIFT_CONSTANTS: Mapping[str, float] = {
    "base_image_seq_len": 256,
    "max_image_seq_len": 4096,
    "base_shift": 0.5,
    "max_shift": 1.15,
}


def check_scheduler_matches_engine(
    scheduler_cfg: Mapping[str, object],
) -> None:
    """Rejects a checkpoint whose scheduler config disagrees with the
    schedule parameters the engine hardcodes.

    The four shift constants are validated only when present: the exporting
    scheduler's own defaults equal the engine's values, so an absent key
    cannot disagree. ``use_dynamic_shifting`` is always validated — the
    exporting scheduler defaults it to False
    (``FlowMatchEulerDiscreteScheduler.__init__``) while the engine always
    shifts, so absence is a real disagreement.

    Raises:
        SystemExit: Naming each mismatched knob and both values.
    """
    mismatches: list[str] = []
    dynamic = scheduler_cfg.get("use_dynamic_shifting", False)
    if dynamic != ENGINE_USE_DYNAMIC_SHIFTING:
        mismatches.append(
            f"use_dynamic_shifting: engine {ENGINE_USE_DYNAMIC_SHIFTING}, "
            f"checkpoint {dynamic}"
        )
    for key, engine_value in ENGINE_SHIFT_CONSTANTS.items():
        if key in scheduler_cfg and scheduler_cfg[key] != engine_value:
            mismatches.append(
                f"{key}: engine {engine_value}, checkpoint {scheduler_cfg[key]}"
            )
    if mismatches:
        raise SystemExit(
            "scheduler config disagrees with the engine's hardcoded "
            "schedule parameters (engine-core's diffusion_schedule.rs), so "
            "the served schedule would not be the checkpoint's: "
            + "; ".join(mismatches)
        )
