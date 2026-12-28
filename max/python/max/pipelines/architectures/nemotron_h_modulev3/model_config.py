# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Config for Nemotron-H hybrid Mamba-2, attention and MoE models."""

from __future__ import annotations

import dataclasses
import enum
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from max.driver import DeviceSpec, load_devices
from max.dtype import DType
from max.graph import DeviceRef
from max.nn._graph_ops import moe_sigmoid_gemv_router_supports
from max.nn.kv_cache import (
    CheckpointWritten,
    MultiKVCacheParams,
    RecurrentStateParams,
    RecurrentStateRegion,
)
from max.nn.outputs import TapSpec
from max.pipelines.kv_cache import cache_dtype_for_encoding
from max.pipelines.lib import KVCacheConfig, MAXModelConfig, PipelineConfig
from max.pipelines.lib.config.model_config import _select_quantization_encoding
from max.pipelines.lib.interfaces import (
    ArchConfigWithKVCache,
    ArchConfigWithStoredKVParams,
)
from max.pipelines.lib.interfaces.arch_config import (
    LogitRowsConfig,
    ModelOutputConfig,
)
from max.pipelines.lib.registration_runtime import DeploymentConfig
from max.pipelines.modeling.config_enums import SupportedEncoding
from max.pipelines.weights import resolve_hf_quant_config
from max.support.math import ceildiv
from transformers import PreTrainedConfig
from typing_extensions import Self

if TYPE_CHECKING:
    from max.pipelines.lib.interfaces.pipeline_model import ModelLoadContext

from .quantization import (
    NVFP4_GROUP_SIZE,
    ModuleFormat,
    NemotronHQuantScheme,
    Parallelism,
    linear_parallelism,
    parse_quant_scheme,
)

logger = logging.getLogger("max.pipelines")

ATTN_CACHE_KEY = "attn"
STATE_CACHE_KEY = "state"
CONV_LEAF_ID = "mamba/conv"
SSM_LEAF_ID = "mamba/ssm"

MAMBA_CHECKPOINT_SLOTS = 2
"""Checkpoints a forward writes per row: the engine asks for at most a branch
point and the prompt's last page boundary."""

MAMBA_CHECKPOINT = CheckpointWritten(granularity=1)
"""Both Mamba leaves are written in the forward at any token: the conv and SSD
ops write the state after any token ``t`` of a prompt row, so the engine
needs no page-boundary cut, with or without a drafter."""

MOE_TP_CHANNEL_ALIGNMENT = 64
"""The multiple each device's share of a routed expert's channels is padded
to under tensor parallelism. It keeps the W4A4 scales a whole number of
interleaved atoms, and the K of the down projection a whole number of AMD
grouped matmul tiles."""


def moe_channels_per_device(channels: int, num_devices: int) -> int:
    """Returns the routed expert channels each device holds, padding included.

    Under tensor parallelism each device holds its ``1 / num_devices`` of
    every expert's channels, zero-padded to :data:`MOE_TP_CHANNEL_ALIGNMENT`.
    """
    if num_devices == 1:
        return channels
    return (
        ceildiv(channels // num_devices, MOE_TP_CHANNEL_ALIGNMENT)
        * MOE_TP_CHANNEL_ALIGNMENT
    )


class LayerKind(enum.Enum):
    """The mixer of a Nemotron-H layer."""

    MAMBA = "mamba"
    ATTENTION = "attention"
    MOE = "moe"
    MLP = "mlp"


# transformers main renamed the block types; both spellings name the same
# mixers.
_BLOCK_KINDS: dict[str, LayerKind] = {
    "mamba": LayerKind.MAMBA,
    "linear_attention": LayerKind.MAMBA,
    "attention": LayerKind.ATTENTION,
    "full_attention": LayerKind.ATTENTION,
    "moe": LayerKind.MOE,
    "mlp": LayerKind.MLP,
}

# The only values of these fields this implementation builds.
_REQUIRED: dict[str, object] = {
    "attention_bias": False,
    "mlp_bias": False,
    "mamba_proj_bias": False,
    "use_conv_bias": True,
    "tie_word_embeddings": False,
    "residual_in_fp32": False,
    "mlp_hidden_act": "relu2",
    "mamba_hidden_act": "silu",
    "mamba_ssm_cache_dtype": "float32",
    "n_group": 1,
    "topk_group": 1,
    # A latent MoE is Nemotron-3 Super's, a different model.
    "moe_latent_size": None,
}


def parse_layer_kinds(block_types: Sequence[str]) -> list[LayerKind]:
    """Maps a ``layers_block_type`` list to per-layer mixer kinds.

    Raises:
        ValueError: If a block type is not one of the known spellings.
    """
    kinds = []
    for block_type in block_types:
        kind = _BLOCK_KINDS.get(block_type)
        if kind is None:
            raise ValueError(
                f"unknown Nemotron-H block type {block_type!r}; expected one "
                f"of {sorted(_BLOCK_KINDS)}"
            )
        kinds.append(kind)
    return kinds


def is_sm100(device: Any) -> bool:
    """Whether a loaded device is an SM100 GPU, which the NVFP4 matmul needs."""
    return device.api == "cuda" and device.architecture_name.startswith("sm_10")


def _check_quantized_runs_on(
    device_specs: Sequence[DeviceSpec], quant_scheme: NemotronHQuantScheme
) -> None:
    """Checks that the devices run the quantized matmuls.

    Raises:
        ValueError: If a module is quantized and a device is not SM100. The
            NVFP4 block-scaled matmul is SM100-only, and the FP8 path is
            validated only there.
    """
    if not quant_scheme.quantized:
        return
    for device in load_devices(device_specs):
        if not is_sm100(device):
            raise ValueError(
                "Nemotron-H runs quantized checkpoints on SM100 GPUs only, "
                f"and {device.architecture_name} is not one. Use the BF16 "
                "checkpoint, such as "
                "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16."
            )


def _runs_fused_router(
    device_specs: Sequence[DeviceSpec],
    num_experts: int,
    num_experts_per_tok: int,
    hidden_size: int,
    hidden_dtype: DType,
) -> bool:
    """Returns whether the MoE router fuses its gate GEMV into top-k.

    Shapes the fused kernel can't run, such as fewer routed experts than one
    warp, keep the separate float32 gate matmul.
    """
    return all(
        device.api in ("hip", "cuda") for device in load_devices(device_specs)
    ) and moe_sigmoid_gemv_router_supports(
        num_experts,
        num_experts_per_tok,
        hidden_size,
        hidden_dtype=hidden_dtype,
        weight_dtype=DType.float32,
    )


@dataclass(kw_only=True)
class NemotronHConfig(
    LogitRowsConfig,
    ArchConfigWithStoredKVParams,
    ArchConfigWithKVCache,
    DeploymentConfig,
):
    """Configuration for a Nemotron-H hybrid decoder.

    Every layer is a pre-norm residual block around one mixer: Mamba-2,
    NoPE grouped-query attention, a relu2 MoE or a relu2 MLP.
    """

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "bfloat16",
        "float4_e2m1fnx2",
    }

    hidden_size: int
    vocab_size: int
    layer_kinds: list[LayerKind]
    layer_norm_epsilon: float

    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int

    intermediate_size: int

    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    moe_shared_expert_intermediate_size: int
    routed_scaling_factor: float
    norm_topk_prob: bool

    mamba_num_heads: int
    mamba_head_dim: int
    n_groups: int
    ssm_state_size: int
    conv_kernel: int

    quant_scheme: NemotronHQuantScheme

    dtype: DType
    devices: list[DeviceRef]
    max_seq_len: int
    kv_params: MultiKVCacheParams
    taps: tuple[TapSpec, ...] = ()
    fused_router: bool = False
    """Whether the MoE router runs its float32 gate GEMV, sigmoid and top-k
    as one fused op instead of a separate float32 matmul. Off whenever
    ``bf16_router_gate`` is on."""
    bf16_router_gate: bool = False
    """Whether the MoE router computes its gate scores with a bfloat16
    tensor-core matmul (float32 accumulation) and keeps its gate weight in
    bfloat16, instead of a float32 gate GEMV or matmul."""
    checkpoint_router_gate_dtype: DType | None = None
    """The dtype the checkpoint stores the MoE router's gate weight in, as
    :meth:`finalize` reads it. ``None`` before then."""
    capture_mamba_replay: bool = False
    """Whether each Mamba block also returns the inputs of its state updates,
    so that a speculative verify can replay the accepted prefix onto the live
    state afterwards (see :mod:`.state_rollback`)."""

    def finalize(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: Mapping[str, Any],
        outputs: ModelOutputConfig | None = None,
    ) -> None:
        """Checks the checkpoint's quantized weights and sets the outputs.

        It also reads the dtype the checkpoint stores the router gates in,
        so that the router declares the gate as stored. A draft names the
        layers whose outputs it reads, and Nemotron-H taps layer inputs: a
        layer's output is the next layer's input.
        """
        del huggingface_config
        self.quant_scheme.check_weights(state_dict.keys())
        for mixer in sorted(self.mixers(LayerKind.MOE)):
            gate = state_dict.get(f"{mixer}.gate.weight")
            if gate is not None:
                self.checkpoint_router_gate_dtype = gate.dtype
                break
        outputs = outputs or ModelOutputConfig()
        self.logit_row_kind = outputs.logit_row_kind
        self.taps = outputs.taps

    def apply_model_load_context(self, context: ModelLoadContext) -> Self:
        """Captures each Mamba layer's replay inputs under speculation."""
        return dataclasses.replace(
            self,
            capture_mamba_replay=(
                context.pipeline_config.speculative is not None
            ),
        )

    @property
    def router_gate_dtype(self) -> DType:
        """The dtype of the MoE router's gate weight.

        The router's matmul reads it; the graph casts the stored gate to
        it once, at init.
        """
        return DType.bfloat16 if self.bf16_router_gate else DType.float32

    @property
    def router_gate_stored_dtype(self) -> DType:
        """The dtype the checkpoint stores the MoE router's gate weight in.

        The module declares the stored dtype, so the gate loads as the
        checkpoint stores it. Before :meth:`finalize` reads it, which is
        when the memory planner runs, it is the published checkpoints'
        dtype: BF16 in the BF16 checkpoint, and float32 in the
        modelopt-quantized one, whose values are exactly representable in
        BF16.
        """
        if self.checkpoint_router_gate_dtype is not None:
            return self.checkpoint_router_gate_dtype
        return DType.float32 if self.quant_scheme.quantized else DType.bfloat16

    def w4a4_mixers(self) -> frozenset[str]:
        """Returns the MoE mixers whose routed experts are NVFP4, run W4A4."""
        return frozenset(
            mixer
            for mixer in self.mixers(LayerKind.MOE)
            if self.quant_scheme.routed_experts_format(mixer, self.num_experts)
            is ModuleFormat.NVFP4_WEIGHT_ONLY
        )

    def shared_expert_slices(self, mixer: str) -> int:
        """Returns the shared expert's width in routed experts.

        The shared expert runs inside the routed W4A4 grouped matmul. ``relu2``
        acts on each channel alone, so the shared expert's channels split into
        slices as wide as a routed expert's, and the shared output is the sum of
        the slices' outputs. Each slice runs as one more expert that every token
        picks at weight 1.
        relu2 acts on each channel alone, so the shared expert's channels
        split into slices as wide as a routed expert's, and the shared output
        is the sum of the slices' outputs. Each slice runs as one more expert
        that every token picks at weight 1, instead of a separate W4A4 MLP
        whose quantize and matmul launches cost more at decode than its
        weight bytes save.

        Args:
            mixer: The MoE mixer's checkpoint path.

        Returns:
            The number of slices, or 0 when the shared expert runs on its
            own: when it or the routed experts are not NVFP4, or when its
            channels are not a whole number of routed experts'. Under tensor
            parallelism each slice splits by channel like a routed expert.
        """
        if mixer not in self.w4a4_mixers():
            return 0
        if any(
            self.quant_scheme.format_of(f"{mixer}.shared_experts.{proj}")
            is not ModuleFormat.NVFP4_WEIGHT_ONLY
            for proj in ("up_proj", "down_proj")
        ):
            return 0
        slices, rest = divmod(
            self.moe_shared_expert_intermediate_size,
            self.moe_intermediate_size,
        )
        if rest:
            return 0
        return slices

    def runs_as_routed_experts(self, module: str) -> bool:
        """Returns whether a shared-expert projection runs as routed experts.

        See :meth:`shared_expert_slices`.
        """
        mixer, sep, _ = module.partition(".shared_experts.")
        return bool(sep) and self.shared_expert_slices(mixer) > 0

    def linear_shape(self, module: str) -> tuple[int, int]:
        """Returns a dense linear module's ``(in_dim, out_dim)``.

        Raises:
            ValueError: If ``module`` is not a quantizable dense linear.
        """
        hidden = self.hidden_size
        if module == "lm_head":
            return hidden, self.vocab_size
        if module.endswith(".mixer.in_proj"):
            return hidden, (
                self.mamba_intermediate_size
                + self.conv_dim
                + self.mamba_num_heads
            )
        if module.endswith(".mixer.out_proj"):
            return self.mamba_intermediate_size, hidden
        if ".shared_experts." in module:
            inner = self.moe_shared_expert_intermediate_size
        elif module.endswith((".mixer.up_proj", ".mixer.down_proj")):
            inner = self.intermediate_size
        else:
            raise ValueError(f"no linear shape is known for '{module}'")
        return (
            (hidden, inner) if module.endswith(".up_proj") else (inner, hidden)
        )

    def mixers(self, kind: LayerKind) -> frozenset[str]:
        """Returns the checkpoint names of the mixers of one kind."""
        return frozenset(
            f"backbone.layers.{i}.mixer"
            for i, layer_kind in enumerate(self.layer_kinds)
            if layer_kind is kind
        )

    @property
    def sharded_kv_heads(self) -> int:
        """Returns the KV heads the k and v projections hold.

        With more devices than KV heads, each head repeats once per device
        in its group, so that every device holds one whole head.
        """
        return max(self.num_key_value_heads, len(self.devices))

    @property
    def moe_intermediate_size_per_device(self) -> int:
        """Returns the routed expert channels each device holds, padding included."""
        return moe_channels_per_device(
            self.moe_intermediate_size, len(self.devices)
        )

    @property
    def nvfp4_experts_split_by_block(self) -> bool:
        """Whether each device's share of the routed channels is whole blocks.

        The down projection's block scales can only be split between blocks.
        The down projection's block scales can only be split between blocks.
        """
        share = self.moe_intermediate_size // len(self.devices)
        return share % NVFP4_GROUP_SIZE == 0

    @property
    def mamba_intermediate_size(self) -> int:
        """The mixer's width, from the head count and the head width."""
        return self.mamba_num_heads * self.mamba_head_dim

    @property
    def conv_dim(self) -> int:
        """The width the causal convolution runs at."""
        return (
            self.mamba_intermediate_size
            + 2 * self.n_groups * self.ssm_state_size
        )

    @classmethod
    def construct_kv_params(
        cls,
        huggingface_config: PreTrainedConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
        *,
        allow_kv_head_replication: bool = False,
    ) -> MultiKVCacheParams:
        """Returns the attention leaf beside the Mamba state.

        The attention layers index the KV cache 0, 1, 2, ... in layer order;
        the Mamba layers do the same in the state leaves. Under speculative
        decoding the attention cache reserves the drafts' pages.
        """
        speculative = pipeline_config.speculative
        data_parallel_degree = pipeline_config.model.data_parallel_degree
        if data_parallel_degree > 1:
            raise ValueError("Nemotron-H does not support data parallelism")
        kinds = parse_layer_kinds(huggingface_config.layers_block_type)
        attn = kv_cache_config.to_params(
            # With more devices than KV heads, the k and v projections repeat
            # each head across a group of devices.
            allow_kv_head_replication=True,
            dtype=cache_dtype,
            n_kv_heads=huggingface_config.num_key_value_heads,
            head_dim=huggingface_config.head_dim,
            num_layers=kinds.count(LayerKind.ATTENTION),
            devices=devices,
            data_parallel_degree=data_parallel_degree,
            speculative_method=speculative.speculative_method
            if speculative
            else None,
            num_draft_tokens=speculative.draft_width if speculative else 0,
        )
        hf = huggingface_config
        num_mamba_layers = kinds.count(LayerKind.MAMBA)
        # Each device holds the state of its own share of the Mamba heads.
        n = len(devices)
        regions = [
            # Separate leaves because the conv and SSM kernels each index
            # their own uniformly strided pool, at different dtypes.
            # NemotronHBackbone unpacks them in this order.
            RecurrentStateRegion(
                leaf_id=CONV_LEAF_ID,
                num_layers=num_mamba_layers,
                row_shape=(
                    (
                        hf.mamba_num_heads * hf.mamba_head_dim
                        + 2 * hf.n_groups * hf.ssm_state_size
                    )
                    // n,
                    hf.conv_kernel - 1,
                ),
                dtype=DType.bfloat16,
                checkpoint=MAMBA_CHECKPOINT,
            ),
            RecurrentStateRegion(
                leaf_id=SSM_LEAF_ID,
                num_layers=num_mamba_layers,
                row_shape=(
                    hf.mamba_num_heads // n,
                    hf.mamba_head_dim,
                    hf.ssm_state_size,
                ),
                dtype=DType.float32,
                checkpoint=MAMBA_CHECKPOINT,
            ),
        ]
        state = RecurrentStateParams(
            regions=tuple(regions),
            devices=attn.devices,
            data_parallel_degree=attn.data_parallel_degree,
            checkpoint_slots=MAMBA_CHECKPOINT_SLOTS,
        )
        return MultiKVCacheParams.from_params(
            {ATTN_CACHE_KEY: attn, STATE_CACHE_KEY: state}
        )

    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Builds the config from the pipeline configuration."""
        model_config = model_config or pipeline_config.model
        hf = model_config.huggingface_config
        if hf is None:
            raise ValueError(
                f"HuggingFace config is required for "
                f"'{model_config.model_path}', but it could not be loaded."
            )
        encoding = _select_quantization_encoding(
            model_config, cls.DEFAULT_ENCODING
        )
        kv_cache_format = model_config.kv_cache.kv_cache_format
        devices = [
            DeviceRef(spec.device_type, spec.id)
            for spec in model_config.device_specs
        ]
        kv_params = cls.construct_kv_params(
            huggingface_config=hf,
            pipeline_config=pipeline_config,
            devices=devices,
            kv_cache_config=model_config.kv_cache,
            cache_dtype=cache_dtype_for_encoding(encoding, kv_cache_format),
        )
        config = cls.from_huggingface(
            hf, kv_params=kv_params, devices=devices, max_seq_len=max_seq_len
        )
        _check_quantized_runs_on(model_config.device_specs, config.quant_scheme)
        config.bf16_router_gate = all(
            is_sm100(device)
            for device in load_devices(model_config.device_specs)
        )
        # The bf16 gate matmul replaces the fused float32 GEMV, so at most
        # one of the two flags is on.
        config.fused_router = (
            not config.bf16_router_gate
            and _runs_fused_router(
                model_config.device_specs,
                num_experts=config.num_experts,
                num_experts_per_tok=config.num_experts_per_tok,
                hidden_size=config.hidden_size,
                hidden_dtype=config.dtype,
            )
        )
        hf_quant_config = resolve_hf_quant_config(hf, {}) or {}
        if hf_quant_config.get("kv_cache_scheme") and kv_cache_format is None:
            logger.info(
                "Nemotron-H: the checkpoint declares KV-cache scales, which "
                "are not applied; the KV cache stays BF16. Pass "
                "--kv-cache-format float8_e4m3fn for an unscaled FP8 cache."
            )
        return config

    @classmethod
    def from_huggingface(
        cls,
        hf: PreTrainedConfig,
        *,
        kv_params: MultiKVCacheParams,
        devices: list[DeviceRef],
        max_seq_len: int,
    ) -> Self:
        """Reads the architecture out of a Hugging Face config.

        Raises:
            NotImplementedError: If the config asks for a variant this
                implementation does not build.
        """
        for name, expected in _REQUIRED.items():
            value = getattr(hf, name, expected)
            if value != expected:
                raise NotImplementedError(
                    f"Nemotron-H supports {name}={expected!r}, but the "
                    f"checkpoint sets {value!r}"
                )
        limit = tuple(getattr(hf, "time_step_limit", ()))
        if limit and limit != (0.0, math.inf):
            raise NotImplementedError(
                f"Nemotron-H does not clamp dt, but the checkpoint sets "
                f"time_step_limit={limit}"
            )
        n = len(devices)
        kv_heads = hf.num_key_value_heads
        if kv_heads % n and n % kv_heads:
            raise ValueError(
                f"Nemotron-H gives each device whole KV heads, so {n} devices "
                f"must divide its {kv_heads} KV heads or be a multiple of them"
            )
        for count, what in (
            (hf.vocab_size, "vocabulary entries"),
            (hf.num_attention_heads, "attention heads"),
            (hf.moe_intermediate_size, "routed expert channels"),
            (
                hf.moe_shared_expert_intermediate_size,
                "shared expert channels",
            ),
            (hf.mamba_num_heads, "Mamba heads"),
            (hf.n_groups, "Mamba groups"),
        ):
            if count % n:
                raise ValueError(
                    f"Nemotron-H shards its {count} {what} across devices, "
                    f"which {n} devices do not divide"
                )
        config = cls(
            hidden_size=hf.hidden_size,
            vocab_size=hf.vocab_size,
            layer_kinds=parse_layer_kinds(hf.layers_block_type),
            layer_norm_epsilon=hf.layer_norm_epsilon,
            num_attention_heads=hf.num_attention_heads,
            num_key_value_heads=hf.num_key_value_heads,
            head_dim=hf.head_dim,
            intermediate_size=hf.intermediate_size,
            num_experts=hf.n_routed_experts,
            num_experts_per_tok=hf.num_experts_per_tok,
            moe_intermediate_size=hf.moe_intermediate_size,
            moe_shared_expert_intermediate_size=(
                hf.moe_shared_expert_intermediate_size
            ),
            routed_scaling_factor=hf.routed_scaling_factor,
            norm_topk_prob=hf.norm_topk_prob,
            mamba_num_heads=hf.mamba_num_heads,
            mamba_head_dim=hf.mamba_head_dim,
            n_groups=hf.n_groups,
            ssm_state_size=hf.ssm_state_size,
            conv_kernel=hf.conv_kernel,
            quant_scheme=parse_quant_scheme(resolve_hf_quant_config(hf, {})),
            # Quantization is per module: activations and every unquantized
            # weight stay BF16 whatever the checkpoint's encoding.
            dtype=DType.bfloat16,
            devices=devices,
            max_seq_len=max_seq_len,
            kv_params=kv_params,
        )
        config.check_quantized_modules()
        return config

    def check_quantized_modules(self) -> None:
        """Checks that every quantized module runs in its stored format.

        Raises:
            NotImplementedError: If a quantized module is built in BF16 only,
                or a mixer's routed experts mix formats.
            ValueError: If each device's share of the NVFP4 routed experts'
                channels is not whole NVFP4 blocks, or an NVFP4 row-parallel
                layer's input does not split into whole 64-column scale
                blocks per device.
        """
        self.quant_scheme.check_dense_modules()
        for mixer in self.mixers(LayerKind.MOE):
            self.quant_scheme.routed_experts_format(mixer, self.num_experts)
        n = len(self.devices)
        if self.w4a4_mixers() and not self.nvfp4_experts_split_by_block:
            raise ValueError(
                f"Nemotron-H cannot run the NVFP4 routed experts of this "
                f"checkpoint on {n} devices: each device's share of their "
                f"{self.moe_intermediate_size} channels is not whole "
                f"{NVFP4_GROUP_SIZE}-channel blocks"
            )
        block = 4 * NVFP4_GROUP_SIZE
        for module, fmt in self.quant_scheme.quantized.items():
            if (
                fmt is not ModuleFormat.NVFP4_WEIGHT_ONLY
                or ".experts." in module
                or self.runs_as_routed_experts(module)
                or linear_parallelism(module) is not Parallelism.ROW
            ):
                continue
            in_dim, _ = self.linear_shape(module)
            if in_dim % (n * block) == 0:
                continue
            # Each device's share of the input must be whole scale blocks.
            counts = [str(d) for d in range(1, n) if in_dim % (d * block) == 0]
            if not counts:
                raise ValueError(
                    f"Nemotron-H cannot run the NVFP4 '{module}' of this "
                    f"checkpoint: its {in_dim} input channels are not whole "
                    f"{block}-channel scale blocks"
                )
            supported = (
                f"{', '.join(counts[:-1])} or {counts[-1]}"
                if len(counts) > 1
                else counts[0]
            )
            raise ValueError(
                f"Nemotron-H runs the NVFP4 '{module}' of this checkpoint on "
                f"{supported} devices, not {n}"
            )
