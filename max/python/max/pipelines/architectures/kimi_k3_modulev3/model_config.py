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
"""Registry config for Kimi K3's text tower (ModuleV3).

Wraps :class:`~.model.KimiK3ModelConfig` instead of re-declaring its shape
fields, so the two configs share one source of truth rather than drifting
apart. The optional vision config describes the checkpoint's image tower.
Every method accepts either the top-level multimodal
``config.json`` or an already-extracted text sub-config, via
:meth:`_get_text_config`.

:attr:`quant_config` comes from :meth:`KimiK3Config.finalize` and
:attr:`ep_config` from the deployment (:meth:`KimiK3Config.apply_runtime`),
not ``initialize()``: neither is available then. Mutually exclusive: EP
doesn't support MXFP4 routed experts yet.

Deliberately leaves out the DSpark drafter itself. The speculative
pieces that reach here are the draft-aware cache sizing (the MLA leaf's
draft width and the verify ring's length, both sized in :mod:`spec_mla`)
and the draft-tap stamps a pairing's build writes onto this config
(:attr:`taps`). What
stays here is the KV-cache tree and the attention-geometry byte
accounting that's inseparable from it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, ClassVar

from max.driver import accelerator_api
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.common_layers.mesh_axis import EP, TP
from max.nn.ep_config import EPConfig, calculate_ep_max_tokens_per_rank
from max.nn.kv_cache import (
    CacheLeafParamInterface,
    KVCacheContextParallel,
    KVCacheParamInterface,
    KVCacheParams,
    MLAKVCacheParams,
    MultiKVCacheParams,
    RecurrentStateParams,
)
from max.nn.outputs import TapSpec
from max.nn.quant_config import QuantConfig
from max.pipelines.kv_cache import cache_dtype_for_encoding
from max.pipelines.lib import (
    GraphRole,
    KVCacheConfig,
    MAXModelConfig,
    PipelineConfig,
)
from max.pipelines.lib.config.model_config import _select_quantization_encoding
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithKVCache,
    LogitRowsConfig,
    ModelOutputConfig,
)
from max.pipelines.lib.registration_runtime import (
    ExpertParallelDeploymentConfig,
    ModuleRuntime,
)
from max.pipelines.lib.utils import upper_bounded_default
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
)
from max.pipelines.speculative.config import SpeculativeConfig
from max.tensor.sharding import DeviceMesh
from transformers import PreTrainedConfig
from typing_extensions import Self, override

from ..deepseekV3_2_modulev3.model_config import resolve_dcp_q_replicate
from .dsa_config import KimiDSAConfig
from .model import KimiK3ModelConfig, KimiK3TapMode
from .spec_mla import (
    kimi_k3_mla_buffer_size,
    kimi_k3_spec_num_draft_tokens,
    kimi_k3_verify_ring_len,
)
from .state_cache import (
    ATTN_CACHE_KEY,
    INDEXER_CACHE_KEY,
    KDA_CHECKPOINT_SLOTS,
    STATE_CACHE_KEY,
    attn_cache,
    indexer_cache_params,
    kda_in_forward_checkpoints,
    kda_state_regions,
    sparse_mla_cache,
)
from .vision_config import KimiK3VisionConfig, has_vision_tower

__all__ = ["KimiK3Config", "KimiK31Config"]

logger = logging.getLogger(__name__)


def _decode_context_parallel(
    degree: int, interleave: int
) -> KVCacheContextParallel | None:
    """Returns the cache's position split, or ``None`` when DCP is off.

    Built here rather than at each cache leaf so a build cannot give the
    attention and the indexer leaves different degrees: the indexer leaf
    inherits the MLA leaf's field (:func:`~.state_cache.indexer_cache_params`).
    """
    if degree < 2:
        return None
    return KVCacheContextParallel(degree=degree, interleave=interleave)


def _check_decode_context_parallel(
    config: KimiK3Config,
    speculative: SpeculativeConfig | None,
    *,
    prefill_context_parallel: bool = False,
) -> None:
    """Raises unless ``config``'s decode context parallelism can be served.

    Every refusal is a capability this architecture does not build rather than
    a policy choice, so an export that asks for one fails at boot instead of
    assembling a graph that either attends the wrong keys or ignores the flag.

    A DSpark pairing is one of those: its drafter's block attention has no
    context-parallel arm to merge the group's partial attentions with, so the
    drafter would keep a whole cache on every rank -- more latent per rank
    than the split target holds -- and the pairing serves at tensor-parallel
    width only. A decode-context-parallel build serves the target alone.

    Args:
        config: The config, after its cache leaves and draft width are set.
        speculative: The pipeline's speculative config, or ``None``.
        prefill_context_parallel: Whether the pipeline asks prefill steps to
            split their query rows over each DCP group.

    Raises:
        ValueError: If the degree is not positive, if an interleave is asked
            for without a degree, if ``dcp_q_replicate`` is false with no
            group to replicate over, or if the head count does not split
            evenly over the replica's devices.
        NotImplementedError: If the checkpoint has no gated DSA layers, if
            DCP meets a speculative pairing, if it runs under expert or
            prefill context parallelism, or if it asks for a gathered query.

    The degree's divisibility and the interleave's are the cache leaf's own
    checks (``KVCacheParams``' post-init validates both against the leaf's
    devices and page size), so they are not repeated here.

    The head split is checked against ``config.devices``, the replica's
    tensor-parallel width: this architecture serves ``data_parallel_degree``
    1 only (:meth:`initialize` refuses more), so no data-parallel factor
    divides that count.
    """
    degree = config.decode_context_parallel_degree
    if degree < 1:
        raise ValueError(
            f"decode_context_parallel_degree must be positive (got {degree})."
        )
    interleave = config.decode_context_parallel_interleave
    if degree == 1:
        if interleave != 1:
            raise ValueError(
                f"decode_context_parallel_interleave={interleave} needs a"
                " decode_context_parallel_degree above 1: without a group"
                " there is no rank for position p to live on."
            )
        if not config.dcp_q_replicate:
            raise ValueError(
                "dcp_q_replicate=False needs a"
                " decode_context_parallel_degree above 1: with one rank per"
                " group every rank already runs every head, so asking it not"
                " to replicate the query asks for the gathered-query layout"
                " this architecture does not build."
            )
        return
    if interleave < 1:
        raise ValueError(
            "decode_context_parallel_interleave must be positive (got"
            f" {interleave})."
        )
    if config.dsa is None:
        raise NotImplementedError(
            "Kimi K3's dense MLA layers build no decode context parallelism:"
            " each attends the whole context, so every rank would need every"
            " position resident. Serve a gated-DSA checkpoint (Kimi K3.1)."
        )
    if speculative is not None and speculative.is_dspark():
        raise NotImplementedError(
            "Kimi K3.1 serves a DSpark pairing at tensor-parallel width: its"
            " drafter's block attention has no context-parallel arm, so a"
            f" decode-context-parallel build (degree={degree}) would keep a"
            " whole cache on every rank. Export the target alone, or without"
            " --decode-context-parallel-degree."
        )
    if speculative is not None and config.spec_num_draft_tokens:
        raise NotImplementedError(
            "Kimi K3.1 serves decode context parallelism for plain decode: a"
            f" {config.spec_num_draft_tokens}-draft-wide step of this"
            " pairing's drafter has no context-parallel arm to merge the"
            " group's partial attentions with, so the verify would attend a"
            " shard of its own cache. Export without the draft, or without"
            " --decode-context-parallel-degree."
        )
    if config.ep_size > 1:
        raise NotImplementedError(
            "Kimi K3.1's decode context parallelism splits the attention"
            " tensor-parallel axis, which needs an attention tensor-parallel"
            " mesh; at expert parallelism"
            f" (ep_size={config.ep_size}) every device holds the whole"
            " attention tower, so there is no axis to split."
        )
    if prefill_context_parallel:
        raise NotImplementedError(
            "Kimi K3.1 builds decode context parallelism for decode steps:"
            " its prefill arm already selects a top-k per row through the"
            " sparse decode op, and prefill context parallelism would split"
            " those rows over the group on top of it."
        )
    if not config.dcp_q_replicate:
        raise NotImplementedError(
            "Kimi K3.1's decode context parallelism builds a replicated"
            " query only (dcp_q_replicate=True): every rank computes all its"
            " DCP group's heads itself."
        )
    devices = len(config.devices)
    heads = config.model.num_attention_heads
    if heads * degree % devices:
        raise ValueError(
            f"Kimi K3.1 cannot run at decode_context_parallel_degree={degree}"
            f" over {devices} devices: its {heads} MLA heads at degree"
            f" {degree} do not split evenly over them, so a rank would own"
            " a fractional head count."
        )


def _check_indexer_cache_format(
    requested: str | None, dsa: KimiDSAConfig
) -> None:
    """Rejects a requested indexer K-cache format this indexer cannot take.

    ``--indexer-kv-cache-format`` picks the sparse indexer's K-cache storage on
    an architecture whose indexer can trade precision for capacity. This one
    cannot: the indexer scores against the FP8 quantization of its own keys, so
    the format is trained numerics rather than a storage choice, and it is
    resolved once for every architecture reusing this indexer
    (:attr:`KimiDSAConfig.indexer_cache_dtypes`). Asking for exactly that
    format is accepted, and asking for any other fails here, by name, instead
    of building a cache the checkpoint never saw. ``None`` -- the flag unset --
    leaves the checkpoint's own format in place, which is not the flag's
    documented "follow the main cache" default because this cache has no choice
    to make.

    Args:
        requested: ``kv_cache.indexer_kv_cache_format``, or ``None``.
        dsa: The checkpoint's parsed DSA block, which carries the dtypes.

    Raises:
        ValueError: If ``requested`` names a format other than the ones the
            indexer uses.
    """
    if requested is None:
        return
    values, _scales = dsa.indexer_cache_dtypes
    try:
        requested_dtype = cache_dtype_for_encoding(None, requested)
    except ValueError as err:
        raise ValueError(
            "Kimi K3.1: --indexer-kv-cache-format"
            f" {requested!r} is not a recognized cache format; this indexer's"
            f" K cache is {values!r}."
        ) from err
    if requested_dtype == values:
        return
    raise ValueError(
        "Kimi K3.1's indexer K cache stores"
        f" {values!r} keys with one scale per token, which is part of its"
        " trained numerics and not a storage choice;"
        f" --indexer-kv-cache-format {requested!r} is not honored. Leave the"
        f" flag unset, or name {values!r}."
    )


@dataclass(kw_only=True)
class KimiK3Config(
    LogitRowsConfig, ArchConfigWithKVCache, ExpertParallelDeploymentConfig
):
    """Registry configuration for Kimi K3's text tower. See the module docstring."""

    takes_batch_context_lengths: ClassVar[bool] = True
    weight_prefixes: ClassVar[Mapping[str, str]] = MappingProxyType(
        {GraphRole.VISION: "vision_encoder."}
    )

    SERVES_DSA: ClassVar[bool] = False
    """Whether this architecture serves a checkpoint with ``dsa_config``.

    ``False`` for Kimi K3: its full-attention layers read every causal key, so
    a K3.1 checkpoint handed to this architecture would run dense gated MLA
    over a sparse checkpoint and return fluent, wrong logits with no error.
    Kimi K3.1's :class:`KimiK31Config` flips it, and
    :meth:`_check_dsa_checkpoint` makes each architecture refuse the other's
    checkpoints.
    """

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "bfloat16",
        # The real checkpoint's routed experts ship packed this way; see
        # `weight_adapters.py` and `layers/moe_latent.py`.
        "float4_e2m1fnx2",
    }

    dtype: DType
    kv_params: KVCacheParamInterface
    devices: list[DeviceRef]
    max_seq_len: int
    model: KimiK3ModelConfig
    """The model-shape fields ``KimiK3Model`` consumes directly; see the
    module docstring for why these live here instead of being flattened."""

    max_batch_context_length: int
    """Cap on context tokens resident across a batch; sizes the MLA layers'
    one-shot prefill decompression buffer. Required rather than defaulted
    because Kimi K3's arch declares ``requires_max_batch_context_length``,
    which guarantees the registry resolves a value before this config is
    built. K3.1's base arch declares no such requirement -- its layers are
    all sparse -- so this is then whatever the runtime resolved (a DSpark
    pairing re-sizes it for its drafter)."""

    quantization_encoding: SupportedEncoding | None = None
    vision_config: KimiK3VisionConfig | None = None

    max_tokens_per_expert: int = 8192
    """Rows one forward can route to an expert, which sizes the routed
    experts' GEMM grid and the MegaFFN's workspace: set by :meth:`initialize`
    from :meth:`routed_expert_row_bound`, since an expert receives a token at
    most once."""

    mesh: DeviceMesh | None = None
    """Device mesh for sharding across multiple devices."""

    ep_config: EPConfig | None = None
    """Expert-parallel configuration, or ``None`` for replicated/TP experts.

    Set by :meth:`apply_runtime` once the deployment has started the
    exchange; see the module docstring.
    """

    ep_size: int = 1
    """``runtime.ep_size``: the expert-parallel degree, 1 for the TP split.

    Held separately from :attr:`ep_config` so the byte-accounting methods
    below can tell the two splits apart without one.
    """

    quant_config: QuantConfig | None = None
    """MXFP4 config when the checkpoint's routed experts arrive packed,
    set by :meth:`finalize`; ``None`` for a
    bf16 checkpoint. See the module docstring."""

    ssm_dtype: DType = DType.bfloat16
    """Dtype of the KDA convolution history; the convolution kernel requires
    its history and ragged input to agree."""

    recurrent_state_dtype: DType = DType.float32
    """Dtype of the persistent KDA recurrent state. FP32 storage preserves
    recurrence precision across decode steps and prefill chunks; promoting
    only the arithmetic still rounds a BF16 pool on each call."""

    taps: tuple[TapSpec, ...] = ()
    """The hidden-state taps the forward returns, one output each.

    Serving leaves this empty. A speculative pairing's builder asks for
    the layers its draft reads, whose :meth:`finalize` stamps here, and
    the forward then appends the tapped features to its outputs.
    """

    tap_mode: KimiK3TapMode = KimiK3TapMode.MIXTURE
    """Which feature each tap reads off the attention-residual stream; see
    :class:`~.model.KimiK3TapMode`.

    The two architectures default differently because only one of the two
    features has evidence behind it. K3.1's acceptance numbers were measured
    against a reference target that hands its drafter the running stream
    (``prefix_sum + pending MLP output``) and keeps the consumer-scored
    mixture behind a flag that ships off, and the running stream is what
    reproduces that target's per-position agreement. Kimi K3's drafter was
    never measured against a reference and may have been trained on the
    mixture, so it keeps ``MIXTURE``. :class:`KimiK31Config` overrides the
    default."""

    spec_num_draft_tokens: int = 0
    """The draft width a speculative pairing verifies, or zero without one.

    :meth:`initialize` stamps the DSpark width
    :func:`~.spec_mla.kimi_k3_spec_num_draft_tokens` resolves, and
    :meth:`apply_runtime` sizes the draft-aware MLA plan cap from it.
    """

    decode_context_parallel_degree: int = 1
    """Attention ranks that split each request's KV positions (1 = off).

    Under decode context parallelism the gated DSA layers' MLA latent cache
    and indexer K cache hold only each rank's positions
    (``kv_cache.context_parallel``, which :meth:`construct_kv_params` puts on
    both leaves), every rank attends all its replica's heads over its share,
    and the partial results merge by their log-sum-exp. Ranks own positions
    round-robin, one at a time or in blocks of
    :attr:`decode_context_parallel_interleave`.
    """

    decode_context_parallel_interleave: int = 1
    """Consecutive positions a DCP rank owns before the next rank's turn.

    Position ``p`` lives on rank ``(p // interleave) % dcp``. 1 stripes
    tokens, which balances every request across ranks. The KV page size (128)
    stripes whole pages, so disaggregated inference can move pages between
    ranks without restriping. It must divide the KV page size, or a logical
    page no longer lands in one physical page per rank, and it needs
    :attr:`decode_context_parallel_degree` > 1.
    """

    dcp_q_replicate: bool = True
    """Whether every DCP rank computes all its group's query heads itself.

    ``True`` is the only mode this architecture builds: each rank holds its
    group's rows of ``q_b_proj`` and ``kv_b_proj`` and attends every one of
    the group's heads, trading weight memory for the query all-gather vLLM's
    and SGLang's gathered-query layout would need. Named after vLLM's
    ``ParallelConfig.dcp_q_replicate``; :meth:`initialize` resolves it from
    the pipeline config, where ``None`` means ``True``
    (``deepseekV3_2_modulev3``'s ``resolve_dcp_q_replicate``).
    """

    deterministic: bool = True
    """Whether the gated DSA layers' indexer top-k is deterministic, from
    :attr:`~max.pipelines.MAXModelConfig.deterministic`."""

    def finalize(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: Mapping[str, Any],
        outputs: ModelOutputConfig,
    ) -> Self:
        """Returns the config completed with the checkpoint and the outputs.

        Routed experts that arrive packed take their MXFP4 quantization. The
        KDA layers declare ``A_log`` at the length the checkpoint stores it,
        which may pad the per-head coefficients with zeros. A speculative
        pairing's outputs carry the layers its draft taps, which serving
        leaves unset.
        """
        del huggingface_config
        model = self.model
        if model.kda_layer_indices:
            a_log = state_dict.get(
                f"layers.{model.kda_layer_indices[0]}.attention.a_log"
            )
            if a_log is not None:
                stored = int(a_log.shape[0])
                if stored < model.kda_num_heads:
                    raise ValueError(
                        f"Kimi K3: A_log stores {stored} coefficients, fewer"
                        f" than the {model.kda_num_heads} KDA heads."
                    )
                model = replace(model, kda_a_log_size=stored)
        quant_config = None
        if self.dtype == DType.uint8:
            quant_config = QuantConfig.mxfp4(
                mlp_quantized_layers=range(
                    self.model.first_k_dense_replace,
                    self.model.num_hidden_layers,
                )
            )
        return replace(
            self,
            model=model,
            quant_config=quant_config,
            logit_row_kind=outputs.logit_row_kind,
            taps=outputs.taps,
        )

    @classmethod
    def get_vision_cache_row_spec(
        cls, huggingface_config: PreTrainedConfig
    ) -> tuple[int, DType] | None:
        """Returns the BF16 text-width row supplied by the vision tower."""
        if not has_vision_tower(huggingface_config):
            return None
        return (
            cls._get_text_config(huggingface_config).hidden_size,
            DType.bfloat16,
        )

    @classmethod
    def estimate_vision_cache_entry_bytes(
        cls, huggingface_config: PreTrainedConfig
    ) -> int:
        """Bounds an image entry by the tower's spatial position limits."""
        row = cls.get_vision_cache_row_spec(huggingface_config)
        if row is None:
            return 0
        # The patch-area budget is applied before padding; it is not a hard
        # bound on the number of merged rows.
        max_patch_side = 512
        merged_rows = max_patch_side**2 // 4
        return merged_rows * row[0] * row[1].size_in_bytes

    def expert_parallel_config(self, runtime: ModuleRuntime) -> EPConfig:
        """Sizes the expert-parallel buffers for ``runtime``.

        Raises:
            NotImplementedError: If the routed experts are MXFP4, or a
                speculative pairing runs under expert parallelism: the
                DSpark draft pairs with the TP trunk, and the fused
                speculative graph takes no expert-parallel exchange
                buffers.
        """
        if self.spec_num_draft_tokens:
            raise NotImplementedError(
                "Kimi K3's speculative graph serves tensor parallelism; the"
                " DSpark draft pairs with the TP trunk, and the fused"
                " speculative graph takes no expert-parallel exchange"
                " buffers."
            )
        if self.quant_config is not None:
            raise NotImplementedError(
                "Kimi K3's expert parallelism doesn't support MXFP4 routed "
                "experts yet"
            )
        n_devices = len(runtime.mesh.devices)
        return EPConfig(
            dispatch_dtype=DType.bfloat16,
            combine_dtype=DType.bfloat16,
            hidden_size=self.model.routed_expert_hidden_size,
            top_k=self.model.num_experts_per_token,
            n_experts=self.model.num_experts,
            max_tokens_per_rank=calculate_ep_max_tokens_per_rank(
                max_batch_input_tokens=runtime.max_batch_input_tokens,
                ep_size=runtime.ep_size,
                data_parallel_degree=1,
                use_allreduce=runtime.ep_use_allreduce,
            ),
            n_gpus_per_node=n_devices,
            n_nodes=runtime.ep_size // n_devices,
            use_allreduce=runtime.ep_use_allreduce,
        )

    def apply_runtime(self, runtime: ModuleRuntime) -> Self:
        """Returns the config placed on the deployment's devices.

        The mesh has an ``ep`` axis under expert parallelism and a ``tp``
        axis otherwise. A speculative pairing also sizes the MLA plan cap
        for the verify windows it runs (:func:`_spec_mla_buffer_size`),
        where the batch token budget a served tower takes would truncate
        them.

        Raises:
            ValueError: If a pairing is on but the deployment resolved no
                batch size, which the draft-aware cap is sized over.
        """
        devices = runtime.mesh.devices
        max_batch_context_length = (
            runtime.max_batch_total_tokens or self.max_batch_context_length
        )
        if self.spec_num_draft_tokens:
            if runtime.max_batch_size is None:
                raise ValueError(
                    "Kimi K3: a speculative build sizes the MLA plan cap"
                    " for a worst case over every batch slot, but"
                    " max_batch_size is unresolved; pass --max-batch-size"
                    " or let memory planning infer one."
                )
            max_batch_context_length = kimi_k3_mla_buffer_size(
                max_batch_context_length=max_batch_context_length,
                max_seq_len=self.max_seq_len,
                page_size=self.attn_kv_params.page_size,
                num_draft_tokens=self.spec_num_draft_tokens,
                max_batch_size=runtime.max_batch_size,
                num_q_heads_per_device=(
                    self.model.num_attention_heads // max(1, len(devices))
                ),
                cache_dtype=self.attn_kv_params.dtype,
                device_api=accelerator_api(),
            )
        return replace(
            self,
            mesh=DeviceMesh(
                tuple(devices),
                (len(devices),),
                (EP if self.ep_size > 1 else TP,),
            ),
            ep_config=runtime.ep,
            max_batch_context_length=max_batch_context_length,
        )

    def get_kv_params(self) -> KVCacheParamInterface:
        """The KV cache parameters the config declares."""
        return self.kv_params

    def get_max_seq_len(self) -> int:
        """The maximum sequence length the config allows."""
        return self.max_seq_len

    @property
    def attn_kv_params(self) -> KVCacheParams:
        """The MLA layers' cache, out of the ``{attn, state}`` tree.

        :attr:`kv_params` is the whole tree, which also carries the KDA
        state; nothing outside this module should reach into it directly.
        """
        return attn_cache(self.kv_params)

    @property
    def mla_latent_cache(self) -> bool:
        """Whether the MLA layers cache the compressed latent.

        Read off the KV params rather than re-derived, so the layer and the
        cache cannot disagree about which one is allocated.
        """
        return isinstance(self.attn_kv_params, MLAKVCacheParams)

    @property
    def dsa(self) -> KimiDSAConfig | None:
        """Kimi K3.1's gated sparse attention, or ``None`` for dense K3.

        Read off :attr:`model`, which parses it from ``text_config``; a
        property rather than a second field so the layer and the weight map
        cannot see two different values. Every DSA decision in this package
        gates on this being not-``None``, never on the model's name.
        """
        return self.model.dsa

    @property
    def tensor_parallel_degree(self) -> int:
        """Devices the tower is split across."""
        return len(self.devices)

    @property
    def expert_parallel(self) -> bool:
        """Whether the routed expert SET is split rather than its FFN width."""
        return self.ep_size > 1

    @staticmethod
    def _get_text_config(
        huggingface_config: PreTrainedConfig,
    ) -> PreTrainedConfig:
        """Extracts the text sub-config, or returns it unchanged if already bare.

        Kimi K3's top-level ``config.json`` carries only the multimodal
        wrapper and has no ``vocab_size`` of its own, so a caller that skips
        the nesting silently gets a defaulted text model. Returning the input
        unchanged when ``text_config`` is absent lets every method here accept
        either the top-level config or an already-extracted text config (the
        shape a VLM wrapper's :class:`ArchVLConfigWithTextSubconfig` passes).
        """
        return getattr(huggingface_config, "text_config", huggingface_config)

    @classmethod
    def calculate_max_seq_len(
        cls,
        huggingface_config: PreTrainedConfig,
        model_config: MAXModelConfig,
    ) -> int:
        """The text config's ``max_position_embeddings``."""
        text_config = cls._get_text_config(huggingface_config)
        return upper_bounded_default(
            upper_bound=text_config.max_position_embeddings,
            default=model_config.max_length,
        )

    @staticmethod
    def get_num_layers(huggingface_config: PreTrainedConfig) -> int:
        """The text config's hidden layer count."""
        return KimiK3Config._get_text_config(
            huggingface_config
        ).num_hidden_layers

    @classmethod
    def declared_state_dtypes(
        cls, pipeline_config: PipelineConfig, kv_cache_config: KVCacheConfig
    ) -> tuple[DType, DType]:
        """Returns ``(conv, recurrent)`` storage dtypes of the KDA state.

        Computed here rather than read off an instance, since the state
        leaves are declared before one exists. FP32 unless
        ``--state-pool-dtype`` overrides it: promoting only the arithmetic
        still rounds a BF16 pool every call.

        Raises:
            ValueError: If ``--state-pool-dtype`` names a dtype the pools
                cannot hold.
        """
        encoding = _select_quantization_encoding(
            pipeline_config.model, cls.DEFAULT_ENCODING
        )
        conv = DType.float32 if encoding == "float32" else DType.bfloat16
        pool_dtype_name = kv_cache_config.state_pool_dtype
        pool_dtypes = {"bfloat16": DType.bfloat16, "float32": DType.float32}
        if pool_dtype_name is not None and pool_dtype_name not in pool_dtypes:
            raise ValueError(
                "Kimi K3 state_pool_dtype must be 'bfloat16' or 'float32',"
                f" got {pool_dtype_name!r}"
            )
        recurrent = (
            DType.float32
            if pool_dtype_name is None
            else pool_dtypes[pool_dtype_name]
        )
        return conv, recurrent

    # `flareMLA_decoding` asserts `depth == 576` (`mla.mojo:793`) and the
    # fused MLA graph ops are bf16/fp8; neither is a tuning knob. Real K3 is
    # 512 + 64, matching exactly.
    _MLA_KERNEL_LATENT_DIM = 576

    @staticmethod
    def _mla_latent_dim(text_config: PreTrainedConfig) -> int:
        return text_config.kv_lora_rank + text_config.qk_rope_head_dim

    @staticmethod
    def supports_mla_latent_cache(
        text_config: PreTrainedConfig, cache_dtype: DType, num_devices: int
    ) -> bool:
        """Whether the fused MLA kernels can serve this shape at this TP degree.

        False sends the model down the decompressed cache, which costs 64x
        the KV bytes and is only viable at bring-up context lengths. Every
        clause is a kernel constraint rather than a policy choice:

        * bf16 or fp8 KV, and a :attr:`_MLA_KERNEL_LATENT_DIM`-wide latent;
        * a per-device Q-head count the SM100 MLA decode kernel is correct
          at. Above 64 and not a multiple of 64 leaves a partial tail head
          group, which returns wrong values silently, so the kernel rejects
          it at compile time. K3 is 96 heads, so TP1 lands exactly there and
          only TP2 and above (48/24/12) can take the latent path.
        """
        heads = text_config.num_attention_heads
        if heads % num_devices:
            return False
        per_device = heads // num_devices
        return (
            cache_dtype in (DType.bfloat16, DType.float8_e4m3fn)
            and KimiK3Config._mla_latent_dim(text_config)
            == KimiK3Config._MLA_KERNEL_LATENT_DIM
            and (per_device <= 64 or per_device % 64 == 0)
        )

    @staticmethod
    def _attn_kv_params(
        text_config: PreTrainedConfig,
        model: KimiK3ModelConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
        *,
        allow_kv_head_replication: bool = False,
    ) -> KVCacheParams:
        """Builds KV params covering the MLA layers only.

        Latent when the fused MLA kernels can run this checkpoint: one
        compressed vector per token, ``kv_lora_rank + qk_rope_head_dim`` wide
        with a single KV head, rather than decompressed per-head K and V. At
        K3's widths that is 576 bytes/token/layer against ``2 x 96 x 192``,
        64x fewer. KDA layers hold constant-size conv and recurrent state
        instead, which :meth:`construct_kv_params` declares beside this leaf.
        """
        if pipeline_config.model.data_parallel_degree > 1:
            raise ValueError("Data parallelism is not supported for Kimi K3")
        num_full_attn = len(model.full_attn_layer_indices)
        speculative = pipeline_config.speculative
        speculative_method = (
            speculative.speculative_method if speculative else None
        )
        # The block manager sizes a request's pages from this leaf's draft
        # width (``_compute_seq_len``), so a verify's window must be charged
        # to it here rather than left to the pairing's stamp -- which the
        # cache manager never sees. See `spec_mla.py`'s module docstring.
        num_draft_tokens = kimi_k3_spec_num_draft_tokens(pipeline_config)
        context_parallel = _decode_context_parallel(
            pipeline_config.model.decode_context_parallel_degree,
            pipeline_config.model.decode_context_parallel_interleave,
        )
        if KimiK3Config.supports_mla_latent_cache(
            text_config, cache_dtype, len(devices)
        ):
            return replace(
                kv_cache_config.to_params(
                    dtype=cache_dtype,
                    n_kv_heads=1,
                    head_dim=KimiK3Config._mla_latent_dim(text_config),
                    num_layers=num_full_attn,
                    devices=devices,
                    data_parallel_degree=1,
                    is_mla=True,
                    num_q_heads=text_config.num_attention_heads,
                    speculative_method=speculative_method,
                    num_draft_tokens=num_draft_tokens,
                ),
                context_parallel=context_parallel,
            )
        if context_parallel is not None:
            raise NotImplementedError(
                "Kimi K3.1's decode context parallelism attends the latent"
                " cache only: the gated DSA layers gather sparse latent rows,"
                " which a decompressed per-head cache does not hold (the"
                " latent cache is unavailable at"
                f" {len(devices)} devices for {cache_dtype})."
            )
        return kv_cache_config.to_params(
            dtype=cache_dtype,
            allow_kv_head_replication=allow_kv_head_replication,
            n_kv_heads=text_config.num_attention_heads,
            head_dim=text_config.qk_nope_head_dim
            + text_config.qk_rope_head_dim,
            num_layers=num_full_attn,
            devices=devices,
            data_parallel_degree=1,
            speculative_method=speculative_method,
            num_draft_tokens=num_draft_tokens,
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
    ) -> KVCacheParamInterface:
        """Builds the cache tree: the MLA layers' leaf beside the KDA state.

        The ``attn`` child is :meth:`_attn_kv_params`; the ``state`` child is
        the KDA conv window and recurrent state. A model with no KDA layers
        gets the attention leaf alone.
        """
        text_config = KimiK3Config._get_text_config(huggingface_config)
        model = KimiK3ModelConfig.from_huggingface_config(
            {"text_config": text_config.to_dict()}
        )
        attn = KimiK3Config._attn_kv_params(
            text_config,
            model,
            pipeline_config,
            devices,
            kv_cache_config,
            cache_dtype,
            allow_kv_head_replication=allow_kv_head_replication,
        )
        # Kimi K3.1: the gated-DSA layers read the rows a lightning indexer
        # selects rather than every causal key, so the MLA leaf has to carry
        # the sparse dispatch (its selection width sizes the split the kernel
        # partitions over) and the indexer gets a K leaf of its own.
        dsa = KimiDSAConfig.from_dsa_config(
            getattr(text_config, "dsa_config", None),
            text_config=text_config,
            num_hidden_layers=model.num_hidden_layers,
            # The checkpoint states these 1-indexed; the model config keeps
            # them 0-indexed for the layer loop.
            full_attn_layers=[i + 1 for i in model.full_attn_layer_indices],
        )
        indexer = None
        if dsa is not None:
            _check_indexer_cache_format(
                kv_cache_config.indexer_kv_cache_format, dsa
            )
        # Only an MLA leaf can carry the sparse key, and a checkpoint whose
        # cache tree is not MLA builds no DSA layer either; the DSA layer's own
        # constructor names that pairing when it is asked to.
        if dsa is not None and isinstance(attn, MLAKVCacheParams):
            attn = sparse_mla_cache(attn, index_topk=dsa.index_topk)
            indexer = indexer_cache_params(
                attn,
                num_layers=dsa.num_dsa_layers,
                index_head_dim=dsa.index_head_dim,
                dtypes=dsa.indexer_cache_dtypes,
            )
        if not model.kda_layer_indices:
            # A leaf of zero bytes would be a page the pool cannot tile.
            if indexer is None:
                return attn
            return MultiKVCacheParams.from_params(
                {ATTN_CACHE_KEY: attn, INDEXER_CACHE_KEY: indexer}
            )
        conv_dtype, recurrent_dtype = KimiK3Config.declared_state_dtypes(
            pipeline_config, kv_cache_config
        )
        # Whether every prompt path writes the KDA checkpoints in the
        # forward, so the engine needs no page-boundary cut for them.
        in_forward = kda_in_forward_checkpoints(
            head_dim=model.kda_head_dim,
            gate_lower_bound=model.kda_gate_lower_bound,
            recurrent_dtype=recurrent_dtype,
            page_size=attn.page_size,
            staged=pipeline_config.model.pipeline_stage is not None,
            speculative=pipeline_config.speculative is not None,
        )
        state = RecurrentStateParams(
            regions=kda_state_regions(
                num_kda_layers=len(model.kda_layer_indices),
                conv_dim=3 * model.kda_num_heads * model.kda_head_dim,
                conv_kernel_size=model.kda_conv_kernel_size,
                num_heads=model.kda_num_heads,
                head_dim=model.kda_head_dim,
                conv_dtype=conv_dtype,
                recurrent_dtype=recurrent_dtype,
                num_devices=len(devices),
                ring_len=kimi_k3_verify_ring_len(pipeline_config),
                in_forward_checkpoints=in_forward,
            ),
            devices=attn.devices,
            data_parallel_degree=attn.data_parallel_degree,
            checkpoint_slots=KDA_CHECKPOINT_SLOTS if in_forward else 0,
        )
        leaves: dict[str, CacheLeafParamInterface] = {
            ATTN_CACHE_KEY: attn,
            STATE_CACHE_KEY: state,
        }
        if indexer is not None:
            leaves[INDEXER_CACHE_KEY] = indexer
        return MultiKVCacheParams.from_params(leaves)

    def per_request_state_bytes(self) -> int:
        """GPU bytes one request occupies in the KDA state leaves, per device.

        These are pages of the KV pool, not a separate reservation. The
        pools follow the head split, so this is what ONE device pays.
        """
        if not self.model.kda_layer_indices:
            return 0
        tp = self.tensor_parallel_degree
        conv_dim = 3 * self.model.kda_num_heads * self.model.kda_head_dim
        conv = (
            (conv_dim // tp)
            * (self.model.kda_conv_kernel_size - 1)
            * self.ssm_dtype.size_in_bytes
        )
        rec = (
            (self.model.kda_num_heads // tp)
            * self.model.kda_head_dim
            * self.model.kda_head_dim
            * self.recurrent_state_dtype.size_in_bytes
        )
        return len(self.model.kda_layer_indices) * (conv + rec)

    def routed_expert_row_bound(self, pipeline_config: PipelineConfig) -> int:
        """Returns an upper bound on the tokens one forward can carry.

        Which scheduler budget supplies it depends on the regime: chunked
        prefill makes ``max_batch_input_tokens`` hard; without it,
        ``max_batch_total_tokens`` (or else ``max_seq_len * max_batch_size``)
        bounds it instead. Speculative decoding adds to whichever applies,
        though this resolves to zero overhead with no speculative config.

        Raises:
            ValueError: When no budget bounds a context-encoding batch.
        """
        runtime = pipeline_config.runtime
        floor = runtime.max_batch_input_tokens
        if runtime.enable_chunked_prefill:
            charged = floor
        elif runtime.max_batch_total_tokens is not None:
            charged = max(floor, runtime.max_batch_total_tokens)
        elif runtime.max_batch_size is not None:
            charged = max(floor, self.max_seq_len * runtime.max_batch_size)
        else:
            raise ValueError(
                "Kimi K3: chunked prefill is disabled and neither"
                " max-batch-total-tokens nor max-batch-size is set, so"
                " nothing bounds a context-encoding batch and the routed"
                " experts' matmul cannot size its M grid. Re-enable chunked"
                " prefill, or set --max-batch-total-tokens."
            )
        speculative = pipeline_config.speculative
        num_speculative_tokens = (
            (speculative.num_speculative_tokens or 0)
            if speculative is not None
            else 0
        )
        max_requests = runtime.max_batch_size or floor
        # A mixed verify step carries a full prefill chunk alongside decode
        # rows of width (num_speculative_tokens + 1) each (base + drafts).
        spec_overhead = (
            (num_speculative_tokens + 1) * max_requests
            if num_speculative_tokens > 0
            else 0
        )
        return charged + spec_overhead

    def validate_tensor_parallel_split(self) -> None:
        """Raises unless every split axis divides by the device count.

        Checked once at config time rather than at the first shard, because
        a ``Weight.shard`` on an indivisible axis silently distributes the
        remainder instead of failing.
        """
        tp = self.tensor_parallel_degree
        if tp == 1:
            return
        model = self.model
        for name, value in (
            ("num_attention_heads", model.num_attention_heads),
            ("kda_num_heads", model.kda_num_heads),
            ("intermediate_size", model.intermediate_size),
            ("moe_intermediate_size", model.moe_intermediate_size),
            (
                "moe_intermediate_size * num_shared_experts",
                model.moe_intermediate_size * model.num_shared_experts,
            ),
            ("routed_expert_hidden_size", model.routed_expert_hidden_size),
            ("vocab_size", model.vocab_size),
        ):
            if value % tp:
                raise ValueError(
                    f"Kimi K3 cannot run at tensor-parallel degree {tp}:"
                    f" {name}={value} does not divide by it."
                )

    @override
    @classmethod
    def initialize(
        cls,
        pipeline_config: PipelineConfig,
        model_config: MAXModelConfig | None = None,
        *,
        max_seq_len: int,
    ) -> Self:
        """Initializes a KimiK3Config instance from pipeline configuration."""
        model_config = model_config or pipeline_config.model
        huggingface_config = model_config.huggingface_config
        if huggingface_config is None:
            raise ValueError(
                "HuggingFace config is required for"
                f" '{model_config.model_path}', but config could not be"
                " loaded. Please ensure the model repository contains a"
                " valid config.json file."
            )
        if model_config.data_parallel_degree > 1:
            raise ValueError("Data parallelism is not supported for Kimi K3")

        text_config = cls._get_text_config(huggingface_config)
        model = KimiK3ModelConfig.from_huggingface_config(
            {"text_config": text_config.to_dict()}
        )

        quantization_encoding = _select_quantization_encoding(
            model_config, cls.DEFAULT_ENCODING
        )
        dtype = supported_encoding_dtype(quantization_encoding)
        cache_dtype = cache_dtype_for_encoding(
            quantization_encoding, model_config.kv_cache.kv_cache_format
        )
        device_refs = [
            DeviceRef(spec.device_type, spec.id)
            for spec in model_config.device_specs
        ]

        kv_params = cls.construct_kv_params(
            huggingface_config=huggingface_config,
            pipeline_config=pipeline_config,
            devices=device_refs,
            kv_cache_config=model_config.kv_cache,
            cache_dtype=cache_dtype,
        )
        conv_state_dtype, recurrent_state_dtype = cls.declared_state_dtypes(
            pipeline_config, model_config.kv_cache
        )
        speculative = pipeline_config.speculative
        vision_config = (
            None
            if speculative is not None and speculative.is_dspark()
            else KimiK3VisionConfig.initialize_from_config(
                pipeline_config, huggingface_config
            )
        )
        if (
            vision_config is not None
            and vision_config.text_hidden_size != model.hidden_size
        ):
            raise ValueError(
                "Kimi K3 vision_config.text_hidden_size"
                f" ({vision_config.text_hidden_size}) must equal the text"
                f" tower's hidden_size ({model.hidden_size}): image rows"
                " replace token embeddings."
            )

        config_instance = cls(
            dtype=dtype,
            kv_params=kv_params,
            devices=device_refs,
            max_seq_len=max_seq_len,
            model=model,
            max_batch_context_length=(
                pipeline_config.runtime.max_batch_total_tokens
                or model_config.max_length
                or max_seq_len
            ),
            quantization_encoding=quantization_encoding,
            ssm_dtype=conv_state_dtype,
            recurrent_state_dtype=recurrent_state_dtype,
            ep_size=pipeline_config.runtime.ep_size,
            spec_num_draft_tokens=(
                kimi_k3_spec_num_draft_tokens(pipeline_config)
            ),
            decode_context_parallel_degree=(
                model_config.decode_context_parallel_degree
            ),
            decode_context_parallel_interleave=(
                model_config.decode_context_parallel_interleave
            ),
            dcp_q_replicate=resolve_dcp_q_replicate(
                model_config.dcp_q_replicate
            ),
            deterministic=model_config.deterministic,
            vision_config=vision_config,
        )
        config_instance = replace(
            config_instance,
            max_tokens_per_expert=config_instance.routed_expert_row_bound(
                pipeline_config
            ),
        )
        config_instance.validate_tensor_parallel_split()
        cls._check_dsa_checkpoint(config_instance.dsa)
        _check_decode_context_parallel(
            config_instance,
            pipeline_config.speculative,
            prefill_context_parallel=bool(
                model_config.prefill_context_parallel
            ),
        )
        return config_instance

    @classmethod
    def _check_dsa_checkpoint(cls, dsa: KimiDSAConfig | None) -> None:
        """Raises unless the checkpoint's DSA matches this architecture.

        Args:
            dsa: The checkpoint's parsed ``dsa_config``, or ``None``.

        Raises:
            ValueError: If the checkpoint declares ``dsa_config`` and this
                architecture does not serve DSA, or the reverse.
        """
        if dsa is not None and not cls.SERVES_DSA:
            raise ValueError(
                "Kimi K3: this checkpoint declares text_config.dsa_config ("
                f"{dsa.num_dsa_layers} gated-DSA layers), which Kimi K3's"
                " dense full-attention layers would silently ignore. Serve it"
                " as KimiK31ForConditionalGeneration_ModuleV3."
            )
        if dsa is None and cls.SERVES_DSA:
            raise ValueError(
                "Kimi K3.1: this checkpoint declares no text_config.dsa_config,"
                " so its full-attention layers are dense MLA, not gated DSA."
                " Serve it as KimiK3ForConditionalGeneration_ModuleV3."
            )


@dataclass(kw_only=True)
class KimiK31Config(KimiK3Config):
    """Kimi K3.1's registry config: Kimi K3's, over a gated-DSA checkpoint.

    K3.1 is K3 post-trained with the 24 full-attention layers replaced by
    gated DSA ones; the decoder, the cache tree's dense half, the KDA state and
    the MoE are the same code. :attr:`SERVES_DSA` makes :meth:`initialize`
    require the ``text_config.dsa_config`` block that :attr:`dsa` parses and
    refuse a checkpoint that has none, and the DSpark pairing's draft tap
    defaults to the running stream here rather than to K3's mixture, because
    only K3.1's tap has been measured against its reference target (see
    :attr:`KimiK3Config.tap_mode`).
    """

    SERVES_DSA = True

    tap_mode: KimiK3TapMode = KimiK3TapMode.PREFIX
    """The running stream by default, not K3's mixture; see
    :attr:`KimiK3Config.tap_mode` for why the two architectures differ."""
