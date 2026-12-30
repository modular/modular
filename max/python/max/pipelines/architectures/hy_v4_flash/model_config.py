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
"""Configuration for Hy4-flash (``HYV4FlashForConditionalGeneration``), text only."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import ClassVar

import numpy as np
from max.dtype import DType
from max.graph import DeviceRef
from max.graph.weights import WeightData, load_weights
from max.nn.kv_cache import (
    KVCacheParamInterface,
    KVCacheQuantizationConfig,
    MultiKVCacheParams,
)
from max.nn.outputs import LogitRows, TapSpec
from max.pipelines.kv_cache import cache_dtype_for_encoding
from max.pipelines.lib import KVCacheConfig, MAXModelConfig, PipelineConfig
from max.pipelines.lib.config.model_config import select_quantization_encoding
from max.pipelines.lib.interfaces.arch_config import (
    ArchConfigWithKVCache,
    LogitRowsConfig,
    ModelOutputConfig,
)
from max.pipelines.lib.output_tail import TapRecorder
from max.pipelines.lib.registration_runtime import (
    ConstantInputs,
    DeploymentConfig,
    ModuleRuntime,
)
from max.pipelines.lib.utils import upper_bounded_default
from max.pipelines.modeling.config_enums import (
    SupportedEncoding,
    supported_encoding_dtype,
)
from transformers import PreTrainedConfig
from typing_extensions import Self, override

from .engram_init import build_engram_static_inputs
from .quant import FP8_BLOCK, HYV4FlashQuantScheme, parse_quant_scheme

DSA = "deepseek_sparse_attention"
"""The layer type of the layers that run the compressed indexer."""

SWA = "sliding_attention"
"""The layer type of the sliding-window layers."""

_LOOKUP_SUFFIX = ".engram_layer.lookup_table"


def _text_config(huggingface_config: PreTrainedConfig) -> PreTrainedConfig:
    return huggingface_config.text_config


@dataclass(kw_only=True)
class HYV4FlashConfig(LogitRowsConfig, ArchConfigWithKVCache, DeploymentConfig):
    """Configuration for Hy4-flash, the text model on ModuleV3."""

    takes_batch_context_lengths: ClassVar[bool] = True
    expert_parallel_communication: ClassVar[bool] = False

    DEFAULT_ENCODING: ClassVar[SupportedEncoding] = "bfloat16"
    SUPPORTED_ENCODINGS: ClassVar[set[SupportedEncoding]] = {
        "bfloat16",
        "float8_e4m3fn",
    }

    dtype: DType
    kv_params: KVCacheParamInterface
    devices: list[DeviceRef]
    quantization_encoding: SupportedEncoding | None = None
    quant: HYV4FlashQuantScheme | None = None
    """What the FP8 checkpoint quantizes, or ``None`` for bfloat16."""
    max_seq_len: int
    pipeline_config: PipelineConfig | None = field(default=None, repr=False)
    engram_lookup_table: np.ndarray | None = field(
        default=None, repr=False, compare=False
    )
    static_constants: ConstantInputs | None = field(
        default=None, repr=False, compare=False
    )
    taps: tuple[TapSpec, ...] = ()
    selection_layers: tuple[int, ...] = ()
    """The DSA layers whose selection the text model also returns, for a
    speculative draft that reads them."""
    deterministic: bool = True
    """Whether the indexers' top-k is deterministic, from
    :attr:`~max.pipelines.MAXModelConfig.deterministic`. The sparse attention
    reduces over a row's columns in order, so with ``False`` its result can
    vary from one launch to the next."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    routed_expert_hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    swa_num_attention_heads: int
    n_shared_experts: int
    n_routed_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    n_group: int
    topk_group: int
    norm_topk_prob: bool
    swiglu_limit: float
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    index_kpool: int
    layer_types: tuple[str, ...]
    mlp_layer_types: tuple[str, ...]
    hc_mult: int
    hc_magnitude: float
    hc_eps: float
    rms_norm_eps: float
    rope_theta_dsa: float
    rope_theta_swa: float
    sliding_window: int
    engram_layer_ids: tuple[int, ...]
    """One-based, as the checkpoint states them."""
    engram_head_vocab_sizes: Mapping[int, tuple[int, ...]]
    """Each Engram layer's hash-head moduli, the 2-gram heads then the 3-gram
    heads, keyed by its one-based id."""
    engram_max_ngram_size: int
    engram_n_head_per_ngram: int
    engram_n_embed_per_ngram: int
    engram_pad_id: int
    engram_seed: int

    @property
    def qk_head_dim(self) -> int:
        """The query and key width per head."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def cache_head_dim(self) -> int:
        """The width of a cached latent row."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def dsa_layers(self) -> list[int]:
        """The layers that run the compressed indexer."""
        return [i for i, t in enumerate(self.layer_types) if t == DSA]

    @property
    def engram_layers(self) -> list[int]:
        """The zero-based layers that carry an Engram block."""
        return sorted(i - 1 for i in self.engram_layer_ids)

    def num_heads(self, layer_idx: int) -> int:
        """Returns the query heads of layer ``layer_idx``."""
        if self.layer_types[layer_idx] == DSA:
            return self.num_attention_heads
        return self.swa_num_attention_heads

    def kv_slot(self, layer_idx: int) -> int:
        """Returns the layer's slot in its latent leaf, ``dsa`` or ``swa``."""
        kind = self.layer_types[layer_idx]
        return sum(t == kind for t in self.layer_types[:layer_idx])

    def index_slot(self, layer_idx: int) -> int:
        """Returns a DSA layer's slot in the indexer's key leaf."""
        return self.dsa_layers.index(layer_idx)

    @property
    def engram_head_dim(self) -> int:
        """The width of one hash head's embedding."""
        return self.engram_n_embed_per_ngram // self.engram_n_head_per_ngram

    @property
    def engram_num_heads(self) -> int:
        """The hash heads of one Engram layer, over every n-gram order."""
        return (self.engram_max_ngram_size - 1) * self.engram_n_head_per_ngram

    def engram_table_rows(self, layer_idx: int) -> int:
        """Returns the rows of an Engram layer's flat embedding table."""
        return sum(self.engram_head_vocab_sizes[layer_idx + 1])

    def get_kv_params(self) -> KVCacheParamInterface:
        """The KV cache parameters the config declares."""
        return self.kv_params

    def get_max_seq_len(self) -> int:
        """The maximum sequence length the config allows."""
        return self.max_seq_len

    @classmethod
    def calculate_max_seq_len(
        cls,
        huggingface_config: PreTrainedConfig,
        model_config: MAXModelConfig,
    ) -> int:
        """The checkpoint's context length, bounded by the config's."""
        return upper_bounded_default(
            upper_bound=_text_config(
                huggingface_config
            ).max_position_embeddings,
            default=model_config.max_length,
        )

    def apply_runtime(self, runtime: ModuleRuntime) -> Self:
        """Checks that a tensor-parallel deployment splits evenly.

        Several devices split attention by head and every MLP, routed experts
        included, by width.
        """
        n = runtime.mesh.num_devices
        if n == 1:
            return self
        if runtime.data_parallel_degree != 1 or runtime.ep_size != 1:
            raise ValueError(
                "Hy4-flash on several devices runs tensor parallelism only:"
                " data_parallel_degree and ep_size must be 1, got"
                f" {runtime.data_parallel_degree} and {runtime.ep_size}"
            )
        dsa_heads = self.num_attention_heads
        if dsa_heads % (8 * n) or self.swa_num_attention_heads % (8 * n):
            raise ValueError(
                "Hy4-flash runs on 1, 2 or 4 devices:"
                f" {dsa_heads} DSA heads over {n} devices leave"
                f" {dsa_heads / n:g} per device, and the SM100 sparse MLA"
                " kernels need a multiple of 8"
            )
        for name, width in (
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("intermediate_size", self.intermediate_size),
            ("vocab_size", self.vocab_size),
        ):
            if width % n:
                raise ValueError(
                    f"{name} ({width}) must be divisible by the {n} devices"
                )
        # An FP8 weight's scales split with it only on whole blocks. Each
        # device takes a multiple of 8 heads, which is whole blocks, so only
        # the expert width can miss.
        share = self.moe_intermediate_size // n
        if self.quant is not None and share % FP8_BLOCK:
            raise ValueError(
                f"Hy4-flash FP8 splits each expert into {share} rows a device"
                f" over {n} devices, which is not whole {FP8_BLOCK}-row scale"
                " blocks"
            )
        return self

    def finalize(
        self,
        huggingface_config: PreTrainedConfig,
        state_dict: Mapping[str, WeightData],
        outputs: ModelOutputConfig,
    ) -> Self:
        """Reads the Engram lookup table, which the hash derives from.

        The weight rules drop the table, since the graph does not read it, so
        it comes from the checkpoint files. A speculative draft that reads
        selected layers reads their DSA selections.

        Raises:
            ValueError: If an FP8 scale is not the config's scale dtype, a
                selected layer is not a DSA layer, or a request without taps
                asks for verify rows, which only the speculative verify
                serves.
        """
        del huggingface_config
        if outputs.logit_row_kind is LogitRows.VERIFY and not outputs.taps:
            raise ValueError(
                "Hy4-Flash returns a variable number of logits only from its"
                " speculative verify pass"
            )
        if self.quant is not None:
            # The graph declares each scale in this dtype and a load reads the
            # checkpoint's bytes as they are, so a different one would be
            # misread rather than converted.
            wrong = sorted(
                name
                for name, weight in state_dict.items()
                if name.endswith("scale_inv")
                and weight.dtype != self.quant.scale_dtype
            )
            if wrong:
                raise ValueError(
                    f"{len(wrong)} FP8 scales are not"
                    f" {self.quant.scale_dtype}, such as {wrong[0]}"
                )
        selection_layers: tuple[int, ...] = ()
        if outputs.taps:
            selection_layers = TapRecorder(outputs.taps).layers
            if any(self.layer_types[i] != DSA for i in selection_layers):
                raise ValueError(
                    "Hy4-flash returns the selections of DSA layers only,"
                    f" got layers {selection_layers}"
                )
        tables = self._read_lookup_tables()
        for i, table in zip(self.engram_layers[1:], tables[1:], strict=True):
            if not np.array_equal(table, tables[0]):
                raise ValueError(
                    f"layer {i}'s Engram lookup_table differs from layer"
                    f" {self.engram_layers[0]}'s; the hash assumes one map"
                )
        return replace(
            self,
            engram_lookup_table=tables[0],
            static_constants=build_engram_static_inputs(
                self.engram_layers,
                [self.engram_table_rows(i) for i in self.engram_layers],
                self.engram_head_dim,
                self.devices,
                state_dict,
            ),
            logit_row_kind=outputs.logit_row_kind,
            taps=outputs.taps,
            selection_layers=selection_layers,
        )

    def _read_lookup_tables(self) -> list[np.ndarray]:
        """Reads each Engram layer's lookup table from the checkpoint files."""
        assert self.pipeline_config is not None
        weights = load_weights(
            self.pipeline_config.model.resolved_weight_paths()
        )
        wanted = {
            f"model.layers.{i}{_LOOKUP_SUFFIX}": i for i in self.engram_layers
        }
        found = {
            wanted[name]: _read_lookup_table(weight.data())
            for name, weight in weights.items()
            if name in wanted
        }
        missing = sorted(set(wanted.values()) - set(found))
        if missing:
            raise ValueError(f"no Engram lookup_table for layers {missing}")
        return [found[i] for i in self.engram_layers]

    @staticmethod
    def construct_kv_params(
        huggingface_config: PreTrainedConfig,
        pipeline_config: PipelineConfig,
        devices: list[DeviceRef],
        kv_cache_config: KVCacheConfig,
        cache_dtype: DType,
    ) -> MultiKVCacheParams:
        """Builds the latent and indexer cache params for the devices.

        The ``dsa_latent`` leaf holds the latent of every indexed layer and the
        ``swa_latent`` leaf that of every sliding-window layer, which only the last
        ``sliding_window`` positions of a request keep. The indexer keeps the
        ``index_pool`` leaf, one FP8 pooled key per group of ``index_kpool``
        tokens, and the ``index_token_key`` leaf, whose few most recent
        bfloat16 token keys finish the group that is still filling.
        """
        text = _text_config(huggingface_config)
        dp_degree = pipeline_config.model.data_parallel_degree
        num_dsa = sum(t == DSA for t in text.layer_types)
        num_swa = len(text.layer_types) - num_dsa
        latent_dim = text.kv_lora_rank + text.qk_rope_head_dim
        dsa = kv_cache_config.to_params(
            dtype=cache_dtype,
            n_kv_heads=1,
            head_dim=latent_dim,
            num_layers=num_dsa,
            devices=devices,
            is_mla=True,
            num_q_heads=text.num_attention_heads,
            data_parallel_degree=dp_degree,
        )
        swa = kv_cache_config.to_params(
            dtype=cache_dtype,
            n_kv_heads=1,
            head_dim=latent_dim,
            num_layers=num_swa,
            devices=devices,
            is_mla=True,
            num_q_heads=text.swa_num_attention_heads,
            window_size=text.sliding_window,
            data_parallel_degree=dp_degree,
        )
        kpool = text.index_kpool
        pooled_head_dim, remainder = divmod(text.index_head_dim, kpool)
        if remainder or dsa.page_size % kpool:
            raise ValueError(
                f"index_head_dim ({text.index_head_dim}) and the page size"
                f" ({dsa.page_size}) must both be divisible by index_kpool"
                f" ({kpool}): a group may not span two pages."
            )
        # The pool kernel finishes a group from the keys at the end of the
        # cached tokens, so the leaf only keeps those.
        index_token_key = kv_cache_config.to_params(
            dtype=DType.bfloat16,
            n_kv_heads=1,
            head_dim=text.index_head_dim,
            num_layers=num_dsa,
            devices=devices,
            is_mla=True,
            num_q_heads=text.num_attention_heads,
            window_size=kpool,
            data_parallel_degree=dp_degree,
        )
        index_pool = kv_cache_config.to_params(
            dtype=DType.float8_e4m3fn,
            n_kv_heads=1,
            head_dim=pooled_head_dim,
            num_layers=num_dsa,
            devices=devices,
            is_mla=True,
            num_q_heads=text.num_attention_heads,
            kvcache_quant_config=KVCacheQuantizationConfig(
                scale_dtype=DType.float32,
                quantization_granularity=pooled_head_dim,
            ),
            data_parallel_degree=dp_degree,
            # The pool store writes at 64 bits and the scorers address the
            # page and its row apart, so the int32 row cap does not apply. It
            # would bind first here: this leaf's pages are the smallest.
            int32_value_row_ids=False,
        )
        return MultiKVCacheParams.from_params(
            {
                "dsa_latent": dsa,
                "swa_latent": swa,
                "index_token_key": index_token_key,
                "index_pool": index_pool,
            }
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
        model_config = model_config or pipeline_config.model
        hf = model_config.huggingface_config
        if hf is None:
            raise ValueError(
                "HuggingFace config is required for"
                f" '{model_config.model_path}', but config could not be loaded."
            )
        text = _text_config(hf)
        quantization_encoding = select_quantization_encoding(
            model_config, cls.DEFAULT_ENCODING
        )
        quant = parse_quant_scheme(hf, tuple(text.mlp_layer_types))
        if (quantization_encoding == "float8_e4m3fn") != (quant is not None):
            raise ValueError(
                f"The {quantization_encoding} encoding does not match the"
                " checkpoint: only the FP8 checkpoint declares a"
                " quantization_config, and it needs float8_e4m3fn."
            )
        devices = [
            DeviceRef(spec.device_type, spec.id)
            for spec in model_config.device_specs
        ]
        kv_params = cls.construct_kv_params(
            huggingface_config=hf,
            pipeline_config=pipeline_config,
            devices=devices,
            kv_cache_config=model_config.kv_cache,
            cache_dtype=cache_dtype_for_encoding(
                quantization_encoding, model_config.kv_cache.kv_cache_format
            ),
        )
        rope = text.rope_parameters
        return cls(
            dtype=supported_encoding_dtype(quantization_encoding),
            kv_params=kv_params,
            devices=devices,
            quantization_encoding=quantization_encoding,
            quant=quant,
            max_seq_len=max_seq_len,
            pipeline_config=pipeline_config,
            deterministic=model_config.deterministic,
            vocab_size=text.vocab_size,
            hidden_size=text.hidden_size,
            intermediate_size=text.intermediate_size,
            moe_intermediate_size=text.moe_intermediate_size,
            routed_expert_hidden_size=text.routed_expert_hidden_size,
            num_hidden_layers=text.num_hidden_layers,
            num_attention_heads=text.num_attention_heads,
            swa_num_attention_heads=text.swa_num_attention_heads,
            n_shared_experts=text.n_shared_experts,
            n_routed_experts=text.n_routed_experts,
            num_experts_per_tok=text.num_experts_per_tok,
            routed_scaling_factor=text.routed_scaling_factor,
            n_group=text.n_group,
            topk_group=text.topk_group,
            norm_topk_prob=text.norm_topk_prob,
            swiglu_limit=text.swiglu_limit,
            q_lora_rank=text.q_lora_rank,
            kv_lora_rank=text.kv_lora_rank,
            qk_nope_head_dim=text.qk_nope_head_dim,
            qk_rope_head_dim=text.qk_rope_head_dim,
            v_head_dim=text.v_head_dim,
            index_n_heads=text.index_n_heads,
            index_head_dim=text.index_head_dim,
            index_topk=text.index_topk,
            index_kpool=text.index_kpool,
            layer_types=tuple(text.layer_types),
            mlp_layer_types=tuple(text.mlp_layer_types),
            hc_mult=text.hc_mult,
            hc_magnitude=text.hc_magnitude,
            hc_eps=text.hc_eps,
            rms_norm_eps=text.rms_norm_eps,
            rope_theta_dsa=float(rope[DSA]["rope_theta"]),
            rope_theta_swa=float(rope[SWA]["rope_theta"]),
            sliding_window=text.sliding_window,
            engram_layer_ids=tuple(text.engram_layer_ids),
            engram_head_vocab_sizes={
                int(layer_id): tuple(itertools.chain.from_iterable(orders))
                for layer_id, orders in text.engram_layer_head_vocab_sizes.items()
            },
            engram_max_ngram_size=text.engram_max_ngram_size,
            engram_n_head_per_ngram=text.engram_n_head_per_ngram,
            engram_n_embed_per_ngram=text.engram_n_embed_per_ngram,
            engram_pad_id=text.engram_pad_id,
            engram_seed=text.engram_seed,
        )


def _read_lookup_table(weight: WeightData) -> np.ndarray:
    """Returns an Engram layer's ``lookup_table`` as int32 on the host."""
    table = np.asarray(weight.to_buffer().to_numpy(), dtype=np.int32)
    return table.reshape(-1)
