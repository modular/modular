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
"""The Qwen3 pipeline model."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, ClassVar, Literal

from max._core.engine import Model
from max.driver import Buffer, is_virtual_device_mode
from max.dtype import DType
from max.engine import InferenceSession
from max.nn.ep_config import EPConfig, calculate_ep_max_tokens_per_rank
from max.nn.kv_cache import KVCacheInputs
from max.nn.legacy.comm.ep.ep_manager import EPBatchManager
from max.pipelines.architectures.llama3.model import LlamaModelBase
from max.pipelines.architectures.qwen3_common.model_config import Qwen3Config
from max.pipelines.context import TextContext
from max.pipelines.lib import ModelInputs, ModelOutputs
from max.pipelines.lib.config.model_config import (
    _select_quantization_encoding,
)
from max.pipelines.lib.graph_specs import GraphRole, GraphSpec
from max.pipelines.lib.interfaces import AlwaysSignalBuffersMixin
from max.pipelines.modeling.config_enums import supported_encoding_dtype
from max.pipelines.weights.quant import parse_quant_config
from typing_extensions import override

from .batch_processor import Qwen3BatchProcessor
from .inputs import Qwen3Inputs
from .qwen3 import Qwen3

logger = logging.getLogger("max.pipelines")


class Qwen3Model(AlwaysSignalBuffersMixin, LlamaModelBase):
    """Qwen3 pipeline model supporting single-GPU, TP, and DP+EP inference.

    Uses AlwaysSignalBuffersMixin since VocabParallelEmbedding and
    ColumnParallelLinear always require signal buffers for allreduce.
    """

    model_config_cls: ClassVar[type[Any]] = Qwen3Config
    batch_processor_cls: ClassVar[type[Qwen3BatchProcessor]] = (
        Qwen3BatchProcessor
    )

    model: Model
    norm_method: Literal["rms_norm", "layer_norm"] = "rms_norm"
    attention_bias: bool = False
    state_dict: dict[str, Any]

    @override
    def prepare_initial_token_inputs(
        self,
        replica_batches: Sequence[Sequence[TextContext]],
        kv_cache_inputs: KVCacheInputs[Buffer, Buffer] | None = None,
        return_n_logits: int = 1,
    ) -> Qwen3Inputs:
        """Delegates to the batch processor and narrows to ``Qwen3Inputs``.

        :meth:`LlamaModelBase.prepare_initial_token_inputs` narrows to
        :class:`Llama3Inputs`; Qwen3's batch processor returns
        :class:`Qwen3Inputs`, which carries the expert-parallel buffers.

        Args:
            replica_batches: The contexts of each data-parallel replica.
            kv_cache_inputs: The KV cache inputs to execute with.
            return_n_logits: How many logits to return per sequence.

        Returns:
            The step's inputs.
        """
        assert self.batch_processor is not None
        inputs = self.batch_processor.prepare_initial_token_inputs(
            replica_batches,
            kv_cache_inputs=kv_cache_inputs,
            return_n_logits=return_n_logits,
        )
        assert isinstance(inputs, Qwen3Inputs)
        return inputs

    @override
    def execute(self, model_inputs: ModelInputs) -> ModelOutputs:
        """Runs the model and returns its outputs.

        Args:
            model_inputs: The step's inputs, which are :class:`Qwen3Inputs`.

        Returns:
            The step's outputs.
        """
        assert isinstance(model_inputs, Qwen3Inputs)
        assert model_inputs.kv_cache_inputs is not None
        model_outputs = self.model.execute(*model_inputs.buffers)

        assert self.batch_processor is not None
        return self.batch_processor.process_outputs(model_outputs)

    def _create_ep_config(
        self,
        state_dict: dict[str, Any] | None = None,
    ) -> EPConfig | None:
        """Create EP config from pipeline settings.

        Args:
            state_dict: Model weight state dict, required for non-bfloat16
                dispatch dtypes (such as FP8) to parse the dispatch quantization
                configuration.
        """
        ep_size = self.pipeline_config.runtime.ep_size
        if ep_size <= 1:
            return None

        n_devices = len(self.devices)
        if ep_size % n_devices != 0:
            raise ValueError(
                f"ep_size ({ep_size}) must be divisible by the number of "
                f"GPUs ({n_devices})."
            )

        config = self.huggingface_config
        n_nodes = ep_size // n_devices
        data_parallel_degree = self.pipeline_config.model.data_parallel_degree

        ep_max_rank_send_tokens = calculate_ep_max_tokens_per_rank(
            max_batch_input_tokens=self.pipeline_config.runtime.max_batch_input_tokens,
            ep_size=ep_size,
            data_parallel_degree=data_parallel_degree,
        )

        encoding = _select_quantization_encoding(
            self.pipeline_config.model, Qwen3Config.DEFAULT_ENCODING
        )
        dispatch_dtype = supported_encoding_dtype(encoding)

        dispatch_quant_config = None
        if dispatch_dtype != DType.bfloat16 and state_dict is not None:
            dispatch_quant_config = parse_quant_config(
                config, state_dict, dispatch_dtype
            )

        return EPConfig(
            dispatch_dtype=dispatch_dtype,
            combine_dtype=DType.bfloat16,
            hidden_size=config.hidden_size,
            top_k=config.num_experts_per_tok,
            n_experts=config.num_experts,
            max_tokens_per_rank=ep_max_rank_send_tokens,
            n_gpus_per_node=n_devices,
            n_nodes=n_nodes,
            dispatch_quant_config=dispatch_quant_config,
        )

    @override
    def _create_model_config(self, state_dict: dict[str, Any]) -> Qwen3Config:
        model_config = Qwen3Config.initialize_from_config(
            self.pipeline_config,
            self.huggingface_config,
            max_seq_len=self.max_seq_len,
        )
        model_config.finalize(
            huggingface_config=self.huggingface_config,
            state_dict=state_dict,
            return_logits=self.return_logits,
            norm_method=self.norm_method,
            attention_bias=self.attention_bias,
        )
        # Set up EP config
        model_config.ep_config = self._create_ep_config(state_dict)
        return model_config

    @override
    def _init_distributed_runtime(
        self,
        session: InferenceSession,
        model_config: Qwen3Config,
    ) -> None:
        self.ep_comm_initializer = None
        ep_config = model_config.ep_config
        if ep_config is None:
            return
        if is_virtual_device_mode():
            return
        # Create EP infrastructure
        self.ep_comm_initializer = self._init_ep_comm(session, ep_config)
        ep_config.node_id = self.ep_comm_initializer.config.node_id

    @override
    def graph_specs(self, model_config: Qwen3Config) -> dict[str, GraphSpec]:
        """Returns the decoder graph spec.

        It covers single-device, tensor-parallel, or data-parallel attention
        with expert-parallel MoE, whichever the config selects.
        """
        ep_config = model_config.ep_config
        # Create EP batch manager for graph buffer wiring (runtime init is
        # in `_init_distributed_runtime`).
        ep_manager: EPBatchManager | None = None
        if ep_config is not None:
            ep_manager = EPBatchManager(ep_config)

        dp = model_config.data_parallel_degree
        if dp > 1:
            logger.info(
                "Qwen3: data_parallel_degree=%d, ep_size=%s. Using "
                "DP-attention + EP-MoE strategy.",
                dp,
                self.pipeline_config.runtime.ep_size,
            )

        nn_model = Qwen3(model_config, ep_manager=ep_manager)
        graph_inputs = nn_model.input_types(self.kv_params)

        nn_model.load_state_dict(
            self.state_dict,
            override_quantization_encoding=True,
            weight_alignment=1,
            strict=(
                not getattr(
                    self.huggingface_config, "tie_word_embeddings", False
                )
            ),
        )
        return {
            GraphRole.DECODER: GraphSpec(
                nn_model,
                "qwen3",
                graph_inputs,
                weights=nn_model.state_dict(),
            )
        }
