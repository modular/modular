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
"""Kimi K3 and K3.1 on ModuleV3, from one package.

The only Kimi K3 architecture: a checkpoint that names
``KimiK3ForConditionalGeneration`` resolves to it, and one that names
``KimiK31ForConditionalGeneration`` (K3.1 Pro's gated DSA) resolves to
``kimi_k31_modulev3_arch``.

TP, EP and MXFP4 are all wired (see :mod:`max.nn.ep` and
``layers/moe_latent.py``); EP and MXFP4 are mutually exclusive, matching
``moonshotai/Kimi-K3`` (MXFP4) vs ``moonshotai/Kimi-K3-ep`` (EP, bf16).
The tower builds for a speculative pairing through the framework's
registered builder, on a config the pairing stamped with the draft's
``target_layer_ids``, so it reads the attention-residual mixture the
drafter was trained against (TP only, the config refusing expert
parallelism there); the fused pairing itself lives in the DSpark drafter's
package (``kimi_k3_modulev3.dspark``).

``kimi_k31_modulev3_arch`` is the same package's second architecture, for
``moonshotai/Kimi-K3.1-Pro``: K3 post-trained, with the 24 full-attention
layers replaced by gated DSA ones -- a lightning indexer selecting the top-k
keys the latent attention reads -- and five ``self_attn.indexer.*`` tensors
added per such layer. Everything else (the KDA layers, the attention-residual
mixture, the routed and shared experts, the output head, the state cache) is
K3's code unchanged, so the two share one decoder module and one weight
adapter. They differ only in their config class's DSA requirement, which makes
each refuse the other's checkpoint instead of silently running the wrong
attention.
"""

from __future__ import annotations

from max.graph.weights import WeightsFormat
from max.pipelines.lib import GraphRole, SupportedArchitecture
from max.pipelines.modeling.types import InputModality, PipelineTask

from .batch_processor import KimiK3BatchProcessor
from .context import KimiK3TextAndVisionContext
from .kimi_k3 import KimiK3Decoder
from .layers.vision.transformer import KimiK3VisionEncoder
from .model_config import KimiK3Config, KimiK31Config
from .tokenizer import kimi_k3_tokenizer
from .weight_adapters import kimi_k3_weight_rules

__all__ = ["kimi_k3_modulev3_arch", "kimi_k31_modulev3_arch"]

kimi_k3_modulev3_arch = SupportedArchitecture(
    name="KimiK3ForConditionalGeneration_ModuleV3",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=["inference-optimization/Kimi-K3-0.40B"],
    default_weights_format=WeightsFormat.safetensors,
    default_encoding=KimiK3Config.DEFAULT_ENCODING,
    supported_encodings=KimiK3Config.SUPPORTED_ENCODINGS,
    input_modalities={InputModality.TEXT, InputModality.IMAGE},
    modules={
        GraphRole.DECODER: KimiK3Decoder,
        GraphRole.VISION: KimiK3VisionEncoder,
    },
    batching=KimiK3BatchProcessor,
    tokenizer=kimi_k3_tokenizer,
    tokenizer_family=("kimi-k3", None),
    reasoning_parser="kimi_k3",
    context_type=KimiK3TextAndVisionContext,
    weight_rules=kimi_k3_weight_rules,
    use_weight_rules=True,
    checkpoints_recurrent_state=True,
    config=KimiK3Config,
    multi_gpu_supported=True,
    requires_max_batch_context_length=True,
    # The fused graph the `Inferact/Kimi-K3-DSpark` drafter builds with this
    # target: the ModuleV3 graph takes the distributed inputs and its traced
    # signal buffers after every declared input
    # (max/mach/docs/models/kimi-k3.md).
    spec_decode_graph_names={"dspark": "unified_dspark_kimi_k3_modulev3"},
    supports_spec_decode_mixed_batches=True,
)

kimi_k31_modulev3_arch = SupportedArchitecture(
    name="KimiK31ForConditionalGeneration_ModuleV3",
    task=PipelineTask.TEXT_GENERATION,
    example_repo_ids=["moonshotai/Kimi-K3.1-Pro"],
    default_weights_format=WeightsFormat.safetensors,
    default_encoding=KimiK31Config.DEFAULT_ENCODING,
    supported_encodings=KimiK31Config.SUPPORTED_ENCODINGS,
    # The same decoder and image path as K3: a K3.1 layer kind is chosen by
    # the config's `dsa` block, not by a second graph body, and the vision
    # role turns itself off for a checkpoint without a tower or a DSpark
    # pairing, as it does for K3.
    input_modalities={InputModality.TEXT, InputModality.IMAGE},
    modules={
        GraphRole.DECODER: KimiK3Decoder,
        GraphRole.VISION: KimiK3VisionEncoder,
    },
    batching=KimiK3BatchProcessor,
    # The same tokenizer as K3: the two checkpoints' encoders are the same
    # code over the same vocabulary, and both render the request's
    # `reasoning_effort` through `encoding_k3.py`'s `thinking_effort` ladder.
    tokenizer=kimi_k3_tokenizer,
    tokenizer_family=("kimi-k3", None),
    reasoning_parser="kimi_k3",
    context_type=KimiK3TextAndVisionContext,
    weight_rules=kimi_k3_weight_rules,
    use_weight_rules=True,
    # As K3: the KDA conv and recurrent pools are the whole recurrence, and
    # K3.1's indexer K cache is paged KV beside them, whose writes are
    # positional like the latent's, so nothing outside the pool survives a
    # checkpoint at a page boundary. `max export` records that on the
    # artifact's recurrent cache, which is what lets an engine that restores
    # it prefix-cache over the pair.
    checkpoints_recurrent_state=True,
    # K3's config plus the DSA requirement; see `KimiK31Config`.
    config=KimiK31Config,
    multi_gpu_supported=True,
    # No `requires_max_batch_context_length`: every attention layer is gated
    # sparse DSA, so the target never plans a dense one-shot MLA prefill
    # window and the export records no `max_batch_total_tokens` cap for it.
    # A DSpark pairing still sizes its drafter's plan cap, whose dense MLA
    # layers keep the window they are built with
    # (`KimiK31Config.apply_runtime`).
    # A K3.1 DSpark drafter pairs through the same fused ModuleV3 graph.
    spec_decode_graph_names={"dspark": "unified_dspark_kimi_k3_modulev3"},
    supports_spec_decode_mixed_batches=True,
)
