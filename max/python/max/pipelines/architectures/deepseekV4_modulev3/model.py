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
"""The checkpoint dtype fixup the registered DeepSeek-V4 config reads."""

from __future__ import annotations

from max.dtype import DType
from transformers import PreTrainedConfig

from .layers.quantization import fp8_block_quant_config
from .model_config import DeepseekV4Config

__all__ = ["set_checkpoint_dtypes"]


# Extracted from deepseekV4/model.py at dfc8109fc0c.
def set_checkpoint_dtypes(
    config: DeepseekV4Config,
    huggingface_config: PreTrainedConfig,
    *,
    norm_dtype: DType,
    embed_dtype: DType,
) -> None:
    """Sets what the config reads off the adapted checkpoint.

    Args:
        config: The config to finish.
        huggingface_config: The checkpoint's HuggingFace config.
        norm_dtype: The adapted dtype of the checkpoint's norm weights.
        embed_dtype: The stored dtype of the checkpoint's bf16 weights,
            ``embed`` among them.

    Raises:
        ValueError: If the encoding is fp8 but the checkpoint declares no fp8
            ``quantization_config``.
    """
    config.norm_dtype = norm_dtype
    if config.quantization_encoding == "float8_e4m3fn":
        # The encoding names the fp8 projections only. The activation dtype
        # is the reference's default dtype, bf16, which is also what the
        # checkpoint stores ``embed`` / ``ffn.gate`` /
        # ``indexer.weights_proj`` in and the reference declares them as;
        # those follow ``config.dtype``, and so does ``head`` (bf16 GEMM, see
        # ``head_logits``). The other weights the reference declares float32
        # (norms, compressor ``wkv`` / ``wgate``) are declared so by the
        # modules: the adapter upcasts them on the serving path, and the
        # graph casts them on the artifact path.
        quant_config = fp8_block_quant_config(
            getattr(huggingface_config, "quantization_config", None),
            config.num_hidden_layers,
        )
        if quant_config is None:
            raise ValueError(
                "quantization_encoding float8_e4m3fn needs a checkpoint "
                "that declares its fp8 quantization_config"
            )
        config.quant_config = quant_config
        config.dtype = embed_dtype
