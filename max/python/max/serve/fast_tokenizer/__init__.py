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
"""Fast tokenizer (BPE) for Kimi, DeepSeek, Gemma 4, GLM-5, Llama 3, registered template families, and universal HF models.

All classes are implemented in Rust and exposed by the
``max.serve.fast_tokenizer._fast_tokenizer`` extension module. Import them
directly from ``max.serve.fast_tokenizer``:

    from max.serve.fast_tokenizer import KimiK2Encoder
    enc = KimiK2Encoder()
    tokens = enc.encode([{"role": "user", "content": "hi"}])
"""

from __future__ import annotations

try:
    from ._fast_tokenizer import (  # type:ignore[import-not-found]
        DeepSeekEncoder,
        DeepSeekV41ChatEncoder,
        DeepSeekV41Encoder,
        GlmEncoder,
        KimiK2Encoder,
        KimiK3Encoder,
        KimiK25Encoder,
        Llama3Encoder,
        TemplateEncoder,
        Tokenizer,
        UniversalEncoder,
        compile_tables,
        family_descriptor,
        has_fast_path,
        install_tables,
        patch_chat_template,
        register_family,
        register_family_file,
        resolve_tables,
    )
except ModuleNotFoundError as e:
    # The extension ships in max-serve-libs, not in max, so without it the
    # fast tokenizer is absent rather than broken.
    if e.name != f"{__name__}._fast_tokenizer":
        raise
    raise ModuleNotFoundError(
        f"{__name__} needs max-serve-libs: install max[serve] on Linux",
        name=__name__,
    ) from e

__all__ = [
    "DeepSeekEncoder",
    "DeepSeekV41ChatEncoder",
    "DeepSeekV41Encoder",
    "GlmEncoder",
    "KimiK2Encoder",
    "KimiK3Encoder",
    "KimiK25Encoder",
    "Llama3Encoder",
    "TemplateEncoder",
    "Tokenizer",
    "UniversalEncoder",
    "compile_tables",
    "family_descriptor",
    "has_fast_path",
    "install_tables",
    "patch_chat_template",
    "register_family",
    "register_family_file",
    "resolve_tables",
]
