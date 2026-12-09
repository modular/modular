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

"""Community model architectures for MAX.

This package ships in the ``max-contrib`` distribution, which ``max[contrib]``
installs. MAX imports it by module name while it builds its architecture
registry and records the entries in :data:`LAZY_ARCHITECTURES` beside the
built-in ones, so ``max serve`` resolves a community model without a flag. An
architecture declared here replaces a built-in declaration of the same name
and task, which is how the community package takes ownership of a model it
contributes.

A package that isn't installed as a distribution registers through
``max serve --custom-architectures`` instead. That path imports the module and
reads its :data:`ARCHITECTURES` list, which this package also provides.

The model families live under :mod:`max_contrib.architectures`, one directory
per family, mirroring ``max.pipelines.architectures``, and hold the family's
own model code. A module that built-in architectures also read stays in
``max.pipelines.architectures.<family>`` and is imported from there; lifting
those modules into neutral packages in the built-in tree is a follow-up that
completes the move.
"""

from __future__ import annotations

__all__ = ["ARCHITECTURES", "LAZY_ARCHITECTURES"]

LAZY_ARCHITECTURES: list[tuple[str, str, str]] = [
    ("Gemma3ForCausalLM", "max_contrib.architectures.gemma3", "gemma3_arch"),
    (
        "Gemma3ForConditionalGeneration",
        "max_contrib.architectures.gemma3",
        "gemma3_multimodal_arch",
    ),
    ("Qwen3ForCausalLM", "max_contrib.architectures.qwen3", "qwen3_arch"),
    (
        "Qwen3MoeForCausalLM",
        "max_contrib.architectures.qwen3",
        "qwen3_moe_arch",
    ),
]
"""``(name, module, symbol)`` for each architecture this package registers.

MAX records these with
:meth:`~max.pipelines.lib.registry.PipelineRegistry.register_lazy`, so the
model code is imported only when a request resolves that architecture. Each
name must match the ``SupportedArchitecture.name`` the symbol resolves to.

Qwen3 text generation registers under the base name, which the built-in Qwen3
embeddings architecture also holds for the embeddings task. A lookup does not
accept a declaration registered for another task, so the task selects one of
the two.
"""


def __getattr__(name: str) -> object:
    """Resolves :data:`ARCHITECTURES` on first use.

    ``--custom-architectures`` reads the list off the imported module, so the
    list is built on access rather than at import. A module-level import would
    also be circular: this module is imported from inside
    ``max.pipelines.architectures``, and the architecture modules import
    ``max.pipelines``.
    """
    if name == "ARCHITECTURES":
        from .architectures import ARCHITECTURES

        return ARCHITECTURES
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
