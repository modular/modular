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
"""Tied-embedding detection from the loaded weights.

``resolve_tie_word_embeddings`` returns True (compute logits as
``h @ embed_tokens.weight.T``) only when the HF config ties AND the
adapter output carries no ``lm_head.weight``.
``PretrainedConfig.tie_word_embeddings`` defaults to True, so a
config.json without the key ties once loaded.

Invariants:
    * AND, not OR: OR logic ties silently when an untied config is
      missing its head, and ignores a materialized lm_head on a tied
      config.
    * Match by suffix over the adapter-output keys: exact-key lookup
      never matches (they carry the ``language_model.`` prefix).
    * A hub checkpoint may store the tied embedding only as
      ``lm_head.weight``: the adapter must alias it to the embedding
      table, then drop the head or untie, consistently.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def resolve_tie_word_embeddings(
    hf_cfg: Any, state_dict_keys: Iterable[str]
) -> bool:
    """True iff the config ties and no ``*lm_head.weight`` was loaded.

    ``state_dict_keys`` may be the adapter-output state dict itself.
    """
    config_ties = bool(getattr(hf_cfg, "tie_word_embeddings", False))
    has_head = any(k.endswith("lm_head.weight") for k in state_dict_keys)
    return config_ties and not has_head
