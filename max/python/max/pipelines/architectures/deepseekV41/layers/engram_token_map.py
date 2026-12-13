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
"""Maps tokenizer ids to the compressed vocabulary the Engram hash uses.

Tokens whose text normalizes to the same string share one compressed id. The
mapping must be reproduced exactly, since the hash of every n-gram depends
on it. The module also holds the recorded digest of the real model's map
(checked by the loader and the tests, never just the count, since a
``tokenizers`` Unicode bump can keep the size and change entries) and the
loader-facing entry point that also returns the compressed vocab size every
hash multiplier derives from.
"""

from __future__ import annotations

import hashlib
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from tokenizers import Regex, normalizers

__all__ = [
    "EXPECTED_COMPRESSED_VOCAB_SIZE",
    "EXPECTED_MAP_SHA256",
    "BackendTokenizerLike",
    "TokenizerLike",
    "build_compressed_token_map",
    "check_map_digest",
    "compressed_token_map_array",
    "compressed_token_map_with_size",
]


class BackendTokenizerLike(Protocol):
    """The slice of a Rust ``tokenizers`` backend this module calls.

    Public so test stand-ins can annotate ``backend_tokenizer`` with it
    (mypy checks Protocol data attributes invariantly).
    """

    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        """Decodes ``ids`` to text, dropping special tokens when asked."""
        ...

    def id_to_token(self, token_id: int) -> str:
        """Returns the token text for ``token_id``."""
        ...


class TokenizerLike(Protocol):
    """The slice of an outer tokenizer this module calls."""

    backend_tokenizer: BackendTokenizerLike

    def __len__(self) -> int: ...


def build_compressed_token_map(
    tokenizer: TokenizerLike,
) -> tuple[list[int], int]:
    """Maps token ids to compressed ids that merge tokens normalizing alike.

    Each id is decoded with the Rust backend and normalized (NFKC, NFD,
    strip accents, lowercase, collapse whitespace, strip); compressed ids
    are assigned in first-seen order. A partial UTF-8 byte token (decode
    contains U+FFFD) is keyed by its raw token string.

    Args:
        tokenizer: A tokenizer with ``__len__`` and a ``backend_tokenizer``.

    Returns:
        ``(token_map, compressed_vocab_size)``, where ``token_map[token_id]``
        is the compressed id for every ``token_id < len(tokenizer)``.
    """
    # A private-use char, so a token that is exactly one space survives
    # Strip() instead of merging into the empty string.
    sentinel = ""
    # The tokenizers stubs declare no constructor for ``Sequence``, though
    # it takes the list of normalizers to run in order.
    sequence: Any = normalizers.Sequence
    normalizer: normalizers.Normalizer = sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    # The raw Rust tokenizer, matching what training decodes with (no
    # clean_up_tokenization_spaces).
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            # A partial UTF-8 byte token: key it by its raw form.
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized or text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def compressed_token_map_array(
    tokenizer: TokenizerLike,
) -> npt.NDArray[np.int32]:
    """:func:`build_compressed_token_map`'s lookup as an int32 array.

    Returns:
        ``[len(tokenizer)]`` int32 compressed ids, indexed by token id.
    """
    lookup, _compressed_vocab_size = build_compressed_token_map(tokenizer)
    return np.asarray(lookup, dtype=np.int32)


# The compressed map's recorded digest (sha256 of the int32 little-endian
# bytes). The loader and tests check this, never just the count.
EXPECTED_MAP_SHA256 = (
    "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481"
)

# The compressed vocab size every hash multiplier derives from.
EXPECTED_COMPRESSED_VOCAB_SIZE = 99092


def compressed_token_map_with_size(
    tokenizer: TokenizerLike,
) -> tuple[npt.NDArray[np.int32], int]:
    """The int32 map plus the compressed vocab size it defines.

    The V3 Engram hash constants derive from both: the map is the ABI
    operand the hash reads at trace time, and the size bounds every
    layer's multiplier draws.

    Args:
        tokenizer: A tokenizer exposing ``__len__`` and a
            ``backend_tokenizer`` with ``.decode()``/``.id_to_token()``,
            the one the model serves with.

    Returns:
        ``(map, compressed_vocab_size)`` where ``map`` is ``[vocab_size]``
        int32 in tokenizer id order.
    """
    lookup, size = build_compressed_token_map(tokenizer)
    return np.asarray(lookup, dtype=np.int32), size


def check_map_digest(token_map: npt.ArrayLike) -> str:
    """Checks a real-model token map against its recorded digest.

    Args:
        token_map: The ``[vocab]`` int32 compressed-id map.

    Returns:
        The hex digest, equal to :data:`EXPECTED_MAP_SHA256`.

    Raises:
        ValueError: If the sha256 of the int32 little-endian bytes is not
            the recorded digest.
    """
    array = np.asarray(token_map, dtype=np.int32)
    digest = hashlib.sha256(array.tobytes()).hexdigest()
    if digest != EXPECTED_MAP_SHA256:
        raise ValueError(
            f"engram token map sha256 {digest} != recorded "
            f"{EXPECTED_MAP_SHA256} (the tokenizer does not reproduce the "
            "recorded Engram map?)"
        )
    return digest
