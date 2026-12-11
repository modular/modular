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

"""Loads the fast encoder for a checkpoint's chat prompts.

HuggingFace still renders the chat template; the encoder only turns the
rendered prompt into token ids. So it is used only for a checkpoint whose
encoding it reproduces, which it claims by the digest of the
``tokenizer.json`` it encodes as.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
from pathlib import Path
from typing import Protocol, runtime_checkable

from transformers import PreTrainedTokenizerBase
from transformers.utils import cached_file

logger = logging.getLogger("max.pipelines")

# The parts of a ``tokenizer.json`` an encode with ``add_special_tokens=False``
# reads. transformers can change them while loading, for example to add an
# extra special token that ``tokenizer_config.json`` declares.
_ENCODE_SECTIONS = ("added_tokens", "normalizer", "pre_tokenizer", "model")


@runtime_checkable
class ChatEncoder(Protocol):
    """An encoder for rendered chat prompts.

    It is built with no arguments, and encodes text exactly as one
    ``tokenizer.json`` does with ``add_special_tokens=False``.

    A class that needs data compiled from the checkpoint also defines the
    static methods ``tokenizer_json_sha256()`` and
    ``install_tables_from(checkpoint_dir)``. :func:`load_chat_encoder` calls
    the second, with the directory that holds the checkpoint's
    ``tokenizer.json``, before it builds an encoder whose digest matches.
    """

    def tokenizer_json_sha256(self) -> str:
        """Returns the SHA-256 hex digest of the ``tokenizer.json`` it encodes as."""
        ...

    def encode(self, text: str) -> bytes:
        """Returns the token ids of ``text`` as little-endian u32s.

        Bytes rather than a list, so no Python int is built per id. May
        release the GIL, and is called from several threads at once.
        """
        ...


def _why_not_eligible(
    encoder: object,
    delegate: PreTrainedTokenizerBase,
    model_path: str,
    revision: str | None,
) -> str | None:
    """Returns why ``encoder`` cannot encode this checkpoint's prompts."""
    if not isinstance(encoder, ChatEncoder):
        return "it is not a chat encoder"
    path = _tokenizer_json_path(model_path, revision)
    if path is None:
        return "the checkpoint has no tokenizer.json"
    on_disk = path.read_bytes()
    if hashlib.sha256(on_disk).hexdigest() != encoder.tokenizer_json_sha256():
        return "the checkpoint's tokenizer.json is not the one it encodes as"
    backend = getattr(delegate, "backend_tokenizer", None)
    if backend is None or delegate.split_special_tokens:
        return "the HuggingFace tokenizer does not encode as its tokenizer.json"
    loaded, saved = json.loads(backend.to_str()), json.loads(on_disk)
    if any(loaded.get(key) != saved.get(key) for key in _ENCODE_SECTIONS):
        return "the HuggingFace tokenizer does not encode as its tokenizer.json"
    return None


def _tokenizer_json_path(model_path: str, revision: str | None) -> Path | None:
    """Returns the local path of the checkpoint's ``tokenizer.json``."""
    try:
        path = cached_file(model_path, "tokenizer.json", revision=revision)
    except OSError:
        return None
    return None if path is None else Path(path)


def _build_encoder(
    encoder_class: type, model_path: str, revision: str | None
) -> tuple[object | None, str | None]:
    """Builds an encoder of *encoder_class*, or returns why it cannot.

    Installs the encoder's tables first when the class asks for them and
    the checkpoint's ``tokenizer.json`` is the one it encodes as.
    """
    install = getattr(encoder_class, "install_tables_from", None)
    if install is not None:
        expected = getattr(encoder_class, "tokenizer_json_sha256", None)
        if expected is None:
            return None, "it installs tables but names no tokenizer.json digest"
        path = _tokenizer_json_path(model_path, revision)
        if path is None:
            return None, "the checkpoint has no tokenizer.json"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected():
            return (
                None,
                "the checkpoint's tokenizer.json is not the one it encodes as",
            )
        try:
            install(path.parent)
        except RuntimeError as e:
            return None, f"its tables could not be installed: {e}"
    try:
        return encoder_class(), None
    except RuntimeError as e:
        return None, f"it could not be built: {e}"


def _encoder_class(impl: str) -> tuple[type | None, str | None]:
    """Returns the class *impl* names, or the reason it names none."""
    module_path, _, class_name = impl.partition(":")
    if not module_path or not class_name:
        return None, "it is not 'module.path:ClassName'"
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as e:
        # A missing dependency inside a shipped module is a broken build, not
        # an absent encoder, so it propagates.
        if e.name is None or not (module_path + ".").startswith(e.name + "."):
            raise
        return None, "this build does not ship it"
    encoder_class = getattr(module, class_name, None)
    if not isinstance(encoder_class, type):
        return None, f"{module_path} has no class {class_name}"
    return encoder_class, None


DEFAULT_CHAT_ENCODERS = (
    "max.serve.fast_tokenizer:GlmEncoder",
    "max.serve.fast_tokenizer:DeepSeekV41Encoder",
)
"""The fast encoders, each declaring the one ``tokenizer.json`` it encodes.

The one whose ``tokenizer.json`` is the checkpoint's encodes its chat
prompts. Builds without the fast tokenizer have none.
"""


def load_chat_encoder(
    tokenizer_impl: str | None,
    delegate: PreTrainedTokenizerBase,
    model_path: str,
    revision: str | None,
) -> ChatEncoder | None:
    """Builds the chat encoder for this checkpoint, when one can serve it.

    With *tokenizer_impl* unset, uses the :data:`DEFAULT_CHAT_ENCODERS`
    entry that declares this checkpoint's ``tokenizer.json``. With it set,
    uses only that one.

    Returns ``None``, so chat prompts encode with the HuggingFace tokenizer,
    when this build doesn't ship the encoder, the name is not a class, the
    encoder's tables cannot be installed, or it doesn't encode exactly as
    this checkpoint's tokenizer. A named encoder
    warns then.
    """
    for impl in (tokenizer_impl,) if tokenizer_impl else DEFAULT_CHAT_ENCODERS:
        encoder: object | None = None
        encoder_class, reason = _encoder_class(impl)
        if encoder_class is not None:
            encoder, reason = _build_encoder(
                encoder_class, model_path, revision
            )
        if encoder is not None:
            reason = _why_not_eligible(encoder, delegate, model_path, revision)
            if reason is None:
                assert isinstance(encoder, ChatEncoder)
                logger.info("Chat prompts encode with tokenizer %r.", impl)
                return encoder
        logger.log(
            logging.WARNING if tokenizer_impl else logging.DEBUG,
            "Not using tokenizer %r because %s; chat prompts encode with the "
            "HuggingFace tokenizer.",
            impl,
            reason,
        )
    return None
