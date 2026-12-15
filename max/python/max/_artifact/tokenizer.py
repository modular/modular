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
"""The ``tokenizer`` component: a checkpoint's tokenizer files and ids."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from typing_extensions import Self

from .value_types import (
    ArtifactFile,
    ArtifactType,
    HuggingFaceRef,
    decode_field,
    expect,
)

TABLES_FILE_NAME = "tokenizer/tables.blob"
"""Where an artifact stores the fast tokenizer's compiled tables."""

DESCRIPTOR_FILE_NAME = "tokenizer/family.json"
"""Where an artifact stores the descriptor of a registered tokenizer family."""


@dataclass(frozen=True)
class Tokenizer:
    """The tokenizer the exported checkpoint is served with.

    Args:
        family: The orchestrator tokenizer family, or ``None`` to have the
            orchestrator pick it by model name.
        flavor: The family's flavor, or ``None`` for its only one.
        files: The checkpoint's tokenizer files, keyed by file name, each
            referenced at the checkpoint's revision rather than copied.
        chat_templates: Each chat template's text, or the path of its file,
            keyed by template name.
        vocab_size: The model's embedding row count.
        sampleable_vocab_size: How many token ids the tokenizer defines, at
            most ``vocab_size``; the rows past it are padding.
        eos_token_ids: The token ids that end generation.
        tables: The fast tokenizer's tables compiled from the checkpoint's
            tokenizer files, or ``None`` for a family with none, such as
            Universal, or a build without the fast tokenizer.
        descriptor: The descriptor of the tokenizer family, as JSON, when
            the family is registered at run time rather than built in, so a
            reader serves it without the package that registered it.
        reasoning_token_ids: The token ids that open and close a reasoning
            span, or ``None`` for a tokenizer that names none.
    """

    family: str | None
    flavor: str | None
    files: Mapping[str, HuggingFaceRef]
    chat_templates: Mapping[str, str | Path]
    vocab_size: int
    sampleable_vocab_size: int
    eos_token_ids: tuple[int, ...]
    tables: bytes | Path | None = None
    descriptor: str | Path | None = None
    reasoning_token_ids: tuple[int, int] | None = None

    def __serialize__(self) -> Mapping[str, ArtifactType]:
        """Returns the ids, the file references, the templates and the tables."""
        serialized: dict[str, ArtifactType] = {
            "family": self.family,
            "flavor": self.flavor,
            "files": dict(self.files),
            "chat_templates": {
                name: ArtifactFile(
                    f"tokenizer/chat_templates/{name}.jinja",
                    template,
                    license="checkpoint",
                )
                for name, template in self.chat_templates.items()
            },
            "vocab_size": self.vocab_size,
            "sampleable_vocab_size": self.sampleable_vocab_size,
            "eos_token_ids": list(self.eos_token_ids),
        }
        if self.tables is not None:
            serialized["tables"] = ArtifactFile(TABLES_FILE_NAME, self.tables)
        if self.descriptor is not None:
            serialized["descriptor"] = ArtifactFile(
                DESCRIPTOR_FILE_NAME, self.descriptor
            )
        if self.reasoning_token_ids is not None:
            serialized["reasoning_token_ids"] = list(self.reasoning_token_ids)
        return serialized

    @classmethod
    def __deserialize__(cls, value: Mapping[str, ArtifactType]) -> Self:
        """Rebuilds the component written by :meth:`__serialize__`.

        Raises:
            ArtifactError: If a field is missing or malformed.
        """
        return cls(
            family=decode_field(
                value, "family", lambda v: None if v is None else expect(v, str)
            ),
            flavor=decode_field(
                value, "flavor", lambda v: None if v is None else expect(v, str)
            ),
            files=decode_field(value, "files", _read_refs),
            chat_templates=decode_field(value, "chat_templates", _read_files),
            vocab_size=decode_field(
                value, "vocab_size", lambda v: expect(v, int)
            ),
            sampleable_vocab_size=decode_field(
                value, "sampleable_vocab_size", lambda v: expect(v, int)
            ),
            eos_token_ids=decode_field(
                value,
                "eos_token_ids",
                lambda v: tuple(expect(i, int) for i in expect(v, list)),
            ),
            tables=(
                expect(expect(value["tables"], ArtifactFile).content, Path)
                if "tables" in value
                else None
            ),
            descriptor=(
                expect(expect(value["descriptor"], ArtifactFile).content, Path)
                if "descriptor" in value
                else None
            ),
            reasoning_token_ids=None
            if "reasoning_token_ids" not in value
            else decode_field(value, "reasoning_token_ids", _read_pair),
        )


def _read_pair(value: ArtifactType) -> tuple[int, int]:
    start, end = (expect(i, int) for i in expect(value, list))
    return start, end


def _read_files(value: ArtifactType) -> dict[str, Path]:
    return {
        name: expect(expect(file, ArtifactFile).content, Path)
        for name, file in expect(value, dict).items()
    }


def _read_refs(value: ArtifactType) -> dict[str, HuggingFaceRef]:
    return {
        name: expect(ref, HuggingFaceRef)
        for name, ref in expect(value, dict).items()
    }
