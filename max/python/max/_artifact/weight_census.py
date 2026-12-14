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
r"""The ``weight_census`` component: the checkpoints an artifact was built on.

The artifact binds its weights by name, so a serving engine pointed at a
checkpoint that drifted from the exported one (a tensor gone, a shape or
dtype changed) would otherwise boot and fail late or serve garbage. The
census records, per checkpoint role, every tensor's name, dtype and shape as
the checkpoint's safetensors headers spell them, which the engine checks the
served checkpoint's headers against before it loads anything.

Each checkpoint's census is a file of one ``<name>\t<dtype>\t<dims>\n``
line per tensor, ``dims`` comma-joined, in byte-order name order. Its sha256
is the census digest, which the section records beside it.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from max.pipelines.lib.weight_transform import CheckpointRole
from typing_extensions import Self

from .value_types import ArtifactError, ArtifactFile, ArtifactType

WEIGHT_CENSUS_DIR = "weight_census"
"""The directory in the artifact that holds each checkpoint's census."""

# The safetensors reader's own cap on a header (100 MB).
_HEADER_CAP = 100_000_000


@dataclass(frozen=True)
class TensorRecord:
    """One checkpoint tensor's dtype and shape, as its header spells them."""

    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class CheckpointCensus:
    """Every tensor of one checkpoint, by name."""

    tensors: Mapping[str, TensorRecord]

    def rows(self) -> str:
        """Returns the census file: one line per tensor, in name order."""
        lines = []
        for name in sorted(self.tensors, key=lambda n: n.encode()):
            record = self.tensors[name]
            dims = ",".join(str(d) for d in record.shape)
            lines.append(f"{name}\t{record.dtype}\t{dims}\n")
        return "".join(lines)

    def sha256(self) -> str:
        """Returns the census digest: the sha256 of :meth:`rows`."""
        return hashlib.sha256(self.rows().encode()).hexdigest()

    @classmethod
    def from_safetensors(cls, paths: Iterable[Path]) -> Self:
        """Reads the census from the headers of a checkpoint's files.

        Only the headers are read, never the tensor data.

        Args:
            paths: The checkpoint's ``.safetensors`` files.

        Raises:
            ArtifactError: If a header is malformed, a name cannot be written
                to the census file, or two files hold one name at different
                dtypes or shapes.
        """
        tensors: dict[str, TensorRecord] = {}
        for path in paths:
            for name, record in _read_header(path).items():
                seen = tensors.setdefault(name, record)
                if seen != record:
                    raise ArtifactError(
                        f"{path}: tensor {name!r} is {record}, but another"
                        f" file of the checkpoint holds it as {seen}"
                    )
        return cls(tensors)

    @classmethod
    def from_rows(cls, text: str) -> Self:
        """Parses a census file written by :meth:`rows`.

        Raises:
            ArtifactError: If a line is malformed or out of order.
        """
        tensors: dict[str, TensorRecord] = {}
        previous: bytes | None = None
        # Split on "\n" alone: splitlines() also breaks on characters a
        # tensor name may hold.
        lines = text.split("\n")
        if lines.pop() != "":
            raise ArtifactError("weight census: the last line has no newline")
        for number, line in enumerate(lines, start=1):
            fields = line.split("\t")
            if len(fields) != 3:
                raise ArtifactError(
                    f"weight census line {number}: expected name, dtype and"
                    f" dims, got {line!r}"
                )
            name, dtype, dims = fields
            key = name.encode()
            if previous is not None and key <= previous:
                raise ArtifactError(
                    f"weight census line {number}: {name!r} is out of order"
                    " or repeated"
                )
            previous = key
            try:
                shape = tuple(int(d) for d in dims.split(",")) if dims else ()
            except ValueError as e:
                raise ArtifactError(
                    f"weight census line {number}: malformed dims {dims!r}"
                ) from e
            tensors[name] = TensorRecord(dtype, shape)
        return cls(tensors)


@dataclass(frozen=True)
class WeightCensus:
    """The census of each checkpoint the artifact's weights come from.

    Args:
        checkpoints: Each checkpoint's census, keyed by its role.
    """

    checkpoints: Mapping[CheckpointRole, CheckpointCensus]

    def __serialize__(self) -> Mapping[str, ArtifactType]:
        """Returns each checkpoint's census file and digest, by role."""
        return {
            role.value: {
                "sha256": census.sha256(),
                "tensors": ArtifactFile(
                    f"{WEIGHT_CENSUS_DIR}/{role.value}.tsv", census.rows()
                ),
            }
            for role, census in sorted(
                self.checkpoints.items(), key=lambda item: item[0].value
            )
        }

    @classmethod
    def __deserialize__(cls, value: Mapping[str, ArtifactType]) -> Self:
        """Rebuilds the census written by :meth:`__serialize__`.

        Raises:
            ArtifactError: If a role is unknown, a field is missing, or a
                census file does not hash to its recorded digest.
        """
        checkpoints: dict[CheckpointRole, CheckpointCensus] = {}
        for role_name, entry in value.items():
            try:
                role = CheckpointRole(role_name)
            except ValueError as e:
                raise ArtifactError(
                    f"weight_census: unknown checkpoint {role_name!r}"
                ) from e
            if not isinstance(entry, Mapping) or entry.keys() != {
                "sha256",
                "tensors",
            }:
                raise ArtifactError(
                    f"weight_census.{role_name} takes fields ['sha256',"
                    f" 'tensors'], got {entry!r}"
                )
            tensors = entry["tensors"]
            if not isinstance(tensors, ArtifactFile) or not isinstance(
                tensors.content, Path
            ):
                raise ArtifactError(
                    f"weight_census.{role_name}.tensors must be a file"
                )
            census = CheckpointCensus.from_rows(tensors.content.read_text())
            if census.sha256() != entry["sha256"]:
                raise ArtifactError(
                    f"weight_census.{role_name}: the census does not hash to"
                    " its recorded sha256"
                )
            checkpoints[role] = census
        return cls(checkpoints)


def _read_header(path: Path) -> dict[str, TensorRecord]:
    """Returns the tensors a ``.safetensors`` file's header declares."""
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ArtifactError(f"{path} is too short to be a safetensors file")
        (length,) = struct.unpack("<Q", prefix)
        if length > _HEADER_CAP:
            raise ArtifactError(
                f"{path}: safetensors header of {length} bytes is past the"
                f" {_HEADER_CAP}-byte cap"
            )
        raw = f.read(length)
    if len(raw) != length:
        raise ArtifactError(f"{path}: truncated safetensors header")
    try:
        header = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ArtifactError(f"{path}: malformed safetensors header: {e}") from e
    if not isinstance(header, dict):
        raise ArtifactError(f"{path}: safetensors header must be an object")
    tensors: dict[str, TensorRecord] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if "\t" in name or "\n" in name or "\r" in name:
            raise ArtifactError(
                f"{path}: tensor name {name!r} holds a tab or line break,"
                " which the weight census cannot record"
            )
        dtype = entry.get("dtype") if isinstance(entry, dict) else None
        shape = entry.get("shape") if isinstance(entry, dict) else None
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not all(
                isinstance(d, int) and not isinstance(d, bool) and d >= 0
                for d in shape
            )
        ):
            raise ArtifactError(
                f"{path}: tensor {name!r} has a malformed dtype or shape"
            )
        tensors[name] = TensorRecord(dtype, tuple(shape))
    return tensors
