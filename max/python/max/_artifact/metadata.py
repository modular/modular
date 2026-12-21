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
"""Provenance and integrity metadata stored in ``metadata.json``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .codec import ref_from_dict, ref_to_dict
from .value_types import ArtifactError, HuggingFaceRef, JsonValue

ARTIFACT_VERSION = 7
"""The artifact format version written at export and required at load.

An artifact of another version is re-exported, not read.
:data:`FORMAT_CHANGES` says what each version changed.
"""

FORMAT_CHANGES: Mapping[int, str] = {
    2: (
        "engine_config records the parallel layout, the capture limits and"
        " the speculative facts, and the overlap helpers are model roles"
    ),
    3: "each KV cache records the dispatch descriptor an engine boots with",
    4: (
        "the fast-tokenizer tables live in the artifact, beside the LICENSE"
        " and README.md every artifact carries"
    ),
    5: (
        "engine_config's capture limits drop max_batch_size: graphs without"
        " step limits capture every batch size"
    ),
    6: (
        "weight_loader can name a stage's graph's weights per stage, and"
        " stages that compile to one program share its MEF"
    ),
    7: (
        "decoder heads name their output leaves logits and tap declarations,"
        " and a decoder takes logit_rows or no row input where it took"
        " return_n_logits"
    ),
}
"""What each artifact format version changed, keyed by version.

A bump adds its entry, so a refused artifact's message names every change
since the version it was exported in. The Mach engine and the orchestrator
keep the same table.
"""


def check_format_version(
    where: object, metadata: ArtifactMetadata, max_version: str
) -> None:
    """Refuses an artifact of another format version, saying why.

    Args:
        where: The artifact, as the message names it.
        metadata: The artifact's metadata.
        max_version: The version of the MAX reading it.

    Raises:
        ArtifactError: If the artifact is not of :data:`ARTIFACT_VERSION`.
    """
    version = metadata.artifact_version
    if version == ARTIFACT_VERSION:
        return
    current = f"this MAX ({max_version}, format {ARTIFACT_VERSION})"
    exported = (
        f"{where} was exported by MAX {metadata.max_version} in artifact"
        f" format {version}"
    )
    if version > ARTIFACT_VERSION:
        raise ArtifactError(
            f"{exported}, which {current} cannot read. Upgrade MAX, or export"
            " the artifact with this version."
        )
    changes = "; ".join(
        FORMAT_CHANGES[v]
        for v in range(version + 1, ARTIFACT_VERSION + 1)
        if v in FORMAT_CHANGES
    )
    raise ArtifactError(
        f"{exported}. The artifact format has changed significantly since,"
        f" and {current} reads only the new one: {changes}. Regenerate the"
        " artifact with `max export` from this version of MAX."
    )


@dataclass(frozen=True)
class ArtifactMetadata:
    """Where an artifact came from and the checksums of its files.

    The MAX version is recorded for provenance and error messages only.
    Artifacts are only guaranteed to load on the build that exported them.
    """

    artifact_version: int
    """The artifact format version, :data:`ARTIFACT_VERSION` to load."""

    model_sources: Sequence[HuggingFaceRef]
    """Every Hugging Face reference used by the artifact's components."""

    max_version: str
    """The MAX version that exported the artifact."""

    export_time: str
    """The ISO-8601 UTC time of the export."""

    host_system: str
    """The OS of the exporting host, from :func:`platform.system`."""

    host_machine: str
    """The CPU architecture of the exporting host, from :func:`platform.machine`.

    This can differ from the target the compiled model runs on.
    """

    files: Mapping[str, str]
    """Maps file names to their hex sha256 checksums."""

    export_inputs: Mapping[str, JsonValue] | None = None
    """The settings the export ran with, or ``None`` if none were recorded."""

    def to_dict(self) -> dict[str, JsonValue]:
        """Returns the JSON form of the metadata."""
        return {
            "artifact_version": self.artifact_version,
            "model_sources": [ref_to_dict(ref) for ref in self.model_sources],
            "max_version": self.max_version,
            "export_time": self.export_time,
            "host": {"system": self.host_system, "machine": self.host_machine},
            "files": dict(self.files),
            "export_inputs": dict(self.export_inputs)
            if self.export_inputs is not None
            else None,
        }

    @classmethod
    def from_dict(cls, value: JsonValue) -> ArtifactMetadata:
        """Parses the JSON form written by :meth:`to_dict`.

        Args:
            value: The parsed contents of ``metadata.json``.

        Returns:
            The metadata.

        Raises:
            ArtifactError: If a field is missing or has the wrong type.
        """
        data = _expect_dict(value, "metadata")
        artifact_version = data.get("artifact_version")
        if not isinstance(artifact_version, int):
            raise ArtifactError("metadata: artifact_version must be an integer")
        host = _expect_dict(data.get("host"), "host")
        model_sources = data.get("model_sources")
        if not isinstance(model_sources, list):
            raise ArtifactError("metadata: model_sources must be a list")
        files = _expect_dict(data.get("files"), "files")
        if not all(isinstance(v, str) for v in files.values()):
            raise ArtifactError("metadata: file checksums must be strings")
        export_inputs = data.get("export_inputs")
        if export_inputs is not None and not isinstance(export_inputs, dict):
            raise ArtifactError("metadata: export_inputs must be an object")
        return cls(
            artifact_version=artifact_version,
            model_sources=tuple(ref_from_dict(ref) for ref in model_sources),
            max_version=_expect_str(data, "max_version"),
            export_time=_expect_str(data, "export_time"),
            host_system=_expect_str(host, "system"),
            host_machine=_expect_str(host, "machine"),
            files={k: str(v) for k, v in files.items()},
            export_inputs=export_inputs,
        )


def _expect_dict(value: JsonValue, name: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ArtifactError(f"metadata: {name} must be an object")
    return value


def _expect_str(data: Mapping[str, JsonValue], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise ArtifactError(f"metadata: {key} must be a string")
    return value
