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
"""The ``model`` component: a pipeline's compiled graphs, one MEF per role."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from max.tensor.compilation import CompiledCallable
from typing_extensions import Self

from .codec import prefix_files
from .value_types import ArtifactError, ArtifactFile, ArtifactType


@dataclass(frozen=True)
class PipelineModules:
    """A pipeline's compiled graphs, keyed by role.

    Each role's graph is a
    :class:`~max.tensor.compilation.CompiledCallable` whose MEF holds
    only that graph. Each role's files are stored under a directory named
    after the role, such as ``decoder/model.mef``. ``max export`` compiles
    each role on its own so that every MEF holds one graph.

    An artifact of a decoder cut into pipeline stages holds a list of graphs
    for a role whose graph is each stage's own, such as the decoder: one
    entry per stage, in stage order, with the stage's files under
    ``<role>/stage-<index>/``.

    Args:
        roles: Each role's compiled graph, such as a pipeline's
            ``compiled_modules``.
        stage_graphs: Each stage's own graph of a role, keyed by role, or
            ``None`` for a stage that does not run the role.

    Raises:
        ArtifactError: If there are no graphs, a role is in both mappings,
            or the stage lists are not one length of two or more.
    """

    roles: Mapping[str, CompiledCallable[..., Any]]
    stage_graphs: Mapping[
        str, tuple[CompiledCallable[..., Any] | None, ...]
    ] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.roles and not self.stage_graphs:
            raise ArtifactError("no graphs are registered by role")
        if both := sorted(self.roles.keys() & self.stage_graphs.keys()):
            raise ArtifactError(f"roles {both} have one graph and stage graphs")
        stages = {len(graphs) for graphs in self.stage_graphs.values()}
        if len(stages) > 1 or any(n < 2 for n in stages):
            raise ArtifactError(
                "every role's stage graphs list the same two or more stages,"
                f" not {sorted(stages)}"
            )

    def __serialize__(self) -> Mapping[str, ArtifactType]:
        """Returns each role's serialized callable.

        Raises:
            ArtifactError: If a role's MEF holds other graphs too.
        """
        serialized: dict[str, ArtifactType] = {
            role: prefix_files(compiled.__serialize__(), role)
            for role, compiled in self.roles.items()
        }
        for role, graphs in self.stage_graphs.items():
            stages: list[ArtifactType] = []
            # The first stage holding each MEF, by the writer that writes it.
            homes: dict[object, int] = {}
            for i, graph in enumerate(graphs):
                if graph is None:
                    stages.append(None)
                    continue
                entry = graph.__serialize__()
                mef = entry["mef"]
                assert isinstance(mef, ArtifactFile)
                home = homes.setdefault(mef.content, i)
                stages.append(prefix_files(entry, f"{role}/stage-{home}"))
            serialized[role] = stages
        return dict(sorted(serialized.items()))

    @classmethod
    def __deserialize__(cls, value: Mapping[str, ArtifactType]) -> Self:
        """Rebuilds the graphs written by :meth:`__serialize__`.

        Raises:
            ArtifactError: If a field is malformed.
        """
        roles: dict[str, CompiledCallable[..., Any]] = {}
        stage_graphs: dict[
            str, tuple[CompiledCallable[..., Any] | None, ...]
        ] = {}
        for role, raw in value.items():
            if isinstance(raw, list):
                stage_graphs[role] = tuple(
                    None if graph is None else _graph(graph, f"{role}[{i}]")
                    for i, graph in enumerate(raw)
                )
            else:
                roles[role] = _graph(raw, role)
        return cls(roles, stage_graphs)


def _graph(raw: ArtifactType, where: str) -> CompiledCallable[..., Any]:
    if not isinstance(raw, Mapping):
        raise ArtifactError(f"{where} must be an object")
    return CompiledCallable.__deserialize__(raw)
