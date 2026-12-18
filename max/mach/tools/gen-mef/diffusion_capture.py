# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Stage-graph capture for diffusion bundle exports, agnostic to how a
component compiles.

A graph API (V2) component compiles through ``InferenceSession.load(graph)``,
which runs ``load_all`` -> ``compile_reusing_mefs`` -> ``init_all``. A
ModuleV3 (``max.nn.Module``) component compiles through ``Module.compile``,
whose ``CompiledCallable`` runs ``compile_reusing_mefs(staged.graph)`` ->
``init`` -> ``init_all``. Both paths meet at ``compile_reusing_mefs`` (the
traced graph, before any device binding) and at ``init_all`` (the weights
registry), so the capture wraps those two methods on the session class: the
graph's MEF is exported right after it compiles, and the registry is recorded
when the same artifact is initialized. Wrapping the class rather than one
session also covers a ModuleV3 component compiled without an explicit
``session=``, which falls back to a process-wide session.

An exporter drives each stage through its component's own entry point (a
constructor or ``from_dir`` that compiles, or ``Module.compile`` with the
stage's ``weights=``) while one capture is installed. The capture never
builds a stage itself, so it takes whatever arguments a component needs.

The session class, graph type and graph describer are passed
in, so the routing logic is testable without the MAX wheel.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, runtime_checkable
from unittest.mock import patch

from diffusion_manifest import GraphSignature
from typing_extensions import Self

logger = logging.getLogger(__name__)


@runtime_checkable
class _Exportable(Protocol):
    def export_mef(self, path: str) -> None: ...


class _Named(Protocol):
    @property
    def name(self) -> str: ...


class StageCapture:
    """Exports mapped stage graphs compiled while installed.

    ``graph_to_stage`` maps a graph name to its stage name, which names the
    MEF file; unmapped graphs are ignored. ``mefs``,
    ``registries``, ``signatures`` and ``externals`` are keyed by graph
    name; a signature is recorded only when ``describe`` is given, and the
    graph's declared weight names only when ``externals`` is. ``restore()``
    uninstalls.
    """

    def __init__(
        self,
        session_cls: type,
        graph_type: type[_Named],
        out_dir: Path,
        graph_to_stage: Mapping[str, str],
        describe: Callable[[_Named], GraphSignature] | None = None,
        externals: Callable[[Any], tuple[str, ...]] | None = None,
    ) -> None:
        self._graph_type = graph_type
        self._out_dir = out_dir
        self._describe = describe
        self._externals = externals
        self.graph_to_stage = graph_to_stage
        self.mefs: dict[str, Path] = {}
        self.registries: dict[str, dict[str, object]] = {}
        self.signatures: dict[str, GraphSignature] = {}
        # The weight names each graph declares, per graph name: what the
        # compiled MEF will look up in a weights registry.
        self.externals: dict[str, tuple[str, ...]] = {}
        # Keyed by id(); the artifact is held so the id cannot be reused.
        self._names: dict[int, tuple[object, str]] = {}
        self._patches = ExitStack()
        wrappers: dict[str, Callable[[Callable[..., object]], object]] = {
            "compile_reusing_mefs": self._wrap_compile,
            "init_all": self._wrap_init_all,
        }
        # TODO(bojiang): replace process-global patches with scoped export hooks.
        # Captures must not overlap or nest, including eager executor threads.
        try:
            for method, wrap in wrappers.items():
                original = getattr(session_cls, method)
                self._patches.enter_context(
                    patch.object(session_cls, method, wrap(original))
                )
        except BaseException:
            self._patches.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.restore()

    def restore(self) -> None:
        self._patches.close()

    def stage_name(self, graph_name: str) -> str:
        return self.graph_to_stage[graph_name]

    def _wrap_compile(
        self, original: Callable[..., object]
    ) -> Callable[..., object]:
        def compile_reusing_mefs(
            session: object, model: object, **kwargs: object
        ) -> object:
            t0 = time.time()
            compiled = original(session, model, **kwargs)
            if (
                isinstance(model, self._graph_type)
                and model.name in self.graph_to_stage
            ):
                assert isinstance(compiled, _Exportable)
                self._export(compiled, model.name, t0)
                if self._describe is not None:
                    self.signatures[model.name] = self._describe(model)
                if self._externals is not None:
                    self.externals[model.name] = self._externals(model)
            return compiled

        return compile_reusing_mefs

    def _wrap_init_all(
        self, original: Callable[..., object]
    ) -> Callable[..., object]:
        def init_all(
            session: object,
            compiled: object,
            *,
            weights_registry: Mapping[str, object] | None = None,
        ) -> object:
            entry = self._names.pop(id(compiled), None)
            if entry is not None and weights_registry:
                self.registries[entry[1]] = dict(weights_registry)
            return original(
                session, compiled, weights_registry=weights_registry
            )

        return init_all

    def _export(self, compiled: _Exportable, name: str, t0: float) -> None:
        mef_path = self._out_dir / f"{self.stage_name(name)}.mef"
        if mef_path in self.mefs.values():
            raise RuntimeError(
                f"stage path {str(mef_path)!r} compiled twice during capture"
            )
        logger.info("exporting %s -> %s", name, mef_path)
        compiled.export_mef(str(mef_path))
        logger.info(
            "%s: %d-byte MEF in %.1fs",
            name,
            mef_path.stat().st_size,
            time.time() - t0,
        )
        self.mefs[name] = mef_path
        self._names[id(compiled)] = (compiled, name)
