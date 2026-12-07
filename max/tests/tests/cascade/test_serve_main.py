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
"""Tests for how ``serve`` sets up the worker context."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from max.experimental.cascade import LocalRuntime, Runtime, Worker
from max.experimental.cascade.deployment.context_config import ContextConfig
from max.experimental.cascade.deployment.routing import HybridRuntime
from max.experimental.cascade.interfaces.pipeline import CascadePipeline
from max.experimental.cascade.serve import main
from max.pipelines.lib import PipelineArgs
from max.pipelines.lib.pipeline_args import _CycloptsPipelineArgs

_RUST_RUNTIME_MODULE = (
    "max.experimental.cascade.rust_runtime.local_rust_runtime"
)


class _Pipeline(CascadePipeline):
    def __init__(self, hint: str) -> None:
        self.first = Worker(deploy_hints=[hint])
        self.second = Worker(deploy_hints=["cpu"])


class _Stop(Exception):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hint", "pools"),
    [("rust", {"cpu", "gpu", "rust"}), ("gpu", {"cpu", "gpu"})],
)
async def test_serve_starts_rust_pool_for_rust_workers(
    monkeypatch: pytest.MonkeyPatch, hint: str, pools: set[str]
) -> None:
    stub = types.ModuleType(_RUST_RUNTIME_MODULE)
    monkeypatch.setattr(stub, "RustRuntime", LocalRuntime, raising=False)
    monkeypatch.setitem(sys.modules, _RUST_RUNTIME_MODULE, stub)
    runtimes: list[Runtime] = []

    async def build_pipeline(args: PipelineArgs) -> _Pipeline:
        return _Pipeline(hint)

    async def build_router(
        pipeline: _Pipeline, runtime: Runtime, emit: bool
    ) -> None:
        runtimes.append(runtime)
        raise _Stop

    monkeypatch.setattr(main, "build_pipeline", build_pipeline)
    monkeypatch.setattr(main, "build_router", build_router)
    with pytest.raises(_Stop):
        await main.serve(
            _CycloptsPipelineArgs(),
            ContextConfig(local_cpu_workers=0),
        )

    (runtime,) = runtimes
    assert isinstance(runtime, HybridRuntime)
    assert set(runtime._runtimes) == pools


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("local_cpu_workers", "local_gpu_workers", "sized"),
    [(2, None, True), (2, 0, False), (0, None, False)],
)
async def test_serve_sizes_gpu_workers_only_when_unset_and_needed(
    monkeypatch: pytest.MonkeyPatch,
    local_cpu_workers: int,
    local_gpu_workers: int | None,
    sized: bool,
) -> None:
    calls: list[PipelineArgs] = []

    def count_unique_device_specs(args: PipelineArgs) -> int:
        calls.append(args)
        return 0

    async def build_pipeline(args: PipelineArgs) -> _Pipeline:
        return _Pipeline("gpu")

    def stop(self: ContextConfig) -> None:
        raise _Stop

    monkeypatch.setattr(
        main, "count_unique_device_specs", count_unique_device_specs
    )
    monkeypatch.setattr(main, "build_pipeline", build_pipeline)
    monkeypatch.setattr(ContextConfig, "export_otlp_endpoint", stop)
    with pytest.raises(_Stop):
        await main.serve(
            _CycloptsPipelineArgs(),
            ContextConfig(
                local_cpu_workers=local_cpu_workers,
                local_gpu_workers=local_gpu_workers,
            ),
        )
    assert bool(calls) == sized


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hint", "context_config", "expected"),
    [
        # Rust workers need every worker in this process.
        ("rust", ContextConfig(), 0),
        # An explicit count is never overridden.
        ("rust", ContextConfig(local_cpu_workers=1), 1),
        # Pipelines without Rust workers keep their CPU worker subprocesses.
        ("gpu", ContextConfig(), ContextConfig().local_cpu_workers),
    ],
)
async def test_serve_defaults_cpu_workers_from_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    hint: str,
    context_config: ContextConfig,
    expected: int,
) -> None:
    seen: list[ContextConfig] = []

    async def build_pipeline(args: PipelineArgs) -> _Pipeline:
        return _Pipeline(hint)

    def stop(self: ContextConfig) -> None:
        seen.append(self)
        raise _Stop

    monkeypatch.setattr(main, "count_unique_device_specs", lambda args: 1)
    monkeypatch.setattr(main, "build_pipeline", build_pipeline)
    monkeypatch.setattr(ContextConfig, "export_otlp_endpoint", stop)
    with pytest.raises(_Stop):
        await main.serve(_CycloptsPipelineArgs(), context_config)

    (config,) = seen
    assert config.local_cpu_workers == expected


def test_config_file_flag_binds_to_serve_not_sub_configs(
    tmp_path: Path,
) -> None:
    """``--config-file`` must reach ``serve``'s own parameter.

    Every flattened ``PipelineArgs`` sub-config inherits ``config_file``
    from ``ConfigFileModel``. Without ``Parameter(parse=False)`` on those
    inherited fields, each also binds ``--config-file`` and cyclopts
    routes the token into a sub-config: a PipelineConfig-shaped recipe
    then fails validation inside that sub-config, and the flag never
    reaches the ``from_flat_kwargs`` merge in ``serve``.
    """
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "model:\n  model_path: org/config-model\n  max_length: 2048\n"
    )

    coll = main.cli.assemble_argument_collection()
    binding = [
        arg
        for arg in coll
        if "--config-file" in arg.names and arg.parameter.parse
    ]
    assert len(binding) == 1, (
        f"--config-file is bound by {len(binding)} arguments; only "
        "serve() may bind it"
    )
    assert binding[0].keys == ()

    # The real App must route the token to serve's own parameter. The
    # rebuild must merge the recipe: the model section folds into the
    # flat fields.
    bound: dict[str, object] = {}

    async def fake_deploy(
        pipeline_args: PipelineArgs,
        context_config: ContextConfig,
        host: str,
        port: int,
    ) -> None:
        bound["args"] = pipeline_args
        raise _Stop

    original = main._serve_deployed
    main._serve_deployed = fake_deploy
    try:
        with pytest.raises(_Stop):
            main.cli(
                [
                    "--model-path",
                    "org/cli-model",
                    "--config-file",
                    str(recipe),
                ]
            )
    finally:
        main._serve_deployed = original

    args = bound["args"]
    assert isinstance(args, PipelineArgs)
    assert args.model_path == "org/cli-model"
    assert args.max_length == 2048
