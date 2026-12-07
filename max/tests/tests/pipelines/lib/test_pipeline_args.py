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
"""Tests for the flat-kwargs -> PipelineArgs -> PipelineConfig path.

The serve entrypoint parses CLI flags into ``PipelineArgs``
(``from_flat_kwargs``) and later constructs the config for the model worker
(``PipelineConfig.from_args``). Any runtime field dropped along that path is
silently reset to its default in the worker, so CLI flags appear accepted but
never take effect.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from pathlib import Path
from types import UnionType
from typing import (
    Annotated,
    Any,
    Literal,
    Union,
    get_args,
    get_origin,
)

import click
import click.testing
import cyclopts
import pytest
import yaml
from cyclopts import Parameter
from max._entrypoints.cli.config import pipeline_config_options
from max.config import ConfigModel
from max.experimental.cascade.deployment.context_config import ContextConfig
from max.pipelines.lib import PipelineArgs, PipelineConfig, ProfilingConfig
from max.pipelines.lib.config.model_config import MAXModelConfig
from max.pipelines.lib.model_manifest import ModelManifest
from max.pipelines.lib.pipeline_args import (
    _FLAT_KWARG_SUBTREES,
    _SHARED_CONFIG_FIELDS,
    _CycloptsPipelineArgs,
    _flatten_set_fields,
)
from max.pipelines.lib.pipeline_runtime_config import PipelineRuntimeConfig
from max.pipelines.sampling import ToolCallPolicy
from max.pipelines.speculative.config import SpeculativeConfig
from pydantic import ValidationError

# Consumed by the CLI, or by ``from_flat_kwargs`` before its unmatched-kwargs
# check, so they need no field to route to.
_CLI_ONLY_FLAGS = frozenset(
    {"devices", "draft_devices", "config_file", "models"}
)


def test_every_cli_flag_routes_to_a_known_destination() -> None:
    """Every flag the CLI generates must have somewhere to land.

    The CLI's list of flattened config models and ``_FLAT_KWARG_SUBTREES``
    are both maintained by hand; drift leaves a flag with no destination.
    """

    @click.command()
    @pipeline_config_options
    def cli(**kwargs) -> None: ...

    flags = {param.name for param in cli.params if param.name}

    destinations = set(PipelineArgs.model_fields)
    for _path, config_class in _FLAT_KWARG_SUBTREES:
        destinations |= {
            field.alias or name
            for name, field in config_class.model_fields.items()
        }
    destinations |= {f"draft_{field}" for field in MAXModelConfig.model_fields}

    unroutable = flags - destinations - _CLI_ONLY_FLAGS
    assert not unroutable, (
        f"CLI flags with no routing destination: {sorted(unroutable)}. "
        "Register the owning config model in _FLAT_KWARG_SUBTREES "
        "(max/python/max/pipelines/lib/pipeline_args.py) so these flags "
        "reconcile with a config file's nested section."
    )


def test_kernel_trace_limits_have_no_cli_flag() -> None:
    """They are set only from a config file's ``profiling`` section."""

    @click.command()
    @pipeline_config_options
    def cli(**kwargs) -> None: ...

    limits = {f for f in ProfilingConfig.model_fields if "kernel_trace" in f}
    assert len(limits) == 4
    assert not limits & {param.name for param in cli.params}


def test_from_args_threads_runtime_flags() -> None:
    args = PipelineArgs(
        runtime=PipelineRuntimeConfig(execute_empty_batches=True)
    )
    config = PipelineConfig.from_args(args)
    assert config.runtime.execute_empty_batches is True


def test_runtime_flags_survive_flat_kwargs_path() -> None:
    # Non-default values for the fields this test guards, spelled the way
    # the CLI passes them (flat).
    config = PipelineConfig.from_args(
        PipelineArgs.from_flat_kwargs(execute_empty_batches=True)
    )
    assert config.runtime.execute_empty_batches is True


def test_context_parallel_flags_survive_flat_kwargs_path() -> None:
    config = PipelineConfig.from_args(
        PipelineArgs.from_flat_kwargs(
            decode_context_parallel_degree=4,
            decode_context_parallel_interleave=128,
            prefill_context_parallel=True,
        )
    )
    assert config.model.decode_context_parallel_degree == 4
    assert config.model.decode_context_parallel_interleave == 128
    assert config.model.prefill_context_parallel is True


def test_sampling_flags_survive_flat_kwargs_path() -> None:
    # gen-mef passes enable_structured_output as a flat kwarg at
    # construction; dropping it on this path would silently export a
    # grammar-incapable sampler MEF.
    config = PipelineConfig.from_args(
        PipelineArgs.from_flat_kwargs(enable_structured_output=True)
    )
    assert config.sampling.enable_structured_output is True


def test_cascade_field_round_trips_through_flat_kwargs() -> None:
    # ``--cascade`` is a top-level PipelineArgs bool surfaced by the serve
    # CLI; it must survive the flat-kwargs path so ``cli_serve`` can branch on
    # ``pipeline_args.cascade``.
    assert PipelineArgs.from_flat_kwargs(cascade=False).cascade is False
    assert PipelineArgs.from_flat_kwargs(cascade=True).cascade is True


def test_tokenizer_impl_reaches_the_pipeline_config() -> None:
    # Standard serving reads it off the config the tokenizer is built from;
    # dropping it would silently serve the HuggingFace tokenizer.
    config = PipelineConfig.from_args(
        PipelineArgs.from_flat_kwargs(tokenizer_impl="pkg.module:Encoder")
    )
    assert config.tokenizer_impl == "pkg.module:Encoder"
    assert PipelineConfig.from_args(PipelineArgs()).tokenizer_impl is None


def test_cascade_skips_huggingface_manifest_probe() -> None:
    # Cascade accepts Cascade-only model paths (e.g. ``echo:``) that the
    # HuggingFace manifest probe rejects. With ``--cascade`` set, the probe
    # must be skipped so ``from_flat_kwargs`` does not fail before the serve
    # entrypoint can forward to Cascade.
    with pytest.raises(ValueError):
        PipelineArgs.from_flat_kwargs(model_path="echo:org/some-model")
    args = PipelineArgs.from_flat_kwargs(
        cascade=True, model_path="echo:org/some-model"
    )
    assert args.cascade is True
    assert args.model_path == "echo:org/some-model"


def test_empty_models_kwarg_is_not_a_manifest_override() -> None:
    # The CLI generates a --models flag from PipelineConfig's models field,
    # so every invocation carries an empty-manifest default. It must not be
    # taken as an explicit manifest override, or every CLI serve/generate
    # produces an empty-manifest config (regression: smoke tests failed at
    # startup with "Cannot determine architecture name: manifest is empty").
    args = PipelineArgs.from_flat_kwargs(models={}, max_batch_size=2)
    assert args._manifest_override is None
    assert PipelineArgs(models=ModelManifest())._manifest_override is None


# One case per generated flag, so new flags are covered the day they land: the
# file value survives, an explicit CLI value wins, a sibling stays untouched.

# Fields the matrix does not drive, and why.
_MATRIX_SKIP = {
    "kv_connector_config": "dict-valued: a merge policy, not precedence",
    "denoising_cache": "a subtree, driven via its own dotted path",
    "enable_lora": "enables its subtree; presence is the signal",
    "first_block_caching": (
        "mutually exclusive with taylorseer, the sibling the matrix would "
        "pair it with"
    ),
    "speculative_method": "enables its subtree; presence is the signal",
}


def _values(annotation: Any) -> list[Any]:
    """Two distinct scalar values, or ``[]`` if none can be derived."""
    if get_origin(annotation) in (Union, UnionType):
        inner = [a for a in get_args(annotation) if a is not type(None)]
        annotation = inner[0] if len(inner) == 1 else annotation
    if annotation is bool:
        return [True, False]
    if annotation is int:
        return [3, 7]
    if annotation is float:
        return [0.25, 0.5]
    if annotation is str:
        return ["alpha", "beta"]
    if get_origin(annotation) is Literal:
        return list(get_args(annotation))[:2]
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return list(annotation)[:2]
    return []


# Subtrees PipelineArgs drops unless their enabling field is set.
_ENABLERS: dict[str, dict[str, Any]] = {
    "lora": {"enable_lora": True},
    "speculative": {
        "speculative_method": _values(
            SpeculativeConfig.model_fields["speculative_method"].annotation
        )[0]
    },
}


def _cases() -> list[tuple[str, type[ConfigModel], str, Any, Any]]:
    cases: list[tuple[str, type[ConfigModel], str, Any, Any]] = []
    for path, config_class in _FLAT_KWARG_SUBTREES:
        for field, info in config_class.model_fields.items():
            if field in _SHARED_CONFIG_FIELDS or field in _MATRIX_SKIP:
                continue
            values = _values(info.annotation)
            if len(values) < 2:
                continue
            if values[0] == info.get_default(call_default_factory=True):
                # Else the config-file assertion just reads the default.
                values.reverse()
            try:  # Keep only values the owning model accepts.
                for value in values:
                    config_class(**{field: value})
            except ValidationError:
                continue
            cases.append((path, config_class, field, *values))
    return cases


_CASES = _cases()


# A neighbour per subtree, to prove an override leaves it alone.
_SIBLINGS: dict[str, list[tuple[str, Any]]] = {}
for _path, _cls, _field, _from_file, _ in _CASES:
    _SIBLINGS.setdefault(_path, []).append((_field, _from_file))


def test_precedence_matrix_covers_every_subtree() -> None:
    """A subtree contributing no case would silently lose all its coverage."""
    assert {path for path, *_ in _CASES} == {
        path for path, _cls in _FLAT_KWARG_SUBTREES
    }, (
        "subtrees with no case: "
        f"{sorted({p for p, _c in _FLAT_KWARG_SUBTREES} - {p for p, *_ in _CASES})}"
    )


@pytest.mark.parametrize(
    ("path", "config_class", "field", "from_file", "from_cli"),
    _CASES,
    ids=[f"{path}.{field}" for path, _c, field, _a, _b in _CASES],
)
def test_config_file_value_survives_and_cli_overrides_it(
    tmp_path: Path,
    path: str,
    config_class: type[ConfigModel],
    field: str,
    from_file: Any,
    from_cli: Any,
) -> None:
    def as_yaml(value: Any) -> Any:
        return value.value if isinstance(value, Enum) else value

    sibling = next(((f, v) for f, v in _SIBLINGS[path] if f != field), None)
    section: dict[str, Any] = dict(_ENABLERS.get(path, {}))
    section[field] = as_yaml(from_file)
    if sibling is not None:
        section[sibling[0]] = as_yaml(sibling[1])
    nested: Any = section
    for part in reversed(path.split(".")):
        nested = {part: nested}
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(nested), encoding="utf-8")

    def routed(read: str, /, **cli: Any) -> Any:
        target: Any = PipelineArgs.from_flat_kwargs(
            config_file=str(recipe), **cli
        )
        for part in path.split("."):
            target = getattr(target, part)
        return getattr(target, read)

    def stored(read: str, value: Any) -> Any:
        return getattr(config_class(**{read: value}), read)

    assert stored(field, from_file) != stored(field, from_cli), (
        "candidates are indistinguishable once stored, so neither assertion "
        "below can observe routing"
    )
    assert routed(field) == stored(field, from_file)
    assert routed(field, **{field: from_cli}) == stored(field, from_cli)
    if sibling is not None:
        assert routed(sibling[0], **{field: from_cli}) == stored(
            sibling[0], sibling[1]
        ), "a CLI flag reset a sibling field set in the config file"


_FROM_ARGS_REBUILT = ("profiling", "runtime", "sampling")

# Fields ``from_args`` checks against the resolved architecture, which a config
# with no model doesn't have.
_FROM_ARGS_SKIP = {"eager"}

_FROM_ARGS_CASES = [
    (path, config_class, field, value)
    for path, config_class, field, value, _ in _CASES
    if path in _FROM_ARGS_REBUILT and field not in _FROM_ARGS_SKIP
]


@pytest.mark.parametrize(
    ("path", "config_class", "field", "value"),
    _FROM_ARGS_CASES,
    ids=[f"{path}.{field}" for path, _c, field, _v in _FROM_ARGS_CASES],
)
def test_from_args_preserves_every_explicitly_set_field(
    path: str, config_class: type[ConfigModel], field: str, value: Any
) -> None:
    """Every explicitly-set field must survive ``PipelineConfig.from_args``.

    Regression guard for the kadabra-v5 incident (ENABLE-2881): ``from_args``
    rebuilt ``SamplingConfig`` from a hand-picked field list that omitted the
    tool-call policy field, so production served with it reset to its default
    and ``tool_choice="required"`` was grammar-forced. Sweeping ``model_fields``
    covers future fields the day they are added.
    """
    config = PipelineConfig.from_args(
        PipelineArgs.from_flat_kwargs(**{field: value})
    )
    expected = getattr(config_class(**{field: value}), field)
    assert getattr(getattr(config, path), field) == expected, (
        f"{path}.{field} was set via CLI flat kwargs but reset by "
        "PipelineConfig.from_args — the worker would serve with the default"
    )


def test_tool_call_policy_reaches_worker_config() -> None:
    """The exact field production lost; kept explicit so the incident's
    reproducer survives even if the matrix's value derivation changes."""
    config = PipelineConfig.from_args(
        PipelineArgs.from_flat_kwargs(
            tool_call_policy=ToolCallPolicy.FORCE_UNCONSTRAINED
        )
    )
    assert (
        config.sampling.tool_call_policy is ToolCallPolicy.FORCE_UNCONSTRAINED
    )


def test_pipeline_args_surface_is_frozen() -> None:
    """Top-level fields are fixed at construction; assignment raises."""
    args = PipelineArgs(max_length=128)
    field = "max_length"
    with pytest.raises(ValidationError, match="frozen"):
        setattr(args, field, 256)


def test_model_copy_preserves_model_fields_set() -> None:
    """Pins the ``model_copy`` invariant internal callers depend on: updated
    keys are marked set and untouched fields stay unset, because
    ``PipelineConfig.from_args`` rebuilds sub-configs from ``model_fields_set``.
    """
    args = PipelineArgs(max_length=128)
    copied = args.model_copy(update={"max_length": 512})
    assert copied.max_length == 512
    assert args.max_length == 128
    assert "max_length" in copied.model_fields_set
    assert "model_path" not in copied.model_fields_set


def test_private_attrs_stay_assignable() -> None:
    """Callers set ``_weights_repo_id`` post-construction; frozen only
    guards declared fields, not private attributes.
    """
    args = PipelineArgs()
    args._weights_repo_id = "org/weights-repo"
    assert args._weights_repo_id == "org/weights-repo"


def test_cyclopts_flat_binding_constructs_a_new_instance() -> None:
    """The cascade CLI binds PipelineArgs with ``Parameter(name="*")`` and a
    default instance; cyclopts must build a fresh instance from parsed flags
    (the constructor path) rather than mutating the default in place.
    """
    app = cyclopts.App(name="probe", help_formatter="plain")
    default_args = PipelineArgs()
    received: list[PipelineArgs] = []

    @app.default
    def probe(
        pipeline_args: Annotated[
            PipelineArgs, Parameter(name="*")
        ] = default_args,
    ) -> None:
        received.append(pipeline_args)

    try:
        app(["--model-path", "org/some-model", "--max-length", "1234"])
    except SystemExit as e:  # cyclopts may exit(0) after a command
        if e.code:
            raise

    (args,) = received
    assert args is not default_args
    assert args.model_path == "org/some-model"
    assert args.max_length == 1234
    assert default_args.model_path == ""
    assert default_args.max_length is None


@pytest.mark.parametrize(
    ("flag", "field"),
    [
        ("--use-dummy-weights", "header_only_weights"),
        ("--draft-use-dummy-weights", "draft_header_only_weights"),
    ],
)
def test_use_dummy_weights_flag_routes_to_header_only_weights(
    flag: str, field: str
) -> None:
    """The user-facing flag names the effect; the field names the mechanism."""
    seen: dict[str, Any] = {}

    @click.command()
    @pipeline_config_options
    def cli(**kwargs) -> None:
        seen.update(kwargs)

    result = click.testing.CliRunner().invoke(cli, [flag])
    assert result.exit_code == 0, result.output
    assert seen[field] is True
    assert "header_only_weights" not in {
        opt.lstrip("-").replace("-", "_")
        for param in cli.params
        for opt in param.opts
    }


def _cyclopts_probe(argv: list[str]) -> _CycloptsPipelineArgs:
    """Parses ``argv`` the way the Cascade serve CLI binds its flags."""
    app = cyclopts.App(name="probe", help_formatter="plain")
    received: list[_CycloptsPipelineArgs] = []

    @app.default
    def probe(
        pipeline_args: Annotated[
            _CycloptsPipelineArgs, Parameter(name="*")
        ] = _CycloptsPipelineArgs(),  # noqa: B008
    ) -> None:
        received.append(pipeline_args)

    try:
        app(argv)
    except SystemExit as e:  # cyclopts may exit(0) after a command
        if e.code:
            raise
    (args,) = received
    return args


@pytest.mark.parametrize(
    ("argv", "check"),
    [
        pytest.param(
            ["--max-batch-size", "4"],
            lambda a: a.runtime.max_batch_size == 4,
            id="runtime",
        ),
        pytest.param(
            ["--kv-cache-page-size", "128"],
            lambda a: a.kv_cache.kv_cache_page_size == 128,
            id="kv-cache",
        ),
        pytest.param(
            [
                "--speculative-method",
                "eagle",
                "--num-speculative-tokens",
                "4",
            ],
            lambda a: (
                _flatten_set_fields(a)
                == {"speculative_method": "eagle", "num_speculative_tokens": 4}
            ),
            id="speculative",
        ),
        pytest.param(
            ["--enable-lora"],
            lambda a: a.lora is not None and a.lora.enable_lora,
            id="lora",
        ),
        pytest.param(
            ["--draft-model-path", "org/tiny-draft"],
            lambda a: (
                a.draft_model is not None
                and a.draft_model.model_path == "org/tiny-draft"
            ),
            id="draft-model",
        ),
        pytest.param(
            ["--draft-devices", "gpu:1"],
            lambda a: (
                a.draft_model is not None
                and [d.id for d in a.draft_model.device_specs] == [1]
            ),
            id="draft-devices",
        ),
        pytest.param(
            ["--draft-use-dummy-weights"],
            lambda a: (
                a.draft_model is not None and a.draft_model.header_only_weights
            ),
            id="draft-use-dummy-weights",
        ),
        pytest.param(
            ["--model", "org/some-model"],
            lambda a: a.model_path == "org/some-model",
            id="model-alias",
        ),
        pytest.param(
            ["--use-dummy-weights"],
            lambda a: a.header_only_weights,
            id="use-dummy-weights",
        ),
        pytest.param(
            ["--devices", "gpu:0"],
            lambda a: [d.id for d in a.device_specs] == [0],
            id="devices-alias",
        ),
    ],
)
def test_cyclopts_flat_flags_parse(
    argv: list[str], check: Callable[[_CycloptsPipelineArgs], bool]
) -> None:
    """Each flattened flag family parses into the right PipelineArgs field.

    The cascade CLI flattens the nested sub-configs (``runtime``,
    ``kv_cache``, ``speculative``, ``lora``, ``draft_model``) so their
    flags match ``max serve``'s flat spellings.
    """
    assert check(_cyclopts_probe(argv))


def test_cyclopts_probe_needs_no_network() -> None:
    """The cascade entrypoint rebuilds with cascade=True, so a plain argv
    with a model path must not probe HuggingFace: the dummy and echo
    pipelines the entrypoint documents have no repo to probe.
    """

    args = _cyclopts_probe(["--model-path", "dummy_textgen"])
    rebuilt = PipelineArgs.from_flat_kwargs(
        **{**_flatten_set_fields(args), "cascade": True}
    )
    assert rebuilt.model_path == "dummy_textgen"


def test_flatten_set_fields_round_trips_parsed_flags() -> None:
    """_flatten_set_fields emits exactly the supplied flags as flat kwargs,
    so from_flat_kwargs rebuilds the instance with max serve semantics.
    """

    args = _cyclopts_probe(
        [
            "--model-path",
            "org/some-model",
            "--max-batch-size",
            "4",
            # Skips HuggingFace manifest probing, as the real cascade
            # entrypoint does: the probe needs network access.
            "--cascade",
        ]
    )
    flat = _flatten_set_fields(args)
    assert flat == {
        "model_path": "org/some-model",
        "max_batch_size": 4,
        "cascade": True,
    }

    rebuilt = PipelineArgs.from_flat_kwargs(**flat)
    assert rebuilt.model_path == "org/some-model"
    assert rebuilt.runtime.max_batch_size == 4


@pytest.mark.parametrize("width", ["5", "3,5"])
def test_click_and_cyclopts_paths_agree(width: str) -> None:
    """The same argv must produce equal PipelineArgs through the click
    ``max serve`` path and the cascade cyclopts path.

    The click path parses flags into flat kwargs and builds via
    ``from_flat_kwargs``. The cascade path parses with cyclopts, then
    rebuilds via ``_flatten_set_fields`` + ``from_flat_kwargs``. Flag-name
    parity without behavioral parity would silently change semantics.
    """

    argv = [
        "--model-path",
        "org/some-model",
        "--max-batch-size",
        "4",
        "--kv-cache-page-size",
        "128",
        "--max-length",
        "4096",
        "--speculative-method",
        "mtp",
        "--num-speculative-tokens",
        width,
    ]

    seen: dict[str, Any] = {}

    @click.command()
    @pipeline_config_options
    def cli(**kwargs) -> None:
        seen.update(kwargs)

    result = click.testing.CliRunner().invoke(cli, argv)
    assert result.exit_code == 0, result.output
    # ``--cascade`` is a dedicated click option on ``max serve``, not a
    # config field, so the click side sets it directly. It skips the
    # HuggingFace manifest probe, which needs network access.
    seen["cascade"] = True
    click_args = PipelineArgs.from_flat_kwargs(**seen)

    cascade_args = PipelineArgs.from_flat_kwargs(
        **_flatten_set_fields(_cyclopts_probe([*argv, "--cascade"]))
    )

    assert click_args == cascade_args
    assert cascade_args.speculative is not None
    assert cascade_args.speculative.num_speculative_tokens == 5
    assert cascade_args.speculative.adaptive_verify_widths == (
        (3, 5) if width == "3,5" else None
    )


@pytest.mark.parametrize(
    ("spec_flags", "k", "floor"),
    [
        ([], 5, 1),
        (["--num-speculative-tokens", "3,7"], 7, 1),
        (["--adaptive-speculative-min-batch-size", "2"], 5, 2),
    ],
)
def test_click_and_cyclopts_paths_agree_with_config_file(
    tmp_path: Path,
    spec_flags: list[str],
    k: int,
    floor: int,
) -> None:
    """A PipelineConfig-shaped recipe merges identically through both paths.

    The cascade CLI must not route ``--config-file`` into the PipelineArgs
    constructor: the ConfigFileModel validator loads the YAML there, and a
    ``model:`` section fails pydantic as an extra field. The serve
    entrypoint takes the flag itself and passes it to from_flat_kwargs,
    which owns the merge. This test reproduces the entrypoint's wiring on
    both sides.
    """

    recipe = {
        "model": {
            "model_path": "org/config-model",
            "max_length": 2048,
        },
        "runtime": {
            "max_batch_size": 8,
        },
        "speculative": {
            "speculative_method": "mtp",
            "num_speculative_tokens": [5, 3, 3],
        },
    }
    config_path = tmp_path / "recipe.yaml"
    config_path.write_text(yaml.dump(recipe))

    model_flags = ["--max-batch-size", "4", *spec_flags]
    argv = [f"--config-file={config_path}", *model_flags]

    seen: dict[str, Any] = {}

    @click.command()
    @pipeline_config_options
    def cli(**kwargs) -> None:
        seen.update(kwargs)

    result = click.testing.CliRunner().invoke(cli, argv)
    assert result.exit_code == 0, result.output
    seen["cascade"] = True
    click_args = PipelineArgs.from_flat_kwargs(**seen)

    # The cascade side: --config-file is a serve() parameter, not a
    # PipelineArgs flag, so the probe sees only the model flags and the
    # entrypoint passes config_file into the rebuild.
    cascade_args = PipelineArgs.from_flat_kwargs(
        **{
            **_flatten_set_fields(_cyclopts_probe([*model_flags, "--cascade"])),
            "config_file": str(config_path),
            "cascade": True,
        }
    )

    assert click_args == cascade_args
    assert cascade_args.model_path == "org/config-model"
    assert cascade_args.max_length == 2048
    assert cascade_args.runtime.max_batch_size == 4
    assert cascade_args.speculative is not None
    assert cascade_args.speculative.num_speculative_tokens == k
    assert cascade_args.speculative.adaptive_verify_widths == (3, k)
    assert cascade_args.speculative.adaptive_speculative_min_batch_size == floor


def test_cyclopts_validates_speculative_floor_after_recipe_merge(
    tmp_path: Path,
) -> None:
    bound = _cyclopts_probe(
        [
            "--num-speculative-tokens",
            "5",
            "--adaptive-speculative-min-batch-size",
            "2",
        ]
    )
    overrides = _flatten_set_fields(bound)
    assert (
        PipelineArgs.from_flat_kwargs(**overrides, cascade=True).speculative
        is None
    )

    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("speculative:\n  speculative_method: mtp\n")
    with pytest.raises(ValidationError, match="requires a width list"):
        PipelineArgs.from_flat_kwargs(
            **overrides, config_file=str(recipe), cascade=True
        )


def test_speculative_recipe_rejects_internal_width_key(tmp_path: Path) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "speculative:\n  speculative_method: mtp\n  verify_widths: '3,5'\n"
    )
    with pytest.raises(ValidationError, match="verify_widths"):
        PipelineArgs.from_flat_kwargs(config_file=str(recipe), cascade=True)


@pytest.mark.parametrize("width", ["3,5", "nonsense"])
def test_explicit_click_width_is_validated_without_speculation(
    width: str,
) -> None:
    @click.command()
    @pipeline_config_options
    def cli(**kwargs) -> None:
        kwargs["cascade"] = True
        args = PipelineArgs.from_flat_kwargs(**kwargs)
        assert args.speculative is None

    result = click.testing.CliRunner().invoke(
        cli, ["--num-speculative-tokens", width]
    )
    if width == "nonsense":
        assert result.exit_code == 2, result.output
        assert "--num-speculative-tokens" in result.output
        assert "as a verify width" in result.output
    else:
        assert result.exit_code == 0, result.output


def test_cascade_knob_aliases_parse() -> None:
    """``max serve --cascade``'s prefixed worker-pool spellings parse.

    The knobs are gated behind ``--cascade`` on the click side, which is
    where the prefix comes from; the cascade entry point accepts both
    spellings so a ``max serve --cascade`` command line can be copied to
    the standalone Cascade entry point (``cascade/serve:main``) verbatim.
    """
    app = cyclopts.App(name="probe", help_formatter="plain")
    received: list[ContextConfig] = []

    @app.default
    def probe(
        context_config: Annotated[
            ContextConfig, Parameter(name="*")
        ] = ContextConfig(),  # noqa: B008
    ) -> None:
        received.append(context_config)

    try:
        app(
            [
                "--cascade-transport",
                "grpc",
                "--cascade-local-cpu-workers",
                "0",
                "--cascade-remote-cpu-workers",
                "host-a:9001",
                "--cascade-remote-gpu-workers",
                "host-b:9001",
            ]
        )
    except SystemExit as e:
        if e.code:
            raise

    (config,) = received
    assert config.transport == "grpc"
    assert config.local_cpu_workers == 0
    assert config.remote_cpu_workers == ("host-a:9001",)
    assert config.remote_gpu_workers == ("host-b:9001",)
