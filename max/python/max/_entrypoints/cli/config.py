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


"""Utilities for working with Config objects in Click."""

from __future__ import annotations

import functools
import inspect
import json
import pathlib
from collections.abc import Callable
from dataclasses import MISSING
from enum import Enum
from pathlib import Path
from types import SimpleNamespace, UnionType
from typing import (
    Any,
    Literal,
    TypeGuard,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

import click
from max.driver import DeviceSpec
from max.pipelines.diffusion.config import DenoisingCacheSettings
from max.pipelines.lib import (
    KVCacheConfig,
    LoRAConfig,
    MAXModelConfig,
    PipelineConfig,
    PipelineRuntimeConfig,
    ProfilingConfig,
    SamplingConfig,
    SpeculativeConfig,
)
from max.pipelines.speculative.adaptive_width import parse_verify_widths
from pydantic import BaseModel
from typing_extensions import ParamSpec

from .device_options import DevicesOptionType

VALID_CONFIG_TYPES = [
    str,
    bool,
    Enum,
    Path,
    DeviceSpec,
    int,
    float,
    dict,
    BaseModel,
]

_P = ParamSpec("_P")
_R = TypeVar("_R")


class JSONType(click.ParamType[Any]):
    """Click parameter type for JSON input."""

    name = "json"

    def convert(
        self,
        value: Any,
        param: click.Parameter | None,
        ctx: click.Context | None,
    ) -> Any:
        # Already-structured values need no parsing: a dict from a config file,
        # or a Pydantic model when the option's default is a model instance
        # rather than None.
        if not isinstance(value, str):
            return value
        # Auto-detect file path vs inline JSON/YAML
        if not value.lstrip().startswith(("{", "[")):
            path = Path(value)
            if path.is_file():
                import yaml

                with open(path) as f:
                    return yaml.safe_load(f)
            self.fail(f"Not valid JSON and file not found: {value}", param, ctx)
        try:
            return json.loads(value)
        except json.JSONDecodeError as e:
            self.fail(f"Invalid JSON: {e}", param, ctx)


def get_interior_type(type_hint: type | str | Any) -> type[Any]:
    interior_args = set(get_args(type_hint)) - {type(None)}
    if len(interior_args) > 1:
        raise ValueError(
            "Parsing does not currently supported Union type, with more than"
            f" one non-None type: {type_hint}"
        )

    return get_args(type_hint)[0]


def is_optional(type_hint: type | str | Any) -> bool:
    return get_origin(type_hint) in (Union, UnionType) and type(
        None
    ) in get_args(type_hint)


def is_flag(field_type: Any) -> bool:
    if field_type is bool:
        return True
    return is_optional(field_type) and get_interior_type(field_type) is bool


def validate_field_type(field_type: Any) -> bool:
    if is_optional(field_type):
        test_type = get_args(field_type)[0]
    else:
        test_type = field_type

    if get_origin(test_type) is list:
        test_type = get_interior_type(test_type)

    if get_origin(test_type) is dict:
        return True

    if get_origin(test_type) is Literal:
        return True

    for valid_type in VALID_CONFIG_TYPES:
        if valid_type == test_type:
            return True

        if get_origin(valid_type) is None and inspect.isclass(test_type):
            if issubclass(test_type, valid_type):
                return True
    raise ValueError(f"type '{test_type}' not supported in config.")


def get_field_type(field_type: Any) -> Any:
    validate_field_type(field_type)

    # Get underlying core field type, is Optional or list.
    if is_optional(field_type):
        field_type = get_interior_type(field_type)
    if get_origin(field_type) is list:
        field_type = get_interior_type(field_type)

    # Update the field_type to be format specific.
    if field_type == Path:
        field_type = click.Path(path_type=pathlib.Path)
    elif (
        get_origin(field_type) is dict
        or field_type is dict
        or (inspect.isclass(field_type) and issubclass(field_type, BaseModel))
    ):
        field_type = JSONType()
    elif get_origin(field_type) is Literal:
        field_type = click.Choice(
            [str(v) for v in get_args(field_type)], case_sensitive=False
        )
    elif inspect.isclass(field_type):
        if issubclass(field_type, Enum):
            field_type = click.Choice(list(field_type), case_sensitive=False)

    return field_type


def get_default(dataclass_field: Any) -> Any:
    if dataclass_field.default_factory != MISSING:
        default = dataclass_field.default_factory()
    elif dataclass_field.default != MISSING:
        default = dataclass_field.default
    else:
        default = None

    return default


def is_multiple(field_type: Any) -> bool:
    return get_origin(field_type) is list


# Config fields whose CLI flag is spelled differently from the field. The
# field name describes the mechanism for code that implements it; the flag
# describes the effect for a user who only needs the outcome. Keyed by the
# un-prefixed field name, so a ``draft_`` copy of the field renames too.
_RENAMED_FLAGS = {"header_only_weights": "use-dummy-weights"}


def get_normalized_flag_names(
    dataclass_field: Any, field_type: Any
) -> tuple[str, ...]:
    normalized_name = dataclass_field.name.lower().replace("_", "-")

    if dataclass_field.name == "model_path":
        return ("--model", "--model-path", dataclass_field.name)

    for field_name, flag in _RENAMED_FLAGS.items():
        if dataclass_field.name == field_name:
            normalized_name = flag
        elif dataclass_field.name.endswith(f"_{field_name}"):
            prefix = dataclass_field.name[: -len(field_name)]
            normalized_name = f"{prefix.replace('_', '-')}{flag}"
        else:
            continue
        # The trailing identifier keeps the Click parameter named after the
        # field, so the value still routes to it.
        if is_flag(field_type):
            return (
                f"--{normalized_name}/--no-{normalized_name}",
                dataclass_field.name,
            )
        return (f"--{normalized_name}", dataclass_field.name)

    if is_flag(field_type):
        return (f"--{normalized_name}/--no-{normalized_name}",)

    return (f"--{normalized_name}",)


def _parse_verify_width_option(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> int | tuple[int, ...] | None:
    if value is None:
        return None
    try:
        return parse_verify_widths(value)
    except ValueError as err:
        raise click.BadParameter(str(err), ctx=ctx, param=param) from err


def create_click_option(
    help_for_fields: dict[str, str],
    dataclass_field: Any,
    field_type: Any,
    *,
    callback: Callable[..., object] | None = None,
    hidden: bool = False,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    # Get Help text.
    help_text = help_for_fields.get(dataclass_field.name)

    # Get help field.
    return click.option(
        *get_normalized_flag_names(dataclass_field, field_type),
        show_default=False,  # Many strings include default already, and True breaks Sphinx docs
        help=help_text,
        is_flag=is_flag(field_type),
        default=get_default(dataclass_field),
        multiple=is_multiple(field_type),
        type=get_field_type(field_type),
        callback=callback,
        hidden=hidden,
    )


def get_fields_from_pydantic_model(
    cls: type[BaseModel],
) -> list[SimpleNamespace]:
    """Get fields from a Pydantic model.

    Returns a list of Field objects compatible with dataclass Field API.
    """
    # Try to import PydanticUndefined to detect unset defaults
    try:
        from pydantic import PydanticUndefined
    except ImportError:
        try:
            from pydantic_core import PydanticUndefined
        except ImportError:
            # Fallback: create a unique sentinel if we can't import it
            PydanticUndefined = type("PydanticUndefined", (), {})()

    pydantic_fields = []
    model_fields = cls.model_fields

    for field_name, field_info in model_fields.items():
        # Create a simple object that mimics dataclass Field.
        field_obj = SimpleNamespace()
        field_obj.name = field_info.alias or field_name
        field_obj.field_name = field_name

        # Extract default value from Pydantic FieldInfo
        # In Pydantic v2, field_info.default is PydanticUndefined if not set,
        # otherwise it's the actual default value (which can be None)
        default_value = getattr(field_info, "default", PydanticUndefined)
        if default_value is not PydanticUndefined:
            field_obj.default = default_value
        else:
            field_obj.default = MISSING

        # Extract default_factory
        # In Pydantic v2, default_factory is None if not set, otherwise it's the factory
        default_factory = getattr(field_info, "default_factory", None)
        if default_factory is not None:
            field_obj.default_factory = default_factory
        else:
            field_obj.default_factory = MISSING

        pydantic_fields.append(field_obj)

    return pydantic_fields


def get_config_skip_fields(cls: type[BaseModel]) -> set[str]:
    """Return config fields that should not be exposed as CLI flags."""
    skip_fields = {
        "device_specs",
        "in_dtype",
        "out_dtype",
    }
    if cls is PipelineConfig:
        skip_fields.update(
            {
                "model",
                "draft_model",
                "sampling",
                "profiling",
                "lora",
                "quant_config",
                "speculative",
                "runtime",
                # Quantize sets this when writing a checkpoint, before
                # the KV cache is built.
                "export_only",
                # max export sets this for the pipeline it builds.
                "artifact_export",
                # The fast tokenizer is declared per checkpoint, not flagged.
                "tokenizer_impl",
            }
        )
    elif cls is PipelineRuntimeConfig:
        # Skip fields that are still duplicated on PipelineConfig to avoid
        # generating duplicate CLI flags.  As fields are migrated from
        # PipelineConfig to PipelineRuntimeConfig and removed from
        # PipelineConfig, they will automatically start being generated
        # from PipelineRuntimeConfig instead.
        skip_fields.update(
            field_name
            for field_name in cls.model_fields
            if field_name in PipelineConfig.model_fields
        )
        # denoising_cache is a nested model — individual flags are
        # generated by @config_to_flag(DenoisingCacheSettings).
        skip_fields.add("denoising_cache")
    elif cls is MAXModelConfig:
        # dcp_q_replicate is graph-internal; gen-mef alone sets it.
        skip_fields.update({"kv_cache", "dcp_q_replicate"})
    elif cls is ProfilingConfig:
        # Kernel-tracing limits are set only from a config file.
        skip_fields.update(
            field_name
            for field_name in cls.model_fields
            if field_name.startswith("kernel_trace_")
        )
    skip_fields.update(
        field_name
        for field_name in cls.model_fields
        if field_name.startswith("_")
    )
    return skip_fields


def config_to_flag(
    cls: type[BaseModel],
    prefix: str | None = None,
    *,
    hidden: frozenset[str] = frozenset(),
    omitted: frozenset[str] = frozenset(),
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    options: list[tuple[str, Callable[..., Any]]] = []
    param_names: set[str] = set()
    help_text = {
        (field_info.alias or field_name): field_info.description
        for field_name, field_info in cls.model_fields.items()
        if field_info.description
    }
    field_types = get_type_hints(cls)
    skip_fields = get_config_skip_fields(cls)

    for _field in get_fields_from_pydantic_model(cls):
        # Skip config fields that are not exposed in CLI.
        if _field.field_name in skip_fields:
            continue

        original_name = _field.name
        field_type = field_types[_field.field_name]
        callback = (
            _parse_verify_width_option
            if cls is SpeculativeConfig
            and original_name == "num_speculative_tokens"
            else None
        )
        # Keep text input intact for the model to validate multi-type fields.
        if (
            is_optional(field_type)
            and str in get_args(field_type)
            and len(get_args(field_type)) > 2
        ):
            field_type = str

        if prefix:
            # Create a copy of the help text with the prefixed name
            new_name = f"{prefix}_{original_name}"

            if new_name in omitted:
                continue

            if original_name in help_text:
                help_text[new_name] = help_text[original_name]

            # Create a new Field with the modified name by copying all attributes
            from copy import copy

            modified_field = copy(_field)
            modified_field.name = new_name
            new_option = create_click_option(
                help_text,
                modified_field,
                field_type,
                callback=callback,
                hidden=new_name in hidden,
            )
            param_names.add(new_name)
        else:
            new_name = original_name
            if new_name in omitted:
                continue
            new_option = create_click_option(
                help_text,
                _field,
                field_type,
                callback=callback,
                hidden=new_name in hidden,
            )
            param_names.add(original_name)
        options.append((new_name, new_option))

    def apply_flags(func: Callable[_P, _R]) -> Callable[_P, _R]:
        @functools.wraps(func)
        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            ctx = click.get_current_context(silent=True)
            if ctx is not None and _config_file_is_set(ctx, kwargs):
                kwargs = _strip_default_params(ctx, kwargs, param_names)  # type: ignore[assignment]
            return func(*args, **kwargs)

        existing = {p.name for p in getattr(wrapped, "__click_params__", [])}
        for name, option in reversed(options):
            if name in existing:
                continue
            wrapped = option(wrapped)
            existing.add(name)
        return wrapped

    return apply_flags


def _config_file_is_set(ctx: click.Context, params: dict[str, Any]) -> bool:
    source = ctx.get_parameter_source("config_file")
    if source is None or source is click.core.ParameterSource.DEFAULT:
        return False
    return params.get("config_file") is not None


def _strip_default_params(
    ctx: click.Context,
    params: dict[str, Any],
    names: set[str],
) -> dict[str, Any]:
    # Strip Click defaults for config_to_flag fields so that
    # ConfigFileModel.load_config_file can fill them from the YAML.
    # Safe because Click defaults originate from Pydantic field defaults,
    # so for fields absent from the config file Pydantic recovers the
    # same default.
    return {
        name: value
        for name, value in params.items()
        if not (
            name in names
            and ctx.get_parameter_source(name)
            is click.core.ParameterSource.DEFAULT
        )
    }


# PipelineArgs fields whose flags pipeline_config_options declares directly
# rather than through config_to_flag.
_QUANTIZATION_PARAM_NAMES = frozenset(
    {
        "quantization_format",
        "targets",
        "error_report_dir",
        "verbose",
        "mse_sweep_scales",
        "source_format",
    }
)


def _exposed_config_names(
    cls: type[BaseModel], prefix: str = ""
) -> frozenset[str]:
    skip_fields = get_config_skip_fields(cls)
    return frozenset(
        f"{prefix}{field.alias or name}"
        for name, field in cls.model_fields.items()
        if name not in skip_fields
    )


def _prefixed(prefix: str, names: frozenset[str]) -> frozenset[str]:
    return frozenset(f"{prefix}{name}" for name in names)


_PIPELINE_CONFIG_OPTION_NAMES = _exposed_config_names(PipelineConfig)
_RUNTIME_OPTION_NAMES = _exposed_config_names(PipelineRuntimeConfig)
_MODEL_OPTION_NAMES = _exposed_config_names(MAXModelConfig)
_DRAFT_MODEL_OPTION_NAMES = _exposed_config_names(MAXModelConfig, "draft_")
_KV_CACHE_OPTION_NAMES = _exposed_config_names(KVCacheConfig)
_DENOISING_OPTION_NAMES = _exposed_config_names(DenoisingCacheSettings)
_LORA_OPTION_NAMES = _exposed_config_names(LoRAConfig)
_PROFILING_OPTION_NAMES = _exposed_config_names(ProfilingConfig)
_SAMPLING_CONFIG_OPTION_NAMES = _exposed_config_names(SamplingConfig)
_SPECULATIVE_OPTION_NAMES = _exposed_config_names(SpeculativeConfig)
_DEVICE_OPTION_NAMES = frozenset({"devices", "draft_devices"})
_ALL_SHARED_OPTION_NAMES = (
    _PIPELINE_CONFIG_OPTION_NAMES
    | _RUNTIME_OPTION_NAMES
    | _MODEL_OPTION_NAMES
    | _DRAFT_MODEL_OPTION_NAMES
    | _KV_CACHE_OPTION_NAMES
    | _DENOISING_OPTION_NAMES
    | _LORA_OPTION_NAMES
    | _PROFILING_OPTION_NAMES
    | _SAMPLING_CONFIG_OPTION_NAMES
    | _SPECULATIVE_OPTION_NAMES
    | _QUANTIZATION_PARAM_NAMES
    | _DEVICE_OPTION_NAMES
)

# Request-server options stay accepted by other commands, but hidden.
_REQUEST_SERVER_OPTION_NAMES = frozenset(
    {
        "allow_extra_request_fields",
        "allow_unsupported_logprobs",
        "ce_delay_ms",
        "dp_ce_balance_enable_dynamic_chunk_size",
        "dp_ce_balance_threshold",
        "dp_ce_balance_timeout_ms",
        "emit_reasoning_content",
        "enable_prioritize_first_decode",
        "max_queue_size_tg",
        "max_request_input_tokens",
        "min_batch_size_tg",
        "prefill_coalesce_max_held_steps",
        "prefill_coalesce_min_pending",
        "prefill_schedule_interval",
        "thinking_temperature",
    }
)
_CONTEXT_PARALLEL_OPTION_NAMES = frozenset(
    {
        "decode_context_parallel_degree",
        "decode_context_parallel_interleave",
        "prefill_context_parallel",
    }
)
_TARGET_ONLY_OPTION_NAMES = frozenset(
    {"header_only_weights", "draft_header_only_weights"}
)
_SERVE_ONLY_OPTION_NAMES = _LORA_OPTION_NAMES | {
    "hisparse_host_gb",
    "response_format_policy",
    "served_model_name",
}

# Draft model options that configure serving, media, or parallelism.
_UNPUBLISHED_DRAFT_OPTION_NAMES = _prefixed(
    "draft_",
    frozenset(
        {
            "chat_template",
            "decode_context_parallel_degree",
            "decode_context_parallel_interleave",
            "deterministic",
            "enable_echo",
            "max_diffusion_steps",
            "max_image_dimension",
            "pool_embeddings",
            "prefill_context_parallel",
            "rope_type",
            "served_model_name",
            "use_subgraphs",
            "vision_config_overrides",
        }
    ),
)
_COMMON_HIDDEN_OPTION_NAMES = frozenset({"models"})

# Encode is an embeddings-only path, so it publishes an allowlist.
_ENCODE_VISIBLE_OPTION_NAMES = frozenset(
    {
        "config_file",
        "custom_architectures",
        "devices",
        "disable_vendor_blas_fallback",
        "force",
        "force_download",
        "gpu_profiling",
        "huggingface_model_revision",
        "huggingface_weight_revision",
        "max_batch_input_tokens",
        "max_batch_size",
        "max_length",
        "model_override",
        "model_path",
        "pool_embeddings",
        "prefer_module_v3",
        "quantization_encoding",
        "section_name",
        "subfolder",
        "trust_remote_code",
        "use_experimental_kernels",
        "use_vendor_blas",
        "use_vendor_ccl",
        "weight_path",
    }
)

# Quantize compiles the export graph and publishes model and quantizer options.
_QUANTIZE_VISIBLE_OPTION_NAMES = (
    frozenset(
        {
            "config_file",
            "custom_architectures",
            "devices",
            "eager",
            "force",
            "force_download",
            "huggingface_model_revision",
            "huggingface_weight_revision",
            "model_override",
            "model_path",
            "prefer_module_v3",
            "quantization_encoding",
            "section_name",
            "subfolder",
            "task",
            "trust_remote_code",
            "weight_path",
        }
    )
    | _QUANTIZATION_PARAM_NAMES
)

_ON_THE_FLY_QUANTIZATION_OPTION_NAMES = frozenset(
    {"quantization_format", "targets"}
)
_HIDDEN_QUANTIZATION_OPTION_NAMES = (
    _QUANTIZATION_PARAM_NAMES - _ON_THE_FLY_QUANTIZATION_OPTION_NAMES
)

_GENERATE_HIDDEN_OPTION_NAMES = (
    _COMMON_HIDDEN_OPTION_NAMES
    | _HIDDEN_QUANTIZATION_OPTION_NAMES
    | _REQUEST_SERVER_OPTION_NAMES
    | _SERVE_ONLY_OPTION_NAMES
    | _TARGET_ONLY_OPTION_NAMES
    | _UNPUBLISHED_DRAFT_OPTION_NAMES
    | _CONTEXT_PARALLEL_OPTION_NAMES
    | {"hisparse_offload", "pool_embeddings"}
)

_WARM_CACHE_HIDDEN_OPTION_NAMES = (
    _COMMON_HIDDEN_OPTION_NAMES
    | _HIDDEN_QUANTIZATION_OPTION_NAMES
    | _REQUEST_SERVER_OPTION_NAMES
    | _SERVE_ONLY_OPTION_NAMES
    | _UNPUBLISHED_DRAFT_OPTION_NAMES
    | {
        "chat_template",
        "debug_verify_replay",
        "eager",
        "eager_usage_validator",
        "temperature",
        "top_k",
    }
)
_EXPORT_HIDDEN_OPTION_NAMES = (
    _COMMON_HIDDEN_OPTION_NAMES
    | _REQUEST_SERVER_OPTION_NAMES
    | (_SERVE_ONLY_OPTION_NAMES - {"hisparse_host_gb"})
    | _UNPUBLISHED_DRAFT_OPTION_NAMES
    | {
        "debug_verify_replay",
        "eager",
        "eager_usage_validator",
        "pool_embeddings",
    }
)
_SERVE_HIDDEN_OPTION_NAMES = (
    _COMMON_HIDDEN_OPTION_NAMES
    | _HIDDEN_QUANTIZATION_OPTION_NAMES
    | _TARGET_ONLY_OPTION_NAMES
    | _UNPUBLISHED_DRAFT_OPTION_NAMES
    | {"eager"}
)

_PIPELINE_OPTION_PROFILES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "encode": (
        _ALL_SHARED_OPTION_NAMES - _ENCODE_VISIBLE_OPTION_NAMES,
        frozenset(),
    ),
    "export": (_EXPORT_HIDDEN_OPTION_NAMES, frozenset()),
    # Generate registers temperature and top_k through sampling_params_options.
    "generate": (
        _GENERATE_HIDDEN_OPTION_NAMES,
        frozenset({"temperature", "top_k"}),
    ),
    "quantize": (
        _ALL_SHARED_OPTION_NAMES - _QUANTIZE_VISIBLE_OPTION_NAMES,
        frozenset(),
    ),
    "serve": (_SERVE_HIDDEN_OPTION_NAMES, frozenset()),
    "warm-cache": (_WARM_CACHE_HIDDEN_OPTION_NAMES, frozenset()),
}


@overload
def pipeline_config_options(
    func: Callable[_P, _R], *, command: str | None = None
) -> Callable[_P, _R]: ...


@overload
def pipeline_config_options(
    func: None = None, *, command: str | None = None
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]: ...


def pipeline_config_options(
    func: Callable[_P, _R] | None = None, *, command: str | None = None
) -> Callable[..., Any]:
    hidden, omitted = (
        _PIPELINE_OPTION_PROFILES[command]
        if command is not None
        else (frozenset(), frozenset())
    )
    if func is None:
        return lambda f: pipeline_config_options(f, command=command)

    quantization_format_help = (
        "On-the-fly quantization format: ``nvfp4``, ``mxfp8``, or ``mxfp4``."
        " With ``--targets``, the matching linear layers quantize inside the"
        " graph."
    )
    targets_help = (
        "Regular expression that matches each linear layer's module path, such"
        " as ``language_model.layers.0.mlp.down_proj``. The module path can"
        " differ from the checkpoint's tensor name. The matching linear layers"
        " quantize. Repeatable. Required with ``--quantization-format``."
    )
    if command == "quantize":
        quantization_format_help = (
            "On-the-fly quantization format: ``nvfp4``, ``mxfp8``, or"
            " ``mxfp4``. Defaults to ``nvfp4`` when unset. With ``--targets``,"
            " the matching linear layers quantize inside the graph."
        )
        targets_help = (
            "Regular expression that matches each linear layer's module path,"
            " such as ``language_model.layers.0.mlp.down_proj``. The module"
            " path can differ from the checkpoint's tensor name. The matching"
            " linear layers quantize. Repeatable. Required for ``max quantize``,"
            " with or without ``--quantization-format``, and can come from"
            " ``targets`` in the config file."
        )
    if command == "serve":
        artifact_note = (
            " An exported ``max export`` artifact fixes its quantization"
            " settings, so passing either flag with an artifact is an error."
        )
        quantization_format_help += artifact_note
        targets_help += artifact_note

    # The order of these decorators must be preserved - ie. PipelineConfig
    # must be applied only after KVCacheConfig, ProfilingConfig etc.
    @config_to_flag(PipelineConfig, hidden=hidden, omitted=omitted)
    @config_to_flag(PipelineRuntimeConfig, hidden=hidden, omitted=omitted)
    @config_to_flag(MAXModelConfig, hidden=hidden, omitted=omitted)
    @config_to_flag(
        MAXModelConfig, prefix="draft", hidden=hidden, omitted=omitted
    )
    @config_to_flag(KVCacheConfig, hidden=hidden, omitted=omitted)
    @config_to_flag(DenoisingCacheSettings, hidden=hidden, omitted=omitted)
    @config_to_flag(LoRAConfig, hidden=hidden, omitted=omitted)
    @config_to_flag(ProfilingConfig, hidden=hidden, omitted=omitted)
    @config_to_flag(SamplingConfig, hidden=hidden, omitted=omitted)
    @config_to_flag(SpeculativeConfig, hidden=hidden, omitted=omitted)
    @click.option(
        "--quantization-format",
        type=str,
        default=None,
        hidden="quantization_format" in hidden,
        help=quantization_format_help,
    )
    @click.option(
        "--targets",
        type=str,
        multiple=True,
        default=(),
        hidden="targets" in hidden,
        help=targets_help,
    )
    @click.option(
        "--error-report-dir",
        type=click.Path(file_okay=False, path_type=pathlib.Path),
        default=None,
        hidden="error_report_dir" in hidden,
        help=(
            "Directory for per-weight quantization error dumps from "
            "on-the-fly quantizers. Sets QuantConfig.report_error."
        ),
    )
    @click.option(
        "--verbose/--no-verbose",
        default=False,
        hidden="verbose" in hidden,
        help="Print the patched module before the on-the-fly quantizer count.",
    )
    @click.option(
        "--mse-sweep-scales/--no-mse-sweep-scales",
        default=False,
        show_default=True,
        hidden="mse_sweep_scales" in hidden,
        help=(
            "For NVFP4, search multipliers of each block's abs-max, from 0.25 to"
            " 4.0 in steps of 0.1 and always including 1.0, and keep the scale"
            " with the smallest quantization MSE. Off by default, which uses the"
            " block's own abs-max. Other formats ignore this."
        ),
    )
    @click.option(
        "--source-format",
        type=click.Choice(["bf16", "fp8"]),
        default=None,
        hidden="source_format" in hidden,
        help=(
            "Check that every targeted weight is stored as this: bf16 (native"
            " precision) or fp8 (block-scaled float8_e4m3fn with"
            " weight_scale_inv). A targeted weight stored as anything else is an"
            " error that names the layer. Optional: when omitted, each weight is"
            " handled by its own format."
        ),
    )
    @click.option(
        "--devices",
        is_flag=False,
        type=DevicesOptionType(),
        show_default=False,
        default=None,
        help=(
            "Whether to run the model on CPU (``--devices=cpu``), GPU (``--devices=gpu``),"
            " every visible GPU (``--devices=gpu:all``), or a list of GPUs"
            " (``--devices=gpu:0,1``). An ID value can be provided optionally to"
            " indicate the device ID to target. If not provided, the model or"
            " config default is used."
        ),
    )
    @click.option(
        "--draft-devices",
        is_flag=False,
        type=DevicesOptionType(),
        show_default=False,
        default=None,
        hidden="draft_devices" in hidden,
        help=(
            "Devices for the draft model in speculative decoding. "
            "If not provided, inherits from ``--devices``. "
            "Accepts the same format as ``--devices``."
        ),
    )
    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        def is_device_handle(value: Any) -> TypeGuard[str | list[int]]:
            return isinstance(value, str) or (
                isinstance(value, list)
                and all(isinstance(x, int) for x in value)
            )

        ctx = click.get_current_context(silent=True)
        if ctx is not None and _config_file_is_set(ctx, kwargs):
            # As config_to_flag does, so the config file can set them.
            for name in _QUANTIZATION_PARAM_NAMES:
                if (
                    ctx.get_parameter_source(name)
                    is click.core.ParameterSource.DEFAULT
                ):
                    kwargs.pop(name, None)

        # Remove the options from kwargs and replace with unified device_specs.
        devices = kwargs.pop("devices")
        draft_devices = kwargs.pop("draft_devices")
        assert devices is None or is_device_handle(devices)
        # Inherit draft_devices from devices if the target devices were explicit.
        if draft_devices is None and devices is not None:
            draft_devices = devices
        assert draft_devices is None or is_device_handle(draft_devices)

        # Enable virtual device mode if target is set.
        # This must happen BEFORE calling device_specs() which does validation.
        if kwargs.get("target"):
            from max.driver import (
                calculate_virtual_device_count_from_cli,
                set_virtual_device_api,
                set_virtual_device_count,
                set_virtual_device_target_arch,
            )
            from max.serve.config import parse_api_and_target_arch

            api, target_arch = parse_api_and_target_arch(
                cast(str, kwargs["target"])
            )
            set_virtual_device_api(api)
            set_virtual_device_target_arch(target_arch)
            target_devices = [] if devices is None else devices
            target_draft_devices = (
                [] if draft_devices is None else draft_devices
            )

            virtual_count = calculate_virtual_device_count_from_cli(
                target_devices, target_draft_devices
            )
            set_virtual_device_count(virtual_count)

        # The type ignores are necessary because "devices" is a str, but in
        # device_specs() we accept them as a DeviceHandle.
        if devices is not None:
            kwargs["device_specs"] = DevicesOptionType.device_specs(devices)  # type: ignore[arg-type]
        if draft_devices is not None:
            kwargs["draft_device_specs"] = DevicesOptionType.device_specs(
                draft_devices  # type: ignore[arg-type]
            )

        return func(*args, **kwargs)

    return wrapper


def sampling_params_options(func: Callable[_P, _R]) -> Callable[_P, _R]:
    @click.option(
        "--top-k",
        is_flag=False,
        type=int,
        show_default=False,
        default=None,
        help="Limits the sampling to the K most probable tokens. Defaults to the model's generation config, or -1 (all tokens) if it doesn't set one. For greedy sampling, set to 1.",
    )
    @click.option(
        "--top-p",
        is_flag=False,
        type=float,
        show_default=False,
        default=None,
        help="Only use the tokens whose cumulative probability is within the top_p threshold. This applies to the top_k tokens.",
    )
    @click.option(
        "--min-p",
        is_flag=False,
        type=float,
        show_default=False,
        default=None,
        help="Float that represents the minimum probability for a token to be considered, relative to the probability of the most likely token. Must be in [0, 1]. Set to 0 to disable this.",
    )
    @click.option(
        "--temperature",
        is_flag=False,
        type=float,
        show_default=False,
        default=None,
        help="Controls the randomness of the model's output; higher values produce more diverse responses.",
    )
    @click.option(
        "--frequency-penalty",
        is_flag=False,
        type=float,
        show_default=False,
        default=None,
        help="The frequency penalty to apply to the model's output. A positive value will penalize new tokens based on their frequency in the generated text.",
    )
    @click.option(
        "--presence-penalty",
        is_flag=False,
        type=float,
        show_default=False,
        default=None,
        help="The presence penalty to apply to the model's output. A positive value will penalize new tokens that have already appeared in the generated text at least once.",
    )
    @click.option(
        "--repetition-penalty",
        is_flag=False,
        type=float,
        show_default=False,
        default=None,
        help="The repetition penalty to apply to the model's output. Values > 1 will penalize new tokens that have already appeared in the generated text at least once.",
    )
    @click.option(
        "--max-new-tokens",
        is_flag=False,
        type=int,
        show_default=False,
        default=None,
        help="Maximum number of new tokens to generate. Defaults to 100.",
    )
    @click.option(
        "--min-new-tokens",
        is_flag=False,
        type=int,
        show_default=False,
        default=None,
        help="Minimum number of tokens to generate in the response.",
    )
    @click.option(
        "--ignore-eos",
        is_flag=True,
        show_default=False,
        default=None,
        help="If True, the response will ignore the EOS token, and continue to generate until the max tokens or a stop string is hit.",
    )
    @click.option(
        "--stop",
        is_flag=False,
        type=str,
        show_default=False,
        default=None,
        multiple=True,
        help="A list of detokenized sequences that can be used as stop criteria when generating a new sequence. Can be specified multiple times.",
    )
    @click.option(
        "--stop-token-ids",
        is_flag=False,
        type=str,
        show_default=False,
        default=None,
        help="A list of token ids that are used as stopping criteria when generating a new sequence. Comma-separated integers.",
    )
    @click.option(
        "--detokenize/--no-detokenize",
        is_flag=True,
        show_default=False,
        default=None,
        help="Whether to detokenize the output tokens into text.",
    )
    @click.option(
        "--seed",
        is_flag=False,
        type=int,
        show_default=False,
        default=None,
        help="Seed for the random number generator.",
    )
    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        return func(*args, **kwargs)

    return wrapper


def parse_task_flags(task_flags: tuple[str, ...]) -> dict[str, str]:
    """Parse task flags into a dictionary.

    The flags must be in the format `flag_name=flag_value`.

    This requires that the task flags are:
    1. Passed and interpreted as strings, including their values.
    2. Be passed as a list of strings via explicit --task-arg flags. For example:
        --task-arg=flag1=value1 --task-arg=flag2=value2

    Args:
        task_flags: A tuple of task flags.

    Returns:
        A dictionary of parsed flag values.
    """
    flags = {}
    for flag in task_flags:
        if "=" not in flag or flag.startswith("--"):
            raise ValueError(
                f"Flag must be in format 'flag_name=flag_value', got: {flag}"
            )

        flag_name, flag_value = flag.split("=", 1)
        flags[flag_name.replace("-", "_")] = flag_value
    return flags
