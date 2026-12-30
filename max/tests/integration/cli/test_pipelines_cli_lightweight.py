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

import click
import pytest
from click.testing import CliRunner
from max._entrypoints import pipelines
from max._entrypoints.cli.config import _PIPELINE_OPTION_PROFILES


def _command_params(command_name: str) -> list[click.Parameter]:
    command = pipelines.main.commands[command_name]
    assert isinstance(command, click.Command)
    return command.get_params(click.Context(command))


def _published_options(command_name: str) -> tuple[set[str], set[str]]:
    options = [
        param
        for param in _command_params(command_name)
        if isinstance(param, click.Option)
    ]
    published = {opt for p in options if not p.hidden for opt in p.opts}
    unpublished = {opt for p in options if p.hidden for opt in p.opts}
    return published, unpublished


def test_lazy_commands_match_option_profiles() -> None:
    lazy_commands = {
        name
        for name, command in pipelines.main.commands.items()
        if isinstance(command, pipelines.WithLazyPipelineOptions)
    }
    assert lazy_commands == set(_PIPELINE_OPTION_PROFILES)


@pytest.mark.parametrize(
    ("command", "published", "unpublished"),
    [
        (
            "serve",
            {"--port", "--lora-paths", "--hisparse-host-gb"},
            {"--eager", "--use-dummy-weights"},
        ),
        (
            "generate",
            {"--prompt", "--temperature", "--max-image-dimension"},
            {"--enable-lora", "--served-model-name"},
        ),
        (
            "quantize",
            {"--output", "--quantization-format", "--source-format"},
            {"--temperature", "--served-model-name"},
        ),
        (
            "encode",
            {"--prompt", "--weight-path"},
            {"--quantization-format", "--eager"},
        ),
        (
            "warm-cache",
            {"--target", "--precompiled-mefs"},
            {"--chat-template", "--served-model-name"},
        ),
        (
            "export",
            {"--output", "--hisparse-offload", "--hisparse-host-gb"},
            {"--lora-paths", "--served-model-name"},
        ),
    ],
)
def test_commands_publish_relevant_options(
    command: str,
    published: set[str],
    unpublished: set[str],
) -> None:
    published_options, unpublished_options = _published_options(command)
    assert published <= published_options
    assert unpublished <= unpublished_options


def test_generate_declares_request_sampling_options_once() -> None:
    params = _command_params("generate")
    for flag in ("--temperature", "--top-k", "--top-p", "--seed"):
        matching = [
            param
            for param in params
            if isinstance(param, click.Option) and flag in param.opts
        ]
        assert len(matching) == 1, flag
        assert not matching[0].hidden, flag


def test_export_help_publishes_hisparse_pair() -> None:
    result = CliRunner().invoke(pipelines.main, ["export", "--help"])
    assert result.exit_code == 0, result.output
    assert "--hisparse-offload" in result.output
    assert "--hisparse-host-gb" in result.output


def test_quantize_help_states_nvfp4_default_and_targets_rule() -> None:
    result = CliRunner().invoke(pipelines.main, ["quantize", "--help"])
    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    assert "Defaults to ``nvfp4`` when unset." in output
    assert "Required for ``max quantize``" in output
    assert "in the config file" in output


def test_serve_help_quantization_does_not_override_export_artifact() -> None:
    result = CliRunner().invoke(pipelines.main, ["serve", "--help"])
    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    assert "fixes its quantization settings" in output
    assert "passing either flag with an artifact is an error" in output


def test_pipelines_list(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        pipelines.main(["list"])
    captured = capsys.readouterr()
    assert "DeepseekV2ForCausalLM" in captured.out


@pytest.mark.parametrize(
    ("command", "refusal"),
    [
        (["serve"], "not max serve"),
        (["warm-cache"], "no decoder to warm"),
        (["export", "--output", "unused"], "nothing to export"),
    ],
)
def test_commands_that_compile_refuse_eager(
    command: list[str], refusal: str
) -> None:
    result = CliRunner().invoke(
        pipelines.main,
        [*command, "--model-path", "HuggingFaceTB/SmolLM2-135M", "--eager"],
    )
    assert result.exit_code == 2, result.output
    assert refusal in result.output


@pytest.mark.parametrize(
    "flag",
    [
        ["--decode-context-parallel-degree", "4"],
        ["--prefill-context-parallel"],
    ],
)
def test_generate_refuses_context_parallelism(flag: list[str]) -> None:
    result = CliRunner().invoke(
        pipelines.main,
        ["generate", "--model-path", "HuggingFaceTB/SmolLM2-135M", *flag],
    )
    assert result.exit_code == 2, result.output
    assert "serve the artifact on Mach" in result.output


def test_generate_refuses_hisparse_offload() -> None:
    result = CliRunner().invoke(
        pipelines.main,
        [
            "generate",
            "--model-path",
            "HuggingFaceTB/SmolLM2-135M",
            "--hisparse-offload",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "--hisparse-host-gb" in result.output


def test_export_has_no_bespoke_hisparse_flag() -> None:
    """HiSparse is the generated ``--hisparse-offload`` KV-cache flag."""
    result = CliRunner().invoke(
        pipelines.main,
        [
            "export",
            "--output",
            "unused",
            "--model-path",
            "HuggingFaceTB/SmolLM2-135M",
            "--hisparse",
        ],
    )
    assert result.exit_code == 2, result.output
    assert "No such option" in result.output
