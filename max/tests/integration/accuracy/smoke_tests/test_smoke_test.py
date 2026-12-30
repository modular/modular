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

import logging
from pathlib import Path

import click
import pytest
import reasoning_parser_selection
from click.testing import CliRunner
from pytest import MonkeyPatch
from smoke_tests import smoke_test
from smoke_tests.smoke_test import MODEL_RECIPES


@pytest.fixture(autouse=True)
def _no_checkpoint_downloads(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(
        reasoning_parser_selection, "_hf_architectures", lambda model: []
    )


def test_reasoning_parser_selection(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(
        reasoning_parser_selection, "_hf_architectures", lambda model: [model]
    )
    get_parser = reasoning_parser_selection.get_reasoning_parser_arg
    arch = "MuseGlimmerForConditionalGeneration"
    assert get_parser("vllm", arch) == "muse_glimmer"
    assert get_parser("sglang", arch) == "muse"
    assert get_parser("sglang", "UnknownArchitecture") == "auto"
    assert get_parser("vllm", "UnknownArchitecture") is None


def test_variants_contain_exactly_one_double_underscore() -> None:
    for variant in (key for key in MODEL_RECIPES if "__" in key):
        count = variant.count("__")
        assert count == 1, (
            f"Model variant {variant!r} must contain exactly one '__'"
            f" (found {count})"
        )


def test_all_model_recipes_load() -> None:
    for variant, recipe_path in MODEL_RECIPES.items():
        recipe = smoke_test._load_recipe(recipe_path)
        assert recipe.model.model_path is not None, variant


def test_hf_repos_for_model_includes_draft_model() -> None:
    """Recipes with draft_model expose both base and draft repos."""
    repos = smoke_test.hf_repos_for_model(
        "meta-llama/Llama-3.1-8B-Instruct__dflash"
    )
    assert "meta-llama/Llama-3.1-8B-Instruct" in repos
    assert "z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat" in repos


def test_hf_repos_for_model_includes_variant_repos() -> None:
    repos = smoke_test.hf_repos_for_model("google/gemma-4-31B-it__pp_mtp")
    assert repos == ["google/gemma-4-31B-it", "google/gemma-4-31B-it-assistant"]


def test_hf_repos_for_model_prefers_recipe_casing() -> None:
    """A lowercased variant still resolves to the recipe's canonical casing.

    The cache is case-sensitive, so the prefetch script's offline probe
    only hits if the repo name matches the cached snapshot exactly. The
    helper adds the recipe-derived `model.model_path` before the variant
    prefix so the casefold dedup keeps the canonical casing.
    """
    repos = smoke_test.hf_repos_for_model(
        "meta-llama/llama-3.1-8b-instruct__dflash"
    )
    assert repos[0] == "meta-llama/Llama-3.1-8B-Instruct"


def test_recipe_gpu_overrides_scale_matching_parallelism() -> None:
    recipe = smoke_test._load_recipe(
        "max/pipelines/architectures/kimik2_5_modulev3/recipes/nvfp4_kimi_k2_6_dpep_8x_b200.yaml"
    )

    args = smoke_test._recipe_gpu_overrides(recipe, gpu_count=4)

    assert args == [
        "--devices",
        "gpu:0,1,2,3",
        "--data-parallel-degree",
        "4",
        "--ep-size",
        "4",
    ]


def test_recipe_gpu_overrides_preserve_intentional_fixed_parallelism() -> None:
    recipe = smoke_test._load_recipe(
        "max/pipelines/architectures/glm5_1_modulev3/recipes/glm_5_2_fp8_tp_ep_8x_b200_mtp.yaml"
    )

    args = smoke_test._recipe_gpu_overrides(recipe, gpu_count=4)

    assert args == ["--devices", "gpu:0,1,2,3", "--ep-size", "4"]


def test_recipe_gpu_overrides_preserve_single_gpu_recipes() -> None:
    recipe = smoke_test._load_recipe(
        "max/pipelines/architectures/llama3_modulev3/recipes/llama31_8b_dflash.yaml"
    )

    args = smoke_test._recipe_gpu_overrides(recipe, gpu_count=4)

    assert args == []


def test_8x_recipe_auto_reduces_on_4_gpu_machine(
    monkeypatch: MonkeyPatch,
) -> None:
    """Regression: an 8-GPU recipe on a 4-GPU runner scales down to 4."""
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)

    # zai-org/GLM-5.3__fp8_tpep_mi355 pins device_specs [0..7] and ep_size 8.
    cmd, _ = smoke_test.get_server_cmd(
        "max", "zai-org/GLM-5.3__fp8_tpep_mi355", gpu_spec=("AMD MI355X", 4)
    )

    assert cmd[cmd.index("--devices") + 1] == "gpu:0,1,2,3"
    assert cmd[cmd.index("--ep-size") + 1] == "4"


def test_no_autoscale_devices_honors_recipe(monkeypatch: MonkeyPatch) -> None:
    """With autoscale off, the recipe's device_specs are left untouched."""
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)

    cmd, _ = smoke_test.get_server_cmd(
        "max",
        "zai-org/GLM-5.3__fp8_tpep_mi355",
        autoscale_devices=False,
        gpu_spec=("AMD MI355X", 4),
    )

    assert "--devices" not in cmd
    assert "--ep-size" not in cmd


def test_max_enables_vmm_on_amd_up_to_4_gpus(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)

    def vmm(gpu_spec: tuple[str, int]) -> str | None:
        _, env = smoke_test.get_server_cmd(
            "max", "Qwen/Qwen3.5-9B", gpu_spec=gpu_spec
        )
        return env.get("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM")

    assert vmm(("AMD MI355X", 1)) == "1"
    assert vmm(("AMD MI355X", 4)) == "1"
    assert vmm(("AMD MI355X", 8)) is None
    assert vmm(("NVIDIA B200", 4)) is None


def test_vllm_translates_recipe_parallelism(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)

    cmd, _ = smoke_test.get_server_cmd(
        "vllm",
        "nvidia/Kimi-K2.5-NVFP4",
        recipe_path=(
            "max/pipelines/architectures/kimik2_5_modulev3/"
            "recipes/nvfp4_with_vision_8x_b200.yaml"
        ),
        serve_image="vllm/vllm-openai:v0.27.1",
        gpu_spec=("NVIDIA B200", 8),
    )

    assert "--enable-expert-parallel" in cmd
    assert "--enable-chunked-prefill" in cmd
    assert "--gpu-memory-utilization" in cmd
    assert "0.8" in cmd
    assert "--data-parallel-size=8" in cmd


def test_container_args_per_vendor(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)
    monkeypatch.setenv("HF_TOKEN", "hf_secret")

    for image, wanted, unwanted in (
        ("vllm/vllm-openai:v0.27.1", "nvidia.com/gpu=all", "/dev/kfd"),
        ("vllm/vllm-openai-rocm:v0.27.1", "/dev/kfd", "nvidia.com/gpu=all"),
    ):
        cmd, _ = smoke_test.get_server_cmd(
            "vllm",
            "meta-llama/Llama-3.1-8B-Instruct",
            serve_image=image,
            gpu_spec=("NVIDIA B200", 1),
        )

        assert wanted in cmd
        assert unwanted not in cmd
        assert "hf_secret" not in " ".join(cmd)
        assert any(a.endswith("/root/.cache/huggingface/hub:ro") for a in cmd)


def test_container_mounts_the_hub_cache_the_runner_names(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    cmd, _ = smoke_test.get_server_cmd(
        "vllm",
        "meta-llama/Llama-3.2-1B-Instruct",
        serve_image="vllm/vllm-openai-cpu:v0.35.0",
        gpu_spec=("N/A", 0),
    )
    assert f"{tmp_path / 'hub'}:/root/.cache/huggingface/hub:ro" in cmd


def test_a_host_without_gpus_serves_on_the_cpu(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)
    model = "meta-llama/Llama-3.2-1B-Instruct"
    gpu_spec = ("N/A", 0)

    max_cmd, _ = smoke_test.get_server_cmd("max", model, gpu_spec=gpu_spec)
    assert max_cmd[max_cmd.index("--devices") + 1] == "cpu"
    # MAX picks its own batch size on the host.
    assert "--max-batch-size" not in max_cmd

    for framework, image in (
        ("vllm", "vllm/vllm-openai-cpu:v0.35.0"),
        ("sglang", "lmsysorg/sglang:v1.0.0-xeon"),
    ):
        cmd, _ = smoke_test.get_server_cmd(
            framework, model, serve_image=image, gpu_spec=gpu_spec
        )
        assert "nvidia.com/gpu=all" not in cmd, framework
        assert "/dev/kfd" not in cmd, framework
        assert "--ipc=host" not in cmd, framework
        assert cmd[cmd.index("--shm-size") + 1] == "8g", framework
    sglang_cmd, _ = smoke_test.get_server_cmd(
        "sglang",
        model,
        serve_image="lmsysorg/sglang:v1.0.0-xeon",
        gpu_spec=gpu_spec,
    )
    assert sglang_cmd[sglang_cmd.index("--device") + 1] == "cpu"


def test_serve_extra_args_reach_reference_servers(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)

    for framework, image in (
        ("vllm", "vllm/vllm-openai:v0.27.1"),
        ("sglang", "lmsysorg/sglang:v1.0.0"),
    ):
        cmd, _ = smoke_test.get_server_cmd(
            framework,
            "meta-llama/Llama-3.1-8B-Instruct",
            serve_image=image,
            serve_extra_args="--kv-cache-dtype fp8 --attention-config '{\"a\": 1}'",
            gpu_spec=("NVIDIA B200", 8),
        )

        assert cmd[-4:] == [
            "--kv-cache-dtype",
            "fp8",
            "--attention-config",
            '{"a": 1}',
        ]


def test_serve_env_reaches_the_container(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)

    cmd, env = smoke_test.get_server_cmd(
        "vllm",
        "meta-llama/Llama-3.1-8B-Instruct",
        serve_image="vllm/vllm-openai:v0.27.1",
        serve_env=smoke_test._parse_serve_env(("VLLM_A=1", "VLLM_B=x=y")),
        gpu_spec=("NVIDIA B200", 8),
    )

    image = cmd.index("vllm/vllm-openai:v0.27.1")
    assert "VLLM_A=1" in cmd[:image]
    assert "VLLM_B=x=y" in cmd[:image]
    assert env == {}


def test_serve_env_values_stay_out_of_the_log(
    monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    started: list[str] = []

    def start_server(cmd: list[str], *args: object, **kwargs: object) -> None:
        started.extend(cmd)
        raise RuntimeError("stop before serving")

    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)
    monkeypatch.setattr(smoke_test, "resolve_canonical_repo_id", str)
    monkeypatch.setattr(
        smoke_test, "get_gpu_name_and_count", lambda: ("NVIDIA B200", 1)
    )
    monkeypatch.setattr(smoke_test, "start_server", start_server)

    with caplog.at_level(logging.INFO):
        CliRunner().invoke(
            smoke_test.smoke_test,
            [
                "meta-llama/Llama-3.1-8B-Instruct",
                "--framework",
                "vllm",
                "--serve-image",
                "vllm/vllm-openai:v0.27.1",
                "--serve-env",
                "HF_TOKEN=hf_secret",
            ],
        )

    assert "HF_TOKEN=hf_secret" in started
    assert "HF_TOKEN=***" in caplog.text
    assert "hf_secret" not in caplog.text


@pytest.mark.parametrize("pair", ["FOO", "=bar", ""])
def test_serve_env_rejects_a_value_without_a_key(pair: str) -> None:
    with pytest.raises(click.BadParameter, match="is not KEY=VALUE"):
        smoke_test._parse_serve_env(("VALID=1", pair))


def test_serve_env_reaches_max_and_overrides_its_defaults(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)

    _, env = smoke_test.get_server_cmd(
        "max",
        "Qwen/Qwen3.5-9B",
        serve_env=smoke_test._parse_serve_env(
            ("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0", "MAX_A=1")
        ),
        gpu_spec=("AMD MI355X", 1),
    )

    assert env["MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM"] == "0"
    assert env["MAX_A"] == "1"


def test_serve_env_is_rejected_for_a_server_with_its_own_config(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(smoke_test, "resolve_canonical_repo_id", str)
    monkeypatch.setitem(
        smoke_test.SERVERS, "mach-ci", lambda model, timeout, vision: None
    )

    result = CliRunner().invoke(
        smoke_test.smoke_test,
        [
            "meta-llama/Llama-3.1-8B-Instruct",
            "--framework",
            "mach-ci",
            "--serve-env",
            "FOO=1",
        ],
    )

    assert result.exit_code == 2
    assert "--serve-env applies to MAX, vLLM and SGLang" in result.output


def test_vllm_uses_tp_for_recipe_default_data_parallel_degree(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)

    cmd, _ = smoke_test.get_server_cmd(
        "vllm",
        "nvidia/GLM-5.2-NVFP4__mtp_tpep",
        serve_image="vllm/vllm-openai:v0.27.1",
        gpu_spec=("NVIDIA B200", 8),
    )

    assert "--enable-expert-parallel" in cmd
    assert "--tensor-parallel-size=8" in cmd
    assert "--data-parallel-size=8" not in cmd


def test_sglang_uses_tp_for_recipe_with_tensor_parallel_attention(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)

    cmd, _ = smoke_test.get_server_cmd(
        "sglang",
        "nvidia/GLM-5.2-NVFP4__mtp_tpep",
        serve_image="lmsysorg/sglang:v1.0.0",
        gpu_spec=("NVIDIA B200", 8),
    )

    assert "--tp-size=8" in cmd
    assert "--expert-parallel-size" in cmd
    assert "8" in cmd
    assert "--mem-fraction-static" in cmd
    assert "0.75" in cmd
    assert "--data-parallel-size=8" not in cmd
    assert "--enable-dp-attention" not in cmd


def test_sglang_uses_data_parallel_attention_for_recipe_dp(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)
    recipe = tmp_path / "dp4_ep4.yaml"
    recipe.write_text(
        "model:\n"
        "  model_path: deepseek-ai/DeepSeek-V4.1-Flash-1017\n"
        "  device_specs: [0, 1, 2, 3]\n"
        "  data_parallel_degree: 4\n"
        "runtime:\n"
        "  ep_size: 4\n"
    )

    cmd, _ = smoke_test.get_server_cmd(
        "sglang",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        serve_image="lmsysorg/sglang:v1.0.0",
        recipe_path=str(recipe),
        gpu_spec=("NVIDIA B200", 4),
    )

    assert "--data-parallel-size=4" in cmd
    assert "--enable-dp-attention" in cmd
    assert "--expert-parallel-size" in cmd
    assert "4" in cmd
    assert "--tp-size=4" not in cmd
    # The recipe sets no device memory utilization, so sglang keeps its default
    # rather than capping it.
    assert "--mem-fraction-static" not in cmd


def test_sglang_uses_recipe_memory_cap(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)

    cmd, _ = smoke_test.get_server_cmd(
        "sglang",
        "meta-llama/Llama-3.1-8B-Instruct__dflash",
        serve_image="lmsysorg/sglang:v1.0.0",
        gpu_spec=("NVIDIA B200", 8),
    )

    assert "--mem-fraction-static" in cmd
    assert "0.75" in cmd


def test_max_get_server_cmd_variant_resolves_yaml(
    monkeypatch: MonkeyPatch,
) -> None:
    """``get_server_cmd`` must load built-in recipe YAML without importing ``max``.

    Serve smoke CI runs the driver under ``uv run`` without the Modular package;
    this path used to fail with ``ModuleNotFoundError: max`` when resolving
    ``MODEL_RECIPES`` variants.
    """
    monkeypatch.setattr(smoke_test, "_inside_bazel", lambda: False)

    variant = "google/gemma-4-31B-it__modulev3"
    recipe_path = MODEL_RECIPES[variant]
    cmd, _ = smoke_test.get_server_cmd(
        "max", variant, gpu_spec=("NVIDIA L40S", 1)
    )

    assert cmd[:3] == [
        ".venv-serve/bin/max",
        "serve",
        "--pretty-print-config",
    ]
    assert "--port" in cmd
    assert cmd[cmd.index("--port") + 1] == "8000"
    assert "--config-file" in cmd
    cfg_idx = cmd.index("--config-file")
    assert cmd[cfg_idx + 1] == recipe_path
    assert "--trust-remote-code" not in cmd


@pytest.mark.parametrize("framework", ["max-ci", "max"])
def test_max_rows_serve_on_max_serves_default(
    monkeypatch: MonkeyPatch, framework: str
) -> None:
    # Smoke tests what max serve picks with no flag; --legacy comes only
    # from --serve-extra-args.
    monkeypatch.setattr(
        smoke_test, "_inside_bazel", lambda: framework == "max-ci"
    )
    cmd, _ = smoke_test.get_server_cmd(
        framework,
        "meta-llama/Llama-3.1-8B-Instruct__modulev3",
        gpu_spec=("NVIDIA B200", 1),
    )
    assert not {"--legacy", "--no-cascade"} & set(cmd)
    assert not any(arg.startswith("--cascade") for arg in cmd)


def test_merge_serve_extra_args_appends_when_absent() -> None:
    args = ["prog", "model", "--framework", "max-ci"]
    merged = smoke_test.merge_serve_extra_args(
        args, "--kv-connector-config=tiered.json"
    )
    assert merged == args + [
        "--serve-extra-args",
        "--kv-connector-config=tiered.json",
    ]


def test_merge_serve_extra_args_splices_into_two_token_form() -> None:
    merged = smoke_test.merge_serve_extra_args(
        ["prog", "--serve-extra-args", "--max-batch-size=16"],
        "--kv-connector-config=tiered.json",
    )
    assert merged == [
        "prog",
        "--serve-extra-args",
        "--kv-connector-config=tiered.json --max-batch-size=16",
    ]


def test_merge_serve_extra_args_splices_into_equals_form() -> None:
    merged = smoke_test.merge_serve_extra_args(
        ["prog", "--serve-extra-args=--max-batch-size=16"],
        "--kv-connector-config=tiered.json",
    )
    assert merged == [
        "prog",
        "--serve-extra-args=--kv-connector-config=tiered.json --max-batch-size=16",
    ]


def test_merge_serve_extra_args_caller_value_goes_last_so_it_wins() -> None:
    """The caller's value lands after the merged-in one, so the serve CLI's
    last-wins parsing gives an explicit caller override of the same flag
    precedence."""
    merged = smoke_test.merge_serve_extra_args(
        ["prog", "--serve-extra-args", "--kv-connector-config=null.json"],
        "--kv-connector-config=tiered.json",
    )
    assert (
        merged[2]
        == "--kv-connector-config=tiered.json --kv-connector-config=null.json"
    )


def test_merge_serve_extra_args_does_not_mutate_input() -> None:
    args = ["prog", "--serve-extra-args", "--max-batch-size=16"]
    snapshot = list(args)
    smoke_test.merge_serve_extra_args(args, "--kv-connector-config=tiered.json")
    assert args == snapshot


CASCADE_KEY = "google/gemma-4-31B-it__cascade"


def test_cascade_gate_admits_max_and_mach_only() -> None:
    for framework in ("max", "max-ci", "mach-ci"):
        smoke_test.cascade_gate(framework, cascade=True)
    for framework in ("vllm", "sglang"):
        with pytest.raises(ValueError, match="only supported for MAX and Mach"):
            smoke_test.cascade_gate(framework, cascade=True)
    # A non-Cascade run is unaffected.
    smoke_test.cascade_gate("vllm", cascade=False)


def test_the_gemma_cascade_row_runs_vision() -> None:
    assert smoke_test.tasks_for(CASCADE_KEY, override=()) == [
        smoke_test.VISION_TASK,
        smoke_test.TEXT_TASK,
    ]


def test_override_tasks_win_over_the_cascade_default() -> None:
    assert smoke_test.tasks_for(CASCADE_KEY, override=("babilong_qa1",)) == [
        "babilong_qa1"
    ]
