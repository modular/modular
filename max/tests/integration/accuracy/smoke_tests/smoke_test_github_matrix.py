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

# /// script
# dependencies = ["click>=8,<9"]
# ///

import json
import re
from collections.abc import Mapping

import click

RUNNERS = {
    "B200": "modrunner-b200-efa",
    "MI355": "modrunner-mi355",
    "2xB200": "modrunner-b200-efa-2x",
    "2xMI355": "modrunner-mi355-2x",
    "4xB200": "modrunner-b200-4x",
    "4xMI355": "modrunner-mi355-4x",
    "8xB200": "modrunner-b200-efa-8x",
    "8xMI355": "modrunner-mi355-8x",
    "CPU": "modrunner-m7i-xlarge",
}

_1xB200 = {"B200"}
_1xMI355 = {"MI355"}
_2xB200 = {"2xB200"}
_2xMI355 = {"2xMI355"}
_4xB200 = {"4xB200"}
_4xMI355 = {"4xMI355"}
_8xB200 = {"8xB200"}
_8xMI355 = {"8xMI355"}
_CPU = {"CPU"}
DISABLE: set[str] = set()
NIGHTLY = {"NIGHTLY"}
VARIANT = {"VARIANT"}
PRIVATE = {"PRIVATE"}
MACH = {"MACH"}

# Model → HW it runs on. DISABLE runs nowhere. NIGHTLY adds the model to the
# scheduled nightly run (`--tier nightly`) on the HW it lists; without it the
# model runs only on manual dispatch. VARIANT marks a `<hf-repo>__<variant>` key
# that runs a recipe from MODEL_RECIPES in smoke_test.py; PRIVATE marks one
# whose recipe ships with a private arch and resolves from private hw_recipes.
# Mach runs every other entry on the same HW as MAX, except that a scheduled
# run skips a variant Mach has no entry for and lists it in the run summary.
# Do not add Mach-only HW tags to hide a model Mach cannot serve on some HW
# yet: let that job fail. A red smoke test is the forcing function to
# implement it or to drop the model.
# MACH marks the one exception, a model CI serves on Mach alone: only mach-ci
# runs it, on the HW it lists, and a MACH variant runs its Mach recipe alone.
#
# To add a model, trigger the smoke test with it first:
# https://github.com/modularml/modular/actions/workflows/serveSmokeTest.yaml
# then list it below with the HW it passed on. VLMs also go in is_vision_model
# in smoke_test.py. A NIGHTLY model with a new reasoning architecture also goes
# in reasoning_parsers.yaml.
# Every entry is exactly one line, sorted by key, with tags in the order
# NIGHTLY, VARIANT, PRIVATE, MACH, HW. The only comment allowed is an existing
# Linear ticket at the end of the line, as `# TODO(PROJ-1234)`.
# fmt: off
MODELS: Mapping[str, set[str]] = {
    "Amazon-FMR/Ergo": NIGHTLY | MACH | _8xB200,
    "ByteDance-Seed/academic-ds-9B": DISABLE,  # TODO(SERVOPT-1120)
    "deepseek-ai/DeepSeek-V4-Flash-0731__modulev3": NIGHTLY | VARIANT | _2xB200,
    "deepseek-ai/DeepSeek-V4-Flash-0731__tp2": NIGHTLY | VARIANT | _2xB200,
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": MACH | _4xB200,
    "deepseek-ai/DeepSeek-V4.1-Flash-1017__dep8": VARIANT | MACH | _8xB200,
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": NIGHTLY | MACH | _4xB200,
    "google/diffusiongemma-26B-A4B-it": _1xB200,
    "google/gemma-4-12B-it": NIGHTLY | MACH | _1xB200,
    "google/gemma-4-12B-it__device_graph_synthesis": VARIANT | _1xB200 | _1xMI355,
    "google/gemma-4-12B-it__dspark": NIGHTLY | VARIANT | _1xB200 | _1xMI355,
    "google/gemma-4-26B-A4B-it": NIGHTLY | MACH | _1xB200 | _1xMI355,
    "google/gemma-4-26B-A4B-it__modulev3": VARIANT | _1xB200,
    "google/gemma-4-26B-A4B-it__tuned": NIGHTLY | VARIANT | MACH | _1xB200,
    "google/gemma-4-31B-it": NIGHTLY | MACH | _1xB200 | _1xMI355,
    "google/gemma-4-31B-it__cascade": NIGHTLY | VARIANT | MACH | _1xB200,
    "google/gemma-4-31B-it__device_graph_synthesis_tp2": VARIANT | _2xB200,
    "google/gemma-4-31B-it__dflash": NIGHTLY | VARIANT | MACH | _1xB200,
    "google/gemma-4-31B-it__modulev3": VARIANT | _1xB200 | _1xMI355,
    "google/gemma-4-31B-it__mtp": NIGHTLY | VARIANT | MACH | _1xB200,
    "google/gemma-4-31B-it__rust_tiered_kvconnector": VARIANT | MACH | _1xB200 | _1xMI355,
    "google/gemma-4-31B-it__tuned": NIGHTLY | VARIANT | MACH | _1xB200,
    "HuggingFaceTB/SmolLM-135M-Instruct": MACH | _1xB200,
    "LiquidAI/d1-3B": MACH | _1xB200,
    "LiquidAI/LFM3-1.7B": NIGHTLY | _1xB200 | _1xMI355,
    "Mapika/decider-0.8b": MACH | _1xB200,
    "Mapika/decider-2b": MACH | _1xB200,
    "meta-llama/Llama-3.1-8B-Instruct": NIGHTLY | _1xB200 | _1xMI355,
    "meta-llama/Llama-3.1-8B-Instruct__dflash": VARIANT | _1xB200 | _1xMI355,  # TODO(SERVOPT-1168)
    "meta-llama/Llama-3.1-8B-Instruct__eagle": VARIANT | _1xB200 | _1xMI355,  # TODO(SERVOPT-1168)
    "meta-llama/Llama-3.1-8B-Instruct__modulev3": VARIANT | _1xB200 | _1xMI355,
    "meta-llama/Llama-3.1-8B-Instruct__rust_tiered_kvconnector": VARIANT | _1xB200 | _1xMI355,
    "meta-llama/Llama-3.2-1B-Instruct": NIGHTLY | _CPU,
    "meta-models/Muse-Glimmer-30B": NIGHTLY | _1xB200,
    "meta-models/Muse-Glimmer-30B__gpu_vision_cache": NIGHTLY | VARIANT | MACH | _1xB200,
    "meta-models/Muse-Spark-Open-816B-A42B-NVFP4": NIGHTLY | MACH | _8xB200,
    "meta-models/Muse-Spark-Open-816B-A42B-NVFP4__dspark": NIGHTLY | VARIANT | MACH | _8xB200,
    "MiniMaxAI/MiniMax-M3-MXFP8": NIGHTLY | _8xMI355,  # TODO(MODELS-1611)
    "mistralai/Mistral-Large-4-1T-A52B-NVFP4": NIGHTLY | MACH | _8xB200,
    "modularai/Llama-3.1-405B-Instruct-autofp8": _4xMI355 | _8xB200,
    "moonshotai/Kimi-K3": NIGHTLY | _8xMI355,
    "moonshotai/Kimi-K3__dspark": NIGHTLY | VARIANT | MACH | _8xMI355,
    "nvidia/DeepSeek-V4.1-Flash-1017-NVFP4": MACH | _4xB200,
    "nvidia/DeepSeek-V4.1-Flash-1017-NVFP4__artifact_vision": VARIANT | MACH | _4xB200,
    "nvidia/diffusiongemma-26B-A4B-it-NVFP4": _1xB200,
    "nvidia/Gemma-4-26B-A4B-NVFP4": NIGHTLY | MACH | _1xB200,
    "nvidia/Gemma-4-26B-A4B-NVFP4__modulev3": VARIANT | _1xB200,
    "nvidia/Gemma-4-26B-A4B-NVFP4__tuned": NIGHTLY | VARIANT | MACH | _1xB200,
    "nvidia/Gemma-4-31B-IT-NVFP4": NIGHTLY | MACH | _1xB200 | _2xB200,
    "nvidia/Gemma-4-31B-IT-NVFP4__mtp": NIGHTLY | VARIANT | MACH | _2xB200,
    "nvidia/Gemma-4-31B-IT-NVFP4__tuned": NIGHTLY | VARIANT | MACH | _1xB200,
    "nvidia/GLM-5.2-NVFP4__mtp_tpep": NIGHTLY | VARIANT | _8xB200,
    "nvidia/Llama-3.1-405B-Instruct-NVFP4": _8xB200,
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16__modulev3": NIGHTLY | VARIANT | _1xMI355 | _2xMI355,
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4__modulev3": NIGHTLY | VARIANT | _1xB200 | _2xB200,
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4__modulev3_dspark": NIGHTLY | VARIANT | _1xB200 | _2xB200,
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4__modulev3_dspark_mixed": VARIANT | MACH | _1xB200 | _2xB200,
    "Qwen/Qwen3-30B-A3B": MACH | _1xB200,
    "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8": _1xB200 | _2xB200,
    "Qwen/Qwen3-VL-4B-Instruct-FP8": _1xB200 | _2xB200,
    "Qwen/Qwen3.5-9B": _1xB200,
    "Qwen/Qwen3.6-27B": _1xB200,
    "Qwen/Qwen3.8-27B": NIGHTLY | _1xB200 | _1xMI355 | _2xB200 | _2xMI355,
    "Qwen/Qwen3.8-27B__modulev3": VARIANT | _2xB200,
    "Qwen/Qwen3.8-27B__rust_tiered_kvconnector": VARIANT | _1xB200 | _1xMI355,
    "RadixArk/GLM-5.3-NVFP4__hisparse_mtp_dpep": VARIANT | MACH | _8xB200,
    "RadixArk/GLM-5.3-NVFP4__hisparse_mtp_tpep": VARIANT | _8xB200,
    "RadixArk/GLM-5.3-NVFP4__mtp_dpep": NIGHTLY | VARIANT | MACH | _8xB200,
    "RadixArk/GLM-5.3-NVFP4__mtp_tpep": NIGHTLY | VARIANT | _8xB200,
    "RadixArk/GLM-5.3-NVFP4__pcp4_dcp4_mtp": NIGHTLY | VARIANT | MACH | _8xB200,
    "RadixArk/Qwen3.8-27B-NVFP4": NIGHTLY | _1xB200,
    "RadixArk/Qwen3.8-27B-NVFP4__dflash2": NIGHTLY | VARIANT | _1xB200,
    "RadixArk/Qwen3.8-27B-NVFP4__modulev3_dflash2": VARIANT | _1xB200,
    "RadixArk/Qwen3.8-27B-NVFP4__modulev3_mtp": NIGHTLY | VARIANT | _1xB200,
    "RecursiveSI/flint": NIGHTLY | _1xB200 | _1xMI355,
    "RedHatAI/Meta-Llama-3.1-405B-Instruct-FP8-dynamic": _4xMI355 | _8xB200,
    "reflection/Beam-1.0-501B-A23B-NVFP4": NIGHTLY | _4xB200,
    "reflection/Beam-1.0-501B-A23B-NVFP4__dflash2": NIGHTLY | VARIANT | MACH | _4xB200,
    "ricursiveAI/Ripple-65B-Preview-NVFP4": NIGHTLY | _1xB200,
    "tencent/Hy4-flash": NIGHTLY | MACH | _4xB200,
    "tencent/Hy4-flash__dfly_mixed": NIGHTLY | VARIANT | MACH | _4xB200,
    "tencent/Hy4-FP8": NIGHTLY | MACH | _8xB200,
    "thinkingmachines/Inkling-2-Small": NIGHTLY | _8xB200,
    "thinkingmachines/Inkling-Small-NVFP4": NIGHTLY | _2xB200,
    "thinkingmachines/Inkling-Small-NVFP4__mtp": NIGHTLY | VARIANT | _2xB200,
    "XiaomiMiMo/MiMo-V2.6-Flash-RL": NIGHTLY | _2xB200,
    "XiaomiMiMo/MiMo-V2.6-Flash-RL__dflash": NIGHTLY | VARIANT | _2xB200,
    "XiaomiMiMo/MiMo-V2.6-Pro-MOPD": NIGHTLY | _8xB200,
    "XiaomiMiMo/MiMo-V2.6-Pro-MOPD__dflash": NIGHTLY | VARIANT | _8xB200,
    "zai-org/GLM-5.3-Flash__mtp_tpep_4xb200": NIGHTLY | VARIANT | MACH | _4xB200,
    "zai-org/GLM-5.3-Flash__mtp_tpep_4xmi355": NIGHTLY | VARIANT | MACH | _4xMI355,
    "zai-org/GLM-5.3-Flash__mtp_tpep_8xb200": VARIANT | MACH | _8xB200,
    "zai-org/GLM-5.3-Flash__mtp_tpep_mi355": VARIANT | MACH | _2xMI355,
    "zai-org/GLM-5.3-Flash__tpep": NIGHTLY | VARIANT | MACH | _4xB200,
    "zai-org/GLM-5.3-Flash__tpep_4xmi355": NIGHTLY | VARIANT | MACH | _4xMI355,
    "zai-org/GLM-5.3-Flash__tpep_8xb200": VARIANT | MACH | _8xB200,
    "zai-org/GLM-5.3-Flash__tpep_mi355": VARIANT | MACH | _2xMI355,
    "zai-org/GLM-5.3__fp8_tpep_mi355": NIGHTLY | VARIANT | _8xMI355,
}
# fmt: on

NIGHTLY_MODELS = frozenset(
    model for model, tags in MODELS.items() if "NIGHTLY" in tags
)

TIERS = ("nightly", "all")


def tier_models(tier: str) -> list[str]:
    """Lists the models a tier schedules, before framework/GPU filtering.

    Args:
        tier: Either ``"nightly"`` for the deployed families or ``"all"`` for
            every entry in ``MODELS``.

    Returns:
        The model keys the tier covers.
    """
    if tier == "all":
        return list(MODELS)
    return [model for model in MODELS if model in NIGHTLY_MODELS]


def excluded(framework: str, gpu: str, model: str) -> bool:
    """Check if a model is excluded from a given framework and/or GPU.

    A model only runs on the HW listed for it in ``MODELS``.
    """
    tags = MODELS.get(model, set())
    if "MACH" in tags and framework != "mach-ci":
        return True
    # Variants run MAX recipes; vLLM and SGLang have no equivalent.
    if "VARIANT" in tags and framework in {"vllm", "sglang"}:
        return True
    return gpu not in tags


def parse_override(raw: str | None) -> list[str]:
    """Parse a comma-separated list of models from the command line."""
    if not raw:
        return []
    parts = re.split(r"[, \n\r]+", raw)
    return [p.strip() for p in parts if p.strip()]


@click.command()
@click.option(
    "--framework",
    type=click.Choice(["sglang", "vllm", "max-ci", "mach-ci"]),
    required=True,
)
@click.option(
    "--models-override",
    default=None,
    help="Comma list of models; ignores the per-model HW list.",
)
@click.option(
    "--tier",
    type=click.Choice(TIERS),
    default="all",
    show_default=True,
    help="Model set: 'nightly' for the deployed families, 'all' for every model.",
)
@click.option("--run-on-b200", is_flag=True)
@click.option("--run-on-mi355", is_flag=True)
@click.option("--run-on-2xb200", is_flag=True)
@click.option("--run-on-2xmi355", is_flag=True)
@click.option("--run-on-4xb200", is_flag=True)
@click.option("--run-on-4xmi355", is_flag=True)
@click.option("--run-on-8xb200", is_flag=True)
@click.option("--run-on-8xmi355", is_flag=True)
@click.option("--run-on-cpu", is_flag=True)
def main(
    framework: str,
    models_override: str | None,
    tier: str,
    run_on_b200: bool,
    run_on_mi355: bool,
    run_on_2xb200: bool,
    run_on_2xmi355: bool,
    run_on_4xb200: bool,
    run_on_4xmi355: bool,
    run_on_8xb200: bool,
    run_on_8xmi355: bool,
    run_on_cpu: bool,
) -> None:
    flags = {
        "B200": run_on_b200,
        "MI355": run_on_mi355,
        "2xB200": run_on_2xb200,
        "2xMI355": run_on_2xmi355,
        "4xB200": run_on_4xb200,
        "4xMI355": run_on_4xmi355,
        "8xB200": run_on_8xb200,
        "8xMI355": run_on_8xmi355,
        "CPU": run_on_cpu,
    }
    gpus = [gpu for gpu, ok in flags.items() if ok]
    models = parse_override(models_override) or tier_models(tier)
    ignore_exclusions = models_override is not None

    job = []
    for gpu in sorted(gpus):
        for model in sorted(models):
            if ignore_exclusions or not excluded(framework, gpu, model):
                job.append(
                    {
                        "model": model,
                        "runs_on": RUNNERS[gpu],
                        "display_name": f"{gpu} - {model}",
                    }
                )

    print(json.dumps({"include": job}, indent=2))


if __name__ == "__main__":
    main()
