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
"""Generate the GitHub Actions matrix for the llm-fuzz Ad Hoc workflow."""

# /// script
# dependencies = ["click>=8,<9"]
# ///

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Final

import click
from pipeline_matrix import PipelineEntry, entries_to_matrix, filter_entries

CONFIGS_DIR = Path("max/tests/integration/accuracy/llm_fuzz/configs")
# The PR fallback when no config changed: the CPU entry, so a pull request
# exercises the harness end to end without taking an accelerator.
SMOKE_TEST_PIPELINE = "modularai/SmolLM-135M-Instruct-FP32"


PIPELINES: Final[list[PipelineEntry]] = [
    PipelineEntry(
        pipeline="google/gemma-4-31B-it",
        model_path="google/gemma-4-31B-it",
        runner="modrunner-b200",
        gpu_flag="--devices gpu:0",
        instance_type="bm.gpu.b200.1",
        timeout=60,
        # Mach only, serving the export artifact over an FP8 KV cache.
        mach_key="google/gemma-4-31B-it__fp8_kv",
    ),
    # Mach only: the NVFP4 target with the DSpark draft, 7 speculative tokens.
    PipelineEntry(
        pipeline="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4__dspark-tp2",
        model_path="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
        runner="modrunner-b200-efa-2x",
        gpu_flag="--devices gpu:0,1",
        instance_type="bm.gpu.b200.2",
        timeout=90,
        mach_key="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4__modulev3_dspark",
    ),
    PipelineEntry(
        pipeline="meta-models/Muse-Glimmer-30B",
        model_path="meta-models/Muse-Glimmer-30B",
        runner="modrunner-b200",
        gpu_flag="--devices gpu:0",
        instance_type="bm.gpu.b200.1",
        timeout=90,
        # Mach only.
        mach_key="meta-models/Muse-Glimmer-30B",
    ),
    PipelineEntry(
        pipeline="XiaomiMiMo/MiMo-V2.6-Flash-RL",
        model_path="XiaomiMiMo/MiMo-V2.6-Flash-RL",
        runner="modrunner-b200-2x",
        gpu_flag="--devices gpu:0,1",
        instance_type="bm.gpu.b200.2",
        timeout=90,
        # Mach only, serving the export artifact at TP2. MAX Serve declares
        # no reasoning or tool parser for MiMo, so its lane fails on parsing.
        mach_key="XiaomiMiMo/MiMo-V2.6-Flash-RL",
    ),
    # Qwen3-VL's two architecture names on one B200 each, serving their
    # ModuleV3 `max export` artifacts: the dense 4B is
    # Qwen3VLForConditionalGeneration and the MoE 30B-A3B is
    # Qwen3VLMoeForConditionalGeneration. Each artifact records the vision
    # graph, its preprocessing graphs and the media layout; the orchestrator
    # takes the format spec by name instead of reading it from the artifact,
    # as the Mach entry passes `--format-spec qwen3_vl`. Only the Kimi-K3 row
    # passes `--pipeline-artifact`.
    PipelineEntry(
        pipeline="Qwen/Qwen3-VL-4B-Instruct-FP8",
        model_path="Qwen/Qwen3-VL-4B-Instruct-FP8",
        runner="modrunner-b200",
        gpu_flag="--devices gpu:0",
        instance_type="bm.gpu.b200.1",
        timeout=90,
        # Mach only.
        mach_key="Qwen/Qwen3-VL-4B-Instruct-FP8",
    ),
    PipelineEntry(
        pipeline="Qwen/Qwen3-VL-30B-A3B-Instruct-FP8",
        model_path="Qwen/Qwen3-VL-30B-A3B-Instruct-FP8",
        runner="modrunner-b200",
        gpu_flag="--devices gpu:0",
        instance_type="bm.gpu.b200.1",
        timeout=90,
        # Mach only.
        mach_key="Qwen/Qwen3-VL-30B-A3B-Instruct-FP8",
    ),
    # Qwen3.5's dense 9B (Qwen3_5ForConditionalGeneration) on one B200,
    # serving the ModuleV3 `max export` artifact of the same `qwen3_5`
    # architecture the Qwen3.8 family serves: the artifact records the
    # gated-DeltaNet state pools, the vision graph and the sizing. The
    # orchestrator takes the format spec by name, as the Mach entry passes
    # `--format-spec qwen3_5`; only the Kimi-K3 row passes
    # `--pipeline-artifact`. Its reasoning channel is on by default, so the
    # reasoning scenarios drive it without a config knob.
    PipelineEntry(
        pipeline="Qwen/Qwen3.5-9B",
        model_path="Qwen/Qwen3.5-9B",
        runner="modrunner-b200",
        gpu_flag="--devices gpu:0",
        instance_type="bm.gpu.b200.1",
        timeout=90,
        # Mach only.
        mach_key="Qwen/Qwen3.5-9B",
    ),
    PipelineEntry(
        pipeline="XiaomiMiMo/MiMo-V2.6-Pro-MOPD",
        model_path="XiaomiMiMo/MiMo-V2.6-Pro-MOPD",
        runner="modrunner-b200-efa-8x",
        gpu_flag="--devices gpu:0,1,2,3,4,5,6,7",
        instance_type="bm.gpu.b200.8",
        timeout=210,
        # Mach only, serving the export artifact at TP8, as for Flash.
        mach_key="XiaomiMiMo/MiMo-V2.6-Pro-MOPD",
    ),
    PipelineEntry(
        pipeline="meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
        model_path="meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
        runner="modrunner-b200-efa-8x",
        gpu_flag="--devices gpu:0,1,2,3,4,5,6,7",
        instance_type="bm.gpu.b200.8",
        timeout=210,
        # Mach serves the shipped recipe, with the DSpark drafter.
        mach_key="meta-models/Muse-Spark-Open-816B-A42B-NVFP4__dspark",
    ),
    PipelineEntry(
        pipeline="reflection/Beam-1.0-501B-A23B-NVFP4",
        model_path="reflection/Beam-1.0-501B-A23B-NVFP4",
        runner="modrunner-b200-4x",
        gpu_flag="--devices gpu:0,1,2,3",
        instance_type="bm.gpu.b200.4",
        timeout=210,
        # Mach only, serving the export artifact with the DFlash2 drafter the
        # model ships with.
        mach_key="reflection/Beam-1.0-501B-A23B-NVFP4__dflash2",
    ),
    PipelineEntry(
        pipeline="tencent/Hy4-FP8",
        model_path="tencent/Hy4-FP8",
        runner="modrunner-b200-efa-8x",
        gpu_flag="--devices gpu:0,1,2,3,4,5,6,7",
        instance_type="bm.gpu.b200.8",
        timeout=210,
        # Mach only, serving the export artifact.
        mach_key="tencent/Hy4-FP8",
    ),
    PipelineEntry(
        pipeline="minimax/MiniMax-M3-MXFP8-ep-tp",
        model_path="MiniMaxAI/MiniMax-M3-MXFP8",
        runner="modrunner-b200-efa-8x",
        gpu_flag="--devices gpu:0,1,2,3,4,5,6,7",
        instance_type="bm.gpu.b200.8",
        timeout=90,
    ),
    # DP=2 + tiered KV offload — mirrors the production M3 serving recipe and
    # is the only config that exercises the overlap-scheduler staging race
    # (heterogeneous_batch_tool_call_invariance scenario).
    PipelineEntry(
        pipeline="minimax/MiniMax-M3-MXFP8-ep-dp",
        model_path="MiniMaxAI/MiniMax-M3-MXFP8",
        runner="modrunner-b200-efa-8x",
        gpu_flag="--devices gpu:0,1,2,3,4,5,6,7",
        instance_type="bm.gpu.b200.8",
        timeout=90,
    ),
    # Mirrors the production MiniMax-M3.1-Flash recipe (kadabra-m31-prod-7):
    # DP=2 x EP=8, NVFP4 KV, DSpark draft from the target repo's dspark/
    # folder, with the tiered connector standing in for dKV. The longer
    # timeout covers the draft model's warm-up on top of the target's.
    PipelineEntry(
        pipeline="minimax/MiniMax-M3.1-Flash",
        model_path="MiniMaxAI/MiniMax-M3.1-Flash",
        runner="modrunner-b200-efa-8x",
        gpu_flag="--devices gpu:0,1,2,3,4,5,6,7",
        instance_type="bm.gpu.b200.8",
        timeout=120,
    ),
    # 8x B200: TP8 attention, EP8 MoE.
    PipelineEntry(
        pipeline="zai-org/GLM-5.3-Flash-FP8-ep-tp",
        model_path="zai-org/GLM-5.3-Flash",
        runner="modrunner-b200-efa-8x",
        gpu_flag="--devices gpu:0,1,2,3,4,5,6,7",
        instance_type="bm.gpu.b200.8",
        timeout=120,
        # Mach only.
        mach_key="zai-org/GLM-5.3-Flash__tpep_8xb200",
    ),
    PipelineEntry(
        pipeline="amd/MiniMax-M3-MXFP4-ep-tp",
        model_path="amd/MiniMax-M3-MXFP4",
        runner="modrunner-mi355-4x",
        gpu_flag="--devices gpu:0,1,2,3",
        instance_type="bm.gpu.mi355x.4",
        timeout=90,
    ),
    # MXFP8 is vendor-agnostic (unlike MXFP4, which needs an AMD-repacked
    # checkpoint), so this reuses the same model_path as the B200 MXFP8
    # entries above; only the runner/topology differ. Mirrors the production
    # smoke-test recipe at
    # max_private/minimax_m3/recipes/mxfp8_tp4dp2ep8_8x_mi355.yaml.
    PipelineEntry(
        pipeline="amd/MiniMax-M3-MXFP8-ep-tp",
        model_path="MiniMaxAI/MiniMax-M3-MXFP8",
        runner="modrunner-mi355-8x",
        gpu_flag="--devices gpu:0,1,2,3,4,5,6,7",
        instance_type="bm.gpu.mi355x.8",
        timeout=90,
    ),
    PipelineEntry(
        pipeline="zai-org/GLM-5.3-Flash-ep-tp",
        model_path="zai-org/GLM-5.3-Flash",
        runner="modrunner-mi355-2x",
        gpu_flag="--devices gpu:0,1",
        instance_type="bm.gpu.mi355x.2",
        timeout=120,
        # Mach only.
        mach_key="zai-org/GLM-5.3-Flash__tpep_mi355",
    ),
    # No mach_key: this fuzzes the MAX lane's max serve, which serves it on
    # cascade with Mach unless the dispatch's server input forces legacy.
    PipelineEntry(
        pipeline="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
        model_path="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
        runner="modrunner-b200",
        gpu_flag="--devices gpu:0",
        instance_type="bm.gpu.b200.1",
        timeout=90,
    ),
    # Tiny model on CPU: a cheap end-to-end check of the fuzz harness and the
    # serve path without occupying an accelerator at all. 135M params in FP32
    # is ~540MB of weights, so there is nothing a GPU buys here. The CPU
    # runner is why llmFuzzAdHoc.yaml's GPU-info step is conditional -- see
    # that step for the coupling.
    PipelineEntry(
        pipeline="modularai/SmolLM-135M-Instruct-FP32",
        model_path="modularai/SmolLM-135M-Instruct-FP32",
        runner="modrunner-m7i-normal",
        gpu_flag="--devices cpu",
        # No bm.gpu.* equivalent for a CPU runner, and the workflow never
        # reads this field; it exists for the matrix schema.
        instance_type="cpu",
        timeout=30,
    ),
]


def _apply_local_model_path(
    entries: list[PipelineEntry],
    local_model_path: str,
    local_model_runner: str,
    local_model_instance_type: str,
) -> list[PipelineEntry]:
    """Reroute every entry to the runner that hosts the local model mount.

    Local model paths only resolve on the runner that has the volume
    mount; any dispatch that names a local path must land there
    regardless of the entry's default runner. The runner label and
    instance type are supplied by the caller (the workflow) so the
    matrix file itself stays free of deployment-specific labels.
    """
    return [
        replace(
            entry,
            runner=local_model_runner,
            instance_type=local_model_instance_type,
            model_path=local_model_path,
        )
        for entry in entries
    ]


def generate_matrix(
    event_name: str,
    selected_pipeline: str,
    base_ref: str | None,
    local_model_path: str,
    local_model_runner: str = "",
    local_model_instance_type: str = "",
) -> list[PipelineEntry]:
    """Return the filtered list of pipeline entries for the GH Actions matrix."""
    final = filter_entries(
        PIPELINES,
        event_name=event_name,
        selected_pipeline=selected_pipeline,
        base_ref=base_ref,
        configs_dir=CONFIGS_DIR,
        smoke_test_pipeline=SMOKE_TEST_PIPELINE,
    )

    if local_model_path:
        if not local_model_runner or not local_model_instance_type:
            print(
                "::error::--local-model-path requires --local-model-runner"
                " and --local-model-instance-type",
                file=sys.stderr,
            )
            sys.exit(1)
        final = _apply_local_model_path(
            final,
            local_model_path,
            local_model_runner,
            local_model_instance_type,
        )

    return final


@click.command()
@click.option(
    "--event-name",
    required=True,
    type=click.Choice(["pull_request", "schedule", "workflow_dispatch"]),
)
@click.option("--selected-pipeline", default="")
@click.option("--base-ref", default=None)
@click.option(
    "--local-model-path",
    default="",
    help=(
        "Local model-weights path (e.g. /mnt/local/data/...)."
        " When non-empty, every matrix entry is rerouted to the runner"
        " supplied via --local-model-runner and its model_path is"
        " overridden."
    ),
)
@click.option(
    "--local-model-runner",
    default="",
    help=(
        "Runner label that hosts the local model-weights mount. Required"
        " when --local-model-path is set."
    ),
)
@click.option(
    "--local-model-instance-type",
    default="",
    help=(
        "Instance type for the local-model-runner. Required when"
        " --local-model-path is set."
    ),
)
def main(
    event_name: str,
    selected_pipeline: str,
    base_ref: str | None,
    local_model_path: str,
    local_model_runner: str,
    local_model_instance_type: str,
) -> None:
    """Generate the GitHub Actions matrix for the llm-fuzz Ad Hoc workflow."""
    final = generate_matrix(
        event_name,
        selected_pipeline,
        base_ref,
        local_model_path,
        local_model_runner,
        local_model_instance_type,
    )
    click.echo(json.dumps(entries_to_matrix(final)))


if __name__ == "__main__":
    main()
