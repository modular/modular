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

"""Samples requests for any benchmark task from its configured dataset."""

from __future__ import annotations

import logging
import os

import yaml
from max.benchmark.benchmark_shared.config import ServingBenchmarkConfig
from max.benchmark.benchmark_shared.datasets._tokenizer_pool import (
    TokenizerPool,
)
from max.benchmark.benchmark_shared.datasets.agentic_tools import (
    ToolConfig,
    tool_profiles_from_mapping,
)
from max.benchmark.benchmark_shared.datasets.registry import (
    ResolvedDataset,
    datasets_for_task,
)
from max.benchmark.benchmark_shared.datasets.sampling import SampleInputs
from max.benchmark.benchmark_shared.datasets.types import Samples
from max.benchmark.benchmark_shared.seeds import Seeds
from max.benchmark.benchmark_shared.tasks import (
    PIXEL_GENERATION_TASKS,
    VIDEO_GENERATION_TASKS,
    BenchmarkTask,
)
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def _resolve_agentic_tool_profiles(
    args: ServingBenchmarkConfig,
) -> list[ToolConfig] | None:
    """Resolve ``--agentic-tool-profiles``, rejecting incoherent combinations.

    Args:
        args: The parsed benchmark configuration.

    Returns:
        The tool profiles, or ``None`` when no agent loop is configured.

    Raises:
        ValueError: If only one of the two agentic flags is set, or if the
            run cannot reach the builder that assembles the loop.
    """
    tools, rounds = (
        args.agentic_tool_profiles,
        args.agentic_rounds_per_turn,
    )
    if tools is None and rounds is None:
        return None
    if tools is None or rounds is None:
        raise ValueError(
            "--agentic-tool-profiles and --agentic-rounds-per-turn must be"
            " set together: the first says what the tools are, the second"
            " how many rounds run per turn."
        )

    # The agent loop is built on the fitted path, and --fit-distributions is
    # wired per dataset rather than centrally.
    # TODO(ENABLE-2345): drop this once that routing is refactored.
    fitted_datasets = ("instruct-coder", "agentic-code", "nemotron-opencode")
    if (
        not args.fit_distributions
        or not args.num_chat_sessions
        or args.dataset_name not in fitted_datasets
    ):
        raise ValueError(
            "--agentic-tool-profiles needs --fit-distributions with"
            f" --num-chat-sessions and --dataset-name in {fitted_datasets};"
            f" got fit_distributions={args.fit_distributions},"
            f" num_chat_sessions={args.num_chat_sessions},"
            f" dataset_name={args.dataset_name!r}."
        )
    return tool_profiles_from_mapping(tools)


def _check_video_flags(
    args: ServingBenchmarkConfig, benchmark_task: BenchmarkTask
) -> None:
    """Rejects video flags that do not describe the video task.

    The default request body sizes its clip from ``--num-frames``. A registered
    video request schema picks its own task from the conditioning frames, so a
    run without them would record text-to-video under ``image-to-video``.

    Raises:
        ValueError: If ``--num-frames`` or ``--keyframes`` does not fit the
            task and the video request schema.
    """
    if benchmark_task not in VIDEO_GENERATION_TASKS:
        return
    schema = args.video_request_schema
    if schema == "default":
        if args.num_frames is None:
            raise ValueError(
                f"--num-frames is required for --benchmark-task {benchmark_task}"
            )
        return
    if benchmark_task == "image-to-video" and args.keyframes is None:
        raise ValueError(
            f"--video-request-schema {schema} needs --keyframes"
            " for --benchmark-task image-to-video"
        )
    if benchmark_task == "text-to-video" and args.keyframes is not None:
        raise ValueError(
            f"--keyframes conditions a {schema} request on images, so it"
            " needs --benchmark-task image-to-video"
        )


def sample_requests(
    *,
    args: ServingBenchmarkConfig,
    dataset: ResolvedDataset,
    benchmark_task: BenchmarkTask,
    tokenizer: PreTrainedTokenizerBase | None,
    chat: bool,
    seeds: Seeds,
    pool: TokenizerPool | None = None,
    shuffle: bool = True,
) -> Samples:
    """Sample requests from the dataset for use in a benchmark.

    Args:
        args: Command-line arguments passed to benchmark_serving.py
        dataset: The dataset to sample from.
        benchmark_task: What type of model is being benchmarked.
        tokenizer: Tokenizer for measuring token lengths of samples.
        chat: Whether the model is being benchmarked with a chat endpoint.
        seeds: Seeds of the sample's random draws.
        pool: A tokenizer pool the caller owns, or None to start one when a
            dataset encodes in parallel.
        shuffle: Whether the dataset may shuffle; False keeps its order.

    Returns:
        The sampled requests.
    """
    spec = dataset.spec
    output_lengths: list[int] | None = None
    tools: list[ToolConfig] | None = None
    if benchmark_task == "text-generation":
        if tokenizer is None:
            raise ValueError(
                "Tokenizer is required for text-generation benchmarks"
            )

        if args.num_chat_sessions and not spec.multiturn_chat:
            raise ValueError(
                f"Multiturn chat is not supported for dataset {dataset}"
            )

        logger.info("sampling requests")

        if args.num_prompts is not None:
            num_requests = args.num_prompts
        elif args.num_chat_sessions is not None:
            num_requests = args.num_chat_sessions
        else:
            raise ValueError(
                "Please specify either '--num-prompts' or '--num-chat-sessions'."
            )

        # NOTE: args.output_lengths is a path to a YAML file, while output_lengths
        # is a list of ints.
        if args.output_lengths is None:
            output_lengths = None
        elif isinstance(args.output_lengths, str) and os.path.exists(
            args.output_lengths
        ):
            with open(args.output_lengths) as f:
                output_lengths = yaml.safe_load(f)["output_lengths"]
        else:
            output_lengths = [int(args.output_lengths)] * num_requests

        tools = _resolve_agentic_tool_profiles(args)

        if benchmark_task not in spec.tasks:
            raise ValueError(f"Unknown / unsupported dataset: {dataset}")
    elif benchmark_task in PIXEL_GENERATION_TASKS:
        if (
            args.agentic_tool_profiles is not None
            or args.agentic_rounds_per_turn is not None
        ):
            raise ValueError(
                "--agentic-tool-profiles is not supported for"
                f" {benchmark_task}: the agent loop is assembled on the"
                " text-generation multiturn path."
            )
        if args.num_prompts is None:
            raise ValueError(
                "Please specify '--num-prompts' for "
                f"{benchmark_task} benchmarks."
            )
        if benchmark_task not in spec.tasks:
            raise ValueError(
                f"{benchmark_task} currently supports only "
                f"--dataset-name {' or '.join(datasets_for_task(benchmark_task))}"
            )
        _check_video_flags(args, benchmark_task)
        logger.info("sampling requests")
    else:
        raise ValueError(f"Unsupported benchmark task: {benchmark_task}")

    return spec.sample(
        SampleInputs(
            config=args,
            source=spec.source,
            data_path=dataset.data_path,
            benchmark_task=benchmark_task,
            tokenizer=tokenizer,
            chat=chat,
            output_lengths=output_lengths,
            tools=tools,
            seeds=seeds,
            pool=pool,
            shuffle=shuffle,
        )
    )
