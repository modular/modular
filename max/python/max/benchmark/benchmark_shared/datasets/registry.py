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

"""The registered benchmark datasets: where each reads its data and how it samples."""

from __future__ import annotations

import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from ..tasks import (
    IMAGE_INPUT_TASKS,
    PIXEL_GENERATION_TASKS,
    TEXT_GENERATION_TASKS,
    BenchmarkTask,
)
from . import (
    agentic_code,
    artificial_analysis,
    arxiv_summarization,
    axolotl,
    batch_job,
    chat_judge,
    code_debug,
    instruct_coder,
    nemotron_opencode,
    obfuscated_conversations,
    pixel_image_edit,
    pixel_synthetic,
    random,
    sharegpt,
    sonnet,
    vision_arena,
)
from .sampling import Sampler
from .source import (
    DatasetSource,
    HuggingFaceCachedSource,
    HuggingFaceStreamedSource,
    PackagedFileSource,
    UserFileSource,
    reject_dataset_path,
)


@dataclass(frozen=True)
class DatasetSpec:
    """How a benchmark dataset reads its data and samples requests.

    A sampler reads its data only through the :class:`SampleInputs` it is
    given, so ``source`` names everything the dataset reads. To add a
    dataset, write a module with a ``sample(inputs)`` function, register it
    here with its source, and document it in max/python/docs/cli/benchmark.rst
    (Datasets section).
    """

    source: DatasetSource | None
    """Where the dataset reads its data from, or None when it generates it.

    The source decides what ``--dataset-path`` does for the dataset.
    """
    sample: Sampler
    """Samples one workload from the dataset."""
    multiturn_chat: bool
    """Whether the dataset can sample multiturn chat sessions."""
    tasks: Collection[BenchmarkTask]
    """The benchmark tasks the dataset can sample requests for."""


@dataclass(frozen=True)
class ResolvedDataset:
    """A registered dataset with the file it reads resolved."""

    name: str
    spec: DatasetSpec
    data_path: str | None
    """The file the dataset reads, or None when it reads no single file."""

    def __str__(self) -> str:
        return self.name


# Sources that more than one dataset reads.
_SHAREGPT = HuggingFaceCachedSource(
    "anon8231489123/ShareGPT_Vicuna_unfiltered",
    "192ab2185289094fc556ec8ce5ce1e8e587154ca",
    files=("ShareGPT_V3_unfiltered_cleaned_split.json",),
)
# The train split of the default `section` config.
_ARXIV_SUMMARIZATION = HuggingFaceCachedSource(
    "ccdv/arxiv-summarization",
    "240aaf1a969b3f8cd0ade6986bfad0cd730ee288",
    files=("section/train-*",),
)

DATASETS: Mapping[str, DatasetSpec] = {
    "agentic-code": DatasetSpec(
        source=HuggingFaceCachedSource(
            "novita/agentic_code_dataset_22",
            "8eae8cbf491b4b44fc7c6b3b9a1bf28e381b9bd9",
            files=("e22_sessions_openai.json",),
        ),
        sample=agentic_code.sample,
        multiturn_chat=True,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "artificial-analysis": DatasetSpec(
        source=_ARXIV_SUMMARIZATION,
        sample=artificial_analysis.sample,
        multiturn_chat=False,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "arxiv-summarization": DatasetSpec(
        source=_ARXIV_SUMMARIZATION,
        sample=arxiv_summarization.sample,
        multiturn_chat=False,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "axolotl": DatasetSpec(
        source=PackagedFileSource("axolotl_dummy.json"),
        sample=axolotl.sample,
        multiturn_chat=False,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "batch-job": DatasetSpec(
        source=UserFileSource(),
        sample=batch_job.sample,
        multiturn_chat=False,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "chat-judge": DatasetSpec(
        source=UserFileSource(),
        sample=chat_judge.sample,
        multiturn_chat=True,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "code_debug": DatasetSpec(
        source=HuggingFaceCachedSource(
            "xinrongzhang2022/InfiniteBench",
            "90f0394333616266d9fe85824ceaf505093cbaa5",
            files=("code_debug.jsonl",),
        ),
        sample=code_debug.sample,
        multiturn_chat=True,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "instruct-coder": DatasetSpec(
        source=HuggingFaceCachedSource(
            "likaixin/InstructCoder",
            "6a778a720284d6520b56bd03d5c3070930d41071",
            files=("train.json",),
        ),
        sample=instruct_coder.sample,
        multiturn_chat=True,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "local-image": DatasetSpec(
        source=UserFileSource(),
        sample=pixel_image_edit.sample,
        multiturn_chat=False,
        tasks=IMAGE_INPUT_TASKS,
    ),
    "nemotron-opencode": DatasetSpec(
        source=HuggingFaceStreamedSource(
            "nvidia/Nemotron-SFT-OpenCode-v1",
            "556d5237acff203f3e1a0be49428634c3606cda2",
            reason=(
                "33 GB across six subsets, of which sampling reads the first"
                " rows of one"
            ),
        ),
        sample=nemotron_opencode.sample,
        multiturn_chat=True,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "obfuscated-conversations": DatasetSpec(
        source=UserFileSource(),
        sample=obfuscated_conversations.sample,
        multiturn_chat=False,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "random": DatasetSpec(
        source=None,
        sample=random.sample,
        multiturn_chat=True,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "sharegpt": DatasetSpec(
        source=_SHAREGPT,
        sample=sharegpt.sample,
        multiturn_chat=False,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "sonnet": DatasetSpec(
        source=PackagedFileSource("sonnet_4x.txt"),
        sample=sonnet.sample,
        multiturn_chat=False,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "synthetic": DatasetSpec(
        source=_SHAREGPT,
        sample=random.sample_synthetic,
        multiturn_chat=True,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "synthetic-pixel": DatasetSpec(
        source=None,
        sample=pixel_synthetic.sample,
        multiturn_chat=False,
        tasks=PIXEL_GENERATION_TASKS,
    ),
    "vision-arena": DatasetSpec(
        source=HuggingFaceCachedSource(
            "lmarena-ai/vision-arena-bench-v0.1",
            "3abe18efa30d674a8903386b463ce278e7f41f2d",
            files=("data/train-*",),
        ),
        sample=vision_arena.sample,
        multiturn_chat=False,
        tasks=TEXT_GENERATION_TASKS,
    ),
}


def datasets_for_task(benchmark_task: BenchmarkTask) -> list[str]:
    """Returns the names of the datasets that sample ``benchmark_task``."""
    return sorted(
        name for name, spec in DATASETS.items() if benchmark_task in spec.tasks
    )


def resolve_dataset(
    name: str, dataset_path: str | None = None
) -> ResolvedDataset:
    """Resolves the file a registered dataset reads, downloading it if needed.

    Args:
        name: The dataset's registered name.
        dataset_path: The ``--dataset-path`` file, which replaces a
            single-file source, is required for a user-file source, and is an
            error for every other dataset.

    Raises:
        ValueError: If no dataset is registered as ``name``, or
            ``dataset_path`` does not fit the dataset's source.
    """
    spec = DATASETS.get(name)
    if spec is None:
        raise ValueError(
            f"Unknown dataset: {name}. "
            f"Available datasets: {', '.join(sorted(DATASETS))}"
        )
    if dataset_path is not None and not os.path.exists(dataset_path):
        raise ValueError(f"Dataset path {dataset_path} does not exist")
    try:
        if spec.source is None:
            reject_dataset_path(dataset_path)
            data_path = None
        else:
            data_path = spec.source.resolve(dataset_path)
    except ValueError as e:
        raise ValueError(f"--dataset-name {name} {e}") from e
    return ResolvedDataset(name=name, spec=spec, data_path=data_path)
