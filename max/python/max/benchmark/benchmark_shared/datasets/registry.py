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

"""Registry mapping dataset names to their implementing classes."""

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
from .source import (
    AGENTIC_CODE,
    ARXIV_SUMMARIZATION,
    AXOLOTL,
    CODE_DEBUG,
    INSTRUCT_CODER,
    NEMOTRON_OPENCODE,
    SHAREGPT,
    SONNET,
    USER_FILE,
    VISION_ARENA,
    DatasetSource,
    reject_dataset_path,
)


@dataclass
class DatasetRegistryEntry:
    """Registry entry for a benchmark dataset."""

    class_name: str
    """The name of the BenchmarkDataset subclass that implements this dataset."""
    has_multiturn_chat_support: bool
    """Whether this dataset supports multiturn chat scenarios."""
    source: DatasetSource | None
    """Where the dataset reads its data from, or None when it generates it."""
    tasks: Collection[BenchmarkTask]
    """The benchmark tasks the dataset can sample requests for."""


"""Registry mapping dataset names to their implementation metadata and capabilities.

This registry serves as the central configuration for all supported benchmark datasets
in the serving benchmarking framework. It enables dynamic class resolution and
capability discovery without requiring explicit imports or hardcoded conditionals.

Structure:
    Each registry entry maps a dataset name (str) to a DatasetRegistryEntry containing:

    - class_name (str): The name of the BenchmarkDataset subclass that implements
      this dataset. The class must be defined in the global namespace of this module.

    - has_multiturn_chat_support (bool): Whether this dataset can generate or handle
      multiturn conversational scenarios. This affects which benchmarking modes
      and evaluation patterns can be applied to the dataset.

    - source (DatasetSource | None): Where the dataset reads its data from,
      or None when it generates its data. The source decides what
      ``--dataset-path`` does for the dataset.

    - tasks (Collection[BenchmarkTask]): The benchmark tasks the dataset can
      sample requests for.

Adding New Datasets:
    To register a new dataset:

    1. Implement a new BenchmarkDataset subclass with sample_requests(), which
       reads the file at ``self.dataset_path`` or its source.

    2. Add an entry to this registry:
       "my_dataset": DatasetRegistryEntry(
           class_name="MyDatasetBenchmarkDataset",
           has_multiturn_chat_support=True,  # or False
           source=MY_DATASET,  # or None when it generates its data
           tasks=TEXT_GENERATION_TASKS,
       )

    3. Document the dataset in max/python/docs/cli/benchmark.rst (Datasets
       section): name, source, required flags, and any dataset-specific CLI
       options.

Notes:
    - The registry is loaded at module import time and should not be modified
      at runtime unless you understand the implications for ongoing benchmarks
    - Multiturn support affects memory usage and complexity of benchmark scenarios
    - Some datasets may support multiturn technically but set it to False due
      to domain-specific constraints or intended usage patterns
"""

DATASET_REGISTRY: Mapping[str, DatasetRegistryEntry] = {
    "artificial-analysis": DatasetRegistryEntry(
        class_name="ArtificialAnalysisBenchmarkDataset",
        has_multiturn_chat_support=False,
        source=ARXIV_SUMMARIZATION,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "arxiv-summarization": DatasetRegistryEntry(
        class_name="ArxivSummarizationBenchmarkDataset",
        has_multiturn_chat_support=False,
        source=ARXIV_SUMMARIZATION,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "axolotl": DatasetRegistryEntry(
        class_name="AxolotlBenchmarkDataset",
        has_multiturn_chat_support=False,
        source=AXOLOTL,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "batch-job": DatasetRegistryEntry(
        class_name="BatchJobBenchmarkDataset",
        has_multiturn_chat_support=False,
        source=USER_FILE,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "code_debug": DatasetRegistryEntry(
        class_name="CodeDebugBenchmarkDataset",
        has_multiturn_chat_support=True,
        source=CODE_DEBUG,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "chat-judge": DatasetRegistryEntry(
        class_name="ChatJudgeBenchmarkDataset",
        has_multiturn_chat_support=True,
        source=USER_FILE,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "obfuscated-conversations": DatasetRegistryEntry(
        class_name="ObfuscatedConversationsBenchmarkDataset",
        has_multiturn_chat_support=False,
        source=USER_FILE,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "local-image": DatasetRegistryEntry(
        class_name="LocalImageBenchmarkDataset",
        has_multiturn_chat_support=False,
        source=USER_FILE,
        tasks=IMAGE_INPUT_TASKS,
    ),
    "random": DatasetRegistryEntry(
        class_name="RandomBenchmarkDataset",
        has_multiturn_chat_support=True,
        source=None,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "synthetic": DatasetRegistryEntry(
        class_name="SyntheticBenchmarkDataset",
        has_multiturn_chat_support=True,
        source=SHAREGPT,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "sharegpt": DatasetRegistryEntry(
        class_name="ShareGPTBenchmarkDataset",
        has_multiturn_chat_support=False,
        source=SHAREGPT,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "sonnet": DatasetRegistryEntry(
        class_name="SonnetBenchmarkDataset",
        has_multiturn_chat_support=False,
        source=SONNET,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "vision-arena": DatasetRegistryEntry(
        class_name="VisionArenaBenchmarkDataset",
        has_multiturn_chat_support=False,
        source=VISION_ARENA,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "synthetic-pixel": DatasetRegistryEntry(
        class_name="SyntheticPixelBenchmarkDataset",
        has_multiturn_chat_support=False,
        source=None,
        tasks=PIXEL_GENERATION_TASKS,
    ),
    "agentic-code": DatasetRegistryEntry(
        class_name="AgenticCodeBenchmarkDataset",
        has_multiturn_chat_support=True,
        source=AGENTIC_CODE,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "instruct-coder": DatasetRegistryEntry(
        class_name="InstructCoderBenchmarkDataset",
        has_multiturn_chat_support=True,
        source=INSTRUCT_CODER,
        tasks=TEXT_GENERATION_TASKS,
    ),
    "nemotron-opencode": DatasetRegistryEntry(
        class_name="NemotronOpenCodeBenchmarkDataset",
        has_multiturn_chat_support=True,
        source=NEMOTRON_OPENCODE,
        tasks=TEXT_GENERATION_TASKS,
    ),
}


def datasets_for_task(benchmark_task: BenchmarkTask) -> list[str]:
    """Returns the names of the datasets that sample ``benchmark_task``."""
    return sorted(
        name
        for name, entry in DATASET_REGISTRY.items()
        if benchmark_task in entry.tasks
    )


def resolve_data_path(
    dataset_name: str, dataset_path: str | None
) -> str | None:
    """Resolves the file a registered dataset reads from its source.

    ``--dataset-path`` replaces a single-file source, is required for a
    user-file source, and is an error for every other dataset.

    Args:
        dataset_name: The dataset's registered name.
        dataset_path: The ``--dataset-path`` file, or None.

    Returns:
        The file the dataset reads, or None when it reads no single file.

    Raises:
        ValueError: If ``dataset_path`` does not exist or does not fit the
            dataset's source.
    """
    if dataset_path is not None and not os.path.exists(dataset_path):
        raise ValueError(f"Dataset path {dataset_path} does not exist")
    source = DATASET_REGISTRY[dataset_name].source
    try:
        if source is None:
            reject_dataset_path(dataset_path)
            return None
        return source.resolve(dataset_path)
    except ValueError as e:
        raise ValueError(f"--dataset-name {dataset_name} {e}") from e
