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


"""Where benchmark datasets read their data from.

Each source decides what ``--dataset-path`` does for a dataset that reads it.
Each Hugging Face source pins a commit. A :class:`HuggingFaceCachedSource`
downloads into the Hugging Face cache, and a
:class:`HuggingFaceStreamedSource` reads over HTTP and writes nothing to it. A
shared cache that keeps only pinned revisions therefore keeps every cached file
a benchmark reads.
"""

from __future__ import annotations

import importlib.resources
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Protocol

import huggingface_hub
from datasets import Dataset, load_dataset
from huggingface_hub import HfFileSystem

from ._hf_download import hf_hub_download_with_retry


class DatasetSource(Protocol):
    """Where a registered dataset reads its data from."""

    def resolve(self, dataset_path: str | None) -> str | None:
        """Returns the file the dataset reads, applying ``--dataset-path``.

        Args:
            dataset_path: The ``--dataset-path`` file, or None.

        Returns:
            The file the dataset reads, or None when the dataset reads its data
            through the source as it samples.

        Raises:
            ValueError: If ``dataset_path`` does not fit this source. The
                message describes the dataset without naming it.
        """
        ...


def reject_dataset_path(dataset_path: str | None) -> None:
    """Rejects ``--dataset-path`` for a dataset that reads no single file.

    Raises:
        ValueError: If ``dataset_path`` is given.
    """
    if dataset_path is not None:
        raise ValueError(
            "does not read --dataset-path; it reads no single file to replace"
        )


@dataclass(frozen=True)
class HuggingFaceCachedSource:
    """A Hub dataset that is downloaded into the Hugging Face cache.

    ``files`` are the repo-relative paths or glob patterns the benchmark reads;
    empty means the whole repo. A cache that pins datasets pins this revision
    and exactly these files.
    """

    repo_id: str
    revision: str
    files: tuple[str, ...] = ()

    def resolve(self, dataset_path: str | None) -> str | None:
        """Returns ``dataset_path`` or the downloaded file, for a single file.

        A source of several files or of a glob reads them as the dataset
        samples, so it resolves to no path and rejects ``dataset_path``.
        """
        single_file = len(self.files) == 1 and not any(
            char in self.files[0] for char in "*?["
        )
        if not single_file:
            reject_dataset_path(dataset_path)
            return None
        return dataset_path or self.fetch_file()

    def fetch_file(self) -> str:
        """Downloads the one file this dataset reads and returns its path."""
        assert len(self.files) == 1, f"{self.repo_id} names {self.files}"
        return hf_hub_download_with_retry(
            repo_id=self.repo_id,
            filename=self.files[0],
            revision=self.revision,
            repo_type="dataset",
        )

    def load_parquet(self) -> Dataset:
        """Downloads the parquet files ``files`` match and loads them.

        Files load in path order, the order ``load_dataset`` reads the repo's
        own split in.
        """
        snapshot = Path(
            huggingface_hub.snapshot_download(
                repo_id=self.repo_id,
                revision=self.revision,
                repo_type="dataset",
                allow_patterns=list(self.files) or None,
            )
        )
        paths = sorted(
            str(path)
            for pattern in self.files or ("**/*.parquet",)
            for path in snapshot.glob(pattern)
        )
        dataset = load_dataset("parquet", data_files=paths, split="train")
        assert isinstance(dataset, Dataset)
        return dataset


@dataclass(frozen=True)
class HuggingFaceStreamedSource:
    """A Hub dataset that is read over HTTP and never cached.

    For a dataset too large to cache when a benchmark reads only part of it.
    ``reason`` says why it is not cached.
    """

    repo_id: str
    revision: str
    reason: str

    def resolve(self, dataset_path: str | None) -> None:
        """Rejects ``dataset_path``, because the dataset streams its files."""
        reject_dataset_path(dataset_path)

    def open(self, path: str) -> IO[bytes]:
        """Opens a repo-relative file at the pinned revision for streaming."""
        return HfFileSystem().open(
            f"datasets/{self.repo_id}@{self.revision}/{path}", "rb"
        )


@dataclass(frozen=True)
class PackagedFileSource:
    """A file shipped in this package's ``packaged_data`` directory."""

    name: str

    def resolve(self, dataset_path: str | None) -> str:
        """Returns ``dataset_path``, or the packaged file without one."""
        return dataset_path or self.path()

    def path(self) -> str:
        """Returns the file's path on disk."""
        with importlib.resources.path(
            f"{__package__}.packaged_data", self.name
        ) as path:
            # FIXME: In some installation scenarios, this path is a temporary
            # file that will be deleted when we exit the context manager.
            return str(path)


@dataclass(frozen=True)
class UserFileSource:
    """The file passed with ``--dataset-path``."""

    def resolve(self, dataset_path: str | None) -> str:
        """Returns ``dataset_path``, which this source requires."""
        if dataset_path is None:
            raise ValueError("reads a local file; pass --dataset-path")
        return dataset_path


SHAREGPT = HuggingFaceCachedSource(
    "anon8231489123/ShareGPT_Vicuna_unfiltered",
    "192ab2185289094fc556ec8ce5ce1e8e587154ca",
    files=("ShareGPT_V3_unfiltered_cleaned_split.json",),
)
CODE_DEBUG = HuggingFaceCachedSource(
    "xinrongzhang2022/InfiniteBench",
    "90f0394333616266d9fe85824ceaf505093cbaa5",
    files=("code_debug.jsonl",),
)
AGENTIC_CODE = HuggingFaceCachedSource(
    "novita/agentic_code_dataset_22",
    "8eae8cbf491b4b44fc7c6b3b9a1bf28e381b9bd9",
    files=("e22_sessions_openai.json",),
)
INSTRUCT_CODER = HuggingFaceCachedSource(
    "likaixin/InstructCoder",
    "6a778a720284d6520b56bd03d5c3070930d41071",
    files=("train.json",),
)
# The train split of the default `section` config.
ARXIV_SUMMARIZATION = HuggingFaceCachedSource(
    "ccdv/arxiv-summarization",
    "240aaf1a969b3f8cd0ade6986bfad0cd730ee288",
    files=("section/train-*",),
)
VISION_ARENA = HuggingFaceCachedSource(
    "lmarena-ai/vision-arena-bench-v0.1",
    "3abe18efa30d674a8903386b463ce278e7f41f2d",
    files=("data/train-*",),
)
NEMOTRON_OPENCODE = HuggingFaceStreamedSource(
    "nvidia/Nemotron-SFT-OpenCode-v1",
    "556d5237acff203f3e1a0be49428634c3606cda2",
    reason=(
        "33 GB across six subsets, of which sampling reads the first rows of"
        " one"
    ),
)
SONNET = PackagedFileSource("sonnet_4x.txt")
AXOLOTL = PackagedFileSource("axolotl_dummy.json")
USER_FILE = UserFileSource()
