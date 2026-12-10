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

Each Hugging Face source pins a commit. A :class:`HuggingFaceCachedSource`
downloads into the Hugging Face cache, and a
:class:`HuggingFaceStreamedSource` reads over HTTP and writes nothing to it. A
shared cache that keeps only pinned revisions therefore keeps every cached file
a benchmark reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import IO

import huggingface_hub
from datasets import Dataset, load_dataset
from huggingface_hub import HfFileSystem

from ._hf_download import hf_hub_download_with_retry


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

    def open(self, path: str) -> IO[bytes]:
        """Opens a repo-relative file at the pinned revision for streaming."""
        return HfFileSystem().open(
            f"datasets/{self.repo_id}@{self.revision}/{path}", "rb"
        )
