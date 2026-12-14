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

"""The one signature every dataset samples through."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from ..seeds import Seeds
from ..tasks import BenchmarkTask
from ._tokenizer_pool import TokenizerPool
from .agentic_tools import ToolConfig
from .source import (
    DatasetSource,
    HuggingFaceCachedSource,
    HuggingFaceStreamedSource,
)
from .types import Samples

if TYPE_CHECKING:
    # The config imports this package, so it is imported for typing only.
    from ..config import ServingBenchmarkConfig


@dataclass(frozen=True)
class SampleInputs:
    """Everything a dataset's sampler reads to sample one workload.

    ``config`` carries every benchmark option. The other fields are what the
    caller resolves once for every dataset: the dataset's source and the file
    resolved from it, the task, the tokenizer, whether the endpoint is a chat
    endpoint, the output lengths ``--output-lengths`` pins, the agentic tool
    profiles, the seeds of the sample's random draws, a tokenizer pool the
    caller may own, and whether the caller lets the sampler shuffle.
    """

    config: ServingBenchmarkConfig
    source: DatasetSource | None
    """The registered source the dataset reads, or None when it generates it."""
    data_path: str | None
    """The file the dataset reads, resolved from its source."""
    benchmark_task: BenchmarkTask
    tokenizer: PreTrainedTokenizerBase | None
    chat: bool
    output_lengths: list[int] | None
    tools: list[ToolConfig] | None
    seeds: Seeds
    pool: TokenizerPool | None = None
    """A tokenizer pool the caller owns, or None to start one per sample."""
    shuffle: bool = True
    """Whether the sampler may shuffle; False keeps the dataset's order."""

    @property
    def data_file(self) -> str:
        """Returns the resolved data file, which a file-based dataset requires."""
        assert self.data_path is not None
        return self.data_path

    @property
    def cached_source(self) -> HuggingFaceCachedSource:
        """Returns the source, which a cached Hugging Face dataset requires."""
        assert isinstance(self.source, HuggingFaceCachedSource)
        return self.source

    @property
    def streamed_source(self) -> HuggingFaceStreamedSource:
        """Returns the source, which a streamed dataset requires."""
        assert isinstance(self.source, HuggingFaceStreamedSource)
        return self.source

    @property
    def num_prompts(self) -> int:
        """Returns ``--num-prompts``, which a single-turn sampler requires."""
        assert self.config.num_prompts is not None
        return self.config.num_prompts

    @property
    def text_tokenizer(self) -> PreTrainedTokenizerBase:
        """Returns the tokenizer, which every text dataset requires."""
        assert self.tokenizer is not None
        return self.tokenizer

    @property
    def shuffle_unless_pinned(self) -> bool:
        """Whether to shuffle when no output lengths are pinned or recorded."""
        return (
            self.shuffle
            and self.output_lengths is None
            and not self.config.record_output_lengths
        )

    @property
    def shuffle_unless_recorded(self) -> bool:
        """Whether to shuffle when output lengths are not recorded."""
        return self.shuffle and not self.config.record_output_lengths

    @property
    def num_chat_sessions(self) -> int:
        """Returns ``--num-chat-sessions``, raised by the warmup headroom.

        The headroom, ``factor * max_warmup_count``, gives the length-biased
        warmup pick room to choose from (sweeps raise it by the largest
        requested concurrency).
        """
        config = self.config
        assert config.num_chat_sessions is not None
        base = config.num_chat_sessions
        if not config.warmup_multiturn or config.warmup_oversample_factor <= 0:
            return base
        max_warmup = 0
        if config.max_concurrent_conversations is not None:
            max_warmup = max(max_warmup, config.max_concurrent_conversations)
        if config.max_concurrency:
            try:
                mcs_ints = [m for m in config.max_concurrency if m is not None]
                if mcs_ints:
                    max_warmup = max(max_warmup, max(mcs_ints))
            except Exception:
                pass
        if max_warmup <= 0:
            return base
        return base + config.warmup_oversample_factor * max_warmup

    def tokenizer_pool(self) -> AbstractContextManager[TokenizerPool]:
        """Returns the caller's pool, or a new one that closes on exit."""
        if self.pool is not None:
            return nullcontext(self.pool)
        return TokenizerPool(
            self.text_tokenizer, disable_tqdm=self.config.disable_tqdm
        )


Sampler = Callable[[SampleInputs], Samples]
