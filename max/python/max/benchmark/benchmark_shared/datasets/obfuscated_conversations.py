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

"""Obfuscated conversations dataset."""

from __future__ import annotations

from collections.abc import Sequence

import msgspec
from max.benchmark.benchmark_shared.seeds import Seeds
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from .distribution import BaseDistribution, NormalDistribution
from .local import LocalBenchmarkDataset
from .sampling import SampleInputs
from .types import RequestSamples, SampledRequest, Samples


class ObfuscatedConversationsLine(msgspec.Struct):
    """One row of the obfuscated conversations file."""

    timestamp: str
    conversation_id: str
    messages: str


class ObfuscatedConversationsBenchmarkDataset(LocalBenchmarkDataset):
    """Obfuscated conversations dataset."""

    def sample_requests(
        self,
        num_requests: int,
        tokenizer: PreTrainedTokenizerBase,
        output_lengths: Sequence[int] | None = None,
        shuffle: bool = True,
        *,
        seeds: Seeds,
        output_len: BaseDistribution | None = None,
        **kwargs,
    ) -> RequestSamples:
        """Samples requests from the obfuscated conversations.

        With ``shuffle``, request ``i`` picks a conversation at random, with
        replacement; without it, requests take a window of consecutive
        conversations at a random start, wrapping at the end of the file.
        Request ``i`` draws its conversation and output length from
        ``seeds.conversation(i)``.

        Args:
            num_requests: Number of requests to sample.
            tokenizer: Tokenizer that measures each prompt.
            output_lengths: Pinned output lengths, one per request. They take
                precedence over ``output_len``.
            shuffle: Whether each request picks a random conversation rather
                than taking the next one of a window.
            seeds: Seeds of the benchmark's random draws.
            output_len: Distribution each request draws its output length
                from when ``output_lengths`` is not given.
            **kwargs: Accepted for interface compatibility; unused.
        """
        if output_lengths is None and output_len is None:
            raise ValueError(
                "output_lengths or output_len is required for"
                " ObfuscatedConversationsBenchmarkDataset"
            )

        assert self.dataset_path is not None, (
            "dataset_path must be provided for"
            " ObfuscatedConversationsBenchmarkDataset"
        )
        with open(self.dataset_path) as jsonl_file:
            decoded_lines = [
                msgspec.json.decode(json_line, type=ObfuscatedConversationsLine)
                for json_line in jsonl_file
            ]

        if len(decoded_lines) < num_requests:
            raise ValueError(
                f"Dataset has {len(decoded_lines)} conversations but"
                f" {num_requests} were requested"
            )

        num_lines = len(decoded_lines)
        # The start does not depend on num_requests, so a longer window
        # extends a shorter one.
        start_idx = (
            0
            if shuffle
            else int(seeds.row_order().stream().random() * num_lines)
        )

        sampled_requests: list[SampledRequest] = []
        for i in range(num_requests):
            rng = seeds.conversation(i).stream()
            conversation_idx = (
                rng.randint(num_lines)
                if shuffle
                else (start_idx + i) % num_lines
            )
            if output_lengths is not None:
                request_output_len = output_lengths[i]
            else:
                assert output_len is not None
                request_output_len = max(round(output_len.sample_value(rng)), 1)
            prompt = decoded_lines[conversation_idx].messages
            sampled_requests.append(
                SampledRequest(
                    prompt_formatted=prompt,
                    prompt_len=len(tokenizer.encode(prompt)),
                    output_len=request_output_len,
                    encoded_images=[],
                    ignore_eos=True,
                )
            )
        return RequestSamples(requests=sampled_requests)


def sample(inputs: SampleInputs) -> Samples:
    """Samples obfuscated conversations, drawing output lengths if unpinned."""
    dataset = inputs.dataset
    assert isinstance(dataset, ObfuscatedConversationsBenchmarkDataset)
    config = inputs.config
    return dataset.sample_requests(
        seeds=inputs.seeds,
        num_requests=inputs.num_prompts,
        tokenizer=inputs.text_tokenizer,
        output_lengths=inputs.output_lengths,
        shuffle=config.obfuscated_conversations_shuffle,
        output_len=NormalDistribution(
            mean=config.obfuscated_conversations_average_output_len,
            std=config.obfuscated_conversations_average_output_len
            * config.obfuscated_conversations_coefficient_of_variation,
        ),
    )
