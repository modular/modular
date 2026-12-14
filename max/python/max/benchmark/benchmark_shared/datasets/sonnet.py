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

"""Sonnet dataset."""

from __future__ import annotations

from collections.abc import Sequence

from max.benchmark.benchmark_shared.seeds import Seeds
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from .sampling import SampleInputs
from .types import RequestSamples, SampledRequest, Samples


def sample_requests(
    data_path: str,
    num_requests: int,
    tokenizer: PreTrainedTokenizerBase,
    output_lengths: Sequence[int] | None = None,
    *,
    seeds: Seeds,
    input_len: int,
    prefix_len: int,
    apply_chat_template: bool,
) -> RequestSamples:
    """Samples requests from the Sonnet dataset.

    Request ``i`` draws its poem lines from ``seeds.conversation(i)``.
    """
    assert input_len > prefix_len, "input_len must be greater than prefix_len."

    # Load the dataset.
    with open(data_path) as f:
        poem_lines = f.readlines()

    # Tokenize the poem lines.
    poem_token_ids = [tokenizer.encode(line) for line in poem_lines]
    average_poem_len = sum(
        len(token_ids) for token_ids in poem_token_ids
    ) / len(poem_token_ids)

    # Base prefix for all requests.
    base_prompt = "Pick as many lines as you can from these poem lines:\n"
    base_message = [
        {
            "role": "user",
            "content": base_prompt,
        }
    ]
    base_prompt_formatted = tokenizer.apply_chat_template(
        base_message, add_generation_prompt=True, tokenize=False
    )
    base_prompt_offset = len(tokenizer.encode(base_prompt_formatted))

    assert input_len > base_prompt_offset, (
        f"input_len must be greater than {base_prompt_offset}."
    )
    num_input_lines = round((input_len - base_prompt_offset) / average_poem_len)

    # First approximately `prefix_len` number of tokens in the
    # prompt are fixed poem lines.
    assert prefix_len > base_prompt_offset, (
        f"prefix_len must be greater than {base_prompt_offset}."
    )

    num_prefix_lines = round(
        (prefix_len - base_prompt_offset) / average_poem_len
    )
    prefix_lines = poem_lines[:num_prefix_lines]

    # Sample the rest of lines per request.
    sampled_requests: list[SampledRequest] = []
    for i in range(num_requests):
        line_indices = (
            seeds.conversation(i)
            .stream()
            .choice(
                len(poem_lines),
                size=num_input_lines - num_prefix_lines,
                replace=False,
            )
        )
        sampled_lines = "".join(
            prefix_lines + [poem_lines[k] for k in line_indices]
        )

        prompt = f"{base_prompt}{sampled_lines}"
        message = [
            {
                "role": "user",
                "content": prompt,
            },
        ]
        prompt_formatted = tokenizer.apply_chat_template(
            message, add_generation_prompt=True, tokenize=False
        )
        # TODO: Figure out why MyPy can't figure this type out otherwise
        assert isinstance(prompt_formatted, str)
        prompt_len = len(tokenizer.encode(prompt_formatted))
        prompt_out = prompt_formatted if apply_chat_template else prompt
        output_len = None if output_lengths is None else output_lengths[i]
        sampled_requests.append(
            SampledRequest(
                prompt_formatted=prompt_out,
                prompt_len=prompt_len,
                output_len=output_len,
                encoded_images=[],
                ignore_eos=(output_len is not None),
            )
        )

    return RequestSamples(requests=sampled_requests)


def sample(inputs: SampleInputs) -> Samples:
    """Samples sonnet requests, templated when the endpoint is chat."""
    return sample_requests(
        inputs.data_file,
        seeds=inputs.seeds,
        num_requests=inputs.num_prompts,
        tokenizer=inputs.text_tokenizer,
        output_lengths=inputs.output_lengths,
        input_len=inputs.config.sonnet_input_len,
        prefix_len=inputs.config.sonnet_prefix_len,
        apply_chat_template=inputs.chat,
    )
