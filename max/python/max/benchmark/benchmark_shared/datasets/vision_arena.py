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

"""VisionArena image-conversation dataset."""

from __future__ import annotations

from collections.abc import Sequence

from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from .sampling import SampleInputs
from .source import HuggingFaceCachedSource
from .types import RequestSamples, SampledRequest, Samples, encode_image


def sample_requests(
    source: HuggingFaceCachedSource,
    num_requests: int,
    tokenizer: PreTrainedTokenizerBase,
    output_lengths: Sequence[int] | None = None,
) -> RequestSamples:
    """Samples vision requests from the VisionArena dataset."""
    dataset = source.load_parquet()
    sampled_requests: list[SampledRequest] = []
    for i in range(num_requests):
        item = dataset[len(sampled_requests)]
        prompt = item["turns"][0][0]["content"]
        encoded_images = [encode_image(img) for img in item["images"]]
        prompt_len = len(tokenizer.encode(prompt))
        output_len = None if output_lengths is None else output_lengths[i]
        sampled_requests.append(
            SampledRequest(
                prompt_formatted=prompt,
                prompt_len=prompt_len,
                output_len=output_len,
                encoded_images=encoded_images,
                ignore_eos=(output_len is not None),
            )
        )
    return RequestSamples(requests=sampled_requests)


def sample(inputs: SampleInputs) -> Samples:
    """Samples VisionArena requests."""
    return sample_requests(
        inputs.cached_source,
        num_requests=inputs.num_prompts,
        tokenizer=inputs.text_tokenizer,
        output_lengths=inputs.output_lengths,
    )
