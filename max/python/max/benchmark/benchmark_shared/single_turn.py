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

"""Single-turn benchmark request generation and execution."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncGenerator, Iterable, Sequence
from typing import Any

try:
    from asyncio import TaskGroup  # type: ignore[attr-defined]  # added in 3.11
except ImportError:
    from taskgroup import TaskGroup  # Python < 3.11 backport

from max.benchmark.benchmark_shared.config import SamplingConfig
from max.benchmark.benchmark_shared.datasets import SampledRequest
from max.benchmark.benchmark_shared.datasets.types import (
    ChatSamples,
    PixelGenerationSampledRequest,
    Samples,
    TextContentBlock,
)
from max.benchmark.benchmark_shared.lora_benchmark_manager import (
    LoRABenchmarkManager,
)
from max.benchmark.benchmark_shared.request import (
    BaseRequestFuncInput,
    BaseRequestFuncOutput,
    ChatMessage,
    PixelGenerationRequestFuncInput,
    RequestDriver,
    RequestFuncInput,
    mark_cancelled_if_past_deadline,
    progressbar_request_driver,
    prompt_carries_image,
    tag_lora_route,
    tag_response_format_outcome,
)
from max.benchmark.benchmark_shared.seeds import Seeds
from max.benchmark.benchmark_shared.tasks import (
    PIXEL_GENERATION_TASKS,
    BenchmarkTask,
)
from max.benchmark.benchmark_shared.utils import (
    deadline_passed,
    deadline_remaining_s,
    exceeds_deadline,
)

logger = logging.getLogger(__name__)

_IMAGE_PRIMING_TEXT = "Describe the image."


def _prepend_run_prefix_to_formatted_prompt(
    prompt: str | list[ChatMessage], run_prefix: str
) -> str | list[ChatMessage]:
    """Return a new prompt with `run_prefix` prepended to the first message."""
    if isinstance(prompt, str):
        return run_prefix + prompt

    # Chat format: prepend to the text content of the first message.
    # content may be a plain string or a list of typed content blocks.
    if not prompt:
        raise ValueError("run_prefix: empty prompt list")
    msg = prompt[0]
    content = msg.content
    if isinstance(content, str):
        new_msg = ChatMessage(role=msg.role, content=run_prefix + content)
    elif isinstance(content, list):
        text_block_idx = next(
            (
                idx
                for idx, block in enumerate(content)
                if isinstance(block, TextContentBlock)
            ),
            None,
        )
        if text_block_idx is None:
            raise ValueError(
                "run_prefix: no text block found in content list; cannot"
                " prepend run prefix"
            )
        text_block = content[text_block_idx]
        assert isinstance(text_block, TextContentBlock)
        new_block = TextContentBlock(text=run_prefix + text_block.text)
        new_content = [
            *content[:text_block_idx],
            new_block,
            *content[text_block_idx + 1 :],
        ]
        new_msg = ChatMessage(role=msg.role, content=new_content)
    else:
        raise ValueError(
            "run_prefix: unsupported prompt shape for first message"
        )
    return [new_msg, *prompt[1:]]


def build_single_turn_request_input(
    *,
    benchmark_task: BenchmarkTask,
    request: SampledRequest,
    model_id: str,
    lora_id: str | None,
    api_url: str,
    sampling: SamplingConfig,
    max_output_len: int | None,
    run_prefix: str | None = None,
    run_prefix_len: int = 0,
    disable_ignore_eos: bool = False,
) -> BaseRequestFuncInput:
    """Builds the request input for one sampled request."""
    request_model_id = model_id if lora_id is None else lora_id
    if benchmark_task == "text-generation":
        max_tokens = min(
            filter(None, (request.output_len, max_output_len)),
            default=None,
        )
        prompt = request.prompt_formatted
        prompt_len = request.prompt_len
        if run_prefix:
            prompt = _prepend_run_prefix_to_formatted_prompt(prompt, run_prefix)
            prompt_len = prompt_len + run_prefix_len
        return RequestFuncInput(
            model=request_model_id,
            session_id=None,
            sampling=sampling,
            prompt=prompt,
            images=request.encoded_images,
            api_url=api_url,
            prompt_len=prompt_len,
            max_tokens=max_tokens,
            ignore_eos=request.ignore_eos and not disable_ignore_eos,
            response_format=request.response_format,
            tools=request.tools,
            # Datasets such as batch-job attach images to the prompt messages
            # and leave ``encoded_images`` empty.
            prompt_carries_image=prompt_carries_image(prompt),
            lora_id=lora_id,
        )
    if benchmark_task in PIXEL_GENERATION_TASKS:
        if not isinstance(request, PixelGenerationSampledRequest):
            raise TypeError(
                "pixel-generation benchmark requires PixelGenerationSampledRequest."
            )
        prompt = request.prompt_formatted
        if run_prefix and isinstance(prompt, str):
            prompt = run_prefix + prompt
        return PixelGenerationRequestFuncInput(
            model=request_model_id,
            session_id=None,
            prompt=prompt,
            input_image_paths=request.input_image_paths,
            api_url=api_url,
            image_options=request.image_options,
        )
    raise ValueError(f"Unsupported benchmark task: {benchmark_task}")


async def get_request(
    input_requests: Sequence[SampledRequest],
    request_rate: float,
    timing_data: dict[str, list[float]],
    seeds: Seeds,
    burstiness: float = 1.0,
    benchmark_should_end_time: int | None = None,
) -> AsyncGenerator[SampledRequest, None]:
    """Asynchronously generates requests at a specified rate.

    Burstiness is OPTIONAL.

    Args:
        input_requests:
            A list of input requests, each represented as a SampledRequest.
        request_rate:
            The rate at which requests are generated (requests/s).
        burstiness:
            The burstiness factor of the request generation.
            Only takes effect when request_rate is not inf.
            Default value is 1, which follows a Poisson process.
            Otherwise, the request intervals follow a gamma distribution.
            A lower burstiness value (0 < burstiness < 1) results
            in more bursty requests, while a higher burstiness value
            (burstiness > 1) results in a more uniform arrival of requests.
        timing_data:
            Dictionary where timing data will be collected with keys:
            - 'intervals': List of actual time intervals between requests
        seeds:
            Seeds of the benchmark's random draws; the gap before request k
            comes from ``seeds.arrival(k)``.
        benchmark_should_end_time:
            A ``perf_counter_ns()`` deadline; generation stops once it passes.
    """
    # Calculate scale parameter theta to maintain the desired request_rate.
    assert burstiness > 0, (
        f"A positive burstiness factor is expected, but given {burstiness}."
    )
    theta = 1.0 / (request_rate * burstiness)

    # Initialize timing data collection - always enabled
    timing_data.setdefault("intervals", [])

    start_time = time.perf_counter()
    last_request_time = start_time

    for k, request in enumerate(input_requests):
        current_time = time.perf_counter()

        # Record timestamp when request is yielded
        if last_request_time != start_time:
            actual_interval = current_time - last_request_time
            timing_data["intervals"].append(actual_interval)

        yield request

        # Update last_request_time for next iteration
        last_request_time = current_time

        if request_rate == float("inf"):
            # If the request rate is infinity, then we don't need to wait.
            continue

        # Sample the request interval from the gamma distribution.
        # If burstiness is 1, it follows exponential distribution.
        interval = (
            seeds.arrival(k + 1).stream().gamma(shape=burstiness, scale=theta)
        )
        if exceeds_deadline(interval, benchmark_should_end_time):
            return
        await asyncio.sleep(interval)


async def run_single_turn_benchmark(
    *,
    input_requests: Sequence[SampledRequest],
    benchmark_task: BenchmarkTask,
    request_rate: float,
    burstiness: float,
    timing_data: dict[str, list[float]] | None,
    semaphore: contextlib.AbstractAsyncContextManager[None],
    benchmark_should_end_time: int | None,
    request_driver: RequestDriver,
    model_id: str,
    api_url: str,
    max_output_len: int | None,
    sampling: SamplingConfig,
    lora_manager: LoRABenchmarkManager | None,
    seeds: Seeds,
    run_prefix: str | None = None,
    run_prefix_len: int = 0,
    disable_ignore_eos: bool = False,
) -> list[BaseRequestFuncOutput]:
    """Run single-turn benchmark scenario."""
    if timing_data is None:
        timing_data = {}

    async def limited_request_func(
        request_func_input: BaseRequestFuncInput,
    ) -> BaseRequestFuncOutput:
        async with semaphore:
            if (
                benchmark_should_end_time is not None
                and time.perf_counter_ns() >= benchmark_should_end_time
            ):
                return request_func_input.get_output_type()(
                    cancelled=True, request_submit_time=time.perf_counter()
                )
            remaining_s = deadline_remaining_s(benchmark_should_end_time)
            try:
                output = await asyncio.wait_for(
                    request_driver.request(request_func_input),
                    timeout=remaining_s,
                )
            except asyncio.TimeoutError:
                return request_func_input.get_output_type()(
                    cancelled=True, request_submit_time=time.perf_counter()
                )
            tag_response_format_outcome(output, request_func_input)
            tag_lora_route(output, request_func_input)
            return mark_cancelled_if_past_deadline(
                output, benchmark_should_end_time
            )

    tasks: list[asyncio.Task[BaseRequestFuncOutput]] = []
    request_idx = 0
    async for request in get_request(
        input_requests,
        request_rate,
        timing_data,
        seeds,
        burstiness,
        benchmark_should_end_time=benchmark_should_end_time,
    ):
        # If we've hit the time limit, then don't issue any more requests
        if benchmark_should_end_time is not None:
            if time.perf_counter_ns() >= benchmark_should_end_time:
                break

        # Determine which LoRA to use for this request
        lora_id = None
        if lora_manager:
            lora_id = lora_manager.get_lora_for_request(request_idx)

        request_func_input = build_single_turn_request_input(
            benchmark_task=benchmark_task,
            request=request,
            model_id=model_id,
            lora_id=lora_id,
            api_url=api_url,
            sampling=sampling,
            max_output_len=max_output_len,
            run_prefix=run_prefix,
            run_prefix_len=run_prefix_len,
            disable_ignore_eos=disable_ignore_eos,
        )
        tasks.append(
            asyncio.create_task(limited_request_func(request_func_input))
        )
        request_idx += 1

    outputs = await asyncio.gather(*tasks)

    if deadline_passed(benchmark_should_end_time):
        cancelled = sum(1 for o in outputs if o.cancelled)
        logger.info(
            "Benchmark stopped by the duration limit"
            " (--max-benchmark-duration-s):"
            f" dispatched {len(outputs)} of {len(input_requests)} requests,"
            f" {cancelled} cancelled in flight."
        )

    return outputs


# A --tools run has at most two (with and without); far more means the dataset
# attaches its own tools per request.
_MAX_EXPECTED_TOOL_VARIANTS = 8


def _warmup_tool_variants(
    samples: Samples, api_url: str
) -> list[list[dict[str, Any]] | None]:
    """Distinct tool lists the measured requests send, tool-free included.

    Chat templates render tools ahead of the user message, so a prefix seeded
    without them misses for every tool-bearing request. Only the chat driver
    sends tools; elsewhere every variant would be the same request.
    """
    if not api_url.endswith("chat/completions"):
        return [None]
    if isinstance(samples, ChatSamples):
        tool_lists: Iterable[list[dict[str, Any]] | None] = (
            message.tools
            for session in samples.chat_sessions
            for message in session.messages
            if message.source == "user"
        )
    else:
        tool_lists = (request.tools for request in samples.requests)
    # The driver sends an empty list as no tools, so the two are one variant.
    variants = {
        json.dumps(tools or None, sort_keys=True): tools or None
        for tools in tool_lists
    }
    return list(variants.values()) or [None]


async def _send_warmup_requests(
    request_driver: RequestDriver,
    inputs: Sequence[RequestFuncInput],
    max_concurrency: int,
    *,
    disable_tqdm: bool,
    desc: str,
) -> list[BaseRequestFuncOutput]:
    """Sends warmup requests concurrently and returns their outputs in order."""
    results: list[BaseRequestFuncOutput | None] = [None] * len(inputs)
    semaphore = asyncio.Semaphore(max_concurrency)
    with progressbar_request_driver(
        request_driver, len(inputs), disable_tqdm=disable_tqdm, desc=desc
    ) as driver:

        async def _run_index(idx: int, inp: RequestFuncInput) -> None:
            async with semaphore:
                results[idx] = await driver.request(inp)

        async with TaskGroup() as tg:
            for idx, inp in enumerate(inputs):
                tg.create_task(_run_index(idx, inp))
    outputs: list[BaseRequestFuncOutput] = []
    for idx, result in enumerate(results):
        if result is None:
            raise RuntimeError(
                f"Warmup task {idx} did not produce a result (this is a bug)"
            )
        outputs.append(result)
    return outputs


async def prime_shared_contexts(
    model_id: str,
    api_url: str,
    samples: Samples,
    request_driver: RequestDriver,
    sampling: SamplingConfig,
    max_concurrency: int,
    run_prefix: str | None = None,
    run_prefix_len: int = 0,
    disable_tqdm: bool = False,
) -> None:
    """Warm up prefix caching by sending each shared context for prefilling."""
    warmup_entries = samples.shared_contexts

    if not warmup_entries:
        logger.warning(
            "shared_contexts is empty; the prefix cache could not be primed."
            " Check that --random-sys-prompt-ratio > 0 (and"
            " --fit-distributions for instruct-coder/agentic-code) and that"
            " input lengths are sufficient to produce a non-trivial shared"
            " context."
        )
        return

    is_chat = isinstance(samples, ChatSamples)
    tool_variants = _warmup_tool_variants(samples, api_url)
    num_warmups = len(warmup_entries) * len(tool_variants)
    logger.info(
        "Warming prefix cache with %d unique shared context(s) x %d tool"
        " variant(s) (%d requests)...",
        len(warmup_entries),
        len(tool_variants),
        num_warmups,
    )
    if len(tool_variants) > _MAX_EXPECTED_TOOL_VARIANTS:
        logger.warning(
            "Prefix-cache warmup: the workload sends %d distinct tool lists,"
            " and each shared context is seeded once per list, so the warmup"
            " grows with the number of lists.",
            len(tool_variants),
        )

    warmup_inputs: list[RequestFuncInput] = []
    warmup_labels: list[tuple[int, int]] = []
    for entry_idx, entry in enumerate(warmup_entries):
        warmup_prompt: str | list[ChatMessage]
        if is_chat:
            warmup_prompt = [
                ChatMessage(
                    role="user",
                    content=[TextContentBlock(text=entry.text)],
                )
            ]
        else:
            warmup_prompt = entry.text

        if run_prefix:
            warmup_prompt = _prepend_run_prefix_to_formatted_prompt(
                warmup_prompt, run_prefix
            )

        for variant_idx, tools in enumerate(tool_variants):
            warmup_labels.append((entry_idx, variant_idx))
            warmup_inputs.append(
                RequestFuncInput(
                    model=model_id,
                    session_id=None,
                    sampling=sampling,
                    prompt=warmup_prompt,
                    images=[],
                    api_url=api_url,
                    prompt_len=entry.num_tokens + run_prefix_len,
                    max_tokens=1,
                    ignore_eos=True,
                    tools=tools,
                    is_cache_warmup=True,
                )
            )

    warmup_start = time.perf_counter()
    warmup_results = await _send_warmup_requests(
        request_driver,
        warmup_inputs,
        max_concurrency,
        disable_tqdm=disable_tqdm,
        desc="prefix-cache warmup",
    )
    warmup_elapsed_s = time.perf_counter() - warmup_start
    for sys_idx, (inp, result) in enumerate(
        zip(warmup_inputs, warmup_results, strict=True)
    ):
        if not result.success:
            entry_idx, variant_idx = warmup_labels[sys_idx]
            num_tools = len(inp.tools) if inp.tools else 0
            raise ValueError(
                f"Shared context warmup request failed for context"
                f" {entry_idx}, tool variant {variant_idx} ({num_tools} tools):"
                f" (prompt: (SKIPPED), prompt_len: {inp.prompt_len}),"
                f" error: {result.error}"
            )

    logger.info(
        "Prefix cache warmup completed and took %.2f seconds.",
        warmup_elapsed_s,
    )


async def prime_image_pool(
    model_id: str,
    api_url: str,
    samples: Samples,
    request_driver: RequestDriver,
    sampling: SamplingConfig,
    max_concurrency: int,
    run_prefix: str | None = None,
    disable_tqdm: bool = False,
) -> None:
    """Sends each shared-pool image once, so the measured run reuses it warm.

    A production server has already seen the images its clients resend.
    One image per request keeps each request within the image-count and
    context limits that the run's own image requests already meet.
    """
    images = samples.shared_images
    if not images:
        logger.warning(
            "Image reuse is on, but no request carries a pooled image; the"
            " image pool was not primed."
        )
        return

    prompt: str | list[ChatMessage] = [
        ChatMessage(
            role="user", content=[TextContentBlock(text=_IMAGE_PRIMING_TEXT)]
        )
    ]
    if run_prefix:
        prompt = _prepend_run_prefix_to_formatted_prompt(prompt, run_prefix)
    inputs = [
        RequestFuncInput(
            model=model_id,
            session_id=None,
            sampling=sampling,
            prompt=prompt,
            images=[image],
            api_url=api_url,
            prompt_len=0,
            max_tokens=1,
            ignore_eos=True,
            is_cache_warmup=True,
        )
        for image in images
    ]

    start = time.perf_counter()
    results = await _send_warmup_requests(
        request_driver,
        inputs,
        max_concurrency,
        disable_tqdm=disable_tqdm,
        desc="image-pool warmup",
    )
    for idx, result in enumerate(results):
        if not result.success:
            raise ValueError(
                f"Image-pool warmup request {idx} failed: {result.error}"
            )
    logger.info(
        "Primed %d pool image(s) in %.2f seconds",
        len(images),
        time.perf_counter() - start,
    )


async def run_single_test_prompt(
    benchmark_task: BenchmarkTask,
    model_id: str,
    api_url: str,
    samples: Samples,
    request_driver: RequestDriver,
    sampling: SamplingConfig,
    max_output_len: int | None,
    run_prefix: str | None = None,
    run_prefix_len: int = 0,
) -> BaseRequestFuncOutput:
    """Runs one test prompt through the request driver."""
    if isinstance(samples, ChatSamples):
        test_question = samples.chat_sessions[0].messages[0]
        test_answer = samples.chat_sessions[0].messages[1]
        test_request = SampledRequest(
            prompt_formatted=[
                ChatMessage(
                    role="user",
                    content=[TextContentBlock(text=test_question.content)],
                )
            ],
            prompt_len=test_question.num_tokens,
            output_len=test_answer.num_tokens,
            encoded_images=[],
            ignore_eos=True,
        )
        # Chat samples define their own target output length per turn.
        test_max_output_len = None
    else:
        test_request = samples.requests[0]
        test_max_output_len = max_output_len

    test_input = build_single_turn_request_input(
        benchmark_task=benchmark_task,
        request=test_request,
        model_id=model_id,
        lora_id=None,
        api_url=api_url,
        sampling=sampling,
        max_output_len=test_max_output_len,
        run_prefix=run_prefix,
        run_prefix_len=run_prefix_len,
    )
    return await request_driver.request(test_input)
