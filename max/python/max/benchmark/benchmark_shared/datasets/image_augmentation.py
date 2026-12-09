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

"""Dataset-agnostic image augmentation for benchmark workloads.

Wraps the same random-image generation `random.py` uses with distributions
over whether a request/session gets images at all, how many, and what size,
so any dataset (not just `random`) can have images mixed into its requests
via `augment_samples_with_images`.
"""

from __future__ import annotations

import dataclasses
import enum
import logging
import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from max.benchmark.benchmark_shared.ratio_split import RatioSplit
from max.benchmark.benchmark_shared.seeds import Seeds, Stream
from PIL import Image
from typing_extensions import assert_never

from .chat_judge import ChatJudgeChatSamples
from .distribution import BaseDistribution, DistributionParameter
from .types import (
    ChatMessage,
    ChatSamples,
    ChatSession,
    OpenAIImage,
    RequestSamples,
    Samples,
    SessionMessage,
    TurnSelector,
    encode_image,
)

logger = logging.getLogger(__name__)

# Reference point the token-length estimate is anchored on: a 512x512 image
# costs ~256 tokens for InternVL-style vision encoders. Real accounting is
# architecture-specific (see e.g. gemma4's patch-budget resize vs.
# qwen2_5vl's smart_resize); this is a coarse cross-architecture estimate for
# workload-shaping purposes only, not a claim about any particular model.
_REFERENCE_LONG_SIDE = 512
_REFERENCE_TOKENS = 256


def generate_random_image(height: int, width: int, rng: Stream) -> Image.Image:
    """Generate a placeholder image with a limited color palette.

    Truly random images end up too large and incompressible; a block-based
    random image with a limited palette keeps encoded payload sizes
    realistic.

    Args:
        height: Image height, in pixels.
        width: Image width, in pixels.
        rng: The random stream the block colors are drawn from.
    """
    block_size = 16
    colors = np.array([0, 64, 128, 192, 255], dtype=np.uint8)

    blocks_h = (height + block_size - 1) // block_size
    blocks_w = (width + block_size - 1) // block_size

    block_colors = rng.choice(len(colors), size=(blocks_h, blocks_w, 3))
    block_array = colors[block_colors]

    array = np.repeat(
        np.repeat(block_array, block_size, axis=0), block_size, axis=1
    )
    array = array[:height, :width]

    return Image.fromarray(array)


class ImageDimensions(NamedTuple):
    """Pixel dimensions of a generated image. Unpacks as (width, height)."""

    width: int
    height: int


def sample_image_dimensions(
    long_side_dist: BaseDistribution,
    aspect_ratio_dist: BaseDistribution,
    rng: Stream,
) -> ImageDimensions:
    """Sample pixel dimensions from long-side and aspect-ratio distributions.

    Args:
        long_side_dist: Distribution for the image's longer side, in pixels.
        aspect_ratio_dist: Distribution for width / height. Values >= 1
            produce a landscape image (long side is the width); values < 1
            produce a portrait image (long side is the height).
        rng: The random stream both sides are drawn from.

    Returns:
        An `ImageDimensions(width, height)`, each floored at 1 pixel.

    Raises:
        ValueError: If the sampled aspect ratio is not positive and finite.
    """
    long_side = max(round(long_side_dist.sample_value(rng)), 1)
    aspect_ratio = aspect_ratio_dist.sample_value(rng)
    if not math.isfinite(aspect_ratio) or aspect_ratio <= 0:
        raise ValueError(
            "--image-aspect-ratio must sample positive, finite values (width /"
            f" height); got {aspect_ratio}."
        )
    if aspect_ratio >= 1:
        width = long_side
        height = max(round(long_side / aspect_ratio), 1)
    else:
        height = long_side
        width = max(round(long_side * aspect_ratio), 1)
    return ImageDimensions(width=width, height=height)


def estimate_image_token_len(width: int, height: int) -> int:
    """Estimate the vision-token cost of one image, scaled by pixel area.

    Anchored on a 512x512 image costing 256 tokens. Scaling by area rather
    than by the long side alone keeps `--image-aspect-ratio` meaningful: a
    1024x256 image costs a quarter of a 1024x1024 one, matching how
    patch-based vision encoders price an image.
    """
    scale = (width * height) / (_REFERENCE_LONG_SIDE**2)
    return max(round(_REFERENCE_TOKENS * scale), 1)


class _ImagePlan(NamedTuple):
    """The images one request or turn will carry, before any pixels exist."""

    dimensions: list[ImageDimensions]
    tokens: int


def _plan_images(
    count_dist: BaseDistribution,
    long_side_dist: BaseDistribution,
    aspect_ratio_dist: BaseDistribution,
    rng: Stream,
) -> _ImagePlan:
    """Draws one request's or turn's image count and sizes."""
    dimensions = [
        sample_image_dimensions(long_side_dist, aspect_ratio_dist, rng)
        for _ in range(max(round(count_dist.sample_value(rng)), 1))
    ]
    return _ImagePlan(
        dimensions,
        sum(estimate_image_token_len(w, h) for w, h in dimensions),
    )


def _render_images(plan: _ImagePlan, rng: Stream) -> list[OpenAIImage]:
    """Generates and encodes the images ``plan`` describes."""
    return [
        encode_image(generate_random_image(height, width, rng))
        for width, height in plan.dimensions
    ]


class _Refusal(enum.Enum):
    """Why a request or session cannot carry images."""

    NO_USER_MESSAGE = enum.auto()
    UNMEASURABLE = enum.auto()


@dataclasses.dataclass(frozen=True)
class _SessionPlan:
    """The images a session will carry, and the messages that carry them."""

    # The session's messages, cut to the drawn turn count when there is one.
    messages: list[SessionMessage]
    images: dict[int, _ImagePlan]


def augment_samples_with_images(
    samples: Samples,
    *,
    fraction: float,
    image_count: DistributionParameter,
    image_long_side: DistributionParameter,
    image_aspect_ratio: DistributionParameter,
    turn: TurnSelector = "first",
    num_turns: DistributionParameter | None = None,
    max_chat_len: int | None = None,
    run_prefix_len: int = 0,
    seeds: Seeds,
) -> None:
    """Mix generated images into a fraction of already-sampled requests/sessions.

    Dataset-agnostic: operates on the `Samples` any dataset produces, after
    sampling, so datasets never need their own image-generation logic.

    Nothing is counted that will not be sent: a request or session whose
    images could not reach the wire -- no user message to attach them to, or
    a chat session the driver would abandon for exceeding `max_chat_len` --
    is left untouched. Chat-judge workloads are skipped outright, since their
    driver sends text only.

    Args:
        samples: Already-sampled requests or chat sessions, mutated in place.
        fraction: Share (0.0-1.0) of requests (single-turn) or sessions
            (multi-turn) that get images. The first ``n`` of them hold
            ``fraction * n`` image-bearing ones to within about two, spread
            through the run rather than bunched. One that cannot carry
            images passes its place to the next one that can, so the share
            falls short only when too few can carry images.

            Drawn per *session* in multi-turn, where
            `augment_samples_with_response_format` draws per turn. The
            difference is deliberate and load-bearing: images persist into
            later turns' payloads, so a per-turn draw inflates the share of
            requests carrying one far past production's. See `TurnSelector`
            for the rule.
        image_count: Distribution for the number of images on a
            request/turn that was selected to have images.
        image_long_side: Distribution for each image's longer side, in pixels.
        image_aspect_ratio: Distribution for each image's width / height.
        turn: Which user turn(s) in a multi-turn session get images:
            "first", "last", or "every".
        num_turns: Distribution for the number of user turns in a session
            that gets images. A longer session is cut to the drawn length; a
            shorter one is kept. None leaves sessions as sampled.
        max_chat_len: Per-session token budget the multi-turn driver enforces.
            When given, sessions whose images would push them past it before
            their first measured turn are skipped rather than counted.
        run_prefix_len: Tokens the per-run unique prefix adds to the first
            measured turn under ``--force-unique-runs``.
        seeds: Seeds of the benchmark's random draws. ``seeds.image_order``
            places the image-bearing requests or sessions, and request or
            session ``i`` draws its images' counts and sizes from
            ``seeds.images(i)`` and their pixels from
            ``seeds.image_pixels(i)``. So its images do not depend on how
            many others were sampled or on another augmentation, unless one
            that could not carry images passed it its place.

    Raises:
        ValueError: If `fraction` is outside [0, 1], or if
            `image_aspect_ratio` samples a non-positive or non-finite value.
        TypeError: If `samples` is neither `RequestSamples` nor `ChatSamples`.
    """
    if not (0.0 <= fraction <= 1.0):
        raise ValueError(f"image_fraction must be in [0, 1], got {fraction}")
    if fraction == 0:
        return

    count_dist = BaseDistribution.from_distribution_parameter(image_count)
    long_side_dist = BaseDistribution.from_distribution_parameter(
        image_long_side
    )
    aspect_ratio_dist = BaseDistribution.from_distribution_parameter(
        image_aspect_ratio
    )
    assert count_dist is not None
    assert long_side_dist is not None
    assert aspect_ratio_dist is not None
    turns_dist = BaseDistribution.from_distribution_parameter(num_turns)

    if isinstance(samples, RequestSamples):
        _augment_request_samples(
            samples,
            fraction,
            count_dist,
            long_side_dist,
            aspect_ratio_dist,
            seeds,
        )
    elif isinstance(samples, ChatJudgeChatSamples):
        # chat_judge_session_driver sends text-only messages, so augmenting
        # here would inflate num_tokens and --dry-run image stats for images
        # that never reach the wire.
        logger.warning(
            "Image augmentation: skipping chat-judge workload; its driver does not send images."
        )
    elif isinstance(samples, ChatSamples):
        _augment_chat_samples(
            samples,
            fraction,
            count_dist,
            long_side_dist,
            aspect_ratio_dist,
            turn,
            seeds,
            max_chat_len,
            run_prefix_len,
            turns_dist,
        )
    else:
        raise TypeError(f"Unsupported samples type: {type(samples)}")


def _image_split(fraction: float, seeds: Seeds) -> RatioSplit:
    """Splits conversations into those with images (category 0) and without."""
    return RatioSplit([fraction, 1.0 - fraction], order=seeds.image_order)


def _first_user_turns(
    messages: Sequence[SessionMessage], turns: int
) -> list[SessionMessage]:
    """Returns the messages before the user turn after the first ``turns``."""
    seen = 0
    for i, message in enumerate(messages):
        if message.source == "user":
            seen += 1
            if seen > turns:
                return list(messages[:i])
    return list(messages)


def _prompt_accepts_images(prompt: str | list[ChatMessage]) -> bool:
    """Whether the request driver will actually put images on the wire.

    It attaches them to the first message with role "user"; a prompt with no
    such message has them dropped at send time, so counting their tokens here
    would describe a workload that never runs.
    """
    if isinstance(prompt, str):
        return True
    return any(message.role == "user" for message in prompt)


def _augment_request_samples(
    samples: RequestSamples,
    fraction: float,
    count_dist: BaseDistribution,
    long_side_dist: BaseDistribution,
    aspect_ratio_dist: BaseDistribution,
    seeds: Seeds,
) -> None:
    plans = [
        _plan_images(
            count_dist,
            long_side_dist,
            aspect_ratio_dist,
            seeds.images(index).stream(),
        )
        if _prompt_accepts_images(request.prompt_formatted)
        else _Refusal.NO_USER_MESSAGE
        for index, request in enumerate(samples.requests)
    ]
    selection = _image_split(fraction, seeds).select(
        0, len(plans), lambda index: isinstance(plans[index], _ImagePlan)
    )
    added_images = 0
    for index in selection.taken:
        plan = plans[index]
        assert isinstance(plan, _ImagePlan)
        request = samples.requests[index]
        request.encoded_images.extend(
            _render_images(plan, seeds.image_pixels(index).stream())
        )
        request.prompt_len += plan.tokens
        added_images += len(plan.dimensions)
    augmented = len(selection.taken)
    no_user_message = len(selection.refused)
    if no_user_message:
        logger.warning(
            "Image augmentation: skipped %d request(s) with no user message;"
            " the driver has nowhere to attach images on those.",
            no_user_message,
        )
    total = len(samples.requests)
    logger.info(
        "Image augmentation: added images to %d/%d requests (%.3f of"
        " requests), %d newly-encoded image(s), %.3f per request",
        augmented,
        total,
        augmented / total if total else 0.0,
        added_images,
        added_images / total if total else 0.0,
    )


def _sends_no_measured_turns(
    session: ChatSession,
    max_chat_len: int,
    extra_tokens: Mapping[int, int] | None = None,
    run_prefix_len: int = 0,
) -> bool:
    """Mirror chat_session_driver's budget walk up to its first measured turn.

    ``extra_tokens`` maps a message index to tokens not yet added to it, so a
    caller can ask "would this session still send anything if I attached these
    images?" without mutating first.

    The driver builds ``prefix_turns`` warmup turns locally, accumulating
    tokens as it goes, and abandons the session outright if that prefix
    overruns the budget. Only afterwards does it send anything, so the first
    measured turn sits at ``prefix_turns * 2`` and carries the whole prefix
    with it.

    ``run_prefix_len`` mirrors the per-run unique prefix the driver charges to
    the first measured turn under ``--force-unique-runs``; like the driver, it
    only applies when there is no warmup prefix ahead of that turn.
    """
    messages = session.messages
    extra = extra_tokens or {}

    def tokens_at(i: int) -> int:
        return messages[i].num_tokens + extra.get(i, 0)

    chat_len = 0
    idx = 0
    prefix_end_idx = session.prefix_turns * 2
    while idx < prefix_end_idx and idx + 1 < len(messages):
        chat_len += tokens_at(idx)
        output_len = tokens_at(idx + 1)
        if chat_len + output_len > max_chat_len:
            return True
        chat_len += output_len
        idx += 2
    if idx < prefix_end_idx or idx + 1 >= len(messages):
        return True
    first_measured = tokens_at(idx) + tokens_at(idx + 1)
    if idx == 0:
        first_measured += run_prefix_len
    return chat_len + first_measured > max_chat_len


def _augment_chat_samples(
    samples: ChatSamples,
    fraction: float,
    count_dist: BaseDistribution,
    long_side_dist: BaseDistribution,
    aspect_ratio_dist: BaseDistribution,
    turn: TurnSelector,
    seeds: Seeds,
    max_chat_len: int | None = None,
    run_prefix_len: int = 0,
    turns_dist: BaseDistribution | None = None,
) -> None:
    def plan(position: int) -> _SessionPlan | _Refusal:
        session = samples.chat_sessions[position]
        rng = seeds.images(position).stream()
        messages = list(session.messages)
        if turns_dist is not None:
            messages = _first_user_turns(
                messages, max(round(turns_dist.sample_value(rng)), 1)
            )
        user_turn_indices = [
            i for i, m in enumerate(messages) if m.source == "user"
        ]
        if not user_turn_indices:
            return _Refusal.NO_USER_MESSAGE
        if turn == "first":
            target_indices = [user_turn_indices[0]]
        elif turn == "last":
            target_indices = [user_turn_indices[-1]]
        elif turn == "every":
            target_indices = user_turn_indices
        else:
            assert_never(turn)
        images = {
            idx: _plan_images(
                count_dist, long_side_dist, aspect_ratio_dist, rng
            )
            for idx in target_indices
        }
        # A session that its images would push past the budget before its
        # first measured turn never sends them, so it does not carry them.
        if max_chat_len is not None and _sends_no_measured_turns(
            dataclasses.replace(session, messages=messages),
            max_chat_len,
            extra_tokens={idx: p.tokens for idx, p in images.items()},
            run_prefix_len=run_prefix_len,
        ):
            return _Refusal.UNMEASURABLE
        return _SessionPlan(messages, images)

    plans = [plan(position) for position in range(len(samples.chat_sessions))]
    selection = _image_split(fraction, seeds).select(
        0,
        len(plans),
        lambda position: isinstance(plans[position], _SessionPlan),
    )
    added_images = 0
    for position in selection.taken:
        session_plan = plans[position]
        assert isinstance(session_plan, _SessionPlan)
        session = samples.chat_sessions[position]
        session.messages = session_plan.messages
        rng = seeds.image_pixels(position).stream()
        for idx, image_plan in session_plan.images.items():
            session.messages[idx].images.extend(_render_images(image_plan, rng))
            session.messages[idx].num_tokens += image_plan.tokens
            added_images += len(image_plan.dimensions)
    augmented = len(selection.taken)
    unmeasurable = [
        samples.chat_sessions[position].id
        for position in selection.refused
        if plans[position] is _Refusal.UNMEASURABLE
    ]
    if unmeasurable:
        logger.warning(
            "Image augmentation: skipped %d session(s) whose images would"
            " exceed the max chat length of %d before their first measured"
            " turn: %s. Lower --image-long-side or --image-count.",
            len(unmeasurable),
            max_chat_len,
            ", ".join(str(sid) for sid in unmeasurable),
        )
    # The per-request shares this sample encodes, which is what a workload is
    # calibrated against. Counted over sampled turns, not dispatched ones: a
    # run capped by --num-prompts or its duration may send a different mix. A
    # turn "carries" an image once it or an earlier turn of its session has
    # one, because the driver resends history.
    total_turns = 0
    carrying_turns = 0
    carried_images = 0
    for session in samples.chat_sessions:
        carried = 0
        for message in session.messages:
            if message.source != "user":
                continue
            total_turns += 1
            carried += len(message.images)
            if carried:
                carrying_turns += 1
                carried_images += carried
    logger.info(
        "Image augmentation: added images to %d/%d chat sessions; across %d"
        " sampled user turns that is %d newly-encoded image(s) (%.3f per"
        " request) with %.1f%% of turns carrying at least one image part,"
        " %.2f image parts on each",
        augmented,
        len(samples.chat_sessions),
        total_turns,
        added_images,
        added_images / total_turns if total_turns else 0.0,
        100.0 * carrying_turns / total_turns if total_turns else 0.0,
        carried_images / carrying_turns if carrying_turns else 0.0,
    )
