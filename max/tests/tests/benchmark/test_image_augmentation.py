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

"""Unit tests for benchmark_shared.datasets.image_augmentation."""

from __future__ import annotations

import asyncio
import logging
import random

import pytest
from max.benchmark.benchmark_shared.config import SamplingConfig
from max.benchmark.benchmark_shared.datasets.chat_judge import (
    ChatJudgeChatSamples,
)
from max.benchmark.benchmark_shared.datasets.distribution import (
    BaseDistribution,
)
from max.benchmark.benchmark_shared.datasets.image_augmentation import (
    ImageDimensions,
    _sends_no_measured_turns,
    augment_samples_with_images,
    estimate_image_token_len,
    sample_image_dimensions,
)
from max.benchmark.benchmark_shared.datasets.types import (
    ChatMessage,
    ChatSamples,
    ChatSession,
    RequestSamples,
    SampledRequest,
    SessionMessage,
    TurnSelector,
)
from max.benchmark.benchmark_shared.request import (
    BaseRequestFuncInput,
    RequestFuncOutput,
)
from max.benchmark.benchmark_shared.seeds import Seeds
from max.benchmark.benchmark_shared.single_turn import prime_image_pool
from tests.benchmark.benchmark_fakes import (
    CapturingDriver,
    make_sampled_request,
    make_session,
)


def _dist(param: str | float) -> BaseDistribution:
    dist = BaseDistribution.from_distribution_parameter(param)
    assert dist is not None
    return dist


@pytest.mark.parametrize(
    ("aspect_ratio", "width", "height"),
    [(1.0, 512, 512), (0.5, 256, 512), (2.0, 512, 256)],
    ids=["square", "portrait", "landscape"],
)
def test_sample_image_dimensions(
    aspect_ratio: float, width: int, height: int
) -> None:
    result = sample_image_dimensions(
        _dist(512), _dist(aspect_ratio), Seeds(0).images(0).stream()
    )
    assert isinstance(result, ImageDimensions)
    assert result.width == width
    assert result.height == height
    unpacked_width, unpacked_height = result
    assert (unpacked_width, unpacked_height) == (width, height)


def test_estimate_image_token_len_reference_point() -> None:
    """512x512 is the anchor: ~256 tokens, matching the prior hardcoded value."""
    assert estimate_image_token_len(512, 512) == 256


def test_estimate_image_token_len_scales_with_area() -> None:
    small = estimate_image_token_len(256, 256)
    large = estimate_image_token_len(1024, 1024)
    assert small < estimate_image_token_len(512, 512) < large


def _make_request(prompt_len: int = 100) -> SampledRequest:
    return make_sampled_request(
        "hello", prompt_len=prompt_len, output_len=10, ignore_eos=False
    )


def test_estimate_image_token_len_uses_pixel_area() -> None:
    """Aspect ratio must affect cost: 1024x256 has the same area as 512x512."""
    assert estimate_image_token_len(1024, 256) == estimate_image_token_len(
        512, 512
    )
    assert estimate_image_token_len(1024, 256) < estimate_image_token_len(
        1024, 1024
    )


def test_sample_image_dimensions_rejects_non_positive_ratio() -> None:
    """Clamping used to turn a bad ratio into a 1px-wide image."""
    with pytest.raises(ValueError, match="image-aspect-ratio"):
        sample_image_dimensions(
            _dist(512), _dist(0.0), Seeds(0).images(0).stream()
        )


def test_augment_request_samples_zero_fraction_is_noop() -> None:
    samples = RequestSamples(requests=[_make_request() for _ in range(20)])
    augment_samples_with_images(
        samples,
        fraction=0.0,
        image_count=1,
        image_long_side=512,
        image_aspect_ratio=1.0,
        seeds=Seeds(0),
    )
    assert all(len(r.encoded_images) == 0 for r in samples.requests)


def test_augment_rejects_out_of_range_fraction() -> None:
    """A negative fraction must raise, not silently no-op, so the range check
    has to run ahead of the zero early-return or it is unreachable."""
    samples = RequestSamples(requests=[_make_request()])
    for bad in (-0.5, 1.5):
        with pytest.raises(
            ValueError, match=r"image_fraction must be in \[0, 1\]"
        ):
            augment_samples_with_images(
                samples,
                fraction=bad,
                image_count=1,
                image_long_side=512,
                image_aspect_ratio=1.0,
                seeds=Seeds(0),
            )


def test_augment_request_samples_full_fraction_adds_images_to_all() -> None:
    samples = RequestSamples(requests=[_make_request() for _ in range(20)])
    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count="DU(2,2)",
        image_long_side=512,
        image_aspect_ratio=1.0,
        seeds=Seeds(0),
    )
    for request in samples.requests:
        assert len(request.encoded_images) == 2
        # Each image should have bumped prompt_len above the original 100.
        assert request.prompt_len > 100


def test_every_prefix_of_requests_holds_the_share() -> None:
    """Every sweep level sends its share, not only the whole sample."""
    n = 300
    samples = RequestSamples(requests=[_make_request() for _ in range(n)])
    augment_samples_with_images(
        samples,
        fraction=0.3,
        image_count=1,
        image_long_side=64,
        image_aspect_ratio=1.0,
        seeds=Seeds(0),
    )
    with_images = 0
    for sent, request in enumerate(samples.requests, start=1):
        with_images += bool(request.encoded_images)
        # Within one block of four requests, which holds 1.2 images.
        assert abs(with_images - 0.3 * sent) < 2.2


def _sessions_with_images(samples: ChatSamples) -> int:
    return sum(
        1
        for session in samples.chat_sessions
        if any(m.images for m in session.messages)
    )


def test_a_small_sample_gets_its_share_under_every_seed() -> None:
    """40 sessions at 6.8% always carry images, as a 40-session level needs."""
    picked = set()
    for seed in range(100):
        samples = ChatSamples(
            chat_sessions=[make_session(i, num_user_turns=1) for i in range(40)]
        )
        augment_samples_with_images(
            samples,
            fraction=0.068,
            image_count=1,
            image_long_side=32,
            image_aspect_ratio=1.0,
            turn="every",
            seeds=Seeds(seed),
        )
        picked.add(_sessions_with_images(samples))
    assert picked <= {1, 2, 3, 4}
    assert len(picked) > 1


def test_a_session_that_cannot_carry_images_is_skipped() -> None:
    # Session 0 has no user turn, so only the other three carry images.
    no_user = ChatSession(
        id=0,
        messages=[SessionMessage(source="assistant", content="", num_tokens=5)],
    )
    samples = ChatSamples(
        chat_sessions=[no_user] + [make_session(i) for i in range(1, 4)]
    )
    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side=64,
        image_aspect_ratio=1.0,
        turn="every",
        seeds=Seeds(0),
    )
    assert _sessions_with_images(samples) == 3


def test_a_session_that_cannot_carry_images_passes_its_place_on() -> None:
    """Session 0 has no user turn, so another session takes its images."""
    for seed in range(10):
        no_user = ChatSession(
            id=0,
            messages=[
                SessionMessage(source="assistant", content="", num_tokens=5)
            ],
        )
        samples = ChatSamples(
            chat_sessions=[no_user] + [make_session(i) for i in range(1, 8)]
        )
        augment_samples_with_images(
            samples,
            fraction=0.5,
            image_count=1,
            image_long_side=32,
            image_aspect_ratio=1.0,
            turn="every",
            seeds=Seeds(seed),
        )
        assert _sessions_with_images(samples) == 4


def _user_turns(session: ChatSession) -> int:
    return sum(1 for m in session.messages if m.source == "user")


def test_image_sessions_are_cut_to_the_drawn_turn_count() -> None:
    samples = ChatSamples(
        chat_sessions=[make_session(i, num_user_turns=6) for i in range(4)]
        + [make_session(4, num_user_turns=2)]
    )
    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side=64,
        image_aspect_ratio=1.0,
        turn="every",
        num_turns=3,
        seeds=Seeds(0),
    )
    assert [_user_turns(s) for s in samples.chat_sessions] == [3, 3, 3, 3, 2]
    for session in samples.chat_sessions:
        # The cut keeps each kept turn's reply.
        assert session.messages[-1].source == "assistant"
        assert all(m.images for m in session.messages if m.source == "user")


def test_sessions_without_images_keep_their_length() -> None:
    samples = ChatSamples(
        chat_sessions=[make_session(i, num_user_turns=6) for i in range(4)]
    )
    augment_samples_with_images(
        samples,
        fraction=0.5,
        image_count=1,
        image_long_side=64,
        image_aspect_ratio=1.0,
        turn="every",
        num_turns=2,
        seeds=Seeds(0),
    )
    for session in samples.chat_sessions:
        has_images = any(m.images for m in session.messages)
        assert _user_turns(session) == (2 if has_images else 6)


def test_a_rejected_session_is_not_cut() -> None:
    samples = ChatSamples(chat_sessions=[make_session(0, num_user_turns=6)])
    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side=512,
        image_aspect_ratio=1.0,
        turn="every",
        num_turns=2,
        max_chat_len=1,
        seeds=Seeds(0),
    )
    assert _user_turns(samples.chat_sessions[0]) == 6


@pytest.mark.parametrize(
    ("turn", "num_sessions", "images_per_user_turn"),
    [
        ("first", 10, [1, 0, 0]),
        ("last", 10, [0, 0, 1]),
        ("every", 5, [1, 1, 1]),
    ],
    ids=["first_turn_only", "last_turn_only", "every_turn"],
)
def test_augment_chat_samples_attaches_images_to_selected_turns(
    turn: TurnSelector, num_sessions: int, images_per_user_turn: list[int]
) -> None:
    samples = ChatSamples(
        chat_sessions=[make_session(i) for i in range(num_sessions)]
    )
    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side=512,
        image_aspect_ratio=1.0,
        turn=turn,
        seeds=Seeds(0),
    )
    for session in samples.chat_sessions:
        assert [
            len(m.images) for m in session.messages if m.source == "user"
        ] == images_per_user_turn
        assert all(
            len(m.images) == 0 for m in session.messages if m.source != "user"
        )


def test_augment_chat_samples_skips_unmeasurable_sessions() -> None:
    """A session whose images would push it past max_chat_len sends no
    measured turns, so it must come back untouched -- attaching anyway would
    leave num_tokens and the --dry-run tables describing an unsent request."""
    samples = ChatSamples(chat_sessions=[make_session(0)])
    before = samples.chat_sessions[0].messages[0].num_tokens

    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side=512,
        image_aspect_ratio=1.0,
        turn="first",
        max_chat_len=1,
        seeds=Seeds(0),
    )

    session = samples.chat_sessions[0]
    assert session.messages[0].images == []
    assert session.messages[0].num_tokens == before


def test_augment_chat_samples_counts_sessions_that_still_fit() -> None:
    samples = ChatSamples(chat_sessions=[make_session(0)])
    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side=512,
        image_aspect_ratio=1.0,
        turn="first",
        max_chat_len=10**6,
        seeds=Seeds(0),
    )
    assert len(samples.chat_sessions[0].messages[0].images) == 1


def test_sends_no_measured_turns_accounts_for_warmup_prefix() -> None:
    """With --warmup-multiturn the first measured turn is at
    prefix_turns * 2 and carries the whole prefix, so a budget check that
    only looks at messages[0] and [1] passes a session the driver abandons."""
    session = make_session(0, num_user_turns=4)
    session.prefix_turns = 3
    # Each prefix turn costs 15; three of them exhaust a budget of 40 before
    # any measured turn is reached, even though messages[0] + [1] is only 15.
    assert session.messages[0].num_tokens + session.messages[1].num_tokens < 40
    assert _sends_no_measured_turns(session, max_chat_len=40)


def test_sends_no_measured_turns_allows_prefix_that_fits() -> None:
    session = make_session(0, num_user_turns=4)
    session.prefix_turns = 1
    assert not _sends_no_measured_turns(session, max_chat_len=10**6)


def test_sends_no_measured_turns_charges_run_prefix_to_first_turn() -> None:
    """--force-unique-runs prepends a per-run prefix to the first measured
    turn, so a session sitting just under the budget without it is abandoned
    with it."""
    session = make_session(0, num_user_turns=2)
    first_turn = session.messages[0].num_tokens + session.messages[1].num_tokens
    assert not _sends_no_measured_turns(session, max_chat_len=first_turn)
    assert _sends_no_measured_turns(
        session, max_chat_len=first_turn, run_prefix_len=1
    )


def test_sends_no_measured_turns_ignores_run_prefix_behind_warmup() -> None:
    """The driver only charges the run prefix at content_idx 0, so a warmup
    prefix ahead of the first measured turn means it never applies."""
    session = make_session(0, num_user_turns=4)
    session.prefix_turns = 1
    assert not _sends_no_measured_turns(
        session, max_chat_len=10**6, run_prefix_len=10**6
    )


def test_augment_chat_samples_excludes_warmup_session_over_budget(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The end-to-end path, not just the helper: a prefixed session the driver
    will abandon must be reported as unmeasurable, not counted as augmented."""
    session = make_session(0, num_user_turns=4)
    session.prefix_turns = 3
    samples = ChatSamples(chat_sessions=[session])

    with caplog.at_level(logging.INFO):
        augment_samples_with_images(
            samples,
            fraction=1.0,
            image_count=1,
            image_long_side=512,
            image_aspect_ratio=1.0,
            turn="first",
            max_chat_len=40,
            seeds=Seeds(0),
        )

    assert "before their first measured turn" in caplog.text
    assert "added images to 0/1 chat sessions" in caplog.text
    # Nothing counted means nothing attached.
    assert samples.chat_sessions[0].messages[0].images == []


def test_augment_request_samples_skips_prompt_with_no_user_message() -> None:
    """The driver attaches images to the first user message; with none, they
    are dropped at send time, so their tokens must never be counted."""
    system_only = make_sampled_request(
        [ChatMessage(role="system", content="be terse")],
        prompt_len=5,
        output_len=8,
        ignore_eos=False,
    )
    samples = RequestSamples(requests=[system_only])

    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side=512,
        image_aspect_ratio=1.0,
        seeds=Seeds(0),
    )

    assert system_only.encoded_images == []
    assert system_only.prompt_len == 5


def test_a_request_with_no_user_message_is_skipped() -> None:
    # Every request is picked; only those with a user message get images.
    system_only = [
        make_sampled_request(
            [ChatMessage(role="system", content="be terse")],
            prompt_len=5,
            output_len=8,
            ignore_eos=False,
        )
        for _ in range(2)
    ]
    samples = RequestSamples(
        requests=system_only + [_make_request() for _ in range(4)]
    )

    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side=64,
        image_aspect_ratio=1.0,
        seeds=Seeds(0),
    )

    assert all(not r.encoded_images for r in system_only)
    with_images = sum(1 for r in samples.requests if r.encoded_images)
    assert with_images == 4


def test_a_request_with_no_user_message_passes_its_place_on() -> None:
    """Request 0 has no user message, so another request takes its images."""
    for seed in range(10):
        system_only = make_sampled_request(
            [ChatMessage(role="system", content="be terse")],
            prompt_len=5,
            output_len=8,
            ignore_eos=False,
        )
        samples = RequestSamples(
            requests=[system_only] + [_make_request() for _ in range(7)]
        )
        augment_samples_with_images(
            samples,
            fraction=0.5,
            image_count=1,
            image_long_side=32,
            image_aspect_ratio=1.0,
            seeds=Seeds(seed),
        )
        assert not system_only.encoded_images
        assert sum(1 for r in samples.requests if r.encoded_images) == 4


def test_augment_request_samples_augments_prompt_with_a_user_message() -> None:
    with_user = make_sampled_request(
        [
            ChatMessage(role="system", content="be terse"),
            ChatMessage(role="user", content="hello"),
        ],
        prompt_len=5,
        output_len=8,
        ignore_eos=False,
    )
    samples = RequestSamples(requests=[with_user])

    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side=512,
        image_aspect_ratio=1.0,
        seeds=Seeds(0),
    )

    assert len(with_user.encoded_images) == 1
    assert with_user.prompt_len > 5


def test_augment_samples_skips_chat_judge() -> None:
    """chat_judge_session_driver sends text-only messages, so augmenting a
    chat-judge workload would report images the server never receives."""
    samples = ChatJudgeChatSamples(
        chat_sessions=[make_session(i) for i in range(5)]
    )
    before = [
        [m.num_tokens for m in session.messages]
        for session in samples.chat_sessions
    ]

    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side=512,
        image_aspect_ratio=1.0,
        turn="every",
        seeds=Seeds(0),
    )

    for session in samples.chat_sessions:
        for message in session.messages:
            assert message.images == []
    after = [
        [m.num_tokens for m in session.messages]
        for session in samples.chat_sessions
    ]
    assert after == before


def test_selection_is_seeded_independently_of_the_global_stream() -> None:
    """The same seed must pick the same sessions however the global stream
    sits, so adding an augmentation ahead of this one changes nothing."""
    picked: list[list[int | None]] = []
    for global_draws in (0, 17):
        random.seed(1234)
        for _ in range(global_draws):
            random.random()
        samples = ChatSamples(
            chat_sessions=[make_session(i) for i in range(40)]
        )
        augment_samples_with_images(
            samples,
            fraction=0.3,
            image_count=1,
            image_long_side=512,
            image_aspect_ratio=1.0,
            turn="every",
            seeds=Seeds(7),
        )
        picked.append(
            [
                s.id
                for s in samples.chat_sessions
                if any(m.images for m in s.messages)
            ]
        )
    assert picked[0] == picked[1]
    assert picked[0], "expected a non-empty selection at fraction=0.3"


def test_distinct_seeds_pick_distinct_sessions() -> None:
    picked: list[list[int | None]] = []
    for seed in (7, 8):
        samples = ChatSamples(
            chat_sessions=[make_session(i) for i in range(40)]
        )
        augment_samples_with_images(
            samples,
            fraction=0.3,
            image_count=1,
            image_long_side=512,
            image_aspect_ratio=1.0,
            turn="every",
            seeds=Seeds(seed),
        )
        picked.append(
            [
                s.id
                for s in samples.chat_sessions
                if any(m.images for m in s.messages)
            ]
        )
    assert picked[0] != picked[1]


def test_logs_the_sampled_per_request_shares(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The log must report the quantities a workload is calibrated against.

    With `every` and one image per turn, images per request and
    the share of turns carrying one both equal the session fraction over the
    sampled population -- the identity a multi-modal workload is built on, so
    a run states it rather than leaving it to be re-derived by hand.
    """
    samples = ChatSamples(chat_sessions=[make_session(i) for i in range(4)])
    with caplog.at_level(logging.INFO):
        augment_samples_with_images(
            samples,
            fraction=1.0,
            image_count=1,
            image_long_side=512,
            image_aspect_ratio=1.0,
            turn="every",
            seeds=Seeds(0),
        )
    assert "1.000 per request" in caplog.text
    assert "100.0% of turns carrying at least one image part" in caplog.text
    # Three-turn sessions resend 1, 2 and 3 parts: two on average.
    assert "2.00 image parts on each" in caplog.text


def test_a_session_keeps_its_images_whatever_the_sample_size() -> None:
    """Session i's images depend only on i, not on how many were sampled."""

    def augmented(num_sessions: int) -> list[list[str]]:
        samples = ChatSamples(
            chat_sessions=[make_session(i) for i in range(num_sessions)]
        )
        augment_samples_with_images(
            samples,
            fraction=0.5,
            image_count="DU(1,3)",
            image_long_side="DU(32,64)",
            image_aspect_ratio=1.0,
            turn="every",
            seeds=Seeds(3),
        )
        return [
            [
                image["image_url"]["url"]
                for m in s.messages
                for image in m.images
            ]
            for s in samples.chat_sessions
        ]

    assert augmented(12)[:4] == augmented(4)
    assert any(augmented(4))


def _image_urls(samples: ChatSamples) -> list[list[str]]:
    return [
        [image["image_url"]["url"] for m in s.messages for image in m.images]
        for s in samples.chat_sessions
    ]


def _augment_with_reuse(
    seed: int,
    reuse_fraction: float,
    reuse_pool_size: int = 1,
    num_sessions: int = 20,
) -> ChatSamples:
    """Gives every session one image on its first turn."""
    samples = ChatSamples(
        chat_sessions=[make_session(i) for i in range(num_sessions)]
    )
    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side="DU(32,64)",
        image_aspect_ratio=1.0,
        seeds=Seeds(seed),
        reuse_fraction=reuse_fraction,
        reuse_pool_size=reuse_pool_size,
    )
    return samples


def test_zero_reuse_draws_every_image_fresh() -> None:
    """Reuse is off by default, and off leaves every image as it was."""
    samples = ChatSamples(chat_sessions=[make_session(i) for i in range(20)])
    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=1,
        image_long_side="DU(32,64)",
        image_aspect_ratio=1.0,
        seeds=Seeds(5),
    )
    fresh = _image_urls(samples)
    assert _image_urls(_augment_with_reuse(5, reuse_fraction=0.0)) == fresh
    assert len({url for urls in fresh for url in urls}) == 20


def test_full_reuse_sends_the_same_bytes_across_sessions() -> None:
    samples = _augment_with_reuse(5, reuse_fraction=1.0, reuse_pool_size=3)
    urls = [url for urls in _image_urls(samples) for url in urls]
    assert len(urls) == 20
    assert len(set(urls)) <= 3
    # Token counts follow the pooled image, not the fresh draw it replaced.
    by_url: dict[str, int] = {}
    for session in samples.chat_sessions:
        first = session.messages[0]
        url = first.images[0]["image_url"]["url"]
        assert by_url.setdefault(url, first.num_tokens) == first.num_tokens


def test_reuse_holds_its_share_in_every_block() -> None:
    """At 0.5 every pair of image sessions holds exactly one pooled one."""
    for seed in range(10):
        fresh = _image_urls(_augment_with_reuse(seed, reuse_fraction=0.0))
        mixed = _image_urls(_augment_with_reuse(seed, reuse_fraction=0.5))
        pooled = [a != b for a, b in zip(fresh, mixed, strict=True)]
        assert all(sum(pooled[i : i + 2]) == 1 for i in range(0, 20, 2))
        # A pool of one sends every pooled session the same image, and a
        # session left fresh keeps its own.
        assert (
            len({urls[0] for urls, p in zip(mixed, pooled, strict=True) if p})
            == 1
        )


@pytest.mark.parametrize("turn", ["first", "every"])
def test_a_session_pooled_images_overflow_keeps_fresh_ones(
    turn: TurnSelector,
) -> None:
    """A session that pooled images would push past max_chat_len keeps its
    fresh images and passes its pooled place to the next image session."""
    # One turn costs 15 text tokens; images run from 1 to 256 tokens.
    max_chat_len = 115

    def augment(reuse_fraction: float) -> ChatSamples:
        samples = ChatSamples(
            chat_sessions=[make_session(i) for i in range(20)]
        )
        augment_samples_with_images(
            samples,
            fraction=1.0,
            image_count=1,
            image_long_side="DU(32,512)",
            image_aspect_ratio=1.0,
            turn=turn,
            max_chat_len=max_chat_len,
            seeds=Seeds(0),
            reuse_fraction=reuse_fraction,
            reuse_pool_size=4,
        )
        return samples

    fresh = _image_urls(augment(0.0))
    mixed_samples = augment(0.5)
    mixed = _image_urls(mixed_samples)
    # At full reuse every image session is offered the pool, so one that
    # still has its fresh images refused it.
    full = _image_urls(augment(1.0))
    image_sessions = [i for i, urls in enumerate(fresh) if urls]
    refused = [i for i in image_sessions if full[i] == fresh[i]]
    assert refused
    assert all(mixed[i] == fresh[i] for i in refused)
    # Refusals pass their places on, so the total holds while enough
    # sessions accept; which pairs hold a pooled session depends on the seed.
    pooled = sum(mixed[i] != fresh[i] for i in image_sessions)
    n, accepting = len(image_sessions), len(image_sessions) - len(refused)
    assert min(n // 2, accepting) <= pooled <= min(-(-n // 2), accepting)
    for session in mixed_samples.chat_sessions:
        first_turn = session.messages[0].num_tokens
        assert first_turn + session.messages[1].num_tokens <= max_chat_len


def test_reuse_pools_single_turn_requests() -> None:
    samples = RequestSamples(requests=[_make_request() for _ in range(8)])
    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=2,
        image_long_side=32,
        image_aspect_ratio=1.0,
        seeds=Seeds(0),
        reuse_fraction=1.0,
        reuse_pool_size=2,
    )
    images = [
        sorted(image["image_url"]["url"] for image in r.encoded_images)
        for r in samples.requests
    ]
    # Two distinct entries per request, drawn from a pool of two.
    assert all(len(set(urls)) == 2 for urls in images)
    assert all(urls == images[0] for urls in images)


@pytest.mark.parametrize(
    ("fraction", "reuse_fraction", "reuse_pool_size", "match"),
    [
        (0.5, 1.5, 1, "image_reuse_fraction"),
        (0.5, 0.5, 0, "image_reuse_pool_size"),
        (0.0, 0.5, 1, "set --image-fraction too"),
    ],
)
def test_augment_rejects_bad_reuse_settings(
    fraction: float, reuse_fraction: float, reuse_pool_size: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        augment_samples_with_images(
            RequestSamples(requests=[_make_request()]),
            fraction=fraction,
            image_count=1,
            image_long_side=32,
            image_aspect_ratio=1.0,
            seeds=Seeds(0),
            reuse_fraction=reuse_fraction,
            reuse_pool_size=reuse_pool_size,
        )


def _prime(
    samples: RequestSamples | ChatSamples,
    driver: CapturingDriver | None = None,
) -> CapturingDriver:
    driver = driver or CapturingDriver()
    asyncio.run(
        prime_image_pool(
            model_id="test",
            api_url="http://localhost:8000/v1/chat/completions",
            samples=samples,
            request_driver=driver,
            sampling=SamplingConfig(),
            max_concurrency=4,
            disable_tqdm=True,
        )
    )
    return driver


def _primed_urls(driver: CapturingDriver) -> list[str]:
    assert all(len(call.images) == 1 for call in driver.calls)
    assert all(call.max_tokens == 1 for call in driver.calls)
    assert all(call.is_cache_warmup for call in driver.calls)
    return [call.images[0]["image_url"]["url"] for call in driver.calls]


@pytest.mark.parametrize("reuse_fraction", [0.5, 1.0])
def test_priming_sends_each_pooled_image_once(reuse_fraction: float) -> None:
    """Priming sends every pool entry the sessions use, once, with the bytes
    the sessions send, and none of the fresh images."""
    fresh = _image_urls(_augment_with_reuse(5, reuse_fraction=0.0))
    samples = _augment_with_reuse(
        5, reuse_fraction=reuse_fraction, reuse_pool_size=4
    )
    sent = {url for urls in _image_urls(samples) for url in urls}
    pooled = sent - {url for urls in fresh for url in urls}
    assert pooled

    primed = _primed_urls(_prime(samples))

    assert len(primed) == len(set(primed))
    assert set(primed) == pooled


def test_priming_covers_pooled_single_turn_requests() -> None:
    samples = RequestSamples(requests=[_make_request() for _ in range(8)])
    augment_samples_with_images(
        samples,
        fraction=1.0,
        image_count=2,
        image_long_side=32,
        image_aspect_ratio=1.0,
        seeds=Seeds(0),
        reuse_fraction=1.0,
        reuse_pool_size=3,
    )
    sent = {
        image["image_url"]["url"]
        for request in samples.requests
        for image in request.encoded_images
    }

    primed = _primed_urls(_prime(samples))

    assert sorted(primed) == sorted(sent)


class _FailingDriver(CapturingDriver):
    async def request(
        self, request_func_input: BaseRequestFuncInput
    ) -> RequestFuncOutput:
        output = await super().request(request_func_input)
        output.success = False
        output.error = "boom"
        return output


def test_a_failed_priming_request_aborts_the_run() -> None:
    samples = _augment_with_reuse(5, reuse_fraction=1.0, reuse_pool_size=4)

    with pytest.raises(
        ValueError, match=r"Image-pool warmup request \d+ failed: boom"
    ):
        _prime(samples, _FailingDriver())


def test_priming_without_pooled_images_warns_and_sends_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        driver = _prime(RequestSamples(requests=[_make_request()]))

    assert driver.calls == []
    assert "image pool was not primed" in caplog.text


def test_nothing_is_primed_without_reuse() -> None:
    samples = _augment_with_reuse(5, reuse_fraction=0.0)

    assert samples.shared_images == []
    assert _prime(samples).calls == []
