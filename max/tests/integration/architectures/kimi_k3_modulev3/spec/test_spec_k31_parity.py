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
"""The spec_parity harness over a tiny K3.1 target: gated DSA, five drafts.

K3.1 replaces K3's dense full-attention layers with gated DSA ones, so a verify
step runs the indexer over its 1+K rows and attends the rows it selects. This
target pairs a tiny random K3.1 checkpoint with a tiny K3.1-config drafter and
requires the same three things the K3 pair does, which together say the
pairing works rather than merely runs:

* the speculative stream decodes the plain one's greedy tokens, twice over;
* drafts are proposed, and under a synthetic rate accepted -- greedy parity
  holds for a pipeline whose draft path never ran;
* every committed token is the plain pipeline's argmax at its own position, so
  a fold that landed short of the accepted block shows up as a miss.

The fixture's prompts sit well inside the selection width, so the indexer
selects every visible position and the sparse layer coincides with the dense
one; the selection itself is graded at the layer level in the parent
directory's ``test_dsa_spec_verify.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import spec_parity
from _tiny_pair import K31_DRAFT_WIDTH, MAX_LENGTH, build_tiny_pair
from spec_parity import ParityReport, SpecRunConfig

_DEVICE_MEMORY_UTILIZATION = 0.5
"""The device fraction these pipelines plan against, as the capture test does.

A run that measures no transients sizes the KV cache against a fixed per-GPU
reserve, which at the default fraction leaves a fixture this small no cache at
all.
"""

# Building the pipelines warms up a KV manager, which virtual devices mock.
pytestmark = pytest.mark.compile_on_gpu(
    "the pipelines need a real KV manager; virtual devices get a mock"
)


@pytest.fixture(scope="module")
def tiny_k31_pair(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Path]:
    """A tiny random K3.1 target, a tiny causal-block DSpark drafter, prompts.

    The target runs the production latent geometry because the indexer's K
    leaf only exists beside an MLA latent one; the drafter declares a causal
    block the way the published K3.1 checkpoint does.
    """
    pair = build_tiny_pair(
        tmp_path_factory.mktemp("k31_tiny_pair"),
        ([7, 8, 9], [12, 0, 3, 5], [42]),
        dsa=True,
        draft_causal=True,
    )
    return pair.target, pair.drafter, pair.prompts


@pytest.fixture(scope="module")
def tiny_k31_pair_without_draft_embedding(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Path]:
    """The same pair, with the drafter shipping no ``embed_tokens``.

    The published K3.1 draft carries no block embedding, so the drafter
    embeds through the target's frozen table; this pair is that checkpoint's
    shape, and the parity check is the one that says the shared table landed
    on the right module.
    """
    pair = build_tiny_pair(
        tmp_path_factory.mktemp("k31_tiny_pair_no_embed"),
        ([7, 8, 9], [12, 0, 3, 5], [42]),
        dsa=True,
        draft_causal=True,
        draft_embed_tokens=False,
    )
    return pair.target, pair.drafter, pair.prompts


@pytest.fixture(scope="module")
def k31_reports(
    tiny_k31_pair: tuple[Path, Path, Path],
    tiny_k31_pair_without_draft_embedding: tuple[Path, Path, Path],
) -> tuple[ParityReport, ParityReport, ParityReport]:
    """Runs all three speculative configs sequentially, then grades against one
    shared plain target pipeline build."""
    target, drafter, prompts = tiny_k31_pair
    _, no_embed_drafter, _ = tiny_k31_pair_without_draft_embedding
    greedy, synthetic, no_embed = spec_parity.run_many(
        target,
        prompts,
        [
            SpecRunConfig(
                drafter=drafter,
                max_new_tokens=16,
                repeat=2,
                num_speculative_tokens=K31_DRAFT_WIDTH,
            ),
            SpecRunConfig(
                drafter=drafter,
                max_new_tokens=33,
                num_speculative_tokens=K31_DRAFT_WIDTH,
                synthetic_acceptance=1.0,
            ),
            SpecRunConfig(
                drafter=no_embed_drafter,
                max_new_tokens=16,
                num_speculative_tokens=K31_DRAFT_WIDTH,
            ),
        ],
        devices=1,
        max_length=MAX_LENGTH,
        trust_remote_code=True,
        teacher_forced=True,
        device_memory_utilization=_DEVICE_MEMORY_UTILIZATION,
    )
    return greedy, synthetic, no_embed


def test_the_tiny_k31_pair_decodes_the_plain_greedy_tokens(
    k31_reports: tuple[ParityReport, ParityReport, ParityReport],
) -> None:
    """Chained DSA verify steps must reproduce plain decode, token for token."""
    report = k31_reports[0]

    assert report.deterministic, "two speculative runs disagreed"
    assert report.identical, [
        (prompt.index, prompt.divergence) for prompt in report.prompts
    ]
    # Parity alone holds for a pipeline whose draft path never ran.
    assert report.drafts_proposed > 0, "no draft was ever proposed"
    # A random drafter almost never agrees with the target, so the committed
    # tokens are all target-chosen: each must be the plain argmax at its own
    # position, a rounding near-tie at worst.
    assert report.near_ties_only, report.teacher_forced_misses


def test_the_tiny_k31_pair_accepts_and_folds_drafts(
    k31_reports: tuple[ParityReport, ParityReport, ParityReport],
) -> None:
    """Accept-everything traffic folds the whole block through the DSA layers.

    The graded positions are the ones the verify chose itself -- the step
    bonuses -- so a state fold short of the accepted block shows up there even
    though the accepted drafts are the drafter's own choice.
    """
    report = k31_reports[1]

    assert report.drafts_proposed > 0
    assert report.drafts_accepted > 0, (
        f"{report.drafts_proposed} drafts proposed, none accepted"
    )
    # At least one graded bonus must sit past the first verify, or the
    # near-tie check below would pass vacuously.
    assert report.fold_sensitive_graded >= 1, (
        "the run graded no position past the first verify"
    )
    assert report.near_ties_only, report.teacher_forced_misses


def test_a_drafter_without_its_own_embedding_decodes_the_same_tokens(
    tiny_k31_pair_without_draft_embedding: tuple[Path, Path, Path],
    k31_reports: tuple[ParityReport, ParityReport, ParityReport],
) -> None:
    """The target's table must land on the drafter, not be silently skipped."""
    assert (
        not (tiny_k31_pair_without_draft_embedding[1] / "model.safetensors")
        .read_bytes()
        .count(b"embed_tokens.weight")
    ), "the fixture drafter must ship no embedding"
    report = k31_reports[2]

    assert report.identical, [
        (prompt.index, prompt.divergence) for prompt in report.prompts
    ]
    assert report.drafts_proposed > 0, "no draft was ever proposed"
    assert report.near_ties_only, report.teacher_forced_misses
