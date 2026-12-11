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
"""The decoder replay a checkpoint resolves.

The replay is the decoder's host-planned kept rows (the layers past the
last KV source). One resolution serves every reader, so the interface's
``from_hf``, gen_mef's parse refusal and the artifact exporter's
pre-build refusal cannot disagree. The architecture reports whether it
plans a replay at all: only one that does resolves a missing key on
under an artifact export, so an architecture without the mechanism
serves and exports with no replay, whatever its checkpoint says.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = [
    "DECODER_REPLAY_DEFAULT",
    "checkpoint_decoder_replay",
    "per_row_verify_replay_refusal",
]


DECODER_REPLAY_DEFAULT = False
"""Whether the decoder replay serves when the text config says nothing.

The serving default. A pipeline artifact of an architecture that plans
the replay turns it on unless the text config names it, so an artifact
export resolves a missing key the opposite way from serving."""


def checkpoint_decoder_replay(
    huggingface_config: object,
    *,
    artifact_export: bool = False,
    arch_plans_replay: bool = False,
) -> bool:
    """Whether the checkpoint resolves the decoder replay on.

    The read is generic, for any architecture's config and not V4.1's
    alone: a multimodal checkpoint nests its text config under
    ``text_config`` and a text-only one is its own, and either form may
    arrive as a mapping or as an attribute-bearing object. A missing key
    resolves to ``artifact_export or DECODER_REPLAY_DEFAULT``, the one
    rule every reader of a planning architecture shares.

    Args:
        huggingface_config: The checkpoint's config, which is only read.
        artifact_export: Whether the pipeline is built for a pipeline
            artifact, which turns the replay on for a planning
            architecture unless the text config names it.
        arch_plans_replay: Whether the architecture plans a replay at
            all, its registry entry's report. An architecture without
            the mechanism resolves none, key or no key.
    """
    if not arch_plans_replay:
        return False
    text_config = (
        huggingface_config.get("text_config", huggingface_config)
        if isinstance(huggingface_config, Mapping)
        else getattr(huggingface_config, "text_config", huggingface_config)
    )
    replay = (
        text_config.get("decoder_replay")
        if isinstance(text_config, Mapping)
        else getattr(text_config, "decoder_replay", None)
    )
    return bool(
        (artifact_export or DECODER_REPLAY_DEFAULT)
        if replay is None
        else replay
    )


def per_row_verify_replay_refusal(resolved_by: str) -> str:
    """The refusal both the exporter and gen_mef raise for this combination.

    ``resolved_by`` names how the checkpoint resolved the replay, each
    caller's own clause.
    """
    return (
        "--per-row-verify cannot be exported over the decoder-replay "
        "kept-row inputs this checkpoint resolves "
        f"(its text config sets decoder_replay: true{resolved_by}): "
        "a per-row verify step's merged lengths are the graph's own "
        "output, so the host cannot plan the kept rows a replay export "
        "needs, and the engine refuses the sidecar at boot. Export from "
        "a decoder_replay: false overlay of the checkpoint instead "
        "(engram_lookback_history and every other config key unchanged)"
    )
