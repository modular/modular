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

"""Defines :class:`PipelineStage`, one stage of a decoder cut into stages.

It imports nothing else from :mod:`max.pipelines`, so a model config can carry
one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from max.graph import TensorType
from max.tree import Tree


@dataclass(frozen=True)
class PipelineStage:
    """One stage of a decoder cut into pipeline stages."""

    index: int
    """The stage's position in the pipeline, from zero."""

    num_stages: int
    """The number of stages in the pipeline."""

    layers: range
    """The decoder layers the stage builds."""

    boundary_types: Tree[TensorType] | None = field(default=None, hash=False)
    """The types of what the previous stage's decoder returns, in the tree it
    returns them, or ``None`` on the first stage."""

    trace_only: bool = False
    """Whether the build ends with
    :class:`~max.pipelines.lib.pipeline_parallel.StageTraced` once the stage knows
    what it hands the next, before anything compiles. An exporter traces the
    stages before the one it builds, to learn that stage's boundary types."""

    partition: tuple[int, ...] | None = None
    """Every stage's layer count, in stage order, or ``None`` when only this
    stage's layers are known. A decoder whose stages share one KV pool sizes
    each stage's caches from the whole partition, so that every stage holds
    the same slots per leaf."""

    draft_slots: int = 0
    """Cache slots the last stage holds past its layers for the layers it
    drafts with inside the model's own caches, such as GLM-5.3-Flash's MTP
    layer. The stages share one KV pool, so every stage holds them, whether
    or not it builds with the speculative config."""

    @property
    def is_first(self) -> bool:
        """Whether the stage takes the model's inputs rather than a cut's."""
        return self.index == 0

    @property
    def is_last(self) -> bool:
        """Whether the stage returns the model's outputs rather than a cut's."""
        return self.index == self.num_stages - 1

    @property
    def stage_ranges(self) -> list[range]:
        """The layers of every stage, in stage order.

        Raises:
            ValueError: If the partition is unknown, or disagrees with this
                stage's layers.
        """
        if self.partition is None:
            raise ValueError(
                f"Pipeline stage {self.index} of {self.num_stages} knows only"
                " its own layers; it needs the whole partition."
            )
        ranges = []
        start = 0
        for size in self.partition:
            ranges.append(range(start, start + size))
            start += size
        if len(ranges) != self.num_stages or ranges[self.index] != self.layers:
            raise ValueError(
                f"The partition {list(self.partition)} does not place layers"
                f" {self.layers.start} to {self.layers.stop - 1} at stage"
                f" {self.index} of {self.num_stages}."
            )
        return ranges
