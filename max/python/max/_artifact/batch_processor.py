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
"""The ``batch_processor`` component: the bounds of each per-step input."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from max.nn.outputs import LogitRows
from typing_extensions import Self

from .value_types import ArtifactError, ArtifactType


@dataclass(frozen=True)
class BatchProcessorDims:
    """The largest size of each symbolic dim of a per-step graph input.

    The serving engine allocates each per-step input once at these sizes and
    slices it per batch. The dims of inputs an owner allocates for the model's
    lifetime, such as KV pages, are not listed: their owners size them.

    Args:
        dims: Each dim's maximum, keyed by name.
        logit_row_kind: The rows of a batch's hidden states the decoder's head
            gathers, as the export declared; ``None`` when the export records
            none.
    """

    dims: Mapping[str, int]
    logit_row_kind: LogitRows | None = None

    def __serialize__(self) -> Mapping[str, ArtifactType]:
        """Returns the dims and, if recorded, the head's row kind."""
        value: dict[str, ArtifactType] = {"dims": dict(self.dims)}
        if self.logit_row_kind is not None:
            value["logit_row_kind"] = self.logit_row_kind.value
        return value

    @classmethod
    def __deserialize__(cls, value: Mapping[str, ArtifactType]) -> Self:
        """Rebuilds the dims and row kind written by :meth:`__serialize__`.

        Raises:
            ArtifactError: If ``dims`` is not an object of positive integers,
                if ``logit_row_kind`` is not a row kind, or if a
                ``logit_rows`` bound is recorded without one.
        """
        dims = value.get("dims")
        if not isinstance(dims, Mapping):
            raise ArtifactError("batch_processor.dims must be an object")
        parsed: dict[str, int] = {}
        for name, size in dims.items():
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                raise ArtifactError(
                    f"batch_processor.dims.{name} must be a positive integer"
                )
            parsed[name] = size
        kind = value.get("logit_row_kind")
        parsed_kind: LogitRows | None = None
        if kind is not None:
            if not isinstance(kind, str):
                raise ArtifactError(
                    "batch_processor.logit_row_kind must be a string"
                )
            try:
                parsed_kind = LogitRows(kind)
            except ValueError:
                raise ArtifactError(
                    f"batch_processor.logit_row_kind is {kind!r}, not one of "
                    f"{', '.join(rows.value for rows in LogitRows)}"
                ) from None
        # A graph that gathers rows states which ones; its bounds alone cannot.
        if parsed_kind is None and "logit_rows" in parsed:
            raise ArtifactError(
                "batch_processor records a logit_rows bound but no logit_row_kind"
            )
        return cls(parsed, parsed_kind)
