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

"""Options that select which outputs a transformer model returns."""

from dataclasses import dataclass
from enum import Enum


class LogitRows(str, Enum):
    """Which rows of the batch's hidden states carry logits.

    The graph gathers rows by index. The caller uploads the indices each
    step, except for three cases. ``LAST`` in every layout is derived from
    the batch's row offsets. ``ALL`` in every layout takes no input. A plain
    ``VERIFY`` on a mesh whose layout has a count takes only that width, and
    each device builds its rows from its own offsets; a layout with no count
    uploads the rows. A request shorter than the width repeats its own last
    row, as the host builder does. A fused verify builds its own rows from a
    merged window and keeps its row indices in ``int64``.
    """

    LAST = "last"
    """The final row of every request."""

    VERIFY = "verify"
    """The final ``n`` rows of every request, padded to a fixed width."""

    ALL = "all"
    """Every row of the batch."""


@dataclass(frozen=True)
class TapSpec:
    """One hidden-state tap: the layers, rows and norm its output carries.

    A tap is declared at export, so a decoder never branches on a mode.
    Its output concatenates the tapped layers' hidden states on the last
    axis, in the order :attr:`layers` names them.
    """

    layers: tuple[int, ...]
    """The layers whose hidden states the tap returns, in declaration order.

    ``(-1,)`` names the final layer, without the model's layer count.
    """

    final_norm: bool = False
    """Whether the model's final norm applies to the tap's rows."""

    rows: LogitRows = LogitRows.LAST
    """The rows of those layers the tap returns."""

    per_device: bool = False
    """Whether every device's shard is returned rather than the first."""

    def __post_init__(self) -> None:
        if not self.layers:
            raise ValueError("a hidden-state tap names at least one layer")
        if any(layer < -1 for layer in self.layers):
            raise ValueError(
                f"the tap {self.name}: a layer below -1 names no layer; "
                "use -1 for the final one"
            )
        if self.final_norm and len(self.layers) > 1:
            raise ValueError(
                f"the tap {self.name}: the final norm applies to one "
                "layer's rows, not to several joined layers"
            )

    @property
    def name(self) -> str:
        """Returns the declaration an exported graph names this tap's leaf by.

        The engine reads a tap by its declaration, so the name carries all
        four fields, in this order.
        """
        layers = ",".join(str(layer) for layer in self.layers)
        return (
            f"tap:layers={layers}:final_norm={int(self.final_norm)}"
            f":rows={self.rows.value}:per_device={int(self.per_device)}"
        )
