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
"""The 2x2 fold LFM2-VL's projector reads beside each run's patch rows.

The projector folds every 2x2 block of patches into one token. The fold is
a function of a run's patch grid, so the batch processor and the exported
preprocessing graph build it here.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def fold_blocks(rows: int, cols: int) -> npt.NDArray[np.int64]:
    """Returns a ``rows x cols`` grid's 2x2 fold.

    Block ``(bh, bw)`` gathers its four patches top-left, top-right,
    bottom-left, bottom-right (see ``vision/projector.py``).
    """
    index = np.arange(rows * cols).reshape(rows, cols)
    return np.stack(
        [
            index[0::2, 0::2].reshape(-1),
            index[0::2, 1::2].reshape(-1),
            index[1::2, 0::2].reshape(-1),
            index[1::2, 1::2].reshape(-1),
        ],
        axis=-1,
    )
