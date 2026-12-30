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
"""The MTP draft head's embedding-first selector, shared by its tests."""

from __future__ import annotations

import numpy as np


def embedding_first_selector(hidden: int) -> np.ndarray:
    """``[I | 0]``: keeps the embedding half of the concatenation.

    ``fc`` is applied as ``x @ w.T`` with ``w`` of shape
    ``[hidden, 2 * hidden]``, so the identity block must sit in the first
    ``hidden`` columns.
    """
    selector = np.zeros((hidden, 2 * hidden), dtype=np.float32)
    selector[:, :hidden] = np.eye(hidden, dtype=np.float32)
    return selector
