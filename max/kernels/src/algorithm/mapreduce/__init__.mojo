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
"""Reductions and maps over rows, written once for every target.

A body is the reduction of one row, written once: it walks its `Row` with
`reduce`, `cache` and `apply`, and reads and writes operands at a `Tile`
through handles (`Input`, `Output`, `HarnessInput`). A `Tier` decides how
the rows are walked on a target.

A reduction is a monoid (`ReduceOp`): an identity, a fold of one tile, and a
`join` of two states. The building blocks walk a row's tiles (`walk`), move
a state's lanes through reflection (`fields`), fold its lanes into one
(`fold`), and join states across the participants of a row (`join`).
"""
