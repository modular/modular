# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Entry point for the overlap helper generator.

A shim rather than a `main` on the library target: the CPU smoke test imports
the graph builders out of `GenOverlapHelpers.py`, and owning that source in both
a library and a binary trips the files-in-multiple-targets lint. Keeping the
entry point in its own file lets the binary depend on the library the test
already uses, so both run the same builders.
"""

from __future__ import annotations

from GenOverlapHelpers import main

if __name__ == "__main__":
    main()
