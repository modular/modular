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
"""Opens the built Mojo IR reference page in the default browser."""

import sys
import webbrowser
from pathlib import Path


def main() -> None:
    # Resolve the runfiles symlink so the browser gets a path that outlives
    # this process.
    page = Path(sys.argv[1]).resolve()
    print(f"Mojo IR reference: {page}")
    if not webbrowser.open(page.as_uri()):
        print("No browser found; open the file above by hand.")


if __name__ == "__main__":
    main()
