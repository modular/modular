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

"""Entry point for the QAIC-toolchain `pipelines` binary.

Re-exports the monorepo `max._entrypoints.pipelines:main` click group. The
wrapping ``dragonfly_py_binary`` (see ``bazel/dragonfly_pipelines.bzl``) sets the
``MODULAR_MOJO_MAX_*`` toolchain env vars to the QAIC mojo packages so the
graph compiler compiles ``--custom-extensions`` QAIC kernels against
``qaic_max``.
"""

import os

from dragonfly_driver_plugins import absolutize_driver_plugins
from max._entrypoints.pipelines import main

if __name__ == "__main__":
    absolutize_driver_plugins()

    if directory := os.getenv("BUILD_WORKSPACE_DIRECTORY"):
        os.chdir(directory)

    main()
