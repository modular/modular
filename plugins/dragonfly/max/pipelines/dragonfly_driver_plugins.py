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

"""The driver plugin list for Dragonfly binaries that change directory."""

import os


def absolutize_driver_plugins() -> None:
    """Makes the `MODULAR_DRIVER_PLUGINS` paths absolute, so they still
    resolve after a chdir.

    `sitecustomize` handles a single plugin path but not the HAL build's
    `[name@]path;[name@]path` list, whose paths are runfiles-relative. The
    list follows `parseDriverPluginSpec` in
    `MLRT/include/MLRT/Driver/DeviceContext/DriverPluginSpec.h`.
    """
    key = "MODULAR_DRIVER_PLUGINS"
    raw = os.environ.get(key)
    if not raw:
        return

    entries = []
    for entry in raw.split(";"):
        name, sep, path = entry.partition("@")
        if not sep:
            name, path = "", entry
        name, path = name.strip(), path.strip()
        if path:
            path = os.path.abspath(path)
            entries.append(f"{name}@{path}" if name else path)
    os.environ[key] = ";".join(entries)
