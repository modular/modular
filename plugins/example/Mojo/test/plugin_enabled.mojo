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
#
# Checks that the compiler picks up the plugin named by
# `MODULAR_COMPILER_PLUGINS`. The plugin announces itself on stderr from a
# static constructor, which runs when the compiler `dlopen`s the shared
# object, so the announcement is proof of loading and nothing else needs to be
# exported for it. The source below only has to give the compiler something to
# compile.
#
# `MODULAR_COMPILER_PLUGINS` takes precedence over `mojo_plugin_paths` in
# `modular.cfg`, so a config file on the host cannot keep the plugin from
# loading.
#
# ===----------------------------------------------------------------------=== #

# RUN: %mojo-build --emit=llvm %s -o %t 2>&1 | FileCheck %s

# CHECK: Plugin enabled


def main():
    pass
