#!/usr/bin/env bash
##===----------------------------------------------------------------------===##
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
##===----------------------------------------------------------------------===##
#
# Prints `-p <crate>` for every Mach crate, one per line. Mach's crates are
# members of the repo's Cargo workspace, where `--workspace` would build every
# Rust crate in the repo, so a cargo command that means "all of Mach" passes
# these instead.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../crates"
for manifest in */Cargo.toml; do
    printf -- '-p %s\n' "${manifest%%/*}"
done
