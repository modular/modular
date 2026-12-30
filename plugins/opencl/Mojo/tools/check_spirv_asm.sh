#!/bin/bash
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
# Checks that the SPIR-V assembly in $1 declares a kernel entry point.
set -euo pipefail
if ! grep -q "OpEntryPoint Kernel" "$1"; then
  echo "error: $1 has no OpEntryPoint Kernel" >&2
  exit 1
fi
