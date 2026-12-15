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
# Checks that the file in $1 starts with the SPIR-V magic number, 0x07230203,
# stored little-endian.
set -euo pipefail
magic="$(od -An -tx1 -N4 "$1" | tr -d ' \n')"
if [[ "${magic}" != "03022307" ]]; then
  echo "error: $1 does not start with the SPIR-V magic number (got ${magic})" >&2
  exit 1
fi
