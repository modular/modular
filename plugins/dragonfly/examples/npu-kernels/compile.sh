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

# Build all hmx_matmul_tuned variants:
#   hmx_matmul_tuned          (default: M-partition, no packed B, no multicast)
#   hmx_matmul_tuned_packb    (-D packb)
#   hmx_matmul_tuned_partn    (-D partitionN)
#   hmx_matmul_tuned_mc       (-D multicast)
#
# Run after sourcing setup.sh (or with MODULAR_* env vars exported).
set -eu

mojo build hmx_matmul_tuned.mojo                  -o hmx_matmul_tuned       && echo "  baseline   built"
mojo build -D packb       hmx_matmul_tuned.mojo   -o hmx_matmul_tuned_packb && echo "  packb      built"
mojo build -D partitionN  hmx_matmul_tuned.mojo   -o hmx_matmul_tuned_partn && echo "  partitionN built"
mojo build -D multicast   hmx_matmul_tuned.mojo   -o hmx_matmul_tuned_mc    && echo "  multicast  built"
