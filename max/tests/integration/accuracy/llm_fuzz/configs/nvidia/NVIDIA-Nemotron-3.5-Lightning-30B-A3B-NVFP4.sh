##===----------------------------------------------------------------------===##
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
##===----------------------------------------------------------------------===##

# shellcheck disable=SC2034  # Variables are used when sourced

# The DSpark config's deployment without the draft, so it serves on cascade
# with Mach under the default server pick: the Mach worker serves no spec
# decode, and max serve falls back to the legacy server for it.

batch_size=64
max_length=32768

extra_pipelines_args=(
  --prefer-module-v3
  --device-memory-utilization=0.9
  --enable-prefix-caching
  --enable-structured-output
  # 400 on tool schemas the grammar cannot fully enforce, instead of
  # compiling a partial grammar the model can slip non-conforming
  # arguments through.
  --tool-call-policy default_strict_true_and_reject_unsupported
  # Unscaled FP8 KV cache, as in the nemotron_h_modulev3 lightning_nvfp4
  # recipe.
  --kv-cache-format=float8_e4m3fn
)

# llm-fuzz knobs. Empty scenarios runs the tool's full default suite.
model_profile=nemotron
scenarios=
circuit_breaker=0
exclude=
