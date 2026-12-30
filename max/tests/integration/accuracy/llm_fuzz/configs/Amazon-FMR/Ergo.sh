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

# Fuzzed on Mach only (no MAX Serve lane). The artifact accepts the
# checkpoint's 1,048,576-token window (the smoke variant exports with no
# --max-length), so this ceiling is the client's, not the deployment's: it
# keeps the boundary probes of kv_cache_pressure and resource_exhaustion at
# prefill sizes that finish inside the client timeout. Those probes then do
# not cross the real limit, and pass on the 200 they get.
max_length=131072

# llm-fuzz knobs. Empty scenarios runs the tool's full default suite.
model_profile=ergo
scenarios=
circuit_breaker=0

# Thinking is on by default, so a request without max_tokens may decode the
# generation config's 131,072 new tokens. The concurrency is vLLM's B300
# preset (--max-num-seqs 64), so both engines see the same load. Timeout:
# 1.2 x 131,072 / 38.69 tokens/s, Mach's slowest of 64 streams. The longest
# reply in the runs is resource_exhaustion's over-limit probe,
# 2 x max_length = 262,144 tokens, which the artifact serves in full. The
# suite sends it alone, and alone Mach decodes it at about 85 tokens/s, in
# under 80% of the timeout. parameter_abuse asks for up to the artifact's
# window, but on its "Say hello" prompt the model stops within a few hundred
# tokens.
extra_fuzz_args="--max-concurrency 64 --timeout 4065"

# Known failures: tests that fail in each of three runs on Mach and against
# vLLM, which serves the same checkpoint with its recipe's NVIDIA flags:
# `--reasoning-parser ergo`, which for Ergo always turns strict thinking on,
# and `--enable-auto-tool-choice --tool-call-parser ergo
# --tool-strict-level function`.
exclude_files+=("$(dirname "${BASH_SOURCE[0]}")/Ergo-known-failures.txt")
