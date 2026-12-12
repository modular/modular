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

# Fuzzed on Mach only (no MAX Serve lane), on two MI355s at TP2/EP2, as the
# smoke key zai-org/GLM-5.3-Flash__tpep_mi355 serves it.
max_length=16384

# llm-fuzz knobs. Empty scenarios runs the tool's full default suite.
# GLM-5.3 uses the GLM-4.5+ tool format the glm-5.1 scenarios target.
model_profile=glm-5.1
scenarios=
circuit_breaker=0

# GLM-5.3's chat template has no thinking toggle: it always opens <think>, and
# "none" can only lower reasoning_effort to its floor rung. Both engines return
# reasoning on these thinking-off requests.
exclude="basic_reasoning_and_tool_usage:response-format-thinking-off"
exclude="${exclude},basic_reasoning_and_tool_usage:open-ended-thinking-off"
exclude="${exclude},basic_reasoning_and_tool_usage:special-token-content-thinking-off"
exclude="${exclude},basic_reasoning_and_tool_usage:content-parts-thinking-off"
exclude="${exclude},openrouter_tests:reasoning-disabled"
