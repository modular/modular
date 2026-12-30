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

# The dense 9B checkpoint (Qwen3_5ForConditionalGeneration). Fuzzed on Mach
# only (no MAX Serve lane), on one B200 at TP1, from the ModuleV3 `max
# export` artifact. The architecture bounds the window at the checkpoint's
# 262,144 positions; the lane exports and serves 32768, the window llm-fuzz
# sizes its long-context probes to. The smoke row exports at the harness's
# 8192 instead, which its gsm8k and chartqa evals fit.
max_length=32768

# The export admits 64 sequences per step, the smoke harness's default, since
# the Mach entry sets no batch size of its own.
batch_size=64

# llm-fuzz knobs. Empty scenarios runs the tool's full default suite: the
# orchestrator serves tool calls and response_format from the qwen3_5 spec
# the Mach entry names. That spec's reasoning channel is on by default, with
# the `<think>` opener prefilled into each assistant turn, so the reasoning scenarios
# run against a thinking deployment without a config knob.
model_profile=qwen3_5
scenarios=
circuit_breaker=0

# llm-fuzz defaults to 200 requests in flight. Against a batch of 64 the
# surplus queues, and the 30 s client timeout then measures the queue rather
# than the engine. A scenario that means to overload the server sets its own
# concurrency. The context ceiling is already pinned from max_length.
extra_fuzz_args="--max-concurrency $batch_size"

# Deliberately empty: no known-failure exemptions yet. A failing test is a
# bug to fix, not an entry to add here.
exclude=
