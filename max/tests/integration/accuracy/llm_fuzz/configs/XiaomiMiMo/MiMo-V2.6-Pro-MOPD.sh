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

# 8x B200, TP8 (the matrix entry's --devices carries the layout). The artifact
# is exported once for all of stage 2: batch 64 as in the Pro smoke entry, and
# a 262144-token limit so the needle_prefix_cache prompts past 128k tokens fit
# the same artifact. The export clamps the limit to what the KV pool holds.
batch_size=64
max_length=262144

# Hold every tool and response-format schema in the grammar and answer 400 for
# one it cannot hold. Main defaults both to non-strict best effort, which the
# fuzz baseline was not measured under.
extra_pipelines_args=(
  --tool-call-policy default_strict_true_and_reject_unsupported
  --response-format-policy default_strict_true_and_reject_unsupported
)

# llm-fuzz knobs. Empty scenarios runs the tool's full default suite. The
# mimo_v2 profile is shared with Flash: the checkpoints use one parser pair.
model_profile=mimo_v2
scenarios=
circuit_breaker=0

# Deliberately empty: no known-failure exemptions yet. A failing test is a
# bug to fix, not an entry to add here.
exclude=
