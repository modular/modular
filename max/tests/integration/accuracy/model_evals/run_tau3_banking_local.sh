#!/usr/bin/env bash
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
#
# tau3-bench banking_knowledge against any OpenAI-compatible endpoint.
#
# Sierra's banking_knowledge domain (97 tasks) has a customer-service agent
# search a bank's knowledge base, verify the customer, and change account
# state with tools while a simulated customer plays the other side. It ships
# in sierra-research/tau2-bench from v1.0.1, which this pins. The airline
# runner (exacto_taubench_local) pins amazon-agi/tau2-bench-verified, which
# has no banking domain. tau2-bench's README says banking_knowledge results
# from versions before 1.0.1 are not comparable with 1.0.1 and later.
#
# The score is the mean binary reward over num_tasks x num_trials
# simulations. A task's reward is the product of its reward basis: the final
# database state, plus, for one of the 97 tasks, a natural-language assertion
# that an LLM grades (see --grader-llm). A run that blows the step cap scores
# 0, and so does a simulation tau2 gave up on after its retries
# (termination_reason infrastructure_error). tau2's own metrics leave those
# out; tau3_banking_report.py reports both.
#
# Agent sampling defaults to tau2's: temperature 0 and nothing else. The
# requests carry no max_tokens unless --max-tokens is given, so a Mach engine
# caps replies at its --max-new-tokens; serve it with that raised to the max
# length, and front it with the model's --format-spec so tool calls parse.
# No reasoning_effort is sent by default; GLM chat templates render a missing
# effort as "Max".
#
# The customer is half the measurement, and which model plays it changes the
# score. The default is Gemma 4 31B on Modular's hosted API
# (api.modular.com), the simulator the AutoExacto pipelines use, at
# temperature 0, reasoning effort medium and max_tokens 8192. Compare
# scores only across runs with the same customer.
#
# Usage:
#   run_tau3_banking_local.sh [options]
#
# Options:
#   --url URL          Endpoint base URL for the agent under test
#                       (default: http://localhost:8000). Trailing /v1 optional.
#   --api-key KEY      API key for an authenticated endpoint. Defaults to
#                       $EXACTO_API_KEY, then $OPENAI_API_KEY, then "dummy".
#   --model MODEL      Model name for the API `model` field. Default:
#                       auto-detect via GET {url}/v1/models.
#   --temperature T    Agent temperature (default: 0.0, tau2's).
#   --top-p P          Agent top_p. Not sent unless given.
#   --reasoning-effort E
#                      reasoning_effort sent with every agent request.
#                       Default "unset" sends none, which leaves the choice to
#                       the chat template (GLM renders that as Max).
#   --max-tokens N     Agent max_tokens. Not sent unless given, in which case
#                       a Mach engine applies its --max-new-tokens.
#   --reasoning-passback on|off
#                      Send each earlier agent turn's reasoning back as
#                       reasoning_content (default: off, stock tau2, which
#                       drops it). Recorded with the results, so compare
#                       scores only across runs with the same setting.
#   --user-llm LLM     litellm name of the customer (default:
#                       openai/google/gemma-4-31b-it). openai/<model> reaches
#                       --user-api-base; openrouter/<model> needs
#                       OPENROUTER_API_KEY; "self" has the endpoint under test
#                       play the customer too, which makes the score a
#                       regression signal only.
#   --user-api-base URL
#                      Base URL of an openai/* customer (trailing /v1
#                       optional). Default: $EXACTO_USER_API_BASE, then
#                       https://api.modular.com/v1.
#   --user-api-key KEY Key for --user-api-base. Default: $EXACTO_USER_API_KEY,
#                       then the agent's key. Passed through the environment,
#                       so it never lands in the results JSON.
#   --user-reasoning-effort E
#                      Customer reasoning_effort (default: medium; under
#                       "self", the agent's). "unset" sends none.
#   --user-max-tokens N
#                      Customer max_tokens (default 8192; "unset" sends none).
#                       Without it a Mach endpoint caps replies at
#                       --max-new-tokens, which a reasoning customer can spend
#                       just thinking.
#   --grader-llm LLM   Model that grades the natural-language assertion of
#                       the one task whose reward needs it. Default "user"
#                       reuses the customer's model, endpoint, key and
#                       settings, so the run needs one credential. Otherwise
#                       openai/<model> with --grader-api-base, or
#                       openrouter/<model>. tau2 grades with
#                       gpt-4.1-2025-04-14 at temperature 0 (for example
#                       openrouter/openai/gpt-4.1-2025-04-14); with any other
#                       grader that task's score, and so the total, is not
#                       directly comparable to Sierra's leaderboard.
#   --grader-api-base URL
#                      Base URL of an openai/* grader (trailing /v1 optional).
#   --grader-api-key KEY
#                      Key for --grader-api-base. Default:
#                       $EXACTO_GRADER_API_KEY. Passed through the environment.
#   --retrieval-config NAME
#                      How the agent searches the knowledge base: bm25 (the
#                       default), bm25_grep or grep_only. All run offline; the
#                       embedding and sandbox configs need credentials or a
#                       sandbox runtime this runner does not provision.
#   --num-trials N     Runs per task (default: 1). Reward is binary, so 97
#                       simulations carry a standard error of about 0.045.
#                       Use 4 or 5 for a measurement; 1 is a smoke run.
#   --task-ids IDS     Run only these tasks, space- or comma-separated (e.g.
#                       "task_017,task_018"). A subset is not a measurement.
#   --num-tasks N      Run only the first N tasks, for a smoke run.
#   --max-concurrency N  Concurrent simulations (default: 8).
#   --max-steps N      Step cap per simulation (default: 200, tau2's).
#   --seed N           Seed (default: 300, tau2's).
#   --serve-config S   Describes the deployment under test (recipe name,
#                       quantization, KV dtype, spec-decode mode). Free text
#                       or JSON, recorded verbatim in score.json.
#   --out-dir DIR      Results directory (default: /tmp/tau3-banking-results).
#                       The run writes tau2-results.json here even when it
#                       fails or is interrupted, so --resume can pick it up.
#   --resume FILE      Continue the run a tau2-results.json records: skip its
#                       finished simulations and rerun the rest, including
#                       those tau2 recorded as infrastructure errors. Pass the
#                       same options as that run; a changed config is refused.
#   --refresh          Re-clone the harness and rebuild its venv.
#   -h, --help         Show this help.
#
# Smoke run (2 tasks, 1 trial) against a local server:
#
#   ./bazelw run //max/tests/integration/accuracy/model_evals:tau3_banking_local -- \
#     --num-tasks 2 --max-concurrency 2
#
# A measurement, 5 trials of all 97 tasks:
#
#   EXACTO_USER_API_KEY=<api.modular.com key> \
#   ./bazelw run //max/tests/integration/accuracy/model_evals:tau3_banking_local -- \
#     --num-trials 5
#
# Env overrides: EXACTO_CACHE, EXACTO_TAU3_PIN, EXACTO_TAU3_PYTHON,
#               EXACTO_API_KEY, EXACTO_USER_API_BASE, EXACTO_USER_API_KEY,
#               EXACTO_GRADER_API_KEY, OPENROUTER_API_KEY.

set -euo pipefail

# Pinned for reproducibility: tag v1.0.1.
PIN="${EXACTO_TAU3_PIN:-fc0055dc4e0a316c3f83133267fbd6faaa770992}"
HARNESS_REPO="https://github.com/sierra-research/tau2-bench"
HARNESS_PYTHON="${EXACTO_TAU3_PYTHON:-3.12}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${BUILD_WORKSPACE_DIRECTORY:-$(cd "$SCRIPT_DIR/../../../../.." && pwd)}"
CACHE="${EXACTO_CACHE:-$REPO_ROOT/.derived/cache}"
# Not tau2-bench-verified: that checkout is the airline runner's.
CHECKOUT="$CACHE/tau2-bench-sierra"
VENV="$CHECKOUT/.venv"

url="http://localhost:8000"
api_key="${EXACTO_API_KEY:-${OPENAI_API_KEY:-}}"
model=""
temperature="0.0"
top_p=""
reasoning_effort="unset"
max_tokens=""
reasoning_passback="off"
user_llm="openai/google/gemma-4-31b-it"
user_api_base=""
user_api_key="${EXACTO_USER_API_KEY:-}"
user_reasoning_effort=""
user_max_tokens=8192
grader_llm="user"
grader_api_base=""
grader_api_key="${EXACTO_GRADER_API_KEY:-}"
retrieval_config="bm25"
num_trials=1
task_ids=""
num_tasks=""
max_concurrency=8
max_steps=200
seed=300
serve_config=""
out_dir="/tmp/tau3-banking-results"
resume=""
refresh=0

usage() {
  awk 'NR >= 15 { if (!/^#/) exit; print }' "${BASH_SOURCE[0]}" \
    | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url) url="$2"; shift 2 ;;
    --api-key) api_key="$2"; shift 2 ;;
    --model) model="$2"; shift 2 ;;
    --temperature) temperature="$2"; shift 2 ;;
    --top-p) top_p="$2"; shift 2 ;;
    --reasoning-effort) reasoning_effort="$2"; shift 2 ;;
    --max-tokens) max_tokens="$2"; shift 2 ;;
    --reasoning-passback) reasoning_passback="$2"; shift 2 ;;
    --user-llm) user_llm="$2"; shift 2 ;;
    --user-api-base) user_api_base="$2"; shift 2 ;;
    --user-api-key) user_api_key="$2"; shift 2 ;;
    --user-reasoning-effort) user_reasoning_effort="$2"; shift 2 ;;
    --user-max-tokens) user_max_tokens="$2"; shift 2 ;;
    --grader-llm) grader_llm="$2"; shift 2 ;;
    --grader-api-base) grader_api_base="$2"; shift 2 ;;
    --grader-api-key) grader_api_key="$2"; shift 2 ;;
    --retrieval-config) retrieval_config="$2"; shift 2 ;;
    --num-trials) num_trials="$2"; shift 2 ;;
    --task-ids) task_ids="$2"; shift 2 ;;
    --num-tasks) num_tasks="$2"; shift 2 ;;
    --max-concurrency) max_concurrency="$2"; shift 2 ;;
    --max-steps) max_steps="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    --serve-config) serve_config="$2"; shift 2 ;;
    --out-dir) out_dir="$2"; shift 2 ;;
    --resume) resume="$2"; shift 2 ;;
    --refresh) refresh=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; echo "try --help" >&2; exit 1 ;;
  esac
done

strip_v1() { local u="${1%/}"; u="${u%/v1}"; echo "${u%/}"; }

url="$(strip_v1 "$url")"
if [[ -n "$resume" && ! -f "$resume" ]]; then
  echo "error: --resume file not found: $resume" >&2
  exit 1
fi
if [[ "$reasoning_passback" != on && "$reasoning_passback" != off ]]; then
  echo "error: --reasoning-passback must be on or off, got '$reasoning_passback'" >&2
  exit 1
fi
case "$retrieval_config" in
  bm25|bm25_grep|grep_only) ;;
  *)
    echo "error: --retrieval-config must be bm25, bm25_grep or grep_only, got '$retrieval_config'" >&2
    exit 1
    ;;
esac
# tau2 takes task ids as separate arguments.
read -r -a task_id_list <<< "${task_ids//,/ }"

# Every simulator and grader endpoint is named explicitly: litellm's openai
# provider would otherwise send OPENAI_API_KEY, the agent's key, to
# api.openai.com.
case "$user_llm" in
  self|"") user_llm="" ;;
  openai/*)
    user_api_base="$(strip_v1 "${user_api_base:-${EXACTO_USER_API_BASE:-https://api.modular.com/v1}}")"
    ;;
  openrouter/*)
    if [[ -n "$user_api_base" ]]; then
      echo "error: --user-api-base applies only to an openai/<model> customer" >&2
      exit 1
    fi
    ;;
  *)
    echo "error: --user-llm must be openai/<model>, openrouter/<model> or self, got '$user_llm'" >&2
    exit 1
    ;;
esac
case "$grader_llm" in
  user) ;;
  openai/*)
    if [[ -z "$grader_api_base" || -z "$grader_api_key" ]]; then
      echo "error: --grader-llm $grader_llm needs --grader-api-base and a key (--grader-api-key or EXACTO_GRADER_API_KEY)" >&2
      exit 1
    fi
    grader_api_base="$(strip_v1 "$grader_api_base")"
    ;;
  openrouter/*) ;;
  *)
    echo "error: --grader-llm must be user, openai/<model> or openrouter/<model>, got '$grader_llm'" >&2
    exit 1
    ;;
esac
if [[ ( "$user_llm" == openrouter/* || "$grader_llm" == openrouter/* ) \
      && -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "error: an openrouter/* customer or grader needs OPENROUTER_API_KEY" >&2
  exit 1
fi

vpy() { env -u PYTHONPATH -u PYTHONHOME "$VENV/bin/python" "$@"; }

find_uv() {
  local uv
  uv="$(command -v uv || true)"
  [[ -z "$uv" && -x "$HOME/.local/bin/uv" ]] && uv="$HOME/.local/bin/uv"
  if [[ -z "$uv" ]]; then
    echo "ERROR: uv not found; install uv to provision the harness venv." >&2
    exit 1
  fi
  echo "$uv"
}

RUNFILES="${RUNFILES_DIR:-${BASH_SOURCE[0]}.runfiles}"
REPORT=""
for candidate in \
  "$RUNFILES/_main/max/tests/integration/accuracy/model_evals/tau3_banking_report.py" \
  "$SCRIPT_DIR/tau3_banking_report.py"; do
  if [[ -f "$candidate" ]]; then REPORT="$candidate"; break; fi
done
if [[ -z "$REPORT" ]]; then
  echo "ERROR: tau3_banking_report.py not found in runfiles or next to this script" >&2
  exit 1
fi

# Each patch must apply exactly once, so an upstream change fails the run
# instead of silently running unpatched.
patch_tau2() {
  vpy - "$CHECKOUT/src/tau2" <<'PYPATCH'
import os
import sys

root = sys.argv[1]


def patch(rel, anchor, replacement, what):
    path = os.path.join(root, rel)
    with open(path) as f:
        src = f.read()
    if src.count(anchor) != 1:
        sys.exit(f"ERROR: tau2 changed; cannot patch the {what} in {path}")
    with open(path, "w") as f:
        f.write(src.replace(anchor, replacement))


# litellm's openai provider reads OPENAI_API_KEY, which the agent uses, so the
# customer and grader need a per-call key. An api_key in the llm args would
# land in the results JSON, so the args name an environment variable instead.
anchor = '    if kwargs.get("num_retries") is None:\n'
patch(
    "utils/llm_utils.py",
    anchor,
    '    if "api_key_env" in kwargs:\n'
    '        kwargs["api_key"] = os.environ[kwargs.pop("api_key_env")]\n'
    + anchor,
    "api_key_env hook",
)

# tau2 hardcodes the natural-language assertion grader to gpt-4.1 on OpenAI,
# with no CLI flag, so the runner passes its grader through the environment.
# Other graders may wrap the JSON verdict in a code fence, which tau2's own
# helper strips; plain JSON parses as before. tau2 passes a reply with no
# verdicts, because all() of nothing is true, so the parse also requires one
# true/false verdict per assertion. Any other reply raises: tau2 retries the
# simulation and then records an infrastructure error, which scores 0.
anchor = (
    'DEFAULT_LLM_NL_ASSERTIONS_ARGS = '
    '{"temperature": DEFAULT_LLM_NL_ASSERTIONS_TEMPERATURE}\n'
)
patch(
    "config.py",
    anchor,
    anchor
    + 'if __import__("os").environ.get("EXACTO_TAU3_GRADER"):\n'
    '    _exacto_grader = __import__("json").loads(\n'
    '        __import__("os").environ["EXACTO_TAU3_GRADER"]\n'
    "    )\n"
    '    DEFAULT_LLM_NL_ASSERTIONS = _exacto_grader["llm"]\n'
    '    DEFAULT_LLM_NL_ASSERTIONS_ARGS = _exacto_grader["args"]\n',
    "NL-assertion grader config",
)
patch(
    "evaluator/evaluator_nl_assertions.py",
    "from tau2.utils.llm_utils import generate\n",
    "from tau2.utils.llm_utils import extract_json_from_llm_response, generate\n",
    "NL-assertion grader import",
)
patch(
    "evaluator/evaluator_nl_assertions.py",
    "        result_data = json.loads(assistant_message.content)\n",
    "        result_data = json.loads(\n"
    "            extract_json_from_llm_response(assistant_message.content)\n"
    "        )\n"
    "        _verdicts = (\n"
    "            result_data.get(\"results\") if isinstance(result_data, dict) else None\n"
    "        )\n"
    "        if (\n"
    "            not isinstance(_verdicts, list)\n"
    "            or len(_verdicts) != len(nl_assertions)\n"
    "            or not all(\n"
    "                isinstance(v, dict) and isinstance(v.get(\"metExpectation\"), bool)\n"
    "                for v in _verdicts\n"
    "            )\n"
    "        ):\n"
    "            raise ValueError(\n"
    "                \"NL-assertion grader gave no valid verdict for each of the \"\n"
    "                f\"{len(nl_assertions)} assertions: \"\n"
    "                f\"{str(assistant_message.content)[:200]!r}\"\n"
    "            )\n",
    "NL-assertion grader parse",
)
PYPATCH
}

# tau2 rebuilds each earlier agent turn from its content and tool calls only,
# so a reasoning model sees a history without its own reasoning. raw_data is
# the whole response; an engine names the field reasoning_content or
# reasoning. Only agent requests change: the customer's view comes from
# flip_roles, which builds messages without raw_data.
patch_reasoning_passback() {
  vpy - "$CHECKOUT/src/tau2/utils/llm_utils.py" <<'PYPATCH'
import sys
path = sys.argv[1]
anchor = (
    "            litellm_messages.append(\n"
    "                {\n"
    "                    \"role\": \"assistant\",\n"
    "                    \"content\": message.content,\n"
    "                    \"tool_calls\": tool_calls,\n"
    "                }\n"
    "            )\n"
)
replacement = '''            _assistant = {
                "role": "assistant",
                "content": message.content,
                "tool_calls": tool_calls,
            }
            _raw = message.raw_data if isinstance(message.raw_data, dict) else {}
            _choice = (_raw.get("choices") or [{}])[0]
            _generated = _choice.get("message") or {}
            _reasoning = _generated.get("reasoning_content") or _generated.get("reasoning")
            if _reasoning:
                _assistant["reasoning_content"] = _reasoning
            litellm_messages.append(_assistant)
'''
with open(path) as f:
    src = f.read()
if src.count(anchor) != 1:
    sys.exit(f"ERROR: tau2 changed; cannot patch reasoning passback in {path}")
with open(path, "w") as f:
    f.write(src.replace(anchor, replacement))
PYPATCH
}

ensure_checkout() {
  local uv; uv="$(find_uv)"
  if [[ "$refresh" == 1 ]]; then rm -rf "$CHECKOUT"; fi
  if [[ ! -d "$CHECKOUT/.git" ]]; then
    echo "[tau3] cloning tau2-bench into $CHECKOUT"
    mkdir -p "$CACHE"
    git clone -q "$HARNESS_REPO" "$CHECKOUT"
  fi
  git -C "$CHECKOUT" fetch -q origin "$PIN" 2>/dev/null || git -C "$CHECKOUT" fetch -q origin
  # -f discards the patches from a previous run, so they apply to a clean
  # tree even when the pin moves.
  git -C "$CHECKOUT" checkout -q -f "$PIN"
  # The lock file pins every dependency; the knowledge extra brings BM25.
  # Cheap when the venv already matches, and it keeps the venv in step with
  # the pin.
  (cd "$CHECKOUT" && env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME \
    "$uv" sync -q --frozen --extra knowledge --python "$HARNESS_PYTHON")
  patch_tau2
  if [[ "$reasoning_passback" == on ]]; then patch_reasoning_passback; fi
}

detect_model() {
  if [[ -n "$model" ]]; then return; fi
  echo "[tau3] auto-detecting served model from $url/v1/models"
  local ids count
  ids="$(curl -sf -m 30 -H "Authorization: Bearer ${api_key:-dummy}" \
    "$url/v1/models" | vpy -c '
import json, sys
data = json.load(sys.stdin).get("data") or []
print("\n".join(str(m.get("id")) for m in data if m.get("id")))
' 2>/dev/null || true)"
  count="$(printf '%s' "$ids" | grep -c . || true)"
  if [[ "${count:-0}" -eq 0 ]]; then
    cat >&2 <<MSG
ERROR: could not auto-detect a model from $url/v1/models.

       The list came back empty, which usually means the credential is
       missing or rejected, or the server does not list what it serves.
       Either way, pass --model with the served name.
MSG
    exit 1
  fi
  if [[ "$count" -gt 1 ]]; then
    # A multi-model gateway lists everything it fronts, in no useful order.
    {
      echo "ERROR: $url/v1/models lists $count models, so there is nothing to"
      echo "       auto-detect. Pass --model with one of:"
      printf '%s\n' "$ids" | sed 's/^/         /'
    } >&2
    exit 1
  fi
  # MAX serve matches the `model` field by exact string equality.
  model="$ids"
  echo "[tau3] model: $model"
}

# An endpoint that rejects `tools`, or a model with no tool-call parser wired
# up, scores near zero for reasons unrelated to accuracy. Check that before
# spending 97 simulations to find out. The request carries the benchmark's own
# agent settings, so an endpoint that accepts those passes the check.
preflight_tools() {
  local body resp code payload
  body="$(vpy -c '
import json, sys
model, temperature, top_p, effort, max_tokens = sys.argv[1:6]
body = {
    "model": model,
    "messages": [
        {"role": "user", "content": "What is the weather in Paris? Call the tool."}
    ],
    "tools": [{"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }}],
    "temperature": float(temperature),
}
if top_p:
    body["top_p"] = float(top_p)
if effort not in ("", "unset"):
    body["reasoning_effort"] = effort
if max_tokens not in ("", "unset"):
    body["max_tokens"] = int(max_tokens)
print(json.dumps(body))
' "$model" "$temperature" "$top_p" "$reasoning_effort" "$max_tokens")"
  # Uncapped, a reasoning model may think for a while before it answers.
  resp="$(curl -s -m 900 -w '\n%{http_code}' \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer ${api_key:-dummy}" \
    -d "$body" "$url/v1/chat/completions" || true)"
  code="${resp##*$'\n'}"
  payload="${resp%$'\n'*}"
  if [[ "$code" != "200" ]]; then
    cat >&2 <<MSG
ERROR: the endpoint rejected a tool-calling request (HTTP ${code:-no response}).

       tau3 banking is a tool-calling benchmark, so it would score near zero
       here for infrastructure reasons rather than accuracy ones.
       Response: $(printf '%s' "$payload" | tr -d '\n' | head -c 400)
MSG
    exit 1
  fi
  vpy - "$payload" <<'PYCHECK'
import json, sys

try:
    choices = json.loads(sys.argv[1]).get("choices") or []
except json.JSONDecodeError:
    sys.exit("ERROR: endpoint returned non-JSON for a tool-calling request")
message = (choices[0].get("message") if choices else {}) or {}
if message.get("tool_calls"):
    print("[tau3] tool-calling preflight: endpoint returned a tool_call")
else:
    print(
        "::warning::the endpoint accepted `tools` but returned no tool_call for "
        "a prompt that asks for one. If the score is near zero, check that this "
        "model has a tool-call parser wired up before reading it as accuracy."
    )
PYCHECK
}

# tau2 retries a simulation whose request fails and then records it as an
# infrastructure error, so a rejected customer key would cost every
# simulation four attempts. One request finds out first.
preflight_customer() {
  [[ "$user_llm" == openai/* ]] || return 0
  local body code
  body="$(vpy -c '
import json, sys
print(json.dumps({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": "Say hi."}],
    "max_tokens": 16,
}))
' "${user_llm#openai/}")"
  code="$(curl -s -m 180 -o /dev/null -w '%{http_code}' \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer ${user_api_key:-${api_key:-dummy}}" \
    -d "$body" "$user_api_base/v1/chat/completions" || true)"
  if [[ "$code" != "200" ]]; then
    cat >&2 <<MSG
ERROR: the customer endpoint $user_api_base/v1 rejected a request for
       ${user_llm#openai/} (HTTP ${code:-no response}). Check --user-api-key
       or EXACTO_USER_API_KEY.
MSG
    exit 1
  fi
}

ensure_checkout
detect_model
preflight_tools
preflight_customer

mkdir -p "$out_dir"
RUN_NAME="exacto-tau3-banking-$$"
RUN_DIR="$CHECKOUT/data/simulations/$RUN_NAME"
RESULTS_JSON="$RUN_DIR/results.json"
rm -rf "$RUN_DIR"

# litellm reaches each endpoint through the openai provider, which takes the
# base URL as an api_base kwarg rather than a flag. "unset" leaves a field
# out.
#
# litellm otherwise gives up on a request after 600 s and tau2 resends it; a
# request still generating (a repetition loop running to the context cap) is
# resent at temperature 0, loops again, and the server keeps decoding the
# abandoned copy. litellm treats "no timeout" as 600 s, so a day stands in
# for none.
llm_args() {
  vpy - "$@" <<'PYARGS'
import json, sys
temperature, top_p, effort, api_base, key_env, max_tokens = sys.argv[1:7]
args = {"temperature": float(temperature), "timeout": 86400, "num_retries": 6}
if top_p:
    args["top_p"] = float(top_p)
if effort not in ("", "unset"):
    args["reasoning_effort"] = effort
if api_base:
    args["api_base"] = api_base
if key_env:
    args["api_key_env"] = key_env
if max_tokens not in ("", "unset"):
    args["max_tokens"] = int(max_tokens)
print(json.dumps(args))
PYARGS
}
agent_args="$(llm_args "$temperature" "$top_p" "$reasoning_effort" \
  "$url/v1" "" "$max_tokens")"

if [[ -z "$user_llm" ]]; then
  user_llm="openai/$model"
  user_reasoning_effort="${user_reasoning_effort:-$reasoning_effort}"
  user_args="$(llm_args 0.0 "" "$user_reasoning_effort" "$url/v1" "" "")"
  user_desc="$user_llm (self-simulated)"
elif [[ "$user_llm" == openai/* ]]; then
  user_reasoning_effort="${user_reasoning_effort:-medium}"
  user_args="$(llm_args 0.0 "" "$user_reasoning_effort" "$user_api_base/v1" \
    EXACTO_USER_API_KEY "$user_max_tokens")"
  user_desc="$user_llm @ $user_api_base/v1"
else
  user_reasoning_effort="${user_reasoning_effort:-medium}"
  user_args="$(llm_args 0.0 "" "$user_reasoning_effort" "" "" "$user_max_tokens")"
  user_desc="$user_llm"
fi

# tau2 grades at temperature 0; the default reuses the customer as-is.
case "$grader_llm" in
  user) grader_model="$user_llm"; grader_args="$user_args" ;;
  openai/*)
    grader_model="$grader_llm"
    grader_args="$(llm_args 0.0 "" "" "$grader_api_base/v1" EXACTO_GRADER_API_KEY "")"
    ;;
  *) grader_model="$grader_llm"; grader_args="$(llm_args 0.0 "" "" "" "" "")" ;;
esac
grader_env="$(vpy -c 'import json, sys; print(json.dumps({"llm": sys.argv[1], "args": json.loads(sys.argv[2])}))' \
  "$grader_model" "$grader_args")"

# tau2 records neither the grader nor the passback setting, so the exported
# results carry them and --resume refuses a mismatch.
exacto_meta="$(vpy -c '
import json, sys
print(json.dumps({
    "harness_repo": sys.argv[1],
    "harness_pin": sys.argv[2],
    "reasoning_passback": sys.argv[3],
    "grader_llm": sys.argv[4],
    "grader_llm_args": json.loads(sys.argv[5]),
}))
' "$HARNESS_REPO" "$PIN" "$reasoning_passback" "$grader_model" "$grader_args")"

export_results() {
  vpy - "$RESULTS_JSON" "$out_dir/tau2-results.json" "$exacto_meta" <<'PYEXPORT'
import json, sys
src, dst, meta = sys.argv[1:]
with open(src) as f:
    results = json.load(f)
results["exacto"] = json.loads(meta)
with open(dst, "w") as f:
    json.dump(results, f, indent=2)
PYEXPORT
}

# Keep the checkpoint however the run ends, and say how to continue. A resume
# that tau2 refused saved nothing new, so it leaves the --resume file as it was.
RESUME_MARKER="$RUN_DIR.resumed"
rm -f "$RESUME_MARKER"
keep_partial_results() {
  local status=$?
  if [[ -f "$RESUME_MARKER" && ! "$RESULTS_JSON" -nt "$RESUME_MARKER" ]]; then
    return
  fi
  if [[ -f "$RESULTS_JSON" ]]; then
    export_results || true
    if (( status != 0 )); then
      echo "[tau3] to continue this run, rerun with the same options plus --resume $out_dir/tau2-results.json" >&2
    fi
  fi
}
trap keep_partial_results EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# tau2 itself drops the infrastructure errors from a resumed file and reruns
# them with the simulations that never ran.
if [[ -n "$resume" ]]; then
  mkdir -p "$RUN_DIR"
  vpy - "$resume" "$RESULTS_JSON" "$exacto_meta" <<'PYRESUME'
import json, sys

src, dst, meta = sys.argv[1:]
want = json.loads(meta)
with open(src) as f:
    results = json.load(f)
saved = results.pop("exacto", None) or {}
for key in ("harness_pin", "reasoning_passback", "grader_llm", "grader_llm_args"):
    if saved.get(key) != want[key]:
        sys.exit(
            f"ERROR: {src} was run with {key} {saved.get(key)!r}, but this run "
            f"has {want[key]!r}. Resume with the same setting."
        )
with open(dst, "w") as f:
    json.dump(results, f, indent=2)
print(f"[tau3] resuming from {src}: {len(results.get('simulations') or [])} saved simulations")
PYRESUME
  touch "$RESUME_MARKER"
fi

args=(
  run
  --domain banking_knowledge
  --retrieval-config "$retrieval_config"
  --agent-llm "openai/$model"
  --agent-llm-args "$agent_args"
  --user-llm "$user_llm"
  --user-llm-args "$user_args"
  --num-trials "$num_trials"
  --max-steps "$max_steps"
  --max-concurrency "$max_concurrency"
  --seed "$seed"
  --save-to "$RUN_NAME"
)
(( ${#task_id_list[@]} )) && args+=(--task-ids "${task_id_list[@]}")
[[ -n "$num_tasks" ]] && args+=(--num-tasks "$num_tasks")

echo "[tau3] running tau3 banking_knowledge: trials=$num_trials tasks=${task_ids:-${num_tasks:-97(all)}} retrieval=$retrieval_config temperature=$temperature reasoning_effort=$reasoning_effort reasoning_passback=$reasoning_passback user=$user_desc user_reasoning_effort=$user_reasoning_effort grader=$grader_model"
(
  cd "$CHECKOUT"
  # Pin the data directory: tau2 otherwise derives it from the installed
  # module's __file__, which need not be this checkout.
  env -u PYTHONPATH -u PYTHONHOME \
    TAU2_DATA_DIR="$CHECKOUT/data" \
    OPENAI_API_KEY="${api_key:-dummy}" \
    EXACTO_USER_API_KEY="${user_api_key:-${api_key:-dummy}}" \
    EXACTO_GRADER_API_KEY="$grader_api_key" \
    EXACTO_TAU3_GRADER="$grader_env" \
    "$VENV/bin/tau2" "${args[@]}" < <(
      # tau2 asks before it resumes an existing file and again if the config
      # changed. Answer yes to the first and no to the second, so a resume
      # never mixes two configs in one score.
      if [[ -n "$resume" ]]; then printf 'y\nn\n'; fi
    )
)

if [[ ! -f "$RESULTS_JSON" ]]; then
  echo "ERROR: tau2 produced no results at $RESULTS_JSON" >&2
  exit 1
fi
export_results
echo "[tau3] harness results: $out_dir/tau2-results.json"

REPORT_ARGS=(--results "$out_dir/tau2-results.json" --out-dir "$out_dir")
[[ -n "$serve_config" ]] && REPORT_ARGS+=(--serve-config "$serve_config")
vpy "$REPORT" "${REPORT_ARGS[@]}"
echo "[tau3] results: $out_dir/score.json"
