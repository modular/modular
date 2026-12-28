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
# Builds an eval harness's venv from a committed, hashed lock. Source it.
#
# A harness's packages are part of what its score measures, so every run
# installs exactly the lock, and a cached venv is rebuilt whenever the lock,
# the harness pin or the Python version changes. Compare scores only across
# runs with the same lock: the runner records its hash with each score.

harness_lock_sha256() {
  if command -v sha256sum >/dev/null; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

# ensure_harness_venv UV VENV LOCK PYTHON PIN [EDITABLE_DIR]
#
# Builds VENV with PYTHON from LOCK, then installs EDITABLE_DIR, the harness
# checkout, without its dependencies, since the lock already holds them. A
# venv can't be moved after it's built, so the build happens in place. The
# stamp is written last, so a build that fails partway is redone next run.
ensure_harness_venv() {
  local uv="$1" venv="$2" lock="$3" python="$4" pin="$5" editable="${6:-}"
  local stamp_file="$venv/.harness-stamp"
  local stamp
  stamp="$(harness_lock_sha256 "$lock") $pin $python"
  if [[ -f "$stamp_file" && "$(cat "$stamp_file")" == "$stamp" ]]; then
    return 0
  fi
  mkdir -p "$(dirname "$venv")"
  # flock is missing on macOS; there the build runs unlocked.
  if command -v flock >/dev/null; then
    exec 9>"$venv.lock"
    flock 9
    # Another run may have built it while this one waited.
    if [[ -f "$stamp_file" && "$(cat "$stamp_file")" == "$stamp" ]]; then
      exec 9>&-
      return 0
    fi
  fi
  echo "[harness] building $venv from $(basename "$lock")" >&2
  rm -rf "$venv"
  "$uv" venv -q --python "$python" "$venv"
  "$uv" pip sync -q --python "$venv/bin/python" --require-hashes "$lock"
  if [[ -n "$editable" ]]; then
    "$uv" pip install -q --python "$venv/bin/python" --no-deps -e "$editable"
  fi
  "$uv" pip check -q --python "$venv/bin/python"
  echo "$stamp" >"$stamp_file"
  if command -v flock >/dev/null; then exec 9>&-; fi
}
