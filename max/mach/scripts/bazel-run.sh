#!/usr/bin/env bash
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
#
# Helper to build/run/clean the mach engine through Bazel, mirroring the
# pattern dkv uses (`//dkv:build` -> scripts/bazel-run.sh).
#
# The engine is compiled by cargo, not rules_rust. Bazel's role is to
# build the native dependencies (`NATIVE_LIBS` in max/mach/native_libs.bzl) as
# `data` deps before this script runs; the engine's build.rs then
# auto-detects them under bazel-bin/. We invoke cargo against the real
# checkout, not the runfiles copy. Mach's crates are members of the repo's
# Cargo workspace, so cargo builds them from the repo root into its target/.

set -euo pipefail

# Resolve the real max/mach/ directory. Under `bazel run`,
# BUILD_WORKSPACE_DIRECTORY points at the repo root the command was invoked
# from; fall back to walking up from this script when run directly.
if [[ -n "${BUILD_WORKSPACE_DIRECTORY:-}" ]]; then
    REPO_ROOT="$BUILD_WORKSPACE_DIRECTORY"
    PROJECT_ROOT="$REPO_ROOT/${MACH_PACKAGE:?the Bazel target must set MACH_PACKAGE}"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    REPO_ROOT="$PROJECT_ROOT"
    while [[ ! -f "$REPO_ROOT/MODULE.bazel" ]]; do
        [[ "$REPO_ROOT" != / ]] || { echo "no MODULE.bazel above $PROJECT_ROOT" >&2; exit 1; }
        REPO_ROOT="$(dirname "$REPO_ROOT")"
    done
fi

# The root rust-toolchain.toml is the one source of the Rust version, as for
# every other cargo build in the repo (CI, Docker, IDEs). Bootstrap rustup if
# it's missing, the way //dkv:build does; --no-modify-path leaves shell
# startup files alone.
RUSTUP="$(command -v rustup || echo "${CARGO_HOME:-$HOME/.cargo}/bin/rustup")"
if [[ ! -x "$RUSTUP" ]]; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
        sh -s -- -y --no-modify-path --default-toolchain none --profile minimal
fi
(cd "$PROJECT_ROOT" && "$RUSTUP" toolchain install)
CARGO="$(cd "$PROJECT_ROOT" && "$RUSTUP" which cargo)"
# cargo finds rustc on PATH, which may have no rustup proxies on it.
PATH="$(dirname "$CARGO"):$PATH"

# Every Mach crate, as `-p` flags: `--workspace` would build every Rust crate in
# the repo.
MACH_PACKAGES=()
while read -r flag package; do
    MACH_PACKAGES+=("$flag" "$package")
done < <("$PROJECT_ROOT/scripts/cargo-packages.sh")
DKV_WORKSPACE_FEATURES=(--features engine-cli/dkv --features engine-benchmark/dkv)
DKV_PACKAGE_FEATURES=(--features dkv)
# dKV's NIXL transport only builds on Linux, and the open-source tree has no
# dKV: its Bazel targets set MACH_DKV=0 (HAS_DKV in //bazel:internal_deps.bzl).
# An empty --features rather than an empty array, which macOS's bash 3.2
# rejects under `set -u`.
if [[ "$(uname -s)" != Linux || "${MACH_DKV:-1}" != 1 ]]; then
    DKV_WORKSPACE_FEATURES=(--features "")
    DKV_PACKAGE_FEATURES=(--features "")
fi
# Extra engine-cli features on top of the dkv ones, for callers that need an
# engine surface dkv does not provide -- `MACH_ENGINE_CLI_FEATURES=av-mux` is
# what boots a schema-v2 audio-video bundle (it needs FFMPEG_DIR to build and
# the FFmpeg shared libraries on the loader path to run; see
# max/mach/docs/build.md). Forwarded to cargo verbatim, so a comma- or
# space-separated list works. Same empty --features rather than an empty array
# as above, and unset by default so `run` keeps its dkv-only feature set.
EXTRA_PACKAGE_FEATURES=(--features "")
if [[ -n "${MACH_ENGINE_CLI_FEATURES:-}" ]]; then
    EXTRA_PACKAGE_FEATURES=(--features "$MACH_ENGINE_CLI_FEATURES")
fi

# A release build links the release native libs, which only exist under
# --config=release or the equivalent --config=ci-build (this script cannot set
# that itself). Fail early with the command to re-run instead of the cryptic
# runtime crash. $1 names the subcommand, $2 the corrected invocation.
require_release_native_libs() {
    local lib
    for lib in "$REPO_ROOT"/bazel-bin/max/lib/max_license/libmax.{so,dylib}; do
        # Bazel's output directory is <cpu>-<compilation mode>-<config tag>.
        case "$(readlink -f "$lib" 2>/dev/null || true)" in
            */*-opt-release/* | */*-opt-production/* | */*-opt-ci-build/*) return 0 ;;
        esac
    done
    echo "error: '$1' needs release native libs; re-run with --config=release:" >&2
    echo "  $2" >&2
    exit 1
}

usage() {
    cat <<EOF
Usage: $0 <command> [-- <extra cargo args>]

Commands:
    build                 Build every Mach crate (debug)
    clean                 Remove cargo build artifacts
    run [debug|release]   Run the engine CLI (engine-cli); profile defaults to
                          debug. A release serve also needs the native libs
                          built release, so pass --config=release as well.
    bench                 Run the offline benchmark harness (engine-benchmark),
                          always release. Needs --config=release too.

Examples:
    ./bazelw run //max/mach:run -- --help
    ./bazelw run --config=release //max/mach:run -- release --model-id … --model …
    ./bazelw run --config=release //max/mach:benchmark -- --model-id … --model …
    ./bazelw run //max/mach:build
    ./bazelw run //max/mach:clean

Environment:
    MACH_ENGINE_CLI_FEATURES
                          Extra engine-cli features for the 'run' command,
                          forwarded to cargo verbatim (comma- or space-
                          separated), on top of the dkv ones. Setting it to
                          'av-mux' serves schema-v2 audio-video bundles; that
                          needs FFMPEG_DIR to build and the FFmpeg shared
                          libraries at run time. Unset, 'run' builds the same
                          feature set as before.
EOF
    exit 1
}

[[ $# -eq 0 ]] && usage

command="$1"
shift

cd "$PROJECT_ROOT"

case "$command" in
    build)
        exec "$CARGO" build "${MACH_PACKAGES[@]}" "${DKV_WORKSPACE_FEATURES[@]}" "$@"
        ;;
    clean)
        exec "$CARGO" clean "${MACH_PACKAGES[@]}" "$@"
        ;;
    run)
        # Optional profile: `run` / `run debug` (default) or `run release`.
        profile=debug
        if [[ "${1:-}" == release || "${1:-}" == debug ]]; then
            profile=$1
            shift
        fi
        if [[ $profile == release ]]; then
            require_release_native_libs "run release" \
                "./bazelw run --config=release //max/mach:run -- release <flags>"
            exec "$CARGO" run --release -p engine-cli \
                "${DKV_PACKAGE_FEATURES[@]}" "${EXTRA_PACKAGE_FEATURES[@]}" -- "$@"
        fi
        exec "$CARGO" run -p engine-cli \
            "${DKV_PACKAGE_FEATURES[@]}" "${EXTRA_PACKAGE_FEATURES[@]}" -- "$@"
        ;;
    bench)
        # Benchmarks are only meaningful against a release build, so unlike
        # `run` there is no debug profile to pick.
        require_release_native_libs "bench" \
            "./bazelw run --config=release //max/mach:benchmark -- <flags>"
        exec "$CARGO" run --release -p engine-benchmark "${DKV_PACKAGE_FEATURES[@]}" -- "$@"
        ;;
    -h | --help)
        usage
        ;;
    *)
        echo "Error: unknown command '$command'" >&2
        usage
        ;;
esac
