# ===----------------------------------------------------------------------=== #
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
# ===----------------------------------------------------------------------=== #

import inspect
import json

from click.testing import CliRunner
from smoke_tests import smoke_test, smoke_test_github_matrix


def _is_valid_matrix_entry(line: str) -> bool:
    """Checks a line like `"org/model__variant": NIGHTLY | VARIANT | _1xB200,`."""
    code = line.split("#")[0].rstrip()
    if not (code.startswith('    "') and code.endswith(",") and '": ' in code):
        return False
    tags = code.split('": ', 1)[1].removesuffix(",").split(" | ")
    leading = [
        t for t in ("NIGHTLY", "VARIANT", "PRIVATE", "MACH") if t in tags
    ]
    return tags[: len(leading)] == leading


def test_variant_tag_iff_dunder_key() -> None:
    bad = [
        m
        for m, tags in smoke_test_github_matrix.MODELS.items()
        if ("__" in m) != ("VARIANT" in tags)
    ]
    assert not bad, (
        f"Keys with '__' must carry the VARIANT tag, and only they may: {bad}"
    )


def test_models_are_sorted() -> None:
    models = list(smoke_test_github_matrix.MODELS)
    expected = sorted(models, key=str.casefold)
    assert models == expected, (
        "MODELS must be sorted by key, ignoring case. First out of place: "
        + next(m for m, e in zip(models, expected, strict=True) if m != e)
    )


def test_matrix_entries_are_one_line_with_tags_in_order() -> None:
    source = inspect.getsource(smoke_test_github_matrix).splitlines()
    bad = []
    start = next(
        i for i, line in enumerate(source) if line.startswith("MODELS:")
    )
    for line in source[start + 1 :]:
        if line == "}":
            break
        if not _is_valid_matrix_entry(line):
            bad.append(line)
    assert not bad, (
        "Matrix entries must be exactly one line, with NIGHTLY, VARIANT, "
        "PRIVATE and MACH, if present, in that order before the HW tags:\n"
        + "\n".join(bad)
    )


def test_variants_have_recipes() -> None:
    missing = [
        k
        for k, tags in smoke_test_github_matrix.MODELS.items()
        if "VARIANT" in tags
        and "PRIVATE" not in tags
        and "MACH" not in tags
        and k not in smoke_test.MODEL_RECIPES
    ]
    assert not missing, (
        f"VARIANT models must have a corresponding entry in "
        f"smoke_test.MODEL_RECIPES: {missing}"
    )


def test_recipes_are_variants_in_matrix() -> None:
    missing = [
        k
        for k in smoke_test.MODEL_RECIPES
        if "__" in k and k not in smoke_test_github_matrix.MODELS
    ]
    assert not missing, (
        f"MODEL_RECIPES keys with '__' must have a VARIANT entry in "
        f"smoke_test_github_matrix.MODELS: {missing}"
    )


def test_nightly_models_list_hw() -> None:
    """NIGHTLY is a schedule tag, not HW: alone it runs the model nowhere."""
    bare = sorted(
        model
        for model, tags in smoke_test_github_matrix.MODELS.items()
        if not tags & set(smoke_test_github_matrix.RUNNERS)
        and "NIGHTLY" in tags
    )
    assert not bare, f"NIGHTLY models must also list the HW they run on: {bare}"


def test_mach_models_run_only_on_mach() -> None:
    """A MACH model is scheduled for mach-ci and for no other framework."""

    def scheduled(framework: str) -> set[str]:
        result = CliRunner().invoke(
            smoke_test_github_matrix.main,
            ["--framework", framework, "--tier", "nightly", "--run-on-8xb200"],
        )
        assert result.exit_code == 0
        return {job["model"] for job in json.loads(result.output)["include"]}

    mach_only = {
        m
        for m, tags in smoke_test_github_matrix.MODELS.items()
        if "MACH" in tags and "NIGHTLY" in tags and "8xB200" in tags
    }
    assert mach_only
    assert mach_only <= scheduled("mach-ci")
    for framework in ("max-ci", "vllm", "sglang"):
        assert not mach_only & scheduled(framework), framework


def test_cpu_models_run_on_the_cpu_runner_alone() -> None:
    """A CPU row runs on the CPU runner for every framework, and no GPU flag
    schedules it."""

    def scheduled(framework: str, *flags: str) -> list[dict[str, str]]:
        result = CliRunner().invoke(
            smoke_test_github_matrix.main,
            ["--framework", framework, "--tier", "nightly", *flags],
        )
        assert result.exit_code == 0
        return json.loads(result.output)["include"]

    cpu_models = {
        m
        for m, tags in smoke_test_github_matrix.MODELS.items()
        if "CPU" in tags and "NIGHTLY" in tags
    }
    assert cpu_models
    for framework in ("max-ci", "mach-ci", "vllm", "sglang"):
        jobs = scheduled(framework, "--run-on-cpu")
        assert {job["model"] for job in jobs} == cpu_models, framework
        assert {job["runs_on"] for job in jobs} == {"modrunner-m7i-xlarge"}
        gpu_jobs = scheduled(framework, "--run-on-b200")
        assert not cpu_models & {job["model"] for job in gpu_jobs}, framework
