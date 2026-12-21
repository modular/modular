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
"""Tests for reading a model profile file and finding a test's baseline."""

from __future__ import annotations

import copy
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest
import yaml
from test_common.endpoint_behavior import profiles
from test_common.endpoint_behavior.gate import (
    Baseline,
    BaselineError,
    Interval,
    Pending,
    ResultType,
    parse_expect,
)
from test_common.endpoint_behavior.profiles import (
    Parameters,
    Profile,
    ProfileError,
    Row,
    baseline_of,
    find_profile,
    lacks_reason,
    load_profile,
    parameter_problem,
    profile_files,
)

NAME = "example-model-8xb200"
EXAMPLE = """\
profile: example-model-8xb200
description: Example model on 8xB200 with the production recipe
parameters:
  model: example-org/example-model
  max_context_length: 131072
  max_output_tokens: 32768
baselines:
  chat/prompt_tokens_fixed_prompt:
    expect: pending
    deadline: 2027-01-15
  context/over_length_request:
    expect: {one_of: [rejected]}
  sampling/temperature_is_accepted[zero]:
    expect: pending
    deadline: "2027-02-01"
    reason: The rollout of the new sampler ends in January.
  structured_output/json_schema_subset:
    expect: "[0.95, 1]"
  vision/image_input_accepted:
    expect: false
    reason: Text-only deployment. The server rejects image parts with a 400.
"""
PARAMETERS = Parameters("example-org/example-model", 131072, 32768)


def write(directory: Path, text: str, name: str = NAME) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.yaml"
    path.write_text(text)
    return path


def test_profile_file_gives_the_name_the_parameters_and_the_rows(
    tmp_path: Path,
) -> None:
    profile = load_profile(write(tmp_path, EXAMPLE))

    assert profile.name == NAME
    assert profile.description == (
        "Example model on 8xB200 with the production recipe"
    )
    assert profile.parameters == PARAMETERS
    assert profile.rows == {
        "chat/prompt_tokens_fixed_prompt": Row(
            "pending", deadline=date(2027, 1, 15)
        ),
        "context/over_length_request": Row({"one_of": ["rejected"]}),
        "sampling/temperature_is_accepted[zero]": Row(
            "pending",
            "The rollout of the new sampler ends in January.",
            date(2027, 2, 1),
        ),
        "structured_output/json_schema_subset": Row("[0.95, 1]"),
        "vision/image_input_accepted": Row(
            False,
            "Text-only deployment. The server rejects image parts with a 400.",
        ),
    }


def test_profile_can_have_no_rows(tmp_path: Path) -> None:
    content = yaml.safe_load(EXAMPLE)
    content["baselines"] = {}

    profile = load_profile(write(tmp_path, yaml.safe_dump(content)))

    assert profile.rows == {}


Content = dict[str, object]
ROW = "vision/image_input_accepted"


def _parent(content: Content, keys: tuple[str, ...]) -> Content:
    """Finds the mapping that holds the last of the keys."""
    target = content
    for key in keys[:-1]:
        inner = target[key]
        assert isinstance(inner, dict)
        target = inner
    return target


def _set(*keys: str, to: object) -> Callable[[Content], None]:
    def change(content: Content) -> None:
        _parent(content, keys)[keys[-1]] = to

    return change


def _drop(*keys: str) -> Callable[[Content], None]:
    def change(content: Content) -> None:
        del _parent(content, keys)[keys[-1]]

    return change


BROKEN_RULES: dict[str, Callable[[Content], None]] = {
    "the key 'owner' is not one of profile, description, parameters,"
    " baselines": _set("owner", to="someone"),
    "the profile name other-model is not the file name without .yaml": _set(
        "profile", to="other-model"
    ),
    "the profile name 'Example Model' is not lower case letters": _set(
        "profile", to="Example Model"
    ),
    "the profile has no description": _set("description", to=" "),
    "`parameters` is not a mapping": _set("parameters", to=["model"]),
    "the parameter 'supports_tools' is not known": _set(
        "parameters", "supports_tools", to=True
    ),
    "the parameter max_output_tokens is missing": _drop(
        "parameters", "max_output_tokens"
    ),
    "the parameter max_context_length is '131072' and not a whole number": _set(
        "parameters", "max_context_length", to="131072"
    ),
    "the parameter max_context_length is 0 and not a whole number": _set(
        "parameters", "max_context_length", to=0
    ),
    "the parameter max_output_tokens is True and not a whole number": _set(
        "parameters", "max_output_tokens", to=True
    ),
    "the parameter model is '' and not a name": _set(
        "parameters", "model", to=""
    ),
    "`baselines` is not a mapping. Write `baselines: {}`": _drop("baselines"),
    "'Vision/image input' is not a test id such as": _set(
        "baselines", "Vision/image input", to={"expect": True}
    ),
    "'vision' is not a test id such as": _set(
        "baselines", "vision", to={"expect": True}
    ),
    f"{ROW}: the row is False and not a mapping with `expect`": _set(
        "baselines", ROW, to=False
    ),
    f"{ROW}: the key 'note' is not one of expect, reason, deadline": _set(
        "baselines", ROW, "note", to="a note"
    ),
    f"{ROW}: the row has no `expect`": _drop("baselines", ROW, "expect"),
    f"{ROW}: `expect` is the list [0.95, 1]. Write an interval in quotes": _set(
        "baselines", ROW, "expect", to=[0.95, 1]
    ),
    "context/over_length_request: `expect` has labels that are not text:"
    " True, 1": _set(
        "baselines",
        "context/over_length_request",
        "expect",
        to={"one_of": ["rejected", True, 1]},
    ),
    f"{ROW}: the reason '' is not a sentence": _set(
        "baselines", ROW, "reason", to=""
    ),
    f"{ROW}: the row has a deadline, and only a pending row has one": _set(
        "baselines", ROW, "deadline", to=date(2027, 1, 15)
    ),
    "chat/prompt_tokens_fixed_prompt: the deadline 'soon' is not a date": _set(
        "baselines", "chat/prompt_tokens_fixed_prompt", "deadline", to="soon"
    ),
}


@pytest.mark.parametrize("message", BROKEN_RULES)
def test_file_that_breaks_a_rule_is_rejected(
    tmp_path: Path, message: str
) -> None:
    content = copy.deepcopy(yaml.safe_load(EXAMPLE))
    BROKEN_RULES[message](content)
    path = write(tmp_path, yaml.safe_dump(content))

    with pytest.raises(ProfileError) as raised:
        load_profile(path)

    assert f"The profile file {path} breaks these rules" in str(raised.value)
    assert message in str(raised.value)


def test_every_broken_rule_is_in_one_message(tmp_path: Path) -> None:
    content = copy.deepcopy(yaml.safe_load(EXAMPLE))
    for change in (
        _set("description", to=""),
        _drop("parameters", "model"),
        _set("baselines", ROW, "expect", to=[0, 1]),
    ):
        change(content)

    with pytest.raises(ProfileError) as raised:
        load_profile(write(tmp_path, yaml.safe_dump(content)))

    message = str(raised.value)
    assert "the profile has no description" in message
    assert "the parameter model is missing" in message
    assert f"{ROW}: `expect` is the list [0, 1]" in message


def test_unquoted_interval_is_rejected_with_the_fix(tmp_path: Path) -> None:
    text = EXAMPLE.replace('"[0.95, 1]"', "[0.95, 1]")

    with pytest.raises(ProfileError, match="Write an interval in quotes"):
        load_profile(write(tmp_path, text))


def test_unquoted_label_that_yaml_reads_as_a_verdict_is_rejected_with_the_fix(
    tmp_path: Path,
) -> None:
    text = EXAMPLE.replace("{one_of: [rejected]}", "{one_of: [yes, no]}")

    with pytest.raises(ProfileError) as raised:
        load_profile(write(tmp_path, text))

    assert "labels that are not text: True, False" in str(raised.value)
    assert 'Write such a label in quotes, such as "yes"' in str(raised.value)


def test_quoted_label_is_text(tmp_path: Path) -> None:
    text = EXAMPLE.replace("{one_of: [rejected]}", '{one_of: ["yes", "no"]}')

    profile = load_profile(write(tmp_path, text))

    assert profile.rows["context/over_length_request"] == Row(
        {"one_of": ["yes", "no"]}
    )


def test_row_can_take_its_keys_from_another_row(tmp_path: Path) -> None:
    text = (
        EXAMPLE.replace("expect: false\n", "&text_only\n    expect: false\n")
        + """\
  vision/video_input_accepted: *text_only
  vision/audio_input_accepted:
    <<: *text_only
    reason: The server has no audio decoder.
"""
    )

    rows = load_profile(write(tmp_path, text)).rows

    assert rows["vision/video_input_accepted"] == rows[ROW]
    assert rows["vision/audio_input_accepted"] == Row(
        False, "The server has no audio decoder."
    )


def test_key_that_is_written_twice_beside_a_merge_is_rejected(
    tmp_path: Path,
) -> None:
    text = (
        EXAMPLE.replace("expect: false\n", "&text_only\n    expect: false\n")
        + """\
  vision/audio_input_accepted:
    <<: *text_only
    reason: The server has no audio decoder.
    reason: The server has no audio decoder at all.
"""
    )

    with pytest.raises(ProfileError, match="the key 'reason' is written twice"):
        load_profile(write(tmp_path, text))


def test_parameter_of_a_type_without_a_check_is_a_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Without this, a new float parameter would be checked as a whole number.
    monkeypatch.setattr(profiles, "parameter_types", lambda: {"ratio": float})

    with pytest.raises(TypeError, match="only for str and int"):
        parameter_problem("ratio", 0.5)


def test_row_that_is_written_twice_is_rejected(tmp_path: Path) -> None:
    # YAML alone would keep the second row and drop the first.
    text = EXAMPLE + f"  {ROW}:\n    expect: true\n"

    with pytest.raises(ProfileError) as raised:
        load_profile(write(tmp_path, text))

    assert "cannot be read" in str(raised.value)
    assert f"the key '{ROW}' is written twice" in str(raised.value)


@pytest.mark.parametrize(
    "text",
    ["", "- a list\n", "profile: [unclosed\n"],
    ids=["empty", "list", "bad"],
)
def test_file_that_is_not_a_mapping_is_rejected(
    tmp_path: Path, text: str
) -> None:
    with pytest.raises(ProfileError, match=r"is not a mapping|cannot be read"):
        load_profile(write(tmp_path, text))


def test_file_that_does_not_exist_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match="cannot be read"):
        load_profile(tmp_path / "missing.yaml")


def test_profile_is_found_by_name_in_any_directory(tmp_path: Path) -> None:
    public, internal = tmp_path / "profiles", tmp_path / "internal"
    public.mkdir()
    path = write(internal, EXAMPLE)

    assert find_profile(NAME, [public, internal]) == path


def test_unknown_profile_name_lists_the_known_ones(tmp_path: Path) -> None:
    write(tmp_path / "profiles", EXAMPLE)
    write(tmp_path / "internal", EXAMPLE, name="another-model")
    directories = [tmp_path / "profiles", tmp_path / "internal"]

    with pytest.raises(ProfileError) as raised:
        find_profile("example-model", directories)

    assert str(raised.value) == (
        "No profile has the name example-model. The known profiles are:"
        f" another-model, {NAME}."
    )


def test_directories_without_a_profile_are_named(tmp_path: Path) -> None:
    with pytest.raises(ProfileError, match=r"hold no profile: .*missing"):
        find_profile(NAME, [tmp_path / "missing"])


def test_every_profile_file_of_the_directories_is_listed(
    tmp_path: Path,
) -> None:
    first = write(tmp_path / "profiles", EXAMPLE)
    second = write(tmp_path / "internal", EXAMPLE, name="another-model")
    (tmp_path / "profiles" / "notes.txt").write_text("not a profile")

    paths = profile_files(
        [tmp_path / "profiles", tmp_path / "internal", tmp_path / "missing"]
    )

    assert paths == [second, first]


def test_profile_with_two_files_is_rejected(tmp_path: Path) -> None:
    write(tmp_path / "profiles", EXAMPLE)
    write(tmp_path / "internal", EXAMPLE)

    with pytest.raises(ProfileError, match="has more than one file"):
        find_profile(NAME, [tmp_path / "profiles", tmp_path / "internal"])


TEST_ID = "tool_calling/required_produces_call"
DEFAULT = parse_expect(ResultType.VERDICT, True)
MARKED = Pending(date(2027, 1, 15))


def profile_with(row: Row | None) -> Profile:
    rows = {} if row is None else {TEST_ID: row}
    return Profile(NAME, "An example", PARAMETERS, rows)


def test_run_without_a_profile_is_judged_against_the_default() -> None:
    assert baseline_of(None, TEST_ID, DEFAULT, None) is DEFAULT
    assert baseline_of(None, TEST_ID, DEFAULT, MARKED) is MARKED


@pytest.mark.parametrize(
    ("row", "marked", "baseline"),
    [
        # A row with a value gates, also when the test is marked pending.
        (Row(True), None, DEFAULT),
        (Row(True), MARKED, DEFAULT),
        (
            Row(False, "Tools are off in this deployment."),
            MARKED,
            Baseline(ResultType.VERDICT, False, False),
        ),
        (
            Row("any", "The deployment is changing."),
            None,
            Baseline(ResultType.VERDICT, None, "any"),
        ),
        # A row without a reason judges with its own value all the same.
        (Row(False), None, Baseline(ResultType.VERDICT, False, False)),
        # A pending row does not gate, and only its own deadline counts.
        (Row("pending"), None, Pending(None)),
        (Row("pending"), MARKED, Pending(None)),
        (
            Row("pending", deadline=date(2027, 3, 1)),
            MARKED,
            Pending(date(2027, 3, 1)),
        ),
        # Without a row, the marker decides.
        (None, MARKED, MARKED),
    ],
)
def test_most_specific_setting_gives_the_baseline(
    row: Row | None, marked: Pending | None, baseline: Baseline | Pending
) -> None:
    assert baseline_of(profile_with(row), TEST_ID, DEFAULT, marked) == baseline


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            None,
            f"the profile {NAME} has no row for this test, and the test is"
            " not marked pending",
        ),
        (
            Row("[0.95, 1]"),
            f"the row of this test in the profile {NAME} is not a verdict"
            " baseline: '[0.95, 1]' is not True or False",
        ),
    ],
)
def test_test_without_a_valid_row_has_no_baseline(
    row: Row | None, message: str
) -> None:
    with pytest.raises(BaselineError) as raised:
        baseline_of(profile_with(row), TEST_ID, DEFAULT, None)

    assert message in str(raised.value)


@pytest.mark.parametrize(
    ("row", "lacks"),
    [
        (Row(False), True),
        (Row("any"), True),
        (Row(False, "Tools are off in this deployment."), False),
        (Row(True), False),
        (Row("pending"), False),
        (None, False),
    ],
)
def test_row_that_differs_from_the_default_lacks_a_reason_without_one(
    row: Row | None, lacks: bool
) -> None:
    profile = profile_with(row)
    baseline = baseline_of(profile, TEST_ID, DEFAULT, MARKED)

    assert lacks_reason(profile, TEST_ID, baseline, DEFAULT) is lacks


def test_run_without_a_profile_lacks_no_reason() -> None:
    assert not lacks_reason(None, TEST_ID, DEFAULT, DEFAULT)


def test_interval_that_is_written_another_way_needs_no_reason() -> None:
    default = parse_expect(ResultType.NUMBER, "[0.95, 1]")
    profile = Profile(
        NAME, "An example", PARAMETERS, {TEST_ID: Row("[0.95,1.0]")}
    )

    baseline = baseline_of(profile, TEST_ID, default, None)

    assert isinstance(baseline, Baseline)
    assert baseline.expect == Interval(0.95, 1, True, True)
    assert not lacks_reason(profile, TEST_ID, baseline, default)
