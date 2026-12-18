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
"""Reads model profile files and finds the baseline of each test.

A model profile is one YAML file. It holds the profile's name, the
parameters that tests read as inputs, and one baseline row per test:

.. code-block:: yaml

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
      structured_output/json_schema_subset:
        expect: "[0.95, 1]"
      vision/image_input_accepted:
        expect: false
        reason: Text-only deployment. The server rejects image parts.

This module does not import pytest, so code that runs no test can read a
profile with the same rules.
"""

from __future__ import annotations

import re
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, get_type_hints

import yaml
from test_common.endpoint_behavior.gate import (
    PENDING,
    Baseline,
    BaselineError,
    Pending,
    parse_deadline,
    parse_expect,
)

SUFFIX = ".yaml"

# A test id is ``group/name`` or ``group/name[parameter]``. The plugin checks
# each part with these patterns when it builds an id, and a profile file is
# checked with the pattern that is made from them.
NAME_PATTERN = re.compile(r"[a-z0-9_]+")
PARAMETER_ID_PATTERN = re.compile(r"[a-z0-9_-]+")
_TEST_ID = re.compile(
    rf"{NAME_PATTERN.pattern}/{NAME_PATTERN.pattern}"
    rf"(?:\[{PARAMETER_ID_PATTERN.pattern}\])?"
)
_PROFILE_NAME = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_MERGE_TAG = "tag:yaml.org,2002:merge"
_FILE_KEYS = ("profile", "description", "parameters", "baselines")
_ROW_KEYS = ("expect", "reason", "deadline")


@dataclass(frozen=True)
class Parameters:
    """The inputs that a model profile gives to the tests.

    A parameter is never a capability and never decides whether a test
    runs. ``model`` is the model name that every request carries.
    """

    model: str
    max_context_length: int
    max_output_tokens: int


@dataclass(frozen=True)
class Row:
    """The baseline row of one test, as the profile file has it.

    ``expect`` is the baseline in the form of the test's result type, or
    the word ``pending``. Only a pending row has a deadline.
    """

    expect: object
    reason: str | None = None
    deadline: date | None = None

    @property
    def pending(self) -> bool:
        """Whether the row has no value yet."""
        return isinstance(self.expect, str) and self.expect == PENDING


@dataclass(frozen=True)
class Profile:
    """One model profile."""

    name: str
    description: str
    parameters: Parameters
    rows: Mapping[str, Row]


class ProfileError(ValueError):
    """A profile file is missing or does not follow the rules."""


class _UniqueKeyLoader(yaml.SafeLoader):
    # YAML keeps the last of two equal keys, which would drop a baseline row
    # without a message.
    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> dict[Hashable, Any]:
        seen: set[Hashable] = set()
        for key_node, _ in node.value:
            # A merge key has no value of its own. The keys that it brings
            # in are defaults, so a key that is also written is not a
            # duplicate.
            if key_node.tag == _MERGE_TAG:
                continue
            key = self.construct_object(key_node, deep=True)
            if isinstance(key, Hashable):
                if key in seen:
                    raise yaml.constructor.ConstructorError(
                        None,
                        None,
                        f"the key {key!r} is written twice",
                        key_node.start_mark,
                    )
                seen.add(key)
        return super().construct_mapping(node, deep)


def parameter_types() -> dict[str, type]:
    """Returns the type of each parameter by name."""
    return get_type_hints(Parameters)


def parameter_problem(name: str, value: object) -> str | None:
    """Checks the value of one parameter.

    Args:
        name: The name of a parameter that the framework defines.
        value: The value as written.

    Returns:
        What is wrong with the value, or ``None`` when it is valid.
    """
    kind = parameter_types()[name]
    if kind is str:
        if not isinstance(value, str) or not value.strip():
            return f"the parameter {name} is {value!r} and not a name"
        return None
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return (
                f"the parameter {name} is {value!r} and not a whole number"
                " above zero"
            )
        return None
    raise TypeError(
        f"The parameter {name} is a {kind.__name__}, and parameter_problem"
        " has a check only for str and int."
    )


def parameter_problems(written: Mapping[str, object]) -> list[str]:
    """Checks a set of parameters against the ones the framework defines.

    Args:
        written: The parameters as written, by name.

    Returns:
        What is wrong, one entry per problem. An empty list means that
        ``make_parameters`` accepts the set.
    """
    types = parameter_types()
    problems = [
        f"the parameter {name!r} is not known"
        for name in written
        if name not in types
    ]
    for name in types:
        if name not in written:
            problems.append(f"the parameter {name} is missing")
        elif problem := parameter_problem(name, written[name]):
            problems.append(problem)
    return problems


def make_parameters(written: Mapping[str, object]) -> Parameters:
    """Builds the parameters from a set that ``parameter_problems`` accepts.

    Args:
        written: The parameters as written, by name.

    Returns:
        The parameters.
    """
    assert not parameter_problems(written)
    values: dict[str, Any] = dict(written)
    return Parameters(**values)


def _read_row(test_id: str, written: object, problems: list[str]) -> Row | None:
    found: list[str] = []
    if not isinstance(written, Mapping):
        problems.append(
            f"{test_id}: the row is {written!r} and not a mapping with `expect`"
        )
        return None
    found.extend(
        f"the key {key!r} is not one of {', '.join(_ROW_KEYS)}"
        for key in written
        if key not in _ROW_KEYS
    )
    expect = written.get("expect")
    if expect is None:
        found.append("the row has no `expect`")
    elif isinstance(expect, list):
        # YAML reads an unquoted [0.95, 1] as a list.
        found.append(
            f"`expect` is the list {expect!r}. Write an interval in quotes,"
            ' such as "[0.95, 1]", and a category as {one_of: [...]}'
        )
    elif isinstance(expect, Mapping) and isinstance(expect.get("one_of"), list):
        # YAML reads an unquoted yes, no, on, off or 1 as another type.
        not_text = [
            label for label in expect["one_of"] if not isinstance(label, str)
        ]
        if not_text:
            found.append(
                "`expect` has labels that are not text:"
                f" {', '.join(map(repr, not_text))}. YAML reads a word such as"
                " yes, no, on, off or null, and a number, as another type."
                ' Write such a label in quotes, such as "yes"'
            )
    reason = written.get("reason")
    if reason is not None and (
        not isinstance(reason, str) or not reason.strip()
    ):
        found.append(f"the reason {reason!r} is not a sentence")
        reason = None
    row = Row(expect=expect, reason=reason.strip() if reason else None)
    if "deadline" in written:
        if not row.pending:
            found.append(
                "the row has a deadline, and only a pending row has one"
            )
        else:
            try:
                row = Row(
                    expect, row.reason, parse_deadline(written["deadline"])
                )
            except BaselineError as error:
                found.append(f"the deadline {error}")
    problems.extend(f"{test_id}: {problem}" for problem in found)
    return None if found else row


def load_profile(path: Path) -> Profile:
    """Reads one profile file and checks everything that needs no test.

    The checks that need a test, such as whether a value has the form of
    the test's result type, are in ``baseline_of``.

    Args:
        path: The profile file. Its name without the suffix must be the
            name of the profile.

    Returns:
        The profile.

    Raises:
        ProfileError: If the file cannot be read or breaks a rule. The
            message lists every problem.
    """
    try:
        with path.open(encoding="utf-8") as file:
            written = yaml.load(file, Loader=_UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as error:
        raise ProfileError(
            f"The profile file {path} cannot be read: {error}"
        ) from error

    problems: list[str] = []
    if not isinstance(written, Mapping):
        raise ProfileError(
            f"The profile file {path} is not a mapping with the keys"
            f" {', '.join(_FILE_KEYS)}."
        )
    problems.extend(
        f"the key {key!r} is not one of {', '.join(_FILE_KEYS)}"
        for key in written
        if key not in _FILE_KEYS
    )

    name = written.get("profile")
    if not isinstance(name, str) or not _PROFILE_NAME.fullmatch(name):
        problems.append(
            f"the profile name {name!r} is not lower case letters and digits"
            " with single hyphens, dots or underscores between them"
        )
    elif name != path.name.removesuffix(SUFFIX):
        problems.append(
            f"the profile name {name} is not the file name without {SUFFIX}"
        )
    description = written.get("description")
    if not isinstance(description, str) or not description.strip():
        problems.append("the profile has no description")

    parameters = written.get("parameters")
    if not isinstance(parameters, Mapping):
        problems.append("`parameters` is not a mapping")
    else:
        problems.extend(parameter_problems(parameters))

    rows: dict[str, Row] = {}
    baselines = written.get("baselines")
    if not isinstance(baselines, Mapping):
        problems.append(
            "`baselines` is not a mapping. Write `baselines: {}` for a"
            " profile without rows"
        )
    else:
        for test_id, row_written in baselines.items():
            if not isinstance(test_id, str) or not _TEST_ID.fullmatch(test_id):
                problems.append(
                    f"{test_id!r} is not a test id such as"
                    " tool_calling/required_produces_call"
                )
                continue
            row = _read_row(test_id, row_written, problems)
            if row is not None:
                rows[test_id] = row

    if problems:
        raise ProfileError(
            f"The profile file {path} breaks these rules:\n  "
            + "\n  ".join(problems)
        )
    assert isinstance(name, str)
    assert isinstance(description, str)
    assert isinstance(parameters, Mapping)
    return Profile(
        name=name,
        description=description.strip(),
        parameters=make_parameters(parameters),
        rows=rows,
    )


def profile_files(directories: Sequence[Path]) -> list[Path]:
    """Lists every profile file in the directories that hold profiles.

    Args:
        directories: The directories to look in.

    Returns:
        The paths, in the order of the profile names.
    """
    return sorted(
        (
            path
            for directory in directories
            if directory.is_dir()
            for path in directory.glob(f"*{SUFFIX}")
        ),
        key=lambda path: (path.name, path),
    )


def find_profile(name: str, directories: Sequence[Path]) -> Path:
    """Finds the file of a profile in the directories that hold profiles.

    Args:
        name: The profile name.
        directories: The directories to look in.

    Returns:
        The path of the one file with that name.

    Raises:
        ProfileError: If no directory or more than one directory has the
            file.
    """
    found = [
        directory / f"{name}{SUFFIX}"
        for directory in directories
        if (directory / f"{name}{SUFFIX}").is_file()
    ]
    if len(found) == 1:
        return found[0]
    if found:
        raise ProfileError(
            f"The profile {name} has more than one file: "
            + ", ".join(str(path) for path in found)
        )
    known = sorted(
        path.name.removesuffix(SUFFIX) for path in profile_files(directories)
    )
    raise ProfileError(
        f"No profile has the name {name}. "
        + (
            "The known profiles are: " + ", ".join(known) + "."
            if known
            else "The profile directories hold no profile: "
            + ", ".join(str(directory) for directory in directories)
            + "."
        )
    )


def baseline_of(
    profile: Profile | None,
    test_id: str,
    default: Baseline,
    pending: Pending | None,
) -> Baseline | Pending:
    """Finds the baseline that judges one test in a run.

    The most specific setting wins. A row with a value gates, also when
    the test is marked pending. A pending row does not gate. Without a row,
    a test that is marked pending does not gate. Without a profile, every
    other test is judged against its default.

    A row gates with its own value also when it differs from the default
    and gives no reason, so a change of a default breaks no profile.
    ``lacks_reason`` finds such a row.

    Args:
        profile: The profile of the run, or ``None`` for a run without one.
        test_id: The id of the test.
        default: The default baseline from the test's marker.
        pending: The pending baseline from the test's marker, or ``None``
            for a test that is not marked pending.

    Returns:
        The baseline of the test.

    Raises:
        BaselineError: If the profile has no row for a test that is not
            marked pending, or if the value of the row does not have the
            form of the test's result type.
    """
    row = profile.rows.get(test_id) if profile is not None else None
    if profile is None or row is None:
        if pending is not None:
            return pending
        if profile is None:
            return default
        raise BaselineError(
            f"the profile {profile.name} has no row for this test, and the"
            " test is not marked pending"
        )
    if row.pending:
        return Pending(row.deadline)
    kind = default.result_type.value
    try:
        return parse_expect(default.result_type, row.expect)
    except BaselineError as error:
        raise BaselineError(
            f"the row of this test in the profile {profile.name} is not a"
            f" {kind} baseline: {error}"
        ) from None


def lacks_reason(
    profile: Profile | None,
    test_id: str,
    baseline: Baseline | Pending,
    default: Baseline,
) -> bool:
    """Says whether a row differs from the default and gives no reason.

    A reason is asked for and not required, because the rows that kept the
    old value of a default that changed have none.

    Args:
        profile: The profile of the run, or ``None`` for a run without one.
        test_id: The id of the test.
        baseline: What ``baseline_of`` returned for the test.
        default: The default baseline from the test's marker.

    Returns:
        ``True`` when the profile has a row with a value for the test, the
        value is not the default, and the row has no reason.
    """
    row = profile.rows.get(test_id) if profile is not None else None
    return (
        row is not None
        and row.reason is None
        and isinstance(baseline, Baseline)
        and baseline.expect != default.expect
    )
