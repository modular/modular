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
"""The pytest plugin that runs endpoint behavior tests.

Load it with ``-p test_common.endpoint_behavior.plugin``. Every test of the
session must then be an endpoint behavior test, and each one produces
exactly one row in the results file, also when it fails or never starts.

The tests share one client, and a client belongs to one event loop. So the
run needs pytest-asyncio 0.26 or newer in auto mode, with these settings:

.. code-block:: text

    -o asyncio_default_fixture_loop_scope=session
    -o asyncio_default_test_loop_scope=session

The API key, if the endpoint needs one, comes from the environment variable
``ENDPOINT_API_KEY``. A flag would put it in the process list and in logs.

``--profile`` names the model profile of the run. The profile gives the
model name, the parameters that tests read and the baseline of each test.
A run without a profile takes ``--model`` and is judged against the
defaults in the markers.

``--seed`` gives the seed of the random inputs. A test takes them from the
``rng`` fixture. A run without the flag picks a seed, and the run record
holds it, so a later run can repeat the inputs.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import inspect
import io
import os
import random
import re
import traceback
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Generator, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pytest

# The pinned pytest has no public name for this class.
from _pytest.terminal import TerminalReporter
from test_common.endpoint_behavior.gate import (
    Baseline,
    BaselineError,
    Conclusion,
    Judgement,
    Outcome,
    Pending,
    ResultType,
    Status,
    Value,
    check_value,
    conclude,
    judge,
    parse_expect,
)
from test_common.endpoint_behavior.markers import (
    GROUP_MARKER,
    TEST_MARKER,
    register_markers,
)
from test_common.endpoint_behavior.profiles import (
    NAME_PATTERN,
    PARAMETER_ID_PATTERN,
    Parameters,
    Profile,
    ProfileError,
    baseline_of,
    baseline_source,
    find_profile,
    lacks_reason,
    load_profile,
    make_parameters,
    parameter_problem,
    parameter_types,
)
from test_common.endpoint_behavior.results import (
    ConclusionRecord,
    ResultRow,
    ResultsWriter,
    RunRecord,
    first_line,
)
from test_common.endpoint_client.client import EndpointClient

API_KEY_ENV = "ENDPOINT_API_KEY"

# pytest uses 0 to 5 for its own exit codes.
EXIT_INCOMPLETE = 10

# A seed is small enough to type again, and it fits a signed 64-bit column
# and a JSON number in every reader.
_SEED_LIMIT = 2**32

_RESULTS_FILE = "endpoint_behavior_results.jsonl"
_LOOP_SETTINGS = (
    "asyncio_default_fixture_loop_scope",
    "asyncio_default_test_loop_scope",
)
_ONE_LOOP = (
    "Endpoint behavior tests share one client, so they need one event loop."
    " Run with pytest-asyncio 0.26 or newer, --asyncio-mode=auto,"
    " -o asyncio_default_fixture_loop_scope=session and"
    " -o asyncio_default_test_loop_scope=session."
)
_NO_SKIP = (
    "pytest.skip and pytest.xfail are not allowed, because they remove the"
    " row of the test"
)
_NAME_RULE = "has characters other than lower case letters, digits and"
_WORD_START = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


@dataclass(frozen=True)
class _Spec:
    """What the markers of one test declare."""

    test_id: str
    group: str
    group_description: str | None
    description: str
    result_type: ResultType
    default: Baseline
    unit: str | None
    location: str
    definition: str

    @property
    def unparametrized_id(self) -> str:
        """The id without the parameter, which names every parameter."""
        return self.test_id.partition("[")[0]


class Report:
    """Records one observation for validation after the test returns."""

    def __init__(self) -> None:
        self.results: list[tuple[Value, object]] = []

    def __call__(self, value: Value, message: object = "") -> None:
        """Records the scalar and an optional diagnostic."""
        self.results.append((value, message))


@dataclass
class _TestState:
    """What is known about one test while it runs."""

    spec: _Spec
    report: Report = field(default_factory=Report)
    # ``None`` until the run has its profile, and for a refused test.
    baseline: Baseline | Pending | None = None
    reason: str | None = None
    # Why the profile gives the test no baseline. Such a test does not run.
    refused: str | None = None
    value: Value | None = None
    baseline_source: str = "default"
    rule_location: str = ""
    judgement: Judgement | None = None
    message: str = ""
    error: str | None = None
    # The reason as it was given, for pytest's output.
    whole_error: str | None = None
    phase: str | None = None
    location: str | None = None
    duration_s: float | None = None
    position: int | None = None
    # Whether pytest's output already shows this test as failed.
    shown: bool = False
    health_checked: bool = False

    def fail(
        self, phase: str, reason: str, location: str | None = None
    ) -> None:
        """Gives the test status ``error``. The first reason stays.

        The row gets the first line of the reason, cut at the limit of a
        row. A reason can hold a text of the endpoint or of an exception.
        """
        if self.error is None:
            self.error = first_line(reason)
            self.whole_error = reason
            self.phase = phase
            self.location = location

    def row(self, status: Status, run_id: str) -> ResultRow:
        baseline = self.baseline
        # Teardown or a health check can invalidate a call that already ran.
        if status is Status.OK:
            assert self.judgement is not None
            judgement = self.judgement
        else:
            judgement = Judgement(Outcome(status.value))
        deadline = baseline.deadline if isinstance(baseline, Pending) else None
        return ResultRow(
            run_id=run_id,
            test_location=self.spec.location,
            definition=self.spec.definition,
            baseline_source=self.baseline_source,
            rule_location=self.rule_location,
            test_id=self.spec.test_id,
            group=self.spec.group,
            description=self.spec.description,
            result_type=self.spec.result_type,
            value=self.value if status is Status.OK else None,
            unit=self.spec.unit,
            message=self.message,
            status=status,
            error=self.error,
            phase=self.phase,
            location=self.location,
            outcome=judgement.outcome,
            direction=judgement.direction,
            baseline=None if baseline is None else baseline.written,
            default=self.spec.default.written,
            reason=self.reason,
            deadline=None if deadline is None else deadline.isoformat(),
            duration_s=self.duration_s,
            position=self.position,
        )


@dataclass(frozen=True)
class _Settings:
    """What the run was told about its endpoint and its profile."""

    url: str
    model: str
    profile: Profile | None
    # ``None`` when the run has no profile and not every parameter flag.
    parameters: Parameters | None
    # The parameters as the run record holds them.
    recorded: dict[str, object]
    # One date for the whole run, so that no result goes overdue partway.
    today: date
    seed: int
    profile_path: Path | None = None


class _Run:
    """The state of one run and its results file."""

    def __init__(
        self, config: pytest.Config, items: Sequence[pytest.Item]
    ) -> None:
        option = config.option
        settings = config.stash[_SETTINGS]
        self.today = settings.today
        self.recovery_wait: float = option.endpoint_recovery_wait
        # Why no further test starts, once the endpoint is known to be down.
        self.stopped: str | None = None
        # A test that failed in setup ends without its health check, and the
        # next test that reaches its setup runs it. After the last test
        # nothing runs it: that test already has status error.
        self.check_owed = False
        self.conclusion: ConclusionRecord | None = None
        self.rows: dict[str, ResultRow] = {}
        self._states = [item.stash[_STATE] for item in items]
        self._started = 0
        # An early filter hides tests even from pytest_collection_modifyitems.
        # Neither a total nor a list of obsolete overrides is reliable then.
        limited = _limited_collection(config)
        collected = config.stash[_COLLECTED]
        self.rows_without_test = (
            sorted(set(settings.profile.rows) - collected)
            if settings.profile and not limited
            else []
        )
        self.rows_without_reason = sorted(
            state.spec.test_id
            for state in self._states
            if state.baseline is not None
            and lacks_reason(
                settings.profile,
                state.spec.test_id,
                state.baseline,
                state.spec.default,
            )
        )
        groups: dict[str, str | None] = {}
        for state in self._states:
            spec = state.spec
            groups[spec.group] = (
                groups.get(spec.group) or spec.group_description
            )
        self.writer = ResultsWriter(
            option.endpoint_results_file or _default_results_file()
        )
        self.header = RunRecord(
            run_id=option.run_id or str(uuid.uuid4()),
            selected_count=len(items),
            total_count=None
            if limited or self.rows_without_test
            else len(collected),
            source=option.run_source,
            suite_revision=option.suite_revision,
            server_revision=option.server_revision,
            dirty=option.dirty,
            ci_url=option.ci_url,
            deployment=option.deployment,
            profile_description=settings.profile.description
            if settings.profile
            else None,
            url=settings.url,
            model=settings.model,
            profile=settings.profile.name if settings.profile else None,
            parameters=settings.recorded,
            seed=settings.seed,
            selection=tuple(option.endpoint_tests),
            arguments=tuple(
                _portable(argument, config) for argument in config.args
            ),
            keyword_filter=option.keyword or None,
            marker_filter=option.markexpr or None,
            partial=limited
            or config.stash.get(_PARTIAL, False)
            or bool(self.rows_without_test),
            groups=groups,
            started_at=_now(),
        )
        self.writer.write(self.header)

    def start(self, state: _TestState) -> None:
        self._started += 1
        state.position = self._started

    def cancel_start(self, state: _TestState) -> None:
        """Takes back the position of a test that a health check stopped."""
        if state.position is not None:
            self._started -= 1
            state.position = None

    def record(self, state: _TestState) -> None:
        """Writes the row of a test that started."""
        self.check_owed = not state.health_checked
        status = Status.OK if state.error is None else Status.ERROR
        self._write(state.row(status, self.header.run_id))

    def finish(self, exitstatus: int) -> None:
        """Writes a row for each test that did not run, and the conclusion."""
        for state in self._states:
            if state.spec.test_id not in self.rows:
                # A test that pytest stopped partway has no result either.
                state.position = None
                self._write(state.row(Status.NOT_RUN, self.header.run_id))
        if exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
            result = conclude(row.outcome for row in self.rows.values())
            self.conclusion = ConclusionRecord(
                run_id=self.header.run_id,
                conclusion=result,
                exit_code={
                    Conclusion.PASS: 0,
                    Conclusion.FAIL: 1,
                    Conclusion.INCOMPLETE: EXIT_INCOMPLETE,
                }[result],
                execution=dict(
                    Counter(row.status.value for row in self.rows.values())
                ),
                counts=dict(
                    Counter(row.outcome.value for row in self.rows.values())
                ),
                finished_at=_now(),
            )
            self.writer.write(self.conclusion)
        self.writer.close()

    def _write(self, row: ResultRow) -> None:
        self.writer.write(row)
        self.rows[row.test_id] = row


_RUN = pytest.StashKey[_Run]()
_SETTINGS = pytest.StashKey[_Settings]()
_STATE = pytest.StashKey[_TestState]()
_PARTIAL = pytest.StashKey[bool]()
# The ids of the tests that pytest collected, before any filter.
_COLLECTED = pytest.StashKey[frozenset[str]]()
# How many tests the plugin's own selection kept. It is set only when every
# collected test passed the checks of the plugin.
_KEPT = pytest.StashKey[int]()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _portable(argument: str, config: pytest.Config) -> str:
    """Writes a pytest argument relative to the root directory.

    An absolute path names a home directory or a sandbox, so the same run
    on two machines would record two different arguments.
    """
    path, separator, node = argument.partition("::")
    try:
        relative = (config.invocation_params.dir / path).relative_to(
            config.rootpath
        )
    except ValueError:
        return argument
    return f"{relative.as_posix()}{separator}{node}"


def _default_results_file() -> Path:
    # Bazel keeps what a test writes to this directory.
    return Path(os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", ".")) / (
        _RESULTS_FILE
    )


def _flag(parameter: str) -> str:
    return "--" + parameter.replace("_", "-")


def pytest_addoption(parser: pytest.Parser) -> None:
    options = parser.getgroup("endpoint-behavior", "endpoint behavior tests")
    options.addoption(
        "--run-id",
        help="Unique id assigned by the caller. Defaults to a new UUID.",
    )
    options.addoption(
        "--run-source", choices=("local", "ci", "pr"), default="local"
    )
    options.addoption("--suite-revision")
    options.addoption("--server-revision")
    options.addoption("--deployment", help="Non-secret deployment recipe.")
    options.addoption("--ci-url")
    options.addoption("--dirty", action="store_true", default=None)
    options.addoption(
        "--clean", action="store_false", dest="dirty", default=None
    )
    options.addoption(
        "--url",
        dest="endpoint_url",
        default=None,
        help="The root URL of the endpoint under test.",
    )
    options.addoption(
        "--model",
        dest="endpoint_model",
        default=None,
        help=(
            "The model name that every request carries, for a run without a"
            " profile."
        ),
    )
    options.addoption(
        "--profile",
        dest="endpoint_profile",
        default=None,
        metavar="NAME",
        help=(
            "The model profile of the run. It gives the model name, the"
            " parameters and the baselines. Without it, each result is"
            " judged against the default in its test's marker."
        ),
    )
    options.addoption(
        "--profiles-dir",
        dest="endpoint_profiles_dirs",
        action="append",
        type=Path,
        default=[],
        metavar="DIR",
        help=(
            "A directory that holds profile files. Repeat the flag for more."
        ),
    )
    for name, kind in parameter_types().items():
        if name == "model":
            continue
        options.addoption(
            _flag(name),
            dest=f"endpoint_{name}",
            type=kind,
            default=None,
            help=(
                f"The parameter {name} that tests read through the profile"
                " fixture, for a run without a profile."
            ),
        )
    options.addoption(
        "--tests",
        dest="endpoint_tests",
        action="append",
        default=[],
        metavar="ID_OR_GROUP",
        help=(
            "Run only this test id or this group. The id of a parametrized"
            " test without its parameter names every parameter. Repeat the"
            " flag for more."
        ),
    )
    options.addoption(
        "--seed",
        dest="endpoint_seed",
        type=int,
        default=None,
        help=(
            "The seed of the random inputs that tests take from the rng"
            f" fixture, from 0 to {_SEED_LIMIT - 1}. Without it, the run"
            " picks one and records it."
        ),
    )
    options.addoption(
        "--suite-input",
        action="append",
        type=Path,
        default=[],
        help="A file used by the suite, included in its definition digest.",
    )
    options.addoption(
        "--results-file",
        dest="endpoint_results_file",
        type=Path,
        default=None,
        help=f"Where to write the results. The default is {_RESULTS_FILE}.",
    )
    options.addoption(
        "--recovery-wait",
        dest="endpoint_recovery_wait",
        type=float,
        default=60.0,
        metavar="SECONDS",
        help=(
            "How long to wait for the endpoint to recover after it fails a"
            " health check. The default is 60."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    register_markers(config)


def pytest_sessionstart(session: pytest.Session) -> None:
    config = session.config
    if config.option.collectonly:
        return
    if not config.pluginmanager.hasplugin("asyncio"):
        raise pytest.UsageError(f"pytest-asyncio is not active. {_ONE_LOOP}")
    for name in _LOOP_SETTINGS:
        try:
            value = config.getini(name)
        except ValueError:
            # A pytest-asyncio older than 0.26 does not know the setting.
            raise pytest.UsageError(
                f"{name} is not a known setting. {_ONE_LOOP}"
            ) from None
        if value != "session":
            raise pytest.UsageError(
                f"{name} is {value!r} and not 'session'. {_ONE_LOOP}"
            )
    # In strict mode pytest skips every test without an asyncio marker. The
    # flag takes precedence over the setting, as in pytest-asyncio.
    mode = config.getoption("asyncio_mode", None) or config.getini(
        "asyncio_mode"
    )
    if mode != "auto":
        raise pytest.UsageError(f"The asyncio mode is not auto. {_ONE_LOOP}")


def _snake_case(name: str) -> str:
    return _WORD_START.sub("_", name).lower()


def _group_of(
    item: pytest.Function, problems: list[str]
) -> tuple[str, str | None]:
    """Reads the name of a test's group, and its description if it has one."""
    owner: object = None
    name: object = None
    description: str | None = None
    for node, mark in item.iter_markers_with_node(GROUP_MARKER):
        written = mark.kwargs.get("description")
        if isinstance(written, str) and written.strip():
            description = written.strip()
        else:
            problems.append("its group has no description")
        owner, name = node, mark.kwargs.get("name")
        break
    if name is None:
        if not isinstance(owner, pytest.Class | pytest.Module):
            owner = item.getparent(pytest.Class) or item.getparent(
                pytest.Module
            )
        if isinstance(owner, pytest.Class):
            name = _snake_case(owner.name.removeprefix("Test"))
        else:
            assert isinstance(owner, pytest.Module)
            name = owner.path.stem.removeprefix("test_")
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        problems.append(f"its group name {name!r} {_NAME_RULE} underscores")
    return str(name), description


def _name_of(item: pytest.Function, problems: list[str]) -> str:
    """Reads the part of a test id that follows the group."""
    name = item.originalname.removeprefix("test_")
    if not NAME_PATTERN.fullmatch(name):
        problems.append(f"its name {name!r} {_NAME_RULE} underscores")
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return name
    # The id is a key in a profile file and a name on the command line.
    if not PARAMETER_ID_PATTERN.fullmatch(callspec.id):
        problems.append(
            f"its parameter id {callspec.id!r} {_NAME_RULE} underscores and"
            " hyphens. Give the parameter an id."
        )
    return f"{name}[{callspec.id}]"


def _limited_collection(config: pytest.Config) -> bool:
    """Detects filters applied before pytest reports deselected items."""
    option = config.option
    discovery = {
        "python_files",
        "python_classes",
        "python_functions",
        "norecursedirs",
        "collect_imported_tests",
    }
    return bool(
        option.ignore
        or option.ignore_glob
        or any("::" in arg for arg in config.args)
        or discovery.intersection(config.inicfg)
        or any(
            setting.partition("=")[0] in discovery
            for setting in option.override_ini or ()
        )
    )


def _definition(config: pytest.Config, items: Sequence[pytest.Item]) -> str:
    """Hashes suite Python files and explicit inputs once per collection.

    Bazel supplies transitive first-party Python sources and declared data
    via ``--suite-input``. Direct pytest callers must list shared inputs
    outside the collection directories themselves.
    """
    files = {Path(path).absolute() for path in config.option.suite_input}
    files.update(item.path for item in items)
    # Direct pytest callers have no Bazel manifest. Include fixtures and
    # helpers even when pytest would never collect them as tests.
    for arg in config.args:
        path = config.invocation_params.dir / arg.partition("::")[0]
        if path.is_dir():
            files.update(path.rglob("*.py"))
        elif path.is_file():
            files.update(path.parent.glob("*.py"))
    digest = hashlib.sha256()
    for name in sorted(
        os.path.relpath(path, config.rootpath) for path in files
    ):
        path = config.rootpath / name
        digest.update(os.fsencode(name))
        digest.update(b"\0")
        content = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                content.update(chunk)
        digest.update(content.digest())
    return digest.hexdigest()


def _read_spec(
    item: pytest.Item, problems: list[str], definition: str
) -> _Spec | None:
    """Reads the markers of one test, and adds what is wrong to ``problems``."""
    found: list[str] = []
    spec = None
    marker = item.get_closest_marker(TEST_MARKER)
    if not isinstance(item, pytest.Function) or marker is None:
        found.append("it has no @behavior marker")
    else:
        doc = inspect.getdoc(item.function) or ""
        description = " ".join(re.split(r"\n\s*\n", doc, maxsplit=1)[0].split())
        result = marker.kwargs.get("result")
        unit = marker.kwargs.get("unit")
        baseline = None
        if not description:
            found.append("it has no description in its docstring")
        if len(list(item.iter_markers(TEST_MARKER))) != 1:
            found.append("declare exactly one behavior")
        if set(marker.kwargs) - {"result", "default", "unit"} or marker.args:
            found.append(
                "unexpected marker arguments, use pending only in a profile"
            )
        if unit is not None and (
            result is not ResultType.NUMBER or not isinstance(unit, str)
        ):
            found.append("a unit must be a string on a number")
        if not isinstance(result, ResultType):
            found.append(f"its result type {result!r} is not a ResultType")
        else:
            try:
                baseline = parse_expect(result, marker.kwargs.get("default"))
            except BaselineError as error:
                found.append(f"its default is not a {result.value}: {error}")
        if not inspect.iscoroutinefunction(inspect.unwrap(item.function)):
            found.append("it is not an async def")
        asyncio_marker = item.get_closest_marker("asyncio")
        if asyncio_marker is not None:
            scope = asyncio_marker.kwargs.get(
                "loop_scope", asyncio_marker.kwargs.get("scope")
            )
            if scope not in (None, "session"):
                found.append(
                    f"its asyncio marker asks for the {scope} loop, and the"
                    " shared client belongs to the session loop"
                )
        group, group_description = _group_of(item, found)
        name = _name_of(item, found)
        if not found:
            assert isinstance(description, str)
            assert isinstance(result, ResultType)
            assert baseline is not None
            spec = _Spec(
                test_id=f"{group}/{name}",
                group=group,
                group_description=group_description,
                description=description.strip(),
                result_type=result,
                default=baseline,
                unit=unit,
                location=f"{_shown_path(item)}:{(item.location[1] or 0) + 1}",
                definition=definition,
            )
    problems.extend(f"{item.nodeid}: {problem}" for problem in found)
    return spec


def _read_settings(
    config: pytest.Config, items: Sequence[pytest.Item]
) -> _Settings:
    """Reads the endpoint and the profile from the flags of the run."""
    option = config.option
    today = datetime.now(timezone.utc).date()
    seed = option.endpoint_seed
    if seed is None:
        seed = random.SystemRandom().randrange(_SEED_LIMIT)
    elif not 0 <= seed < _SEED_LIMIT:
        raise pytest.UsageError(
            f"--seed is {seed} and not from 0 to {_SEED_LIMIT - 1}."
        )
    if option.run_id is not None and not option.run_id.strip():
        raise pytest.UsageError("A run id cannot be empty.")
    if not option.endpoint_url:
        raise pytest.UsageError(
            "--url is required to run endpoint behavior tests."
        )
    if option.run_source != "local" and not option.endpoint_profile:
        raise pytest.UsageError("--profile is required for CI and PR runs.")
    for url in (option.endpoint_url, option.ci_url):
        if url:
            parts = urlsplit(url)
            if parts.username is not None or parts.query or parts.fragment:
                raise pytest.UsageError(
                    "Supply a URL without credentials, query or fragment."
                )
    flags: dict[str, object] = {
        name: getattr(option, f"endpoint_{name}") for name in parameter_types()
    }
    given = {name: value for name, value in flags.items() if value is not None}

    if option.endpoint_profile:
        if given:
            raise pytest.UsageError(
                f"{', '.join(map(_flag, given))} cannot go with --profile,"
                " because the profile gives the parameters."
            )
        if not option.endpoint_profiles_dirs:
            raise pytest.UsageError(
                "--profile needs --profiles-dir, the directory that holds"
                " the profile files."
            )
        try:
            path = find_profile(
                option.endpoint_profile, option.endpoint_profiles_dirs
            )
            profile = load_profile(path)
        except ProfileError as error:
            raise pytest.UsageError(str(error)) from None
        return _Settings(
            url=option.endpoint_url,
            model=profile.parameters.model,
            profile=profile,
            profile_path=path,
            parameters=profile.parameters,
            recorded=dataclasses.asdict(profile.parameters),
            today=today,
            seed=seed,
        )

    model = flags["model"]
    if not model:
        raise pytest.UsageError(
            "--model or --profile is required to run endpoint behavior tests."
        )
    problems = [
        problem
        for name, value in given.items()
        if (problem := parameter_problem(name, value))
    ]
    if problems:
        raise pytest.UsageError("; ".join(problems))
    missing = [_flag(name) for name in flags if name not in given]
    readers = [
        item.nodeid
        for item in items
        if "profile" in getattr(item, "fixturenames", ())
    ]
    if missing and readers:
        raise pytest.UsageError(
            f"{', '.join(missing)} or --profile is required, because these"
            " tests read the profile fixture:\n  " + "\n  ".join(readers)
        )
    assert isinstance(model, str)
    return _Settings(
        url=option.endpoint_url,
        model=model,
        profile=None,
        parameters=None if missing else make_parameters(flags),
        recorded=flags,
        today=today,
        seed=seed,
    )


@pytest.hookimpl(wrapper=True)
def pytest_collectreport(
    report: pytest.CollectReport,
) -> Generator[None, None, None]:
    # A skipped module leaves no items. Convert its report before pytest
    # counts collection failures, including in collect-only sessions.
    if report.skipped:
        report.outcome = "failed"
        report.longrepr = f"Endpoint collection cannot skip {report.nodeid}. {report.longreprtext}"
    yield


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    problems: list[str] = []
    first_with_id: dict[str, str] = {}
    described: dict[str, tuple[str, str]] = {}
    definition = _definition(config, items)
    for item in items:
        spec = _read_spec(item, problems, definition)
        if spec is None:
            continue
        other = first_with_id.get(spec.test_id)
        first_with_id[spec.test_id] = item.nodeid
        if other is not None:
            problems.append(
                f"{item.nodeid}: its id {spec.test_id} is also the id of"
                f" {other}"
            )
        if spec.group_description is not None:
            text, where = described.setdefault(
                spec.group, (spec.group_description, item.nodeid)
            )
            if text != spec.group_description:
                problems.append(
                    f"{item.nodeid}: its group {spec.group} has another"
                    f" description at {where}"
                )
        item.stash[_STATE] = _TestState(spec)
    if problems:
        raise pytest.UsageError(
            "These tests cannot run as endpoint behavior tests:\n  "
            + "\n  ".join(problems)
        )
    config.stash[_COLLECTED] = frozenset(first_with_id)

    selection: list[str] = config.option.endpoint_tests
    if selection:
        specs = [item.stash[_STATE].spec for item in items]
        known = {
            name
            for spec in specs
            for name in (spec.test_id, spec.unparametrized_id, spec.group)
        }
        unknown = [name for name in selection if name not in known]
        if unknown:
            raise pytest.UsageError(
                "--tests names no test id and no group: " + ", ".join(unknown)
            )
        chosen = set(selection)
        kept: list[pytest.Item] = []
        left_out: list[pytest.Item] = []
        for item, spec in zip(items, specs, strict=True):
            selected = not chosen.isdisjoint(
                (spec.test_id, spec.unparametrized_id, spec.group)
            )
            (kept if selected else left_out).append(item)
        if left_out:
            config.hook.pytest_deselected(items=left_out)
            items[:] = kept
    config.stash[_KEPT] = len(items)


def pytest_deselected(items: Sequence[pytest.Item]) -> None:
    if items:
        items[0].config.stash[_PARTIAL] = True


def pytest_collection_finish(session: pytest.Session) -> None:
    config = session.config
    items = session.items
    # pytest calls this hook also after pytest_collection_modifyitems raised.
    if _KEPT not in config.stash or not items or config.option.collectonly:
        return
    # A plugin can drop tests without a report, as the one that splits a
    # target into shards does.
    if len(items) < config.stash[_KEPT]:
        config.stash[_PARTIAL] = True
    # The settings are read here, after -k and -m, because the flags that a
    # run needs depend on the tests that stay in it.
    settings = _read_settings(config, items)
    for item in items:
        state = item.stash[_STATE]
        spec = state.spec
        try:
            state.baseline = baseline_of(
                settings.profile, spec.test_id, spec.default
            )
        except BaselineError as error:
            state.refused = str(error)
        state.baseline_source = baseline_source(settings.profile, spec.test_id)
        state.rule_location = spec.location
        if settings.profile and state.baseline_source == "profile":
            path = settings.profile_path
            assert path is not None
            prefix = (
                "internal/" if path.parent.parent.name == "internal" else ""
            )
            state.rule_location = (
                f"{prefix}{path.parent.name}/{path.name} {spec.test_id}"
            )
            state.reason = settings.profile.rows[spec.test_id].reason
    config.stash[_SETTINGS] = settings
    # A file that pytest could not import leaves tests out, so there is no
    # complete run to record. pytest stops here by itself, unless it was
    # told to go on.
    if session.testsfailed:
        if config.option.continue_on_collection_errors:
            raise pytest.UsageError(
                "A test file failed to import, so there is no complete run"
                " to record. Endpoint behavior tests do not run with"
                " --continue-on-collection-errors."
            )
        return
    config.stash[_RUN] = _Run(config, items)


@dataclass(frozen=True)
class CollectedTest:
    """What a check that runs no test knows about one test."""

    test_id: str
    default: Baseline
    definition: str


class CollectionError(Exception):
    """pytest could not collect the tests. The message is pytest's output."""


class _SpecCatcher:
    def __init__(self) -> None:
        self.specs: list[_Spec] | None = None

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        config = session.config
        stash = config.stash
        option = config.option
        if (
            _limited_collection(config)
            or option.keyword
            or option.markexpr
            or option.deselect
            or option.endpoint_tests
            or stash.get(_PARTIAL, False)
        ):
            raise pytest.UsageError(
                "A suite check requires an unfiltered collection."
            )
        if (
            _KEPT in stash
            and not session.testsfailed
            and len(session.items) == len(stash[_COLLECTED])
        ):
            self.specs = [item.stash[_STATE].spec for item in session.items]


def collect_tests(arguments: Sequence[str]) -> list[CollectedTest]:
    """Collects endpoint behavior tests without running them.

    The collection applies every rule that a run applies to a test, so a
    check of the profile files sees the tests as a run does.

    Args:
        arguments: What pytest gets: the files or directories of the suite,
            and any option that its collection needs.

    Returns:
        The tests, in collection order.

    Raises:
        CollectionError: If pytest reports a problem or finds no test.
    """
    catcher = _SpecCatcher()
    output = io.StringIO()
    with (
        contextlib.redirect_stdout(output),
        contextlib.redirect_stderr(output),
    ):
        code = pytest.main(
            [
                *arguments,
                "-p",
                __name__,
                "-p",
                "no:cacheprovider",
                "--collect-only",
                "-q",
            ],
            plugins=[catcher],
        )
    if code != pytest.ExitCode.OK or not catcher.specs:
        raise CollectionError(output.getvalue().strip() or "No test.")
    return [
        CollectedTest(spec.test_id, spec.default, spec.definition)
        for spec in catcher.specs
    ]


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    run = item.config.stash.get(_RUN, None)
    if run is None:
        return
    if run.stopped is not None:
        pytest.skip(run.stopped)
    run.start(item.stash[_STATE])


def _take_value(state: _TestState) -> None:
    reported = state.report.results
    declared = state.spec.result_type
    if len(reported) != 1:
        state.fail(
            "call",
            "the test returned without a report"
            if not reported
            else f"the test reported {len(reported)} results, and a test"
            " reports exactly one",
        )
        return
    value, message = reported[0]
    if reason := check_value(declared, value):
        state.fail("call", reason)
    else:
        state.value = value
        state.message = "" if message is None else str(message)


def _show(state: _TestState, report: pytest.TestReport, text: str) -> None:
    """Makes pytest show the test as failed, once per test."""
    if report.failed:
        state.shown = True
    elif not state.shown:
        report.outcome = "failed"
        report.longrepr = f"{state.spec.test_id}: {text}"
        state.shown = True


def _location(item: pytest.Item, error: BaseException) -> str | None:
    """Finds the last line of the test's file that an exception passed.

    The cause of an exception comes first, because it is nearer to the
    mistake. An exception that never passed the file, such as one from a
    fixture in another file, has no location.
    """
    test_file = os.path.realpath(item.path)
    chain = [error]
    while (cause := chain[-1].__cause__) is not None and cause not in chain:
        chain.append(cause)
    for one in reversed(chain):
        lines = [
            line
            for frame, line in traceback.walk_tb(one.__traceback__)
            if os.path.realpath(frame.f_code.co_filename) == test_file
        ]
        if lines:
            return f"{_shown_path(item)}:{lines[-1]}"
    return None


def _shown_path(item: pytest.Item) -> str:
    """Gives the test's file as a run on another machine also names it."""
    try:
        return item.path.relative_to(item.config.rootpath).as_posix()
    except ValueError:
        return item.path.name


def _read_report(
    item: pytest.Item,
    state: _TestState,
    report: pytest.TestReport,
    call: pytest.CallInfo[None],
    phase: str,
    today: date,
) -> None:
    """Takes what one phase of a test says about its row."""
    if phase == "call":
        state.duration_s = round(report.duration, 3)
    if report.skipped or hasattr(report, "wasxfail"):
        state.fail(phase, _NO_SKIP)
    elif report.failed:
        # pytest fails a test without an exception when it passes with a
        # strict xfail marker.
        if call.excinfo is not None:
            state.fail(
                phase,
                call.excinfo.exconly(),
                _location(item, call.excinfo.value),
            )
        else:
            state.fail(
                phase,
                report.longreprtext or "pytest marked the test as failed",
            )
    elif phase == "call":
        _take_value(state)
    elif phase == "teardown" and len(state.report.results) > 1:
        state.fail(phase, "the test reported another result during teardown")

    if state.whole_error is not None:
        _show(state, report, state.whole_error)
    elif phase == "call":
        baseline = state.baseline
        assert baseline is not None
        judgement = judge(Status.OK, state.value, baseline, today)
        state.judgement = judgement
        if judgement.outcome is Outcome.MISMATCH:
            side = f" ({judgement.direction})" if judgement.direction else ""
            _show(
                state,
                report,
                f"the result {state.value!r} does not match the baseline"
                f" {baseline.written!r}{side}",
            )
        elif judgement.outcome is Outcome.OVERDUE:
            assert isinstance(baseline, Pending)
            _show(
                state,
                report,
                f"the result {state.value!r} is pending, and its deadline"
                f" {baseline.deadline} has passed",
            )


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    run = item.config.stash.get(_RUN, None)
    if run is None:
        return report
    state = item.stash[_STATE]
    if report.when == "setup" and report.skipped and run.stopped is not None:
        # The run stopped before this test. Its row is written at the end.
        run.cancel_start(state)
        return report
    if state.position is None:
        return report

    phase = report.when or "call"
    try:
        _read_report(item, state, report, call, phase, run.today)
        if phase == "teardown":
            run.record(state)
    except Exception as error:
        # A fault here would end the session and take the rows of the tests
        # that follow. The test gets an error and a row without the fields
        # that a test supplies.
        state.fail(phase, f"the endpoint behavior plugin failed: {error!r}")
        state.message = ""
        _show(state, report, str(state.whole_error))
        if phase == "teardown":
            run.record(state)
    return report


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    run = session.config.stash.get(_RUN, None)
    if run is None:
        return
    run.finish(exitstatus)
    if run.conclusion is not None:
        session.exitstatus = run.conclusion.exit_code


def _first_few(names: Sequence[str]) -> str:
    more = len(names) - 3
    return ", ".join(names[:3]) + (f" and {more} more" if more > 0 else "")


def pytest_terminal_summary(
    terminalreporter: TerminalReporter, config: pytest.Config
) -> None:
    run = config.stash.get(_RUN, None)
    if run is None or run.conclusion is None:
        return
    line = terminalreporter.line
    header, summary = run.header, run.conclusion
    counts, execution = Counter(summary.counts), Counter(summary.execution)
    terminalreporter.section("endpoint behavior")
    line(f"profile: {header.profile or 'none'}")
    if config.option.verbose >= 0:
        line(f"seed: {header.seed}")
        line(f"run id: {header.run_id}")
    scope = "PARTIAL" if header.partial else "FULL"
    total = header.total_count if header.total_count is not None else "?"
    line(
        f"conclusion: {summary.conclusion.value} (exit {summary.exit_code}) {scope} {header.selected_count}/{total} selected"
    )
    line(
        f"execution: {execution['ok']}/{header.selected_count} observed, {execution['error']} errors, {execution['not_run']} not run"
    )
    line(
        f"baseline: {counts['match'] + counts['mismatch']} established baselines, "
        f"{counts['match']} matched, {counts['mismatch']} mismatched, "
        f"{counts['pending']} pending, {counts['observe_only']} observe only, {counts['overdue']} overdue"
    )
    verbose = config.option.verbose > 0
    details = [
        r
        for r in run.rows.values()
        if verbose
        or r.outcome in (Outcome.MISMATCH, Outcome.OVERDUE, Outcome.ERROR)
    ]
    if config.option.verbose >= 0:
        for row in details if verbose else details[:5]:
            line(f"{row.test_id} ({row.test_location}) {row.description}")
            line(
                f"  {row.outcome.value}: {row.error or repr(row.value)} {row.unit or ''} expected {row.baseline!r} ({row.baseline_source}, {row.rule_location})"
            )
            if row.reason:
                line(f"  Reason: {row.reason}")
            if verbose:
                line(f"  Default: {row.default!r}  {row.message}")
        if not verbose and len(details) > 5:
            line(f"  {len(details) - 5} more failures")
    if config.option.verbose < 0:
        line(f"results file: {run.writer.path}")
        return
    if run.rows_without_test:
        terminalreporter.line(
            f"partial: the profile has {len(run.rows_without_test)} row(s)"
            " without a test in the collected files:"
            f" {_first_few(run.rows_without_test)}"
        )
    if run.rows_without_reason:
        terminalreporter.line(
            f"note: {len(run.rows_without_reason)} row(s) of the profile"
            " expect another value than the default and give no reason:"
            f" {_first_few(run.rows_without_reason)}"
        )
    if run.stopped is not None:
        terminalreporter.line(f"stopped: {run.stopped}")
    terminalreporter.line(f"results file: {run.writer.path}")


@pytest.fixture(scope="session")
async def client(
    request: pytest.FixtureRequest,
) -> AsyncIterator[EndpointClient]:
    """The one client of the run. Every test and fixture can ask for it.

    Its ``exchanges`` list is the history of the whole run, in order, and
    the plugin never empties it. A test that reads its own records notes
    the length of the list before it sends, and reads from there.
    """
    settings = request.config.stash[_SETTINGS]
    async with EndpointClient(
        settings.url,
        settings.model,
        api_key=os.environ.get(API_KEY_ENV) or None,
    ) as opened:
        yield opened


@pytest.fixture(scope="session")
def profile(request: pytest.FixtureRequest) -> Parameters:
    """The parameters of the run's model profile.

    A test reads them as inputs, such as the context length that a prompt
    must exceed. They never say whether the test runs. A run without a
    profile takes them from flags.
    """
    parameters = request.config.stash[_SETTINGS].parameters
    if parameters is None:
        # Collection checks the tests that name the fixture. This covers a
        # test that asks for it while it runs.
        pytest.fail(
            "the run has no profile and not every parameter flag, so the"
            " profile fixture has no values",
            pytrace=False,
        )
    return parameters


@pytest.fixture
def rng(request: pytest.FixtureRequest) -> random.Random:
    """A random generator for the inputs of this test.

    It comes from the seed of the run and the id of the test. So a test
    gets the same inputs when it runs alone or in another order, and
    ``--seed`` with the seed of an earlier run repeats them.
    """
    seed = request.config.stash[_SETTINGS].seed
    test_id = request.node.stash[_STATE].spec.test_id
    return random.Random(f"{seed}:{test_id}")


@pytest.fixture
def report(request: pytest.FixtureRequest) -> Report:
    """Takes the one result of the test."""
    return request.node.stash[_STATE].report


async def _recovers(client: EndpointClient, wait: float) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait
    pause = min(5.0, wait / 10)
    while (remaining := deadline - loop.time()) > 0:
        await asyncio.sleep(min(pause, remaining))
        check = await client.health_check(
            timeout=max(min(30.0, deadline - loop.time()), 1.0)
        )
        if check.healthy:
            return True
    return False


async def _check_endpoint(
    run: _Run, client: EndpointClient, blamed: _TestState | None
) -> None:
    """Checks the endpoint, and stops the run if it stays down."""
    check = await client.health_check()
    if check.healthy:
        return
    if blamed is not None:
        blamed.fail(
            "health_check",
            f"the endpoint failed the health check after the test:"
            f" {check.detail}",
        )
    if not await _recovers(client, run.recovery_wait):
        run.stopped = (
            f"the endpoint did not recover within {run.recovery_wait:g} s of"
            f" a failed health check: {check.detail}"
        )


@pytest.fixture(scope="session", autouse=True)
async def _endpoint_preflight(
    request: pytest.FixtureRequest, client: EndpointClient
) -> None:
    run = request.config.stash[_RUN]
    check = await client.health_check()
    if not check.healthy:
        run.stopped = (
            "the endpoint failed the health check before the first test:"
            f" {check.detail}"
        )
        pytest.skip(run.stopped)


@pytest.fixture(autouse=True)
async def _endpoint_watch(
    request: pytest.FixtureRequest,
    client: EndpointClient,
    _endpoint_preflight: None,
) -> AsyncIterator[None]:
    run = request.config.stash[_RUN]
    state = request.node.stash[_STATE]
    if run.check_owed:
        await _check_endpoint(run, client, None)
        if run.stopped is not None:
            pytest.skip(run.stopped)
    if state.refused is not None:
        # Here and not in the setup hook, so that the health checks come
        # first. With an endpoint that is down, a test without a baseline is
        # not run, like every other test.
        state.fail("setup", state.refused)
        pytest.fail(state.refused, pytrace=False)
    tasks = asyncio.all_tasks()
    yield
    # On the shared loop a task that a test leaves behind keeps running, and
    # its requests would land in the middle of the next test.
    left = asyncio.all_tasks() - tasks - {asyncio.current_task()}
    for task in left:
        task.cancel()
    await asyncio.gather(*left, return_exceptions=True)
    if left:
        state.fail(
            "teardown",
            f"the test left {len(left)} task(s) running, and they were"
            " cancelled",
        )
    state.health_checked = True
    await _check_endpoint(run, client, state)
