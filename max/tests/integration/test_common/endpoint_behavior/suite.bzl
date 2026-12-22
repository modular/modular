"""The build targets of one suite of endpoint behavior tests."""

load("@rules_python//python:py_info.bzl", "PyInfo")
load(
    "//bazel:api.bzl",
    "modular_py_binary",
    "modular_py_library",
    "modular_run_binary_test",
    "requirement",
)

_FRAMEWORK = "//max/tests/integration/test_common/endpoint_behavior"
_CLIENT = "//max/tests/integration/test_common/endpoint_client"

def _program_impl(ctx):
    # Expand filegroups and local Python dependencies here. The binary
    # needs the same inputs even when started outside `bazel run`.
    sources = ctx.attr.tests[PyInfo].transitive_sources.to_list()
    inputs = [f.short_path for f in sources if not f.short_path.startswith("../")]
    inputs.extend([f.short_path for f in ctx.files.data])
    lines = [
        '"""The program of one suite. The macro endpoint_behavior_suite wrote it."""',
        "",
        "import sys",
        "from pathlib import Path",
        "",
        "from test_common.endpoint_behavior.suite import main",
        "",
        "# Not resolved: the runfiles hold links to the source tree, and the",
        "# run must read only the files that the build gave it.",
        "HERE = Path(__file__).absolute().parent",
        "ROOT = HERE.parents[" + str(ctx.label.package.count("/")) + "]",
        "INPUTS = " + repr(sorted(inputs)),
        "",
        'if __name__ == "__main__":',
        "    raise SystemExit(",
        "        main(",
        "            [",
        "                \"--suite-tests=\" + str(HERE / " + repr(ctx.attr.tests_dir) + "),",
        '                *("--suite-input=" + str(ROOT / path) for path in INPUTS),',
    ] + [
        "                \"--suite-profiles=\" + str(HERE / " + repr(directory) + "),"
        for directory in ctx.attr.profiles_dirs
    ] + [
        "                *sys.argv[1:],",
        "            ],",
        "            run_args=" + repr(ctx.attr.run_args) + ",",
        "        )",
        "    )",
        "",
    ]
    ctx.actions.write(ctx.outputs.out, "\n".join(lines))

_program = rule(
    implementation = _program_impl,
    attrs = {
        "tests": attr.label(providers = [PyInfo]),
        "data": attr.label_list(allow_files = True),
        "tests_dir": attr.string(),
        "profiles_dirs": attr.string_list(),
        "run_args": attr.string_list(),
        "out": attr.output(),
    },
)

def endpoint_behavior_suite(
        name,
        tests_dir = "tests",
        profiles_dirs = ["profiles", "internal/profiles"],
        deps = [],
        data = [],
        args = [],
        profile_check = True,
        run_check = True,
        tags = [],
        visibility = None):
    """Makes the targets of a suite: its binary and its presubmit checks.

    With every default, a suite is a package with its test files in
    `tests/` and its profile files in `profiles/`, and for private models
    in `internal/profiles/`, which the public tree does not have:

    ```starlark
    endpoint_behavior_suite(name = "my_suite")
    ```

    `bazel run :my_suite -- --url <url> --profile <profile>` then runs the
    suite in one pytest session. The run is a binary and not a test: it
    needs an endpoint, its result must not be cached, and its exit code
    must reach the caller.

    The macro makes these targets:

    - `<name>`: the binary of a run. Its program holds the directories of
      the suite, so `bazel run` and the built file both work.
    - `<name>.tests`: the library of the test files, with the files that
      the tests read.
    - `<name>.profiles`: the profile files.
    - `<name>.program`: the rule that writes `<name>_main.py`, the program
      of the binary, into the package. A suite must not have a file of
      that name in its package. Bazel gives no error for it: the name then
      means the written program, and the file of the suite is not used.
    - `<name>.profile_check`: a test that compares every profile file with
      the tests.
    - `<name>.run_check`: a test that starts the binary against a port
      that refuses connections.

    Both checks run the binary itself, so they read the files that the
    binary has. A profile file that the binary does not get fails them.

    Args:
        name: The name of the binary.
        tests_dir: The directory of the test files, relative to the
            package. Every Python file below it belongs to the suite.
        profiles_dirs: The directories of the profile files, relative to
            the package. A directory can be absent.
        deps: What the test files import, apart from the framework, the
            client and pytest.
        data: Files that the tests read, including those below `tests_dir`.
            The binary fingerprints these files and the transitive first-party
            Python sources of `<name>.tests` to detect stale observations.
        args: Extra pytest and plugin arguments before the caller's arguments
            for runs and `--check`. Baseline commands have their own parser.
        profile_check: Whether to make the check of the profile files. Turn
            it off for a suite without a profile, which the check refuses.
            Without the check, stale overrides show only in a run against
            an endpoint.
        run_check: Whether to make the check that starts the binary. It
            needs one profile.
        tags: Tags for every target.
        visibility: The visibility of the binary.
    """
    profiles = name + ".profiles"
    tests = name + ".tests"
    program = name + "_main.py"

    native.filegroup(
        name = profiles,
        srcs = native.glob(
            [directory + "/*.yaml" for directory in profiles_dirs],
            allow_empty = True,
        ),
        tags = tags,
    )

    # A library and not a test target. A test target runs each test file in
    # a session of its own, and a run of the suite is one session.
    modular_py_library(
        name = tests,
        testonly = True,
        srcs = native.glob([tests_dir + "/**/*.py"]),
        # Only the files that the suite names. A glob of the directory
        # would also take a file that is not in the repository, such as an
        # editor's swap file, and the binary and both checks would then
        # build and run again on that machine.
        data = data,
        # A suite need not import each of these.
        ignore_extra_deps = [_CLIENT, _FRAMEWORK, requirement("pytest")],
        tags = tags,
        deps = deps + [_CLIENT, _FRAMEWORK, requirement("pytest")],
    )

    _program(
        name = name + ".program",
        testonly = True,
        out = program,
        tests = ":" + tests,
        data = data,
        tests_dir = tests_dir,
        profiles_dirs = profiles_dirs,
        run_args = args,
        tags = tags,
    )

    modular_py_binary(
        name = name,
        testonly = True,
        srcs = [program],
        data = [":" + profiles],
        # The program imports only the framework. pytest loads the plugins
        # and the test files.
        ignore_extra_deps = [
            ":" + tests,
            requirement("pytest"),
            requirement("pytest-asyncio"),
        ],
        main = program,
        tags = tags,
        visibility = visibility,
        deps = [
            ":" + tests,
            _FRAMEWORK,
            requirement("pytest"),
            requirement("pytest-asyncio"),
        ],
    )

    # Each check runs the binary as a caller would, with one flag more.
    if profile_check:
        modular_run_binary_test(
            name = name + ".profile_check",
            size = "small",
            args = ["--check=profiles"],
            binary = ":" + name,
            tags = tags,
        )
    if run_check:
        modular_run_binary_test(
            name = name + ".run_check",
            size = "small",
            args = ["--check=run"],
            binary = ":" + name,
            tags = tags,
        )
