"""A Rust test whose runner writes its own test.xml."""

load("@rules_rust//rust:defs.bzl", "rust_clippy", "rust_test")
load("@rules_shell//shell:sh_test.bzl", "sh_test")

# rules_rust doesn't stage `libclang_rt.<san>.so` into test runfiles, so Rust
# test binaries fail to load under asan/ubsan.
_NO_SANITIZER = select({
    "//:asan": ["@platforms//:incompatible"],
    "//:ubsan": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

# A macOS binary links on the Linux remote executor, which has neither
# `dsymutil` (split debuginfo) nor `rust-objcopy` (the opt-mode strip pass).
_MACOS_CROSS_LINK_FLAGS = select({
    "@platforms//os:macos": [
        "-C",
        "split-debuginfo=off",
        "-C",
        "strip=none",
    ],
    "//conditions:default": [],
})

# Attributes of a test run. The binary's rust_test would accept them, and they
# would have no effect on the test target.
_TEST_RUN_ATTRS = ["flaky", "local", "shard_count"]

def rust_test_binary_clippy(name, binary, tags = [], target_compatible_with = []):
    """Adds `<name>_clippy`, which runs clippy on a `manual` rust_test binary.

    The clippy aspect only reaches the targets a build names, and CI never
    names a `manual` binary, so the binary gets clippy through this target. It
    builds only under `--config=rust-clippy`.

    Args:
        name: The test target's name.
        binary: The binary's label.
        tags: The test target's tags.
        target_compatible_with: The test target's constraints.
    """
    rust_clippy(
        name = name + "_clippy",
        testonly = True,
        deps = [binary],
        tags = [t for t in tags if t != "gpu"] + ["maybe-unused"],
        target_compatible_with = target_compatible_with + _NO_SANITIZER + select({
            "//bazel/rust:clippy_enabled": [],
            "//conditions:default": ["@platforms//:incompatible"],
        }),
    )

def modular_rust_test(
        name,
        args = [],
        data = [],
        env = {},
        exec_properties = None,
        rustc_flags = [],
        size = None,
        tags = [],
        target_compatible_with = [],
        timeout = None,
        **kwargs):
    """A rust_test that runs once through run_rust_test.sh.

    Bazel makes test.xml for a test that doesn't write one with a second
    action on the test's own executor. This builds the test as
    `<name>_binary` and runs it through run_rust_test.sh, which writes
    test.xml with libtest's failure report as the failure's text.

    Args:
        name: The test target's name.
        args: libtest arguments, e.g. `["--ignored", "<name>"]`.
        data: Runtime files.
        env: Environment for the test. It can name a file in `data` with
            $(rootpath).
        exec_properties: Execution properties of the test.
        rustc_flags: Extra rustc flags for the binary.
        size: Test size.
        tags: Tags for the test target. The binary is always `manual`.
        target_compatible_with: Platforms the test supports. asan and ubsan
            are always excluded.
        timeout: Test timeout.
        **kwargs: Forwarded to the rust_test that builds the binary.
    """
    for attr in _TEST_RUN_ATTRS:
        if attr in kwargs:
            fail("modular_rust_test doesn't support `{}`".format(attr))
    binary = name + "_binary"
    rust_test(
        name = binary,
        data = data,
        rustc_flags = rustc_flags + _MACOS_CROSS_LINK_FLAGS,
        tags = ["manual"],
        target_compatible_with = target_compatible_with + _NO_SANITIZER,
        **kwargs,
    )
    rust_test_binary_clippy(
        name = name,
        binary = ":" + binary,
        tags = tags,
        target_compatible_with = target_compatible_with,
    )
    sh_test(
        name = name,
        size = size,
        srcs = ["//bazel/internal:run_rust_test"],
        args = ["$(rootpath :{})".format(binary)] + args,
        data = [":" + binary] + data,
        env = env,
        exec_properties = exec_properties,
        tags = tags,
        target_compatible_with = target_compatible_with + _NO_SANITIZER,
        timeout = timeout,
    )
