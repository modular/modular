"""Rust test rules shared by the internal and open-source //bazel/rust:defs.bzl."""

load("@rules_rust//rust:defs.bzl", "rust_test")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//bazel/internal:config.bzl", "GPU_TEST_ENV", "get_default_exec_properties", "get_default_test_env", "validate_gpu_tags")  # buildifier: disable=bzl-visibility
load(":modular_rust_test.bzl", "rust_test_binary_clippy")

# rules_rust doesn't stage `libclang_rt.<san>.so` into test runfiles, so Rust
# test binaries fail to load under asan/ubsan.
NO_SANITIZER_COMPATIBLE_WITH = select({
    "//:asan": ["@platforms//:incompatible"],
    "//:ubsan": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

def rust_test_per_process(name, args = [], env = {}, exec_properties = None, size = None, tags = [], target_compatible_with = None, test_rule = rust_test, **kwargs):
    """A rust_test whose tests each run in their own process, as under cargo-nextest.

    The cargo workspaces' CI runs tests under cargo-nextest, and some tests rely
    on it: they set process environment variables and assume no other test
    shares their process. libtest runs every test of a binary in one process,
    so this builds the test binary and runs it through
    run_rust_test.sh --per-process instead.

    Args:
        name: The test target's name.
        args: libtest arguments, e.g. `["--skip", "<name>"]`.
        env: Environment for every test process. It can name a file in
            `data` with $(rootpath).
        exec_properties: Execution properties. Setting it marks a GPU test;
            see `run_rust_test_per_process`.
        size: Test size.
        tags: Tags for the test target. The binary is always `manual`.
        target_compatible_with: Platforms the test supports. asan and ubsan
            are always excluded.
        test_rule: The rule that builds the test binary.
        **kwargs: Forwarded to `test_rule`.
    """
    binary = name + "_binary"
    test_rule(
        name = binary,
        tags = ["manual"],
        target_compatible_with = (target_compatible_with or []) + NO_SANITIZER_COMPATIBLE_WITH,
        **kwargs,
    )

    rust_test_binary_clippy(
        name = name,
        binary = ":" + binary,
        tags = tags,
        target_compatible_with = target_compatible_with or [],
    )
    run_rust_test_per_process(
        name = name,
        binary = ":" + binary,
        args = args,
        data = kwargs.get("data", []),
        env = env,
        exec_properties = exec_properties,
        size = size,
        tags = tags,
        target_compatible_with = target_compatible_with,
    )

def run_rust_test_per_process(name, binary, args = [], data = [], env = {}, exec_properties = None, size = None, tags = [], target_compatible_with = None):
    """Runs the tests of an existing rust_test binary, each in its own process.

    Lets several targets run one binary with different arguments, e.g. GPU
    tests under each driver backend, without recompiling it per target.

    Args:
        name: The test target's name.
        binary: The rust_test binary, usually `<name>_binary`.
        args: libtest arguments, e.g. `["--ignored", "<module>::"]`.
        data: Runtime files beyond the binary's own.
        env: Environment for every test process.
            Under HAL, `MODULAR_DRIVER_PLUGINS` defaults to the CPU plugin.
        exec_properties: Execution properties. Setting it marks a GPU test,
            which gets the same env and executor resources as other MAX GPU
            tests; without them the memory manager is sized to 0 and device
            allocations fail.
        size: Test size.
        tags: Tags for the test target.
        target_compatible_with: Platforms the test supports. asan and ubsan
            are always excluded.
    """
    toolchains = []
    if exec_properties != None:
        validate_gpu_tags(tags, target_compatible_with or [])
        exec_properties = get_default_exec_properties(tags, target_compatible_with or []) | exec_properties
        default_test_env = get_default_test_env(name, exec_properties, (target_compatible_with or []) + NO_SANITIZER_COMPATIBLE_WITH)
        env = GPU_TEST_ENV | default_test_env.env | env
        toolchains = ["//bazel/internal:current_gpu_toolchain"] + default_test_env.toolchains
    sh_test(
        name = name,
        size = size,
        srcs = ["//bazel/internal:run_rust_test"],
        args = ["--per-process", "$(rootpath %s)" % binary] + args,
        data = [binary] + data + select({
            "//:hal_device_context_enabled": ["//Target:CPUPlugin.so"],
            "//conditions:default": [],
        }),
        # A HAL libmax creates even its CPU device from a plugin.
        env = select({
            "//:hal_device_context_enabled": {"MODULAR_DRIVER_PLUGINS": "CPU@$(rootpath //Target:CPUPlugin.so)"},
            "//conditions:default": {},
        }) | env,
        exec_properties = exec_properties,
        tags = tags,
        toolchains = toolchains,
        target_compatible_with = (target_compatible_with or []) + NO_SANITIZER_COMPATIBLE_WITH,
    )
