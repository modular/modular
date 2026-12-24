"""A test rule that runs a given modular_py_binary target."""

load("//bazel/internal:config.bzl", "GPU_TEST_ENV", "RUNTIME_SANITIZER_DATA", "device_graph_constraints", "env_for_available_tools", "get_default_exec_properties", "get_default_test_env", "runtime_sanitizer_env", "validate_gpu_tags")  # buildifier: disable=bzl-visibility
load(":binary_test.bzl", "binary_test")

def modular_run_binary_test(
        name,
        binary,
        data = [],
        env = {},
        target_compatible_with = [],
        gpu_constraints = [],
        exec_properties = {},
        tags = [],
        toolchains = [],
        testonly = True,
        **kwargs):
    """Run a binary as a test, the test result will be the exit code of the binary.

    Args:
        name: Name of the test target
        binary: Label of the binary to run
        data: Runtime data required by the binary
        env: Environment variables to set
        target_compatible_with: See upstream docs
        gpu_constraints: GPU requirements for the tests
        exec_properties: https://bazel.build/reference/be/common-definitions#common-attributes
        tags: See upstream docs
        toolchains: Extra toolchains
        testonly: Whether the test target is testonly. Bazel implies this for
            a native test rule but not for a Starlark one, and the target
            needs it to depend on the testonly target `get_default_test_env`
            declares for it.
        **kwargs: Passed through to the test target
    """
    validate_gpu_tags(tags, target_compatible_with + gpu_constraints)
    target_compatible_with = target_compatible_with + device_graph_constraints(tags)

    all_exec_properties = get_default_exec_properties(tags, gpu_constraints) | exec_properties
    default_test_env = get_default_test_env(name, all_exec_properties, target_compatible_with + gpu_constraints)
    binary_test(
        name = name,
        binary = binary,
        data = RUNTIME_SANITIZER_DATA + data,
        env = GPU_TEST_ENV | default_test_env.env | runtime_sanitizer_env(location_specifier = "rootpath") | env_for_available_tools() | env,
        tags = tags,
        target_compatible_with = target_compatible_with + gpu_constraints,
        exec_properties = all_exec_properties,
        testonly = testonly,
        toolchains = toolchains + [
            "//bazel/internal:current_gpu_toolchain",
        ] + default_test_env.toolchains,
        **kwargs,
    )
