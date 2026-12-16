"""Dragonfly-specific wrapper around mojo_test with NPU build defaults."""

load("@bazel_skylib//rules:build_test.bzl", "build_test")
load("//bazel:api.bzl", "mojo_binary", "mojo_test")
load("//plugins/dragonfly/bazel:dragonfly_image.bzl", "DRAGONFLY_CONTAINER_IMAGE")
load("//plugins/dragonfly/bazel:qaic_device.bzl", "qaic_device_exec_properties")

def mojo_dragonfly_test(
        name,
        srcs,
        deps = [],
        tags = [],
        enable_assertions = True,
        qaic_device_count = 1,
        legacy_only = False,
        **kwargs):
    """Emits a `mojo_test` that runs on a dragonfly device.

    Args:
        name: Name of the test target.
        srcs: Mojo sources of the test.
        deps: Deps added to the dragonfly `std`, `qaic_std` and `qaic_max`.
        tags: Tags added to `qaic` and `no-sandbox`.
        enable_assertions: Whether the test is built with assertions.
        qaic_device_count: Devices the test needs; above 1, it sets
            `QAIC_DEVICE_COUNT`.
        legacy_only: Whether to skip the test under the HAL `DeviceContext`,
            for tests that drive the legacy host API directly.
        **kwargs: Forwarded to `mojo_test`; an `env` entry is merged over the
            default environment.
    """
    env = {
        "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_ONLY": "false",
    }
    if qaic_device_count > 1:
        env["QAIC_DEVICE_COUNT"] = str(qaic_device_count)
    env.update(kwargs.pop("env", {}))

    mojo_test(
        name = name,
        srcs = srcs,
        size = "large",
        enable_assertions = enable_assertions,
        env = env,
        # Only the compile needs the SDK in the image, so it stays on a plain
        # CPU platform; the test action needs the device and lands on a device
        # host via `target_compatible_with`, which also picks up that
        # platform's image.
        exec_properties = {
            "mojo_compile.container-image": DRAGONFLY_CONTAINER_IMAGE,
        } | qaic_device_exec_properties(env),
        # `no-sandbox` lets the test see /dev/accel/* and share
        # /tmp/qaic_device_locks/ with the qaic_device_wrapper run_under
        # script that hands out device indices under `--config=local-ai100`.
        tags = ["qaic", "no-sandbox"] + tags,
        target_compatible_with = ["//plugins/dragonfly:has_dragonfly"] + (select({
            "//plugins/dragonfly:hal_device_context_dragonfly": ["@platforms//:incompatible"],
            "//conditions:default": [],
        }) if legacy_only else []),
        deps = [
            "//plugins/dragonfly/qaic_plugin/mojo/qaic_max",
            "//plugins/dragonfly/qaic_plugin/mojo/qaic_std",
            "@mojo//:std",
        ] + deps,
        **kwargs
    )

def mojo_dragonfly_compile_test(
        name,
        srcs,
        deps = [],
        tags = [],
        enable_assertions = True,
        legacy_only = False,
        **kwargs):
    """Emits a `manual` `mojo_binary` for a dragonfly Mojo test; compiled, never run.

    `--target-accelerator` follows `//:qaic_arch`: aic100 under
    `--config=local-ai100`, aic200 under `--config=local-ai200`.
    `legacy_only` skips the binary under the HAL `DeviceContext`.
    """
    env = {
        "MODULAR_COMPILER_PLUGINS": "./$(rootpath //plugins/dragonfly/Mojo:mojo-compiler-plugin)",
    }
    env.update(kwargs.pop("env", {}))

    mojo_binary(
        name = name,
        srcs = srcs,
        testonly = True,
        enable_assertions = enable_assertions,
        exec_properties = {
            "mojo_compile.container-image": DRAGONFLY_CONTAINER_IMAGE,
        },
        tags = ["qaic", "no-sandbox", "manual"] + tags,
        target_compatible_with = ["//plugins/dragonfly:has_dragonfly"] + (select({
            "//plugins/dragonfly:hal_device_context_dragonfly": ["@platforms//:incompatible"],
            "//conditions:default": [],
        }) if legacy_only else []),
        deps = [
            "//plugins/dragonfly/qaic_plugin/mojo/qaic_max",
            "//plugins/dragonfly/qaic_plugin/mojo/qaic_std",
            "@mojo//:std",
        ] + deps,
        **kwargs
    )

# `qaic_arch` string build setting (`--//:qaic_arch=aic200`). The dragonfly copts
# toolchain select()s the `--target-accelerator` of Mojo programs and tests on
# it, and the plugin test kernels their Hexagon version. Mojo libraries such as
# `qaic_std` don't read it, so the release wheels are the same for every arch.
_QaicArchInfo = provider(
    doc = "Holds the value of the qaic_arch build setting.",
    fields = ["value"],
)

def _qaic_arch_flag_impl(ctx):
    return [_QaicArchInfo(value = ctx.build_setting_value)]

qaic_arch_flag = rule(
    implementation = _qaic_arch_flag_impl,
    build_setting = config.string(flag = True),
)

def mojo_dragonfly_compile_suite(name, targets, legacy_only_targets = [], visibility = None):
    """Build test over per-file `*.compile` targets; passes iff they all compile.

    The arch follows `//:qaic_arch`: aic100 under `--config=local-ai100`,
    aic200 under `--config=local-ai200`.

    Puts `legacy_only_targets` in a `build_test` of their own in order to keep
    one incompatible target from skipping the whole suite.

    Args:
        name: Target name (conventionally `compile`).
        targets: Per-file `*.compile` target labels.
        legacy_only_targets: Per-file `*.compile` target labels built with
            `legacy_only = True`.
        visibility: Visibility for the build test.
    """
    if not legacy_only_targets:
        build_test(
            name = name,
            targets = targets,
            tags = ["manual"],
            visibility = visibility,
        )
        return

    tests = [":" + name + "_legacy_only"]
    build_test(
        name = name + "_legacy_only",
        targets = legacy_only_targets,
        tags = ["manual"],
        target_compatible_with = select({
            "//plugins/dragonfly:hal_device_context_dragonfly": ["@platforms//:incompatible"],
            "//conditions:default": [],
        }),
    )
    if targets:
        tests.append(":" + name + "_common")
        build_test(
            name = name + "_common",
            targets = targets,
            tags = ["manual"],
        )
    native.test_suite(
        name = name,
        tags = ["manual"],
        tests = tests,
        visibility = visibility,
    )
