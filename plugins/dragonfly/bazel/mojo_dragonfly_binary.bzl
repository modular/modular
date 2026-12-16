"""Dragonfly-specific wrapper around mojo_binary with NPU build defaults."""

load("//bazel:api.bzl", "mojo_binary", "mojo_test")
load("//plugins/dragonfly/bazel:dragonfly_image.bzl", "DRAGONFLY_CONTAINER_IMAGE")

def mojo_dragonfly_binary(
        name,
        srcs,
        deps = [],
        tags = [],
        enable_assertions = False,
        qaic_device_count = 1,
        legacy_only = False,
        **kwargs):
    """Create build and run targets for mojo files.

    Args:
      name: Name of the `mojo_binary` target.
      srcs: Mojo sources. The run target is named `<srcs[0]>.run`.
      deps: Extra dependencies, added after the Dragonfly stdlib.
      tags: Extra tags for both the binary and the run target.
      enable_assertions: Whether to build with Mojo assertions enabled.
      qaic_device_count: Number of QAIC devices the run needs. Values
        above 1 set `QAIC_DEVICE_COUNT` in the environment.
      legacy_only: Whether to skip the binary under the HAL `DeviceContext`,
        for binaries that drive the legacy host API directly.
      **kwargs: Passed through to both `mojo_binary` and `mojo_test`.
    """
    env = {
        "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_ONLY": "false",
    }
    if qaic_device_count > 1:
        env["QAIC_DEVICE_COUNT"] = str(qaic_device_count)

    common = dict(
        srcs = srcs,
        enable_assertions = enable_assertions,
        env = env,
        # Nothing in the build needs the device, only the SDK in the image, so
        # the compile stays on a plain CPU platform and the C++ link keeps that
        # platform's own image.
        exec_properties = {
            "mojo_compile.container-image": DRAGONFLY_CONTAINER_IMAGE,
        },
        target_compatible_with = ["//plugins/dragonfly:has_dragonfly"] + (select({
            "//plugins/dragonfly:hal_device_context_dragonfly": ["@platforms//:incompatible"],
            "//conditions:default": [],
        }) if legacy_only else []),
        deps = [
            "//plugins/dragonfly/qaic_plugin/mojo/qaic_max",
            "//plugins/dragonfly/qaic_plugin/mojo/qaic_std",
            "@mojo//:std",
        ] + deps,
        **kwargs,
    )

    mojo_binary(
        name = name,
        # `no-sandbox` lets the binary see /dev/accel/* and share
        # /tmp/qaic_device_locks/ with the qaic_device_wrapper run_under
        # script that hands out device indices under `--config=local-ai100`.
        tags = ["qaic", "no-sandbox"] + tags,
        **common,
    )

    mojo_test(
        name = srcs[0] + ".run",
        size = "enormous",
        tags = ["qaic", "no-sandbox", "manual"] + tags,
        **common,
    )
