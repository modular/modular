"""Dragonfly-specific wrapper around `py_test` for the `max/tests` e2e suite.

Bakes in the QAIC plugin wiring shared by every test in
`max/tests/BUILD.bazel`. Per-test extras (extra `data`, `env`, or `tags`) are
merged on top.
"""

load("//bazel:api.bzl", "modular_py_test")
load("//plugins/dragonfly/bazel:dragonfly_graph_blobs.bzl", "DRAGONFLY_GRAPH_BLOB_ENV")
load("//plugins/dragonfly/bazel:dragonfly_image.bzl", "DRAGONFLY_CONTAINER_IMAGE")
load("//plugins/dragonfly/bazel:qaic_device.bzl", "qaic_device_exec_properties")

_QAIC_KERNELS = "//plugins/dragonfly/max/kernels/src/builtin_kernels:qaic"

# Keeps `precompile_mefs` recording off the device pool, on an executor whose
# platform still selects the dragonfly mojo packages.
_RECORD_EXEC_CONSTRAINTS = [
    "//plugins/dragonfly:has_dragonfly",
    "//plugins/dragonfly:dragonfly_compile_executor",
]

# Shared mojo runfile + QAIC plugin environment for every Dragonfly py_test.
_COMMON_ENV = {
    "LD_LIBRARY_PATH": "/opt/qti-aic/dev/lib/x86_64",
    "MODULAR_COMPILER_PLUGINS": "./$(rootpath //plugins/dragonfly/Mojo:mojo-compiler-plugin)",
    # QAIC uses chunkAlloc-backed DDR; the memory manager needs real
    # capacity to satisfy InferenceSession tensor allocations.
    "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_ONLY": "false",
    "QAIC_LIB_PATH": "/opt/qti-aic/dev/lib/x86_64/libQAic.so",
} | DRAGONFLY_GRAPH_BLOB_ENV

def _DEVICE_FREE_ENV(needs_device):
    """Tells `qaic_device_wrapper` to claim nothing.

    The dragonfly configs apply the wrapper through `--run_under` for every test,
    tagged or not, so dropping the `qaic` tag alone still leaves a virtual
    test holding a device lock. Zero is the wrapper's opt out.
    """
    return {} if needs_device else {"QAIC_DEVICE_COUNT": "0"}

def _DEVICE_FREE_EXEC_PROPERTIES(needs_device):
    """Runs the test action on a CPU executor.

    `//plugins/dragonfly:has_dragonfly` puts the test action on the dragonfly
    platform, whose own `gpu-count` holds a share of an AI100 Ultra card on
    the small device pool.
    A virtual test opens no card, so it overrides the pool and asks for none.
    The target keeps the SDK image.
    """
    if needs_device:
        return {}
    return {
        "test.Pool": "m7i-large-executors",
        "test.resources:gpu-count": "0",
    }

def dragonfly_py_test(
        name,
        args = [],
        data = [],
        deps = [],
        env = {},
        ignore_extra_deps = [],
        mojo_deps = [],
        tags = [],
        target_compatible_with = [],
        needs_device = True,
        **kwargs):
    """A `py_test` wired for the QAIC backend.

    Args:
        name: Target name for the produced `py_test`.
        args: Extra pytest arguments.
        data: Extra runtime data deps, appended to the common set.
        deps: Extra `py_library` deps.
        env: Extra environment variables, merged on top of the common
            mojo/QAIC env.
        ignore_extra_deps: Forwarded to `modular_py_test`.
        mojo_deps: Extra Mojo packages on the test's import path, after the
            dragonfly kernel package, which the graph compiler loads as a
            `builtin_kernels` module.
        tags: Extra tags, appended after `"qaic"`.
        target_compatible_with: Extra constraints, appended to the common
            `//plugins/dragonfly:has_dragonfly` one.
        needs_device: Whether the test opens a real accelerator. A test that
            runs entirely on virtual devices sets this False, which drops the
            `qaic` tag, the `gpu-count` request and the wrapper's device
            claim, runs the test on a CPU executor instead of the device
            pool, and excludes the HAL arm that has no qaic compilation
            device. It still builds against
            `//plugins/dragonfly:has_dragonfly` and still carries the SDK
            image, so the graph compiler can emit device code.
        **kwargs: Forwarded verbatim to the underlying `py_test`, including
            `precompile_mefs`, which records the test's graphs on a CPU
            executor and replays them on the device.
    """

    modular_py_test(
        name = name,
        args = args,
        data = [
            "//plugins/dragonfly/Mojo:mojo-compiler-plugin",
        ] + data,
        deps = deps,
        env = _COMMON_ENV | env | _DEVICE_FREE_ENV(needs_device),
        ignore_extra_deps = ignore_extra_deps,
        mojo_deps = [_QAIC_KERNELS] + mojo_deps,
        exec_properties = {
                              "container-image": DRAGONFLY_CONTAINER_IMAGE,
                          } | (qaic_device_exec_properties(env) if needs_device else {}) |
                          _DEVICE_FREE_EXEC_PROPERTIES(needs_device),
        # `precompile_mefs` only records for a test tagged `gpu`.
        tags = (["qaic"] if needs_device else []) +
               (["gpu"] if kwargs.get("precompile_mefs") else []) + tags,
        # A gpu constraint, so `precompile_mefs` records for the dragonfly lane.
        gpu_constraints = ["//plugins/dragonfly:has_dragonfly"],
        precompile_exec_compatible_with = _RECORD_EXEC_CONSTRAINTS,
        # Also here, for the generated `pydeps_test`, which reads only this
        # list. As a select, because the other generated targets join both
        # lists and a repeated label is an error.
        target_compatible_with = select({
            "//plugins/dragonfly:has_dragonfly": [],
            "//conditions:default": ["@platforms//:incompatible"],
        }) + target_compatible_with,
        **kwargs,
    )

def qwen4_exp_bringup_py_test(name, tags = [], **kwargs):
    """A `dragonfly_py_test` defaulting to the qwen4_exp bring-up's tag set.

    Every qwen4_exp bring-up test is `manual` (not yet part of the default
    `//...` sweep) and `no-mypy` (FIXME SDLC-4326) until promoted out of
    bring-up. Centralizing the default here makes promoting a test later
    (dropping `manual` once it is stable) a one-line diff instead of an edit
    across every qwen4_exp `BUILD.bazel`.

    Args:
        name: Target name for the produced `dragonfly_py_test`.
        tags: Extra tags (e.g. `"exclusive"`, `"external"`, `"no-remote"`),
            appended after the bring-up defaults.
        **kwargs: Forwarded verbatim to `dragonfly_py_test`.
    """
    dragonfly_py_test(
        name = name,
        tags = ["manual", "no-mypy"] + tags,  # FIXME (SDLC-4326)
        **kwargs,
    )
