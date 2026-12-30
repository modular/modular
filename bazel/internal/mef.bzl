"""Generate MEF files from python Graphs."""

load("@cfg_workaround.bzl", "TARGET_CONSTRAINTS")
load("@mojo//:mojo.bzl", "BUILTIN_KERNEL_MOJOPKGS", "INTERNAL_KERNEL_MOJOPKGS")
load(":modular_genrule.bzl", "modular_genrule")
load(":modular_py_binary.bzl", "modular_py_binary")

# All transitive mojo dependencies of //max:kernels
MOJO_DEPS = [
    "//max:algorithm",
    "//max:builtin_primitives",
    "//max:_cublas",
    "//max:_cudnn",
    "//max:_cufft",
    "//max:_miopen",
    "//max:_rocblas",
    "//max:comm",
    "//max:extensibility",
    "//max:internal_utils",
    "//max:kv_cache",
    "//max:layout",
    "//max:linalg",
    "//max:nn",
    "//max:pipeline",
    "//max:quantization",
    "//max:shmem",
    "//max:state_space",
    "//max:structured_kernels",
    "//max:weights_registry",
    "//max:max_mojo",
    "@mojo//:std",
] + INTERNAL_KERNEL_MOJOPKGS

def mef(name, src, args = [], target_compatible_with = [], mojo_deps = MOJO_DEPS, testonly = False, **kwargs):
    """Generate mef file from a python executable.

    The generated file will be {name}.mef.

    Args:
        name: The target name for the generated file.
        src: .py file generating the MEF file.
        args: Args added to the python file's execution
        target_compatible_with: Constraints for platform execution
        mojo_deps: Additional mojo dependencies to add to the python file's execution
        testonly: Marks both generated targets testonly, for a MEF only tests consume
        **kwargs: forwarded to the `py_binary` target
    """
    py_binary_name = name + ".py_binary"
    mef_name = name + ".mef"

    modular_py_binary(
        name = py_binary_name,
        srcs = [src],
        main = src,
        target_compatible_with = target_compatible_with,
        mojo_deps = mojo_deps,
        testonly = testonly,
        **kwargs,
    )

    modular_genrule(
        name = name,
        outs = [mef_name],
        testonly = testonly,
        exec_compatible_with = TARGET_CONSTRAINTS + target_compatible_with,
        target_compatible_with = target_compatible_with + select({
            "//:asan": ["@platforms//:incompatible"],  # TODO: SDLC-4011
            "//conditions:default": [],
        }),
        # A HAL libmax creates even its CPU device from a plugin.
        cmd = select({
            "//:hal_device_context_enabled": "MODULAR_DRIVER_PLUGINS=CPU@$$PWD/$(execpath //Target:CPUPlugin.so) ",
            "//conditions:default": "",
        }) + " ".join([
            "MODULAR_HOME=.",
            "MODULAR_MOJO_MAX_IMPORT_PATH=" + ",".join([
                "$$(dirname $(execpath {}))".format(dep)
                for dep in mojo_deps
            ] + [
                # The built-in kernels are a namespace: their packages sit in
                # `builtin_kernels/`, which resolves from its parent. One entry
                # covers them all, so the list stays the length of `mojo_deps`.
                "$$(dirname $$(dirname $(execpath {})))".format(
                    BUILTIN_KERNEL_MOJOPKGS[0],
                ),
            ]),
            "$(execpath :" + py_binary_name + ")",
            "$(execpath :" + mef_name + ")",
        ] + args),
        tools = [":" + py_binary_name] + mojo_deps + BUILTIN_KERNEL_MOJOPKGS + select({
            "//:hal_device_context_enabled": ["//Target:CPUPlugin.so"],
            "//conditions:default": [],
        }),
    )
