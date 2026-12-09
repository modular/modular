"""An internal Mojo toolchain to point to our local tools."""

load("@cfg_workaround.bzl", "CFG_WORKAROUND")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("@rules_mojo//mojo:providers.bzl", "MojoInfo", "MojoToolchainInfo")
load("@rules_mojo//mojo/private:utils.bzl", "parse_env")  # buildifier: disable=bzl-visibility

MojoBuildEnvInfo = provider(
    doc = "Extra environment variables to merge into Mojo build-tool action envs.",
    fields = {
        "env": "dict[str, str] merged into the env of actions that invoke mojo as a build tool",
    },
)

def _mojo_toolchain_impl(ctx):
    precompile_files = []
    for dep in ctx.attr.precompile_tools + [ctx.attr.mojo]:
        precompile_files.append(dep[DefaultInfo].default_runfiles.files)
        precompile_files.append(dep[DefaultInfo].files)

    build_files = []
    for dep in ctx.attr.build_tools + [ctx.attr.lld]:
        build_files.append(dep[DefaultInfo].default_runfiles.files)
        build_files.append(dep[DefaultInfo].files)

    copts = []
    gpu_toolchain = ctx.toolchains["@rules_mojo//:gpu_toolchain_type"]
    if gpu_toolchain:
        copts.append("--target-accelerator=" + gpu_toolchain.mojo_gpu_toolchain_info.target_accelerator)

    is_macos = ctx.target_platform_has_constraint(ctx.attr._macos_constraint[platform_common.ConstraintValueInfo])
    if is_macos:
        min_os = ctx.fragments.cpp.minimum_os_version() or ctx.fragments.apple.macos_minimum_os_flag
        if min_os:
            is_x86_64 = ctx.target_platform_has_constraint(ctx.attr._x86_64_constraint[platform_common.ConstraintValueInfo])
            arch = "x86_64" if is_x86_64 else "arm64"
            copts.append("--target-triple={}-apple-macosx{}".format(arch, min_os))

    copts_toolchain = ctx.toolchains["@rules_mojo//:copts_toolchain_type"]
    if copts_toolchain:
        copts.extend(copts_toolchain.copts_toolchain_info.copts)
        precompile_copts = copts_toolchain.copts_toolchain_info.precompile_copts
    else:
        precompile_copts = []

    precompile_targets = ctx.attr.precompile_tools + [ctx.attr.mojo]
    build_targets = ctx.attr.build_tools + [ctx.attr.lld] + precompile_targets

    # Expose compiler plugin env for build actions.  Rules that invoke the Mojo
    # compiler (kgen.bzl, and rules_mojo via patch) merge this into their action
    # env so that MODULAR_COMPILER_PLUGINS is set automatically when the plugin
    # is present, without requiring a hardcoded --action_env in local.bazelrc.
    build_env = ctx.attr.precompile_env | ctx.attr.build_env
    if ctx.file.compiler_plugin:
        build_env["MODULAR_COMPILER_PLUGINS"] = "$(location " + str(ctx.attr.compiler_plugin.label) + ")"
        build_files.append(depset([ctx.file.compiler_plugin]))
        build_targets.append(ctx.attr.compiler_plugin)

    # Let a plugin contribute extra build-action env (e.g. a plugin-specific SDK
    # lib path) so it reaches only mojo build actions, not a global --action_env
    # that would pollute every action's cache key.
    if ctx.attr.extra_build_env:
        build_env.update(ctx.attr.extra_build_env[MojoBuildEnvInfo].env)

    # Expose driver plugins for test runtime.  The runtime_env and
    # extra_runfiles fields are merged by rules_mojo into RunEnvironmentInfo
    # so tests find the plugins without a hardcoded --test_env in local.bazelrc.
    runtime_env = dict(ctx.attr.runtime_env)
    extra_runfiles = []
    entries = []
    for target, plugin_name in ctx.attr.driver_plugins.items():
        plugin = target[DefaultInfo].files.to_list()[0]
        entries.append((plugin_name + "@" if plugin_name else "") + "$(location " + str(target.label) + ")")
        extra_runfiles.append(plugin)

        # The plugin's shared library deps, which its RPATH finds in runfiles.
        extra_runfiles.extend(target[DefaultInfo].default_runfiles.files.to_list())
    if entries:
        runtime_env["MODULAR_DRIVER_PLUGINS"] = ";".join(entries)

    return [
        platform_common.ToolchainInfo(
            mojo_toolchain_info = MojoToolchainInfo(
                copts = precompile_copts + copts,
                build_env = build_env,
                preprocessed_build_env = parse_env(ctx, build_env, build_targets),
                build_tools = precompile_files + build_files,
                precompile_copts = precompile_copts,
                precompile_env = ctx.attr.precompile_env,
                preprocessed_precompile_env = parse_env(ctx, ctx.attr.precompile_env, precompile_targets),
                precompile_tools = precompile_files,
                lld = ctx.executable.lld,
                mojo = ctx.executable.mojo,
                implicit_deps = ctx.attr.implicit_deps,
                runtime_env = runtime_env,
                preprocessed_runtime_env = parse_env(ctx, runtime_env, ctx.attr.driver_plugins.keys()),
                extra_runfiles = extra_runfiles + ctx.files.extra_runfiles,
            ),
        ),
    ]

mojo_toolchain = rule(
    implementation = _mojo_toolchain_impl,
    attrs = {
        "copts": attr.string_list(
            mandatory = False,
            doc = "Additional compiler options to pass to the Mojo compiler. Additive on precompile_copts.",
        ),
        "build_env": attr.string_dict(
            mandatory = False,
            doc = "Dict of environment variables to set during compilation. Additive on precompile_env.",
        ),
        "build_tools": attr.label_list(
            providers = [DefaultInfo],
            allow_files = True,
            mandatory = False,
            cfg = CFG_WORKAROUND,  # NOTE: This differs from the rules_mojo toolchain
            doc = "Additional tools to make available to Mojo compile actions. Additive on precompile_tools.",
        ),
        "precompile_copts": attr.string_list(
            mandatory = False,
            doc = "Additional compiler options to pass to the Mojo compiler when running 'mojo precompile'.",
        ),
        "precompile_env": attr.string_dict(
            mandatory = False,
            doc = "Dict of environment variables to set during precompilation.",
        ),
        "precompile_tools": attr.label_list(
            providers = [DefaultInfo],
            allow_files = True,
            mandatory = False,
            cfg = CFG_WORKAROUND,  # NOTE: This differs from the rules_mojo toolchain
            doc = "Additional tools to make available to Mojo precompile actions.",
        ),
        "lld": attr.label(
            allow_files = True,
            mandatory = True,
            executable = True,
            cfg = CFG_WORKAROUND,  # NOTE: This differs from the rules_mojo toolchain
            doc = "The lld executable to link with.",
        ),
        "mojo": attr.label(
            mandatory = True,
            executable = True,
            cfg = CFG_WORKAROUND,  # NOTE: This differs from the rules_mojo toolchain
            doc = "The mojo compiler executable to build with.",
        ),
        "implicit_deps": attr.label_list(
            providers = [[CcInfo], [MojoInfo]],
            mandatory = False,
            cfg = "target",
            doc = "Implicit dependencies that every target should depend on, providing either CcInfo, or MojoInfo.",
        ),
        "runtime_env": attr.string_dict(
            mandatory = False,
            doc = "Dict of environment variables to set on compiled Mojo programs at runtime.",
        ),
        "extra_runfiles": attr.label_list(
            providers = [DefaultInfo],
            allow_files = True,
            mandatory = False,
            cfg = "target",
            doc = "Additional files to make available to compiled Mojo programs at runtime.",
        ),
        # TODO: Plumb through as `build_env` and `build_tools`
        "compiler_plugin": attr.label(
            mandatory = False,
            allow_single_file = True,
            cfg = CFG_WORKAROUND,
            doc = "Optional compiler plugin (.so) to set via MODULAR_COMPILER_PLUGINS in build actions.",
        ),
        # TODO: Plumb through as `runtime_env` and `extra_runfiles`
        "driver_plugins": attr.label_keyed_string_dict(
            allow_files = True,
            cfg = "target",
            doc = "Optional driver plugins (.so) to set via MODULAR_DRIVER_PLUGINS at test runtime, each mapped to an optional name to register it under.",
        ),
        # TODO: Unify with `build_env`
        "extra_build_env": attr.label(
            mandatory = False,
            providers = [MojoBuildEnvInfo],
            cfg = "target",
            doc = "Optional target providing MojoBuildEnvInfo with extra build-action env vars.",
        ),
        "_macos_constraint": attr.label(
            default = Label("@platforms//os:macos"),
        ),
        "_x86_64_constraint": attr.label(
            default = Label("@platforms//cpu:x86_64"),
        ),
    },
    toolchains = [
        config_common.toolchain_type("@rules_mojo//:copts_toolchain_type", mandatory = False),
        config_common.toolchain_type("@rules_mojo//:gpu_toolchain_type", mandatory = False),
    ],
    fragments = ["cpp", "apple"],
)

def _mojo_build_env_impl(ctx):
    return [MojoBuildEnvInfo(env = ctx.attr.env)]

mojo_build_env = rule(
    implementation = _mojo_build_env_impl,
    attrs = {
        "env": attr.string_dict(
            doc = "Environment variables to merge into Mojo build-tool actions.",
        ),
    },
    doc = "Vends extra build-action env vars to mojo_toolchain via MojoBuildEnvInfo.",
)
