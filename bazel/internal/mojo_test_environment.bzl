"""Fetch the environment variables that need to be set to execute Mojo during a test."""

load("@bazel_skylib//lib:new_sets.bzl", "sets")
load("@bazel_skylib//lib:paths.bzl", "paths")
load("@bazel_tools//tools/build_defs/cc:action_names.bzl", "ACTION_NAMES")
load("@bazel_tools//tools/cpp:toolchain_utils.bzl", "find_cpp_toolchain", "use_cpp_toolchain")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("@rules_mojo//mojo:providers.bzl", "MojoInfo")
load("@rules_mojo//mojo/private:utils.bzl", "collect_mojoinfo", "resolve_env")  # buildifier: disable=bzl-visibility
load("@rules_python//python:py_info.bzl", "PyInfo")

def _extract_linker_variables(ctx):
    cc_toolchain = find_cpp_toolchain(ctx)
    feature_configuration = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )
    linker_driver = cc_common.get_tool_for_action(
        feature_configuration = feature_configuration,
        action_name = ACTION_NAMES.cpp_link_executable,
    )
    variables = cc_common.create_link_variables(
        cc_toolchain = cc_toolchain,
        feature_configuration = feature_configuration,
    )
    env = cc_common.get_environment_variables(
        feature_configuration = feature_configuration,
        action_name = ACTION_NAMES.cpp_link_executable,
        variables = variables,
    )

    link_arguments = cc_common.get_memory_inefficient_command_line(
        feature_configuration = feature_configuration,
        action_name = ACTION_NAMES.cpp_link_executable,
        variables = variables,
    )

    system_libs = []
    for x in link_arguments:
        if x.startswith("-Wl,"):
            args = x.split(",")[1:]
            if args == ["-pie"]:
                # Skip -pie because some tests link shared libs libs,
                # assume they will add it anyways
                continue
            for y in args:
                system_libs.append("-Xlinker")
                system_libs.append(y)
        else:
            system_libs.append(x)

    return linker_driver, system_libs, env, cc_toolchain

def _runtime_link_files(ctx, cc_toolchain):
    """Toolchain files a test reads when it links Mojo while running.

    Derived by subtraction rather than by listing tools: everything the
    toolchain declares, minus the sysroot files only a compile reads. Naming
    the tools instead means every tool the link path reaches indirectly -- the
    driver script, the clang it execs, the resource directory compiler-rt
    lives in -- is one someone has to remember, and a missing one surfaces at
    test runtime as a link or spawn failure far from here.

    The two halves overlap (usr/lib is in both), so a file is dropped only
    when the compile half claims it and the link half does not.
    """
    link = {f: None for f in ctx.attr._sysroot_link_files[DefaultInfo].files.to_list()}
    compile_only = {
        f: None
        for f in ctx.attr._sysroot_compile_files[DefaultInfo].files.to_list()
        if f not in link
    }
    return depset([f for f in cc_toolchain.all_files.to_list() if f not in compile_only])

def _mojo_test_environment_implementation(ctx):
    toolchain = ctx.toolchains["@rules_mojo//:toolchain_type"]
    mojo_toolchain = toolchain.mojo_toolchain_info

    # The driver plugins Mojo tests get from the toolchain, so Python tests on
    # the same platform load the same ones.
    driver_plugins = resolve_env(mojo_toolchain.preprocessed_runtime_env, is_runtime = True).get("MODULAR_DRIVER_PLUGINS", "")
    driver_plugin_runfiles = ctx.runfiles(files = mojo_toolchain.extra_runfiles)

    # A test that compiles Mojo while it runs gets the environment that the
    # toolchain gives Mojo build actions. Test macros name
    # MODULAR_COMPILER_PLUGINS on every target, so it needs a value even when
    # the toolchain sets none.
    build_env = {"MODULAR_COMPILER_PLUGINS": ""} | resolve_env(mojo_toolchain.preprocessed_build_env, is_runtime = True)

    dep_import_paths, transitive_mojodeps, data_ccdeps = collect_mojoinfo(ctx.attr.data)
    if not transitive_mojodeps:
        # A test without Mojo deps gets only the files that `build_env` names.
        # The toolchain's build tools would add the Mojo compiler to every
        # Python test.
        build_env_runfiles = ctx.runfiles(files = [
            piece
            for pieces in mojo_toolchain.preprocessed_build_env.values()
            for piece in pieces
            if type(piece) == "File"
        ])
        return [
            CcInfo(),  # Requirement of py_test
            PyInfo(transitive_sources = depset()),  # Requirement of py_test
            DefaultInfo(runfiles = driver_plugin_runfiles.merge(build_env_runfiles)),
            platform_common.TemplateVariableInfo(build_env | {
                "COMPILER_RT_PATH": "",
                "COMPUTED_IMPORT_PATH": "",
                "COMPUTED_LIBS": "",
                "LLD_PATH": "",
                "MODULAR_DRIVER_PLUGINS": driver_plugins,
                "MOJO_BINARY_PATH": "",
                "MOJO_LINKER_DRIVER": "",
                "MOJO_LINKER_SYSTEM_LIBS": "",
            }),
        ]

    # The import_paths when used as runfiles like this differs from the standard ones
    # `import_path` is the package's root relative to its own directory, so a
    # namespace package, whose name is the directory holding it, resolves from
    # the directory above. Taking the dirname alone would hide it.
    import_paths = sets.make()
    for entry in dep_import_paths.to_list():
        pkg = entry.package
        directory = paths.dirname(pkg.short_path if ctx.attr.short_path else pkg.path)
        sets.insert(import_paths, paths.normalize(paths.join(directory, entry.import_path)))

    transitive_runfiles = []
    for target in ctx.attr.data:
        transitive_runfiles.append(target[DefaultInfo].default_runfiles)

    shared_libs = []
    transitive_files = [depset([mojo_toolchain.lld])] + mojo_toolchain.build_tools
    compilerrt = None
    cc_deps = mojo_toolchain.implicit_deps + ([ctx.attr._link_extra_lib] if ctx.attr._link_extra_lib else [])
    for lib in cc_deps:
        if CcInfo not in lib:
            continue

        for linker_input in lib[CcInfo].linking_context.linker_inputs.to_list():
            for library in linker_input.libraries:
                transitive_files.append(depset([library.dynamic_library]))

                if "CompilerRT" in lib.label.name:
                    compilerrt = library.dynamic_library

                path = library.dynamic_library.path
                if ctx.attr.short_path:
                    path = library.dynamic_library.short_path

                shared_libs.append(path)
                shared_libs.append("-Xlinker,-rpath,-Xlinker,{}".format(paths.dirname(path)))

    # Cc libraries reached through the Mojo dependency graph rather than the
    # toolchain: CompilerRT comes in via `std`, and the AsyncRT bindings via
    # `max`, so they arrive as ccdeps of the mojo deps that need them.
    for linker_input in data_ccdeps.linking_context.linker_inputs.to_list():
        for library in linker_input.libraries:
            if not library.dynamic_library:
                continue

            transitive_files.append(depset([library.dynamic_library]))

            # Matched on the library rather than the target name, because these
            # arrive through a merged CcInfo that no longer carries labels.
            if "KGENCompilerRTShared" in library.dynamic_library.basename:
                compilerrt = library.dynamic_library

            path = library.dynamic_library.path
            if ctx.attr.short_path:
                path = library.dynamic_library.short_path

            shared_libs.append(path)
            shared_libs.append("-Xlinker,-rpath,-Xlinker,{}".format(paths.dirname(path)))

    if not compilerrt:
        fail("CompilerRT library not found")

    # NOTE: env should probably be used here but can't be passed through directly, right now it is only ZERO_AR_DATE
    linker_driver, system_libs, _, cc_toolchain = _extract_linker_variables(ctx)
    if ctx.attr.short_path:
        linker_driver = linker_driver.replace("external/", "../")
    new_system_libs = []
    for lib in system_libs:
        # This is only for cross compilation, which doesn't happen in the test
        if lib.startswith("-resource-dir="):
            continue

        # Escape $ORIGIN otherwise it will fail later
        lib = lib.replace("$ORIGIN", "$$ORIGIN")

        if ctx.attr.short_path:
            new_system_libs.append(lib.replace("external/", "../"))
        else:
            new_system_libs.append(lib)

    return [
        CcInfo(),  # Requirement of py_test
        PyInfo(transitive_sources = depset()),  # Requirement of py_test
        DefaultInfo(
            runfiles = ctx.runfiles(
                transitive_files = depset(transitive = [transitive_mojodeps] + transitive_files +
                                                       [_runtime_link_files(ctx, cc_toolchain)]),
            ).merge_all(transitive_runfiles + [driver_plugin_runfiles]),
        ),
        platform_common.TemplateVariableInfo(build_env | {
            # CompilerRT is no longer an implicit dep, so it is only present for
            # targets that actually reach it. Always define the variable --
            # consumers expand $(COMPILER_RT_PATH) unconditionally, and an
            # undefined template variable is an error rather than an empty
            # string.
            "COMPILER_RT_PATH": (
                (compilerrt.short_path if ctx.attr.short_path else compilerrt.path) if compilerrt else ""
            ),
            "COMPUTED_IMPORT_PATH": ",".join(sorted(sets.to_list(import_paths))),
            "COMPUTED_LIBS": ",".join(sorted(shared_libs)),
            "LLD_PATH": mojo_toolchain.lld.short_path if ctx.attr.short_path else mojo_toolchain.lld.path,
            "MODULAR_DRIVER_PLUGINS": driver_plugins,
            "MOJO_BINARY_PATH": mojo_toolchain.mojo.short_path if ctx.attr.short_path else mojo_toolchain.mojo.path,
            "MOJO_LINKER_DRIVER": linker_driver,
            "MOJO_LINKER_SYSTEM_LIBS": ",".join(new_system_libs),
        }),
    ]

mojo_test_environment = rule(
    implementation = _mojo_test_environment_implementation,
    attrs = {
        "short_path": attr.bool(default = True),
        "data": attr.label_list(
            providers = [MojoInfo],
        ),
        "_sysroot_compile_files": attr.label(
            doc = "Sysroot files a compile reads; a runtime link does not stage these.",
            default = "//bazel/internal/cc-toolchain:sysroot_compile_files",
        ),
        "_sysroot_link_files": attr.label(
            doc = "Sysroot files a link reads, kept even where the compile half also claims them.",
            default = "//bazel/internal/cc-toolchain:sysroot_link_files",
        ),
        "_link_extra_lib": attr.label(
            default = "@bazel_tools//tools/cpp:link_extra_lib",
            providers = [CcInfo],
        ),
    },
    toolchains = use_cpp_toolchain() + [
        "@bazel_tools//tools/test:default_test_toolchain_type",
        "@rules_mojo//:toolchain_type",
    ],
    fragments = ["cpp"],
)
