"""Minimal py_binary wrapper that wires mojo_deps into runfiles.

A trimmed copy of `@@//oss/modular/bazel/internal:modular_py_binary.bzl` —
just the bits we need to give the kbench Python harness access to mojo
.mojoc artifacts via `$(COMPUTED_IMPORT_PATH)`. Uses `@@//`
labels throughout so the macro can be invoked from inside the plugin
module without bzlmod resolving the bare `@` to the plugin repo.

Skips mypy aspect, venv generation, repl, and pydeps_test — none of
which we need for the benchmark driver. Add them back if a future Dragonfly
py_binary wants them.
"""

load("@rules_python//python:defs.bzl", "py_binary")
load("//bazel:api.bzl", "collect_transitive_mojoinfo", "mojo_test_environment")
load(
    "//bazel/internal:config.bzl",  # buildifier: disable=bzl-visibility
    "RUNTIME_SANITIZER_DATA",
    "runtime_sanitizer_env",
)

def dragonfly_py_binary(
        name,
        srcs,
        main = None,
        env = {},
        data = [],
        deps = [],
        mojo_deps = [],
        imports = [],
        tags = [],
        testonly = False,
        target_compatible_with = [],
        **kwargs):
    """py_binary with mojo runfile wiring matching modular_py_binary's contract.

    Args:
        name: Target name for the produced py_binary plus its
            `<name>.mojo_test_env` / `<name>.mojo_deps` helper targets.
        srcs: Python sources for the binary. Must include the `main`
            entry file unless `main` comes in via `deps`.
        main: Optional name of the entry Python file (defaults to
            `srcs[0]`).
        env: Extra environment variables for the binary. Merged on top
            of the mojo runfile env vars (`MODULAR_MOJO_MAX_*`).
        data: Runtime data deps; combined with the per-target
            `mojo_test_env` target so kbench's subprocess can find shipped
            `.mojoc` artifacts.
        deps: Python deps. Standard `py_binary` semantics.
        mojo_deps: `mojo_library` targets
            whose import paths should land in the binary's runfiles.
        imports: Python import paths to add to `sys.path`. Forwarded to
            `py_binary` unchanged.
        tags: Bazel tags. `no-pydeps` is appended automatically.
        testonly: Standard Bazel `testonly` flag.
        target_compatible_with: Constraints the produced binary must
            satisfy. Forwarded to all helper targets too.
        **kwargs: Forwarded verbatim to the underlying `py_binary`.
    """
    mojo_test_env_name = name + ".mojo_test_env"
    transitive_mojo_deps = name + ".mojo_deps"

    collect_transitive_mojoinfo(
        name = transitive_mojo_deps,
        deps_to_scan = deps,
        target_compatible_with = target_compatible_with,
        testonly = testonly,
    )

    mojo_test_environment(
        name = mojo_test_env_name,
        data = mojo_deps + [transitive_mojo_deps],
        short_path = True,
        target_compatible_with = target_compatible_with,
        testonly = testonly,
    )

    extra_env = {
        "PYTHONUNBUFFERED": "set",
        "MODULAR_MOJO_MAX_COMPILERRT_PATH": "$(COMPILER_RT_PATH)",
        "MODULAR_MOJO_MAX_DRIVER_PATH": "$(MOJO_BINARY_PATH)",
        "MODULAR_MOJO_MAX_IMPORT_PATH": "$(COMPUTED_IMPORT_PATH)",
        "MODULAR_MOJO_MAX_LINKER_DRIVER": "$(MOJO_LINKER_DRIVER)",
        "MODULAR_MOJO_MAX_LLD_PATH": "$(LLD_PATH)",
        "MODULAR_MOJO_MAX_SHARED_LIBS": "$(COMPUTED_LIBS)",
        "MODULAR_MOJO_MAX_SYSTEM_LIBS": "$(MOJO_LINKER_SYSTEM_LIBS)",
    } | runtime_sanitizer_env()

    py_binary(
        name = name,
        srcs = srcs,
        main = main,
        data = RUNTIME_SANITIZER_DATA + [mojo_test_env_name] + data,
        deps = deps + ["//bazel/internal:bazel_sitecustomize"],
        # env_for_available_tools() from oss/modular/bazel/internal:config.bzl
        # is intentionally NOT included: it uses bare-`@` select keys that
        # don't resolve from the plugin module (`@plugin+`). The kbench
        # subprocess only needs the MODULAR_MOJO_MAX_* vars below.
        env = extra_env | env,
        toolchains = ["//bazel/internal:current_gpu_toolchain", mojo_test_env_name],
        imports = imports,
        tags = tags + ["no-pydeps"],
        testonly = testonly,
        target_compatible_with = target_compatible_with,
        **kwargs,
    )
