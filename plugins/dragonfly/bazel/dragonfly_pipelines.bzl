"""`dragonfly_pipelines` — the MAX `pipelines` entrypoint wired for the QAIC backend.

`bazel run //plugins/dragonfly/max/pipelines:dragonfly_pipelines -- generate ...` runs the same
CLI as `@@//max/python/max/_entrypoints:pipelines`, but with the
`MODULAR_MOJO_MAX_*` toolchain env vars pointed at the QAIC mojo packages
(adding `qaic_std`, `qaic_sdk` and the QAIC builtin kernels). Without this,
the graph compiler compiles architecture-embedded QAIC kernel sources against
the bundled base packages and they fail with API mismatches
(`compile_function` overload no-match, unknown `unrolled_acc`, etc.).

The mechanism mirrors `dragonfly_py_test`: `dragonfly_py_binary` runs the pipelines
`main` under a per-target `mojo_test_environment` whose `data` lists the QAIC
mojo packages, so `$(COMPUTED_IMPORT_PATH)` resolves to the QAIC packages. The
binary's own `env` overrides the inherited environment, so a manual
`MODULAR_MOJO_MAX_IMPORT_PATH` export does not work — the value has to come
from the make-var here.

`dragonfly_serve_bench` is a sibling for benchmark drivers that spawn that server
from their own runfiles; it lives here because it reuses the same mojopkg list
and plugin env. Macros that spawn the server take its label as `serve_bin`, so
a caller can point them at a binary that carries more architectures.
"""

load("//bazel:api.bzl", "modular_py_test", "requirement")
load(
    "//plugins/dragonfly/bazel:dragonfly_driver_plugin.bzl",
    "DRAGONFLY_DRIVER_PLUGIN_DATA",
    "DRAGONFLY_DRIVER_PLUGIN_ENV",
)
load("//plugins/dragonfly/bazel:dragonfly_graph_blobs.bzl", "DRAGONFLY_GRAPH_BLOB_ENV")
load("//plugins/dragonfly/bazel:dragonfly_image.bzl", "DRAGONFLY_CONTAINER_IMAGE")
load("//plugins/dragonfly/bazel:dragonfly_py_binary.bzl", "dragonfly_py_binary")
load("//plugins/dragonfly/bazel:qaic_device.bzl", "qaic_device_exec_properties")

# Mirror `@mojo//:mojo.bzl`'s `PROD_MOJOPKGS` (the base pipelines binary's
# `mojo_deps`) but add `qaic_std` and `qaic_sdk`. Order is irrelevant:
# `mojo_test_environment` sorts the computed import path.
#
# `PROD_MOJOPKGS`'s `//Kernels/...` packages are all omitted: they back GPU ops
# QAIC never runs, and the graph compiler treats `//Kernels/lib/graph_compiler`
# (the package that imports them) as optional, so leaving them out costs those
# ops rather than the whole kernel registry.
QAIC_PROD_MOJOPKGS = [
    "//plugins/dragonfly/max/kernels/src/builtin_kernels:qaic",
    "//plugins/dragonfly/qaic_plugin/mojo/qaic_max",
    "//plugins/dragonfly/qaic_plugin/mojo/qaic_std",
    "//plugins/dragonfly/qaic_sdk",
    "@mojo//:std",
    "//max:max_mojo",
    "//max:kv_cache",
    "//max:layout",
    "//max:linalg",
    "//max:nn",
    "//max:shmem",
    "//max:quantization",
    "//max:extensibility",
    "//max:builtin_primitives",
    "//max:builtin_kernels",
    "//max:weights_registry",
    "//max:internal_utils",
    "//max:comm",
    "//max:state_space",
    "//max:pipeline",
    "//max:structured_kernels",
    "//max:_cublas",
    "//max:_cufft",
    "//max:_cudnn",
    "//max:_rocblas",
    "//max:_miopen",
]

# Runtime data every plugin-side binary needs in its runfiles.
DRAGONFLY_PLUGIN_DATA = [
    "//plugins/dragonfly/Mojo:mojo-compiler-plugin",
] + DRAGONFLY_DRIVER_PLUGIN_DATA

_DEFAULT_SERVE_BIN = "//plugins/dragonfly/max/pipelines:dragonfly_pipelines"

DRAGONFLY_TAGS = ["qaic", "no-sandbox", "manual"]

# Plugin runtime env mirroring `dragonfly_py_test._COMMON_ENV`: the driver/compiler
# plugin `.so`s, the QAIC SDK lib, and the real memory manager.
DRAGONFLY_PLUGIN_ENV = {
    "LD_LIBRARY_PATH": "/opt/qti-aic/dev/lib/x86_64",
    "MODULAR_COMPILER_PLUGINS": "./$(rootpath //plugins/dragonfly/Mojo:mojo-compiler-plugin)",
    "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_ONLY": "false",
    "QAIC_LIB_PATH": "/opt/qti-aic/dev/lib/x86_64/libQAic.so",
} | DRAGONFLY_DRIVER_PLUGIN_ENV | DRAGONFLY_GRAPH_BLOB_ENV

def dragonfly_pipelines(
        name,
        main = "dragonfly_pipelines_main.py",
        deps = [],
        data = [],
        env = {},
        **kwargs):
    """The `pipelines` CLI wired for the QAIC toolchain + plugins.

    Args:
        name: Target name for the produced `py_binary`.
        main: The entry Python file, or a label of it from another package.
        deps: Extra Python deps appended to the pipelines entrypoint deps.
        data: Extra runtime data deps appended to the common set.
        env: Extra env vars merged on top of the plugin env.
        **kwargs: Forwarded verbatim to `dragonfly_py_binary`.
    """
    dragonfly_py_binary(
        name = name,
        srcs = [main],
        main = main,
        mojo_deps = QAIC_PROD_MOJOPKGS,
        data = DRAGONFLY_PLUGIN_DATA + data,
        env = DRAGONFLY_PLUGIN_ENV | env,
        exec_properties = {
            "container-image": DRAGONFLY_CONTAINER_IMAGE,
        },
        target_compatible_with = ["//plugins/dragonfly:has_dragonfly"],
        tags = DRAGONFLY_TAGS,
        deps = [
            "//max/python/max/_entrypoints",
            "//max/python/max/_entrypoints:_pipelines",
            "//max/python/max:_core",
            "//max/python/max/benchmark:benchmark_serving_lib",
            "//max/python/max/pipelines",
            # `glm5_next_qaic.arch` imports the in-repo GLM reasoning and tool
            # parsers for their registration side effect. The Dragonfly architecture
            # package is loaded from the checkout at run time, so its imports
            # resolve against this binary's runfiles.
            "//max/python/max/pipelines/architectures/glm5_next",
            # `deepseekV41_qaic.arch` takes the DeepSeek-V4.1 chat tokenizer
            # and its reasoning and tool parsers from the GPU package, the
            # same way.
            "//max/python/max/pipelines/architectures/deepseekV41",
            "//max/python/max/pipelines/context",
            "//max/python/max/profiler",
            "//max/python/max/serve:config",
            "//max/python/max/serve/telemetry",
            "//plugins/dragonfly/max/pipelines:dragonfly_driver_plugins",
            # `--custom-architectures` loads the Dragonfly architectures from their
            # source directory, outside bazel's deps, so the model-agnostic
            # helpers they import must already be on the import path.
            "//plugins/dragonfly/max/collectives",
            "//plugins/dragonfly/max/kv_cache",
        ] + deps,
        **kwargs,
    )

def dragonfly_py_tool(
        name,
        srcs,
        main,
        deps = [],
        data = [],
        env = {},
        profiler = False,
        serve_bin = _DEFAULT_SERVE_BIN,
        **kwargs):
    """A plugin-side driver that loads models in-process and may spawn the server.

    Carries the same `mojo_deps`, plugin data and env as `dragonfly_pipelines`.
    `DRAGONFLY_SERVE_BIN` points at the server binary for drivers that spawn it.

    Args:
        name: Target name for the produced `py_binary`.
        srcs: Python sources, including `main`.
        main: The entry Python file.
        deps: Extra Python deps appended to the common set.
        data: Extra runtime data deps appended to the common set.
        env: Extra env vars merged on top of the plugin env.
        profiler: Adds the MAX profiler plugin, so that a child process can
            capture a device trace through the `MODULAR_MAX_DEBUG_PROFILING_*`
            knobs. The plugin export leaves the profiler out, so only targets
            that the export also leaves out may set it.
        serve_bin: The `dragonfly_pipelines` binary that `DRAGONFLY_SERVE_BIN` names.
        **kwargs: Forwarded verbatim to `dragonfly_py_binary`.
    """
    profiler_data = []
    profiler_env = {}
    if profiler:
        profiler_data = ["//max/internal/profiler:MAXProfilerPlugin"]
        profiler_env = {
            "MODULAR_PROFILER_PLUGIN": "./$(rootpath //max/internal/profiler:MAXProfilerPlugin)",
        }
    dragonfly_py_binary(
        name = name,
        srcs = srcs,
        main = main,
        mojo_deps = QAIC_PROD_MOJOPKGS,
        data = [serve_bin] + profiler_data + DRAGONFLY_PLUGIN_DATA + data,
        env = DRAGONFLY_PLUGIN_ENV | {
            "DRAGONFLY_SERVE_BIN": "./$(rootpath %s)" % serve_bin,
        } | profiler_env | env,
        exec_compatible_with = ["//plugins/dragonfly:has_dragonfly"],
        target_compatible_with = ["//plugins/dragonfly:has_dragonfly"],
        tags = DRAGONFLY_TAGS,
        imports = ["."],
        deps = [
            "//max/python/max/_entrypoints",
            "//max/python/max/_entrypoints:_pipelines",
            "//max/python/max:_core",
            "//max/python/max/driver",
            "//max/python/max/pipelines",
            "//max/python/max/pipelines/context",
            "//max/python/max/profiler",
            "//plugins/dragonfly/max/collectives",
            "//plugins/dragonfly/max/kv_cache",
            "//plugins/dragonfly/python/dragonfly_profiler",
        ] + deps,
        **kwargs,
    )

def dragonfly_serve_bench(
        name,
        deps = [],
        data = [],
        env = {},
        serve_bin = _DEFAULT_SERVE_BIN,
        **kwargs):
    """Serving sweep driver that spawns `dragonfly_pipelines` from its own runfiles.

    Args:
        name: Target name for the produced `py_binary`.
        deps: Extra Python deps appended to the common set.
        data: Extra runtime data deps appended to the common set.
        env: Extra env vars merged on top of the plugin env.
        serve_bin: The `dragonfly_pipelines` binary that the driver spawns.
        **kwargs: Forwarded verbatim to `dragonfly_py_binary`.
    """

    # The driver carries the same `mojo_deps` and plugin `env` as the server it
    # spawns. Bazel applies a target's `env` only when bazel itself launches
    # that target, so a `dragonfly_pipelines` exec'd from a sibling's runfiles gets
    # none of its own. The driver's `sitecustomize` absolutizes these values
    # against the driver's runfiles at interpreter startup, and the child
    # inherits the resolved paths through `os.environ`.
    dragonfly_py_binary(
        name = name,
        srcs = [
            "dragonfly_serve_bench.py",
            "_corpus.py",
            "_server.py",
            "_verdict.py",
        ],
        main = "dragonfly_serve_bench.py",
        mojo_deps = QAIC_PROD_MOJOPKGS,
        data = [serve_bin] + DRAGONFLY_PLUGIN_DATA + data,
        env = DRAGONFLY_PLUGIN_ENV | {
            "DRAGONFLY_SERVE_BIN": "./$(rootpath %s)" % serve_bin,
        } | env,
        exec_compatible_with = ["//plugins/dragonfly:has_dragonfly"],
        target_compatible_with = ["//plugins/dragonfly:has_dragonfly"],
        tags = DRAGONFLY_TAGS,
        # Puts the driver's own package dir on `sys.path` so its sibling
        # modules import as top-level names, matching `kbench_dragonfly`.
        imports = ["."],
        deps = [
            "//max/python/max/benchmark:benchmark_serving_lib",
            # Direct, though benchmark_serving_lib already brings it in
            # transitively: dragonfly_serve_bench imports `Backend` from it by name,
            # and pydeps wants the dep spelled where the import is.
            "//max/python/max/benchmark/benchmark_shared:backend_names",
            # Resolves the architecture package's runfiles path under a bazel
            # test; unused but still imported (see `_resolve_arch_dir`) under
            # `bazel run`, so this binary needs it too.
            "@rules_python//python/runfiles",
            requirement("click"),
            requirement("datasets"),
            requirement("psutil"),
            requirement("requests"),
            requirement("transformers"),
        ] + deps,
        **kwargs,
    )

def dragonfly_serve_sweep_test(
        name,
        args,
        env = {},
        deps = [],
        data = [],
        arch_data = [],
        serve_bin = _DEFAULT_SERVE_BIN,
        **kwargs):
    """One point (or small matrix) of the serving sweep, run as a `py_test`.

    Reuses `dragonfly_serve_bench`'s sources and the same mojo/plugin wiring
    `dragonfly_pipelines` needs, through `modular_py_test` instead of a `py_binary`,
    so the sweep runs under `bazel test` like any other dragonfly `py_test`,
    rather than only via `bazel run` on an interactive box.

    The actual entry point is the tiny `_run_serve_sweep.py`, shared by every
    target this macro produces: it reads `args` back out of
    `DRAGONFLY_SWEEP_ARGS_JSON` and calls `dragonfly_serve_bench.main` with it, so one
    driver file covers every point in the matrix instead of a hand-written
    copy per model/config.

    Args:
        name: Target name for the produced `py_test`.
        args: `dragonfly_serve_bench` CLI arguments for this point, as a flat list
            of strings (e.g. `["--ctx", "4096", "--concurrency", "1"]`).
            JSON-encoded into `DRAGONFLY_SWEEP_ARGS_JSON` rather than shell-joined,
            so an intentionally empty value (`--draft-model ""`, for plain
            decode) round-trips instead of being silently dropped.
            A run's `--test_arg` values follow these, so they can override
            one, e.g. `--test_arg=--concurrency --test_arg=1`.
        env: Extra env vars (e.g. `QAIC_DEVICE_COUNT`), merged on top of the
            plugin env.
        deps: Extra Python deps appended to the common set.
        data: Extra runtime data deps appended to the common set.
        arch_data: The architecture packages the server loads.
            `--custom-architectures` loads a package from a filesystem path
            outside bazel's dependency graph. A `bazel test` has no checkout on
            disk, so the test ships the packages as data and
            `dragonfly_serve_bench._resolve_arch_dir` finds them through the
            runfiles API.
        serve_bin: The `dragonfly_pipelines` binary that the sweep spawns.
        **kwargs: Forwarded verbatim to `modular_py_test` (e.g. `timeout`).
    """
    modular_py_test(
        name = name,
        srcs = [
            "dragonfly_serve_bench.py",
            "_corpus.py",
            "_server.py",
            "_run_serve_sweep.py",
            "_verdict.py",
        ],
        main = "_run_serve_sweep.py",
        mojo_deps = QAIC_PROD_MOJOPKGS,
        data = [serve_bin] + DRAGONFLY_PLUGIN_DATA + arch_data + data,
        env = DRAGONFLY_PLUGIN_ENV | {
            "DRAGONFLY_SERVE_BIN": "./$(rootpath %s)" % serve_bin,
            "DRAGONFLY_SWEEP_ARGS_JSON": json.encode(args),
            # A test host may have no network egress. Without this the
            # server's OTel metrics/trace exporters retry a POST to
            # the telemetry endpoint on every flush for the test's whole
            # duration -- each one a `socket.gaierror` -- which floods
            # `serve.log` badly enough to push an actual request failure's
            # traceback out of `_server.dump_log`'s tail window.
            "OTEL_SDK_DISABLED": "true",
        } | env,
        exec_properties = qaic_device_exec_properties(env),
        exec_compatible_with = ["//plugins/dragonfly:has_dragonfly"],
        target_compatible_with = ["//plugins/dragonfly:has_dragonfly"],
        tags = DRAGONFLY_TAGS,
        imports = ["."],
        deps = [
            "//max/python/max/benchmark:benchmark_serving_lib",
            "//max/python/max/benchmark/benchmark_shared:backend_names",
            # Direct, for the same reason as backend_names above: pydeps wants
            # a dep declared where the import is, and `modular_py_test` (unlike
            # `dragonfly_py_binary`, which carries `no-pydeps`) actually enforces it
            # -- `dragonfly_serve_bench.py` imports `server_metrics`/`metrics`
            # (ParsedMetrics, compute_metrics_delta, fetch_and_parse_metrics,
            # TextGenAggregates) directly, by name, not just transitively.
            # `modular_py_test` already adds `@rules_python//python/runfiles`
            # (unlike `dragonfly_py_binary`, which is why `dragonfly_serve_bench` above
            # lists it explicitly) -- adding it again here duplicates the
            # label and fails the build.
            "//max/python/max/benchmark/benchmark_shared",
            requirement("click"),
            requirement("datasets"),
            requirement("psutil"),
            requirement("requests"),
            requirement("transformers"),
        ] + deps,
        **kwargs,
    )
