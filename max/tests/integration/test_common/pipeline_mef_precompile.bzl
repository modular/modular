"""A build action that precompiles a whole pipeline's graphs to reusable MEFs.

The sibling of ``mef_precompile.bzl``: that one suits a test that builds its own
``max.graph.Graph`` and can hand a builder to a producer, this one suits a test
that drives a *pipeline* (a `max generate` / `max serve` CLI test, say) and so
never sees the graphs. A CPU build action runs the pipeline under MAX's
virtual-device knobs with ``--export-mefs`` pointed at a declared output
directory, which makes every graph the pipeline compiles land there as a MEF plus
a manifest. The GPU consumer passes the same directory to ``--precompiled-mefs``
and initializes those artifacts instead of compiling.

Note this is *not* the MEF cache. Reusing artifacts by path avoids matching a
compile key that covers the host CPU target, kernel-package contents and the
build configuration -- none of which agree between a build action and a test --
and a graph with no artifact raises rather than silently falling back to a full
recompile. The consumer still has to build the same graphs, so config the
pipeline derives from device memory must be pinned on both sides.

The consumer has to pass ``--no-precompiled-mefs-verify-body`` as well. The
record compiles under virtual devices, so the graphs it builds carry a
compile-only memory plan and weight staging; the program it produces is the one
the run needs, but the graph text is not the text a run with real devices
builds. The name-and-signature match is what says the artifact is the right
one here, and the consuming test's assertions say it runs.

Public API:

- ``precompiled_pipeline_mefs(name, producer, ...)``: the macro a test calls.
  The arch to compile for comes from the mojo toolchain, so the call site names
  neither it nor the host-CPU target.

The rule reuses the ``precompile_pipeline.bzl`` recipe: a ``py_binary``'s ``env``
block carries the ``MODULAR_MOJO_MAX_*`` kernel-import vars only under ``bazel
run``/``test``, never when exec'd as a build tool, so read the binary's
``RunEnvironmentInfo`` and re-inject it, then ``cd`` into the runfiles tree so
those short_path vars resolve.
"""

load("//bazel/internal:mojo_targets.bzl", "mojo_targets_from_toolchain")  # buildifier: disable=bzl-visibility

def _precompiled_pipeline_mefs_impl(ctx):
    mef_dir = ctx.actions.declare_directory(ctx.attr.name + "_mefs")

    targets = mojo_targets_from_toolchain(ctx)
    target = targets.accelerator
    cpu_target = targets.cpu_target

    # A pipeline compiles for an accelerator or not at all, so say so here
    # rather than hand the producer an empty target and let it fail
    # confusingly. A target gated to a GPU lane never reaches this.
    if not target:
        fail(
            "the mojo toolchain names no target accelerator, so there is " +
            "nothing to precompile for; gate this target to a GPU lane",
        )

    binary = ctx.attr.producer[DefaultInfo].files_to_run
    env = dict(ctx.attr.producer[RunEnvironmentInfo].environment)

    # The pipeline is named by HuggingFace repo id, so the producer has to
    # resolve the model's config and weights -- but a build action must not
    # reach the network to do it, and the build platforms rightly run with
    # `dockerNetwork = off`. The executors mount the shared HuggingFace cache
    # read-only at the default location, and a flag set names an explicit
    # revision, so offline mode resolves straight to that snapshot. Same bargain
    # as the sibling rule in `precompile_pipeline.bzl`; a machine whose cache is
    # missing the pinned revision has to populate it before building this.
    env["HF_HUB_OFFLINE"] = "1"

    args = ctx.actions.args()
    args.add(binary.executable)
    args.add(mef_dir.path)
    args.add("--target")
    args.add(target)
    args.add("--cpu-target")
    args.add(cpu_target)
    args.add_all(ctx.attr.producer_args)

    # The binary's env vars hold short_path values that resolve relative to the
    # runfiles root, but a build action's CWD is the execroot: absolutize the
    # output path up front, point MODULAR_DERIVED_PATH at a throwaway scratch dir
    # (MAX's compile caches land there rather than in a declared output), then cd
    # into the runfiles dir before running.
    ctx.actions.run_shell(
        command = """\
set -e
EXE="$PWD/$1"; shift
OUT="$PWD/$1"; shift
export MODULAR_DERIVED_PATH="$PWD/pipeline_mef_scratch"
mkdir -p "$MODULAR_DERIVED_PATH"
cd "${EXE}.runfiles/_main"
"$EXE" --out "$OUT" "$@"
""",
        arguments = [args],
        tools = [binary],
        use_default_shell_env = True,
        env = env,
        outputs = [mef_dir],
        mnemonic = "PrecompilePipelineMefs",
        progress_message = "Precompiling pipeline MEFs %{output}",
    )

    return [DefaultInfo(files = depset([mef_dir]))]

_precompiled_pipeline_mefs = rule(
    doc = "Compiles a pipeline's graphs to MEFs as a CPU build action.",
    implementation = _precompiled_pipeline_mefs_impl,
    attrs = {
        "producer": attr.label(
            mandatory = True,
            executable = True,
            # Target config rather than the usual CFG_WORKAROUND exec config, so
            # the artifacts are built by the same toolchain and kernel packages
            # the consumer runs with. Consumer platforms here are linux-x86_64,
            # which the build workers are too, so the binary still runs.
            cfg = "target",
            doc = "A modular_py_binary that runs a pipeline with the " +
                  "consumer's flags. Takes --out, --target and --cpu-target.",
        ),
        "producer_args": attr.string_list(
            doc = "Extra arguments for the producer, naming which pipeline " +
                  "configuration to compile for.",
        ),
    },
    toolchains = [
        "@rules_mojo//:toolchain_type",
    ],
)

def precompiled_pipeline_mefs(
        name,
        producer,
        producer_args = [],
        testonly = True,
        **kwargs):
    """Precompiles a pipeline's graphs to MEFs on a CPU build action.

    The consumer test depends on ``:name`` via ``data``, reads
    ``$(rootpath :name)`` out of its environment, and passes it to the pipeline
    as ``--precompiled-mefs``.

    Args:
        name: Target name; produces a ``<name>_mefs`` directory of MEFs plus a
            ``manifest.json``.
        producer: A modular_py_binary that runs the pipeline (label).
        producer_args: Extra arguments for the producer, naming which pipeline
            configuration to compile for.
        testonly: Whether the target is test-only. Defaults to ``True``.
        **kwargs: Common attrs (visibility, tags, target_compatible_with, ...).
    """
    _precompiled_pipeline_mefs(
        name = name,
        producer = producer,
        producer_args = producer_args,
        testonly = testonly,
        **kwargs,
    )
