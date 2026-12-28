"""Exposes targets' runfiles as default outputs."""

def _runfiles_files_impl(ctx):
    return [DefaultInfo(files = depset(transitive = [
        src[DefaultInfo].default_runfiles.files
        for src in ctx.attr.srcs
    ]))]

runfiles_files = rule(
    implementation = _runfiles_files_impl,
    doc = """Forwards the runfiles of `srcs` as this target's default outputs.

    `bazel build` with --remote_download_outputs=toplevel downloads a top-level
    target's default outputs but not its runfiles. A shared library's dynamic
    deps are runfiles, so a non-bazel consumer that builds a library and loads
    it from bazel-bin also needs this target built to find them.
    """,
    attrs = {
        "srcs": attr.label_list(mandatory = True),
    },
)
