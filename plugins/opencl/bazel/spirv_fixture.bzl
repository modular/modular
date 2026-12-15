"""Compiles a hand-written LLVM IR test fixture to SPIR-V."""

def _spirv_fixture_impl(ctx):
    ext = {"asm": ".spvasm", "obj": ".spv"}[ctx.attr.filetype]
    out = ctx.actions.declare_file(ctx.file.src.basename.removesuffix(".ll") + ext)
    args = ctx.actions.args()
    args.add("-mtriple=spirv64-unknown-unknown")

    # The plugin emits through the legacy codegen pass manager, so the
    # fixtures do too, even where LLVM defaults SPIR-V to the new one.
    args.add("-enable-new-pm=0")
    args.add("-filetype=" + ctx.attr.filetype)
    args.add("-o", out)
    args.add(ctx.file.src)
    ctx.actions.run(
        executable = ctx.executable._llc,
        arguments = [args],
        inputs = [ctx.file.src],
        outputs = [out],
        mnemonic = "SpirvLlc",
        progress_message = "Compiling %{input} to SPIR-V",
    )
    return [DefaultInfo(files = depset([out]))]

spirv_fixture = rule(
    implementation = _spirv_fixture_impl,
    doc = "Compiles one `.ll` file with spirv-llc to `<basename>.spv`, or `.spvasm` for `filetype = \"asm\"`.",
    attrs = {
        "filetype": attr.string(
            default = "obj",
            values = ["asm", "obj"],
        ),
        "src": attr.label(
            allow_single_file = [".ll"],
            mandatory = True,
        ),
        # llc with LLVM's optional SPIR-V target registered.
        "_llc": attr.label(
            default = "//plugins/opencl/KGEN:spirv-llc",
            executable = True,
            cfg = "exec",
        ),
    },
)
