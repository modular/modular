# HexagonAttachStackAttrs

A target-gated MLIR pass that attaches Hexagon-specific function
attributes to every non-declaration `llvm.func` in a Hexagon module.
Lives in the **dragonfly plugin subtree** (`plugins/dragonfly/`), separate
from the shared monorepo `Mojo/` tree, because the behavior is only
meaningful when compiling for dragonfly. Wired into the host's `-lower-to-llvm`
pipeline through a generic host-side shim pass —
**`TargetSpecificLLVMLowering`** — that resolves the module's target
lowering from the host registry and calls into the plugin via
`M_KGEN_addPostLowerToLLVMPasses`.

## What the pass does

For each `mlir::LLVM::LLVMFuncOp` in the module:

1. Skip the op if it has no body (declarations carry nothing to align or
   inline).
2. Self-gate on the enclosing module's `M.target_info` attribute — return
   immediately when `target.getTriple().getArch() != llvm::Triple::hexagon`.
3. **Default branch** — always applies: set function alignment to
   128 bytes.
4. **`no_inline` opt-in branch** — when the env var
   `MODULAR_HEXAGON_NOINLINE` is set on the compiler process:
   - Drop `always_inline` if present (LLVM's verifier rejects functions
     that carry both `always_inline` and `no_inline`, so the order
     matters).
   - Set `no_inline`.

Source:
`plugins/dragonfly/Mojo/lib/KGENToLLVM/HexagonAttachStackAttrs.cpp`.

## Why `no_inline` is opt-in

A/B bisection on
`//plugins/dragonfly/examples/npu-kernels:hmx_matmul.mojo.test`
established (logs at `bazel-testlogs/.../hmx_matmul.mojo.test/test.log`):

| Pass mode                        | `hmx_matmul.mojo.test`     | ELF size  |
|----------------------------------|----------------------------|-----------|
| Disabled                         | 5/5 PASS                   | 122,256 B |
| Alignment-only (current default) | 5/5 PASS                   | 126,352 B |
| Alignment + `no_inline` (legacy) | 0/5 PASS: QAIC `QS_ERROR`  | 129,072 B |

Applying `no_inline` blanket to every non-external `LLVMFuncOp` blocks
LLVM's inliner from inlining helpers (e.g.
`TilingHmxMatmulMulticast::setup_vtcm_buffers`,
`matmul::utils::DMAOps::nsp_dma_submit`) that KGEN's `AutomaticInline`
pass retained as separate function definitions in the LLVM module. The
HMX matmul + GPT-2 attention kernels fail at QAIC NPU dispatch when
those helpers can't be inlined — observed as `QS_ERROR` from
`qaic_execute_jit_function`. Five tests regress under the legacy
behavior: `hmx_matmul.mojo.test`, `hmx_matmul_tuned.mojo.test`,
`hmx_matmul_tuned_v2.mojo.test`, `test_mha.mojo.test`,
`test_fusion.mojo.test`. The 16 other failures observed in the full
sweep are downstream device-pool exhaustion from those five wedging
QAIC devices until each one timed out.

The 128-byte alignment is harmless on its own (a small ELF-size cost
and no slowdown in that test), so it stays on by default.

## Where it lives in the codebase

| File                                                                | Role                                                                                                                                |
|---------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|
| `plugins/dragonfly/Mojo/include/Mojo/DragonflyPasses.td`            | TableGen `def` (generates `DragonflyPasses.h.inc`)                                                                                  |
| `plugins/dragonfly/Mojo/include/Mojo/ToolCommon/DragonflyPasses.h`  | Public header — pulls in `GEN_PASS_DECL` + `GEN_PASS_REGISTRATION` (mirrors monorepo's `Mojo/include/Mojo/ToolCommon/KGENPasses.h`) |
| `plugins/dragonfly/Mojo/include/Mojo/Compiler/Compiler.h`           | Declares every `M_KGEN_*` plugin entry point, including `M_KGEN_addPostLowerToLLVMPasses`                                           |
| `plugins/dragonfly/Mojo/lib/KGENToLLVM/HexagonAttachStackAttrs.cpp` | Pass body (`runOnOperation`) + `GEN_PASS_DEF` instantiation + definition of `M_KGEN_addPostLowerToLLVMPasses`                       |
| `plugins/dragonfly/Mojo/BUILD.bazel`                                | TableGen target `DragonflyPassesIncGen` + `kgen-compiler` library                                                                   |
| `plugins/dragonfly/Mojo/test/kgen-to-llvm/`                         | LIT tests + runner script (mirrors monorepo `Mojo/test/kgen/kgen-to-llvm/`)                                                         |

By design, the monorepo's `Mojo/` doesn't reference the pass.

## How it gets registered with the lowering pipeline

The plugin contributes the pass through `M_KGEN_addPostLowerToLLVMPasses`.
The host reaches that hook through the `TargetLowering` registry:

- A generic, module-anchored shim pass, **`TargetSpecificLLVMLowering`**, is
  slotted in `buildLowerToLLVMPipeline` after canonicalize/CSE and before
  `DebugInfoToLLVM`. It resolves the module's `TargetLowering` from
  `TargetLoweringRegistry` (dispatched by triple) and runs that target's
  `addPostLowerToLLVMPasses` on a nested `OpPassManager`.
- For a dragonfly module the lookup resolves to a **`PluginImplLowering`** — a
  `TargetLowering` that wraps one loaded plugin. Its `addPostLowerToLLVMPasses`
  forwards to `Plugin::addPostLowerToLLVMPasses`, which `dlsym`s
  `M_KGEN_addPostLowerToLLVMPasses`.
- The plugin dispatcher **`PluginLowering`**
  (`Mojo/lib/KGENToLLVM/Target/Plugin/PluginLowering.cpp`) owns the
  `PluginManager` that `dlopen`s the `.so`s, built lazily on first lookup;
  each `PluginImplLowering` it produces wraps a fixed plugin.

The diagram below walks the chain across the `.so` boundary; the
[file map](#files-involved-in-the-hook-chain) under it indexes every
piece by location and role.

```mermaid
flowchart TD
    subgraph H["host process — kgen-opt / mojo (statically linked MLIR)"]
        direction TB

        A1["main()<br/><i>Mojo/tools/kgen-opt/kgen-opt.cpp</i><br/>KGEN::registerDefaultKGENPasses(...)<br/>↓<br/>registers <code>-lower-to-llvm</code> CLI flag"]
        A2["CLI parsing reaches <code>-lower-to-llvm</code><br/>↓<br/>MlirOptMain invokes the registered pipeline thunk"]
        A3["registerLowerToLLVMPipeline thunk<br/><i>Mojo/lib/Compiler/ObjectCompiler/<br/>KGENToLLVMPipeline.cpp</i><br/>↓<br/>buildLowerToLLVMPipeline(pm, options)"]
        A4["buildLowerToLLVMPipeline(pm, options)<br/><i>KGENToLLVMPipeline.cpp</i><br/>↓<br/>... add all KGEN→LLVM passes ...<br/>↓<br/>canonicalize, CSE<br/>↓<br/>pm.addPass(createTargetSpecificLLVMLowering())"]
        A5["pm.addPass(DebugInfo::createDebugInfoToLLVM())<br/>(must remain last)"]
        A6["MlirOptMain runs the assembled pipeline on the input IR"]
        A7["TargetSpecificLLVMLoweringPass::runOnOperation()<br/><i>Mojo/lib/KGENToLLVM/<br/>TargetSpecificLLVMLowering.cpp</i><br/>↓<br/>targetInfo = lookupTargetInfo(module)"]
        A8["lowering = TargetLoweringRegistry::get().lookup(triple)<br/>if (!lowering) return;"]
        A8b["PluginLowering::resolve(triple)<br/><i>Mojo/lib/KGENToLLVM/Target/Plugin/<br/>PluginLowering.cpp</i><br/>↓<br/>loadedPlugins() (lazy): a PluginManager reads<br/>MODULAR_COMPILER_PLUGINS and dlopens each .so,<br/>one PluginImplLowering per plugin<br/>↓<br/>return the PluginImplLowering matching the triple"]
        A9["nested PassManager<br/>lowering->addPostLowerToLLVMPasses(nested)<br/>↓<br/>PluginImplLowering::addPostLowerToLLVMPasses<br/>↓<br/>Plugin::addPostLowerToLLVMPasses<br/>↓<br/>dlsym(&quot;M_KGEN_addPostLowerToLLVMPasses&quot;)"]
        A10["nested.run(module)<br/>runs the target's contributed passes on each LLVMFuncOp"]

        A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> A7 --> A8 --> A8b --> A9
        A9 --> A10
    end

    subgraph P["libmojo-compiler-plugin.so (dragonfly plugin)"]
        direction TB

        B1["<b>M_KGEN_addPostLowerToLLVMPasses(pm)</b><br/><i>declared in Mojo/include/Mojo/Compiler/Compiler.h,<br/>defined in Mojo/lib/KGENToLLVM/<br/>HexagonAttachStackAttrs.cpp</i><br/>↓<br/>extern &quot;C&quot;, visibility=default"]
        B2["pm.addNestedPass&lt;LLVMFuncOp&gt;(<br/>  M::KGEN::createHexagonAttachStackAttrs())"]
        B3["createHexagonAttachStackAttrs() (tablegen-generated)<br/><i>plugins/dragonfly/Mojo/include/Mojo/<br/>DragonflyPasses.h.inc</i> (GEN_PASS_DEF)<br/>↓<br/>std::make_unique&lt;HexagonAttachStackAttrsPass&gt;"]
        B4["HexagonAttachStackAttrsPass::runOnOperation()<br/><i>plugins/dragonfly/Mojo/lib/KGENToLLVM/<br/>HexagonAttachStackAttrs.cpp</i><br/>↓<br/>lookupTargetInfo(func) → bail if not Hexagon<br/>↓<br/>set alignment=128 (default)<br/>↓<br/>if MODULAR_HEXAGON_NOINLINE: drop always_inline, set no_inline"]

        B1 --> B2 --> B3
    end

    A9 -->|"dlsym call across .so boundary"| B1
    A10 -. one instance per LLVMFuncOp .-> B4

    style H fill:#eef6ff,stroke:#3b82f6,stroke-width:2px
    style P fill:#fff7ed,stroke:#ea580c,stroke-width:2px
    style A7 fill:#fde68a,stroke:#b45309
    style A8 fill:#fde68a,stroke:#b45309
```

### Files involved in the hook chain

Indexed in **call order** so the diagram and the table line up:

| #   | Side   | File                                                                                             | What it contributes                                                                                                                                                                                                          |
|-----|--------|--------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1   | host   | `Mojo/tools/kgen-opt/kgen-opt.cpp`                                                               | Calls `registerDefaultKGENPasses` at startup — the entry point for `-lower-to-llvm`                                                                                                                                          |
| 2   | host   | `Mojo/lib/Compiler/ObjectCompiler/KGENToLLVMPipeline.cpp`                                        | Defines `buildLowerToLLVMPipeline`; appends `createTargetSpecificLLVMLowering()` to the pipeline after canonicalize/CSE                                                                                                      |
| 3   | host   | `Mojo/include/Mojo/KGENPasses.td` + generated `KGENPasses.h.inc`                                 | TableGen `def TargetSpecificLLVMLowering` (`GEN_PASS_DEF`)                                                                                                                                                                   |
| 4   | host   | `Mojo/lib/KGENToLLVM/TargetSpecificLLVMLowering.cpp`                                             | Pass body. `runOnOperation` resolves the module's `TargetLowering` via `TargetLoweringRegistry::get().lookup(triple)`, builds a nested `PassManager`, and runs `lowering->addPostLowerToLLVMPasses(nested)`                  |
| 5   | host   | `Mojo/lib/Support/PluginUtils.cpp`                                                               | `PluginManager` ctor reads `MODULAR_COMPILER_PLUGINS` and `dlopen`s each `.so`; built lazily by `PluginLowering`'s `loadedPlugins()` (`Target/Plugin/PluginLowering.cpp`), which wraps each plugin in a `PluginImplLowering` |
| 6   | host   | `Mojo/include/Mojo/Support/PluginUtils.h`                                                        | Declares `Plugin::addPostLowerToLLVMPasses`, which does the `dlsym`                                                                                                                                                          |
| 7   | plugin | `plugins/dragonfly/Mojo/include/Mojo/Compiler/Compiler.h`                                        | Declares `M_KGEN_addPostLowerToLLVMPasses` as `extern "C"`, alongside the other four `M_KGEN_*` plugin entry points                                                                                                          |
| 8   | plugin | `plugins/dragonfly/Mojo/include/Mojo/DragonflyPasses.{td,h}` + generated `DragonflyPasses.h.inc` | TableGen declaration + `GEN_PASS_DEF` body for `createHexagonAttachStackAttrs()`                                                                                                                                             |
| 9   | plugin | `plugins/dragonfly/Mojo/lib/KGENToLLVM/HexagonAttachStackAttrs.cpp`                              | The pass body — `runOnOperation` with the Hexagon self-gate — and the definition of `M_KGEN_addPostLowerToLLVMPasses` (the symbol `dlsym` finds; appends the pass to the host's `OpPassManager`)                             |
| 10  | plugin | `plugins/dragonfly/Mojo/BUILD.bazel`                                                             | `gentbl_cc_library` for `DragonflyPassesIncGen`, glob-picks up the `lib/**/*.cpp` files, links into `kgen-compiler` and then `libmojo-compiler-plugin.so`                                                                    |

### What runs when

Three distinct phases, each touching a different subset of these files:

1. **Process startup (host only).** `kgen-opt` registers MLIR dialects and
   passes (files 1, 2, 3). `TargetSpecificLLVMLowering` sits in the host's pass
   registry; no plugin `.so` is resident — each only lives on disk.
2. **`-lower-to-llvm` invocation, pipeline construction (host only).**
   `buildLowerToLLVMPipeline` appends every host pass — including
   `createTargetSpecificLLVMLowering()` (file 4) — to the `OpPassManager`.
3. **Pipeline execution (host resolves the target, drives plugin code).**
   When `MlirOptMain` reaches `TargetSpecificLLVMLowering` (file 4), the pass
   reads `M.target_info` and looks the triple up in `TargetLoweringRegistry`.
   The first lookup builds `PluginLowering`'s `loadedPlugins()` (file 5): a
   `PluginManager` `dlopen`s each plugin in `MODULAR_COMPILER_PLUGINS` (the
   `.so` becomes resident in the host's address space) and wraps each in a
   `PluginImplLowering`. For a dragonfly module the lookup returns that
   `PluginImplLowering`, and the pass runs
   `lowering->addPostLowerToLLVMPasses(nested)`, which forwards through
   `Plugin::addPostLowerToLLVMPasses` (file 6 → `dlsym` → file 9's
   `M_KGEN_addPostLowerToLLVMPasses`). The plugin appends its pass instance
   (file 9 via file 8) into that nested manager, which runs across each
   `LLVMFuncOp`, invoking the plugin's `runOnOperation` (file 9) — which
   self-gates and possibly mutates attributes.

Plugin side (defined in
`plugins/dragonfly/Mojo/lib/KGENToLLVM/HexagonAttachStackAttrs.cpp`,
declared in `plugins/dragonfly/Mojo/include/Mojo/Compiler/Compiler.h`):

```cpp
M::ErrorOrSuccess
M_KGEN_addPostLowerToLLVMPasses(mlir::OpPassManager &pm) {
  pm.addNestedPass<mlir::LLVM::LLVMFuncOp>(
      M::KGEN::createHexagonAttachStackAttrs());
  return M::success();
}
```

Host side (`Mojo/include/Mojo/Support/PluginUtils.h`):
`Plugin::addPostLowerToLLVMPasses(pm)` resolves the symbol via `dlsym` and
forwards the `OpPassManager`. It returns without acting when the symbol isn't
exported, so plugins with no late passes need not opt out.

Host pass (`Mojo/lib/KGENToLLVM/TargetSpecificLLVMLowering.cpp`):

```cpp
void TargetSpecificLLVMLoweringPass::runOnOperation() {
  mlir::ModuleOp module = getOperation();
  TargetInfoAttr targetInfo = lookupTargetInfo(module);
  if (!targetInfo)
    return;
  const TargetLowering *lowering =
      TargetLoweringRegistry::get().lookup(targetInfo.getTriple());
  if (!lowering)
    return;
  mlir::PassManager nested(&getContext(), mlir::ModuleOp::getOperationName());
  lowering->addPostLowerToLLVMPasses(nested);
  if (nested.size() == 0)
    return;
  if (failed(nested.run(module)))
    signalPassFailure();
}
```

The pass self-gates at two levels: it returns early when the module has no
`M.target_info` or no registered `TargetLowering` claims the triple, and the
plugin's contributed pass self-gates again inside its own `runOnOperation`, so
adding `TargetSpecificLLVMLowering` unconditionally on every build is safe.

## How the LIT tests invoke the pass

The LIT tests run the *pipeline* and FileCheck the post-pipeline output:

```text
// RUN: kgen-opt %s -lower-to-llvm | FileCheck %s
```

Tests live at `plugins/dragonfly/Mojo/test/kgen-to-llvm/`, mirroring
the monorepo's `Mojo/test/kgen/kgen-to-llvm/`:

- `hexagon-aligned-alloc.mlir` — POP→LLVM lowering pattern.
- `hexagon-attach-stack-attrs.mlir` — covers BOTH branches from a single
  source via two `RUN:` lines + `FileCheck --check-prefix`:
  `CHECK-DEFAULT` (no env var → alignment only, `always_inline` preserved)
  and `CHECK-OPTIN` (`MODULAR_HEXAGON_NOINLINE=1` → also strips
  `always_inline` and adds `no_inline`).
- `hexagon-attach-stack-attrs-noop.mlir` — non-Hexagon target: pass
  returns early regardless of env-var state.
- `hexagon-attach-stack-attrs-translation.mlir` — opt-in branch
  (`MODULAR_HEXAGON_NOINLINE=1`): pass output survives MLIR→LLVM IR
  translation with both `noinline` and `align 128` on the function.
- `hexagon-attach-stack-attrs-mojo.mojo` — opt-in branch
  (`MODULAR_HEXAGON_NOINLINE=1`): end-to-end from Mojo source through
  `mojo build --target-triple hexagon-…  --emit=llvm`.

## Running the tests

```bash
# Build only, no execution:
./bazelw build --config=local-ai100 \
  //plugins/dragonfly/Mojo/test:all

# Run on local hardware:
./bazelw test --config=local-ai100 \
  //plugins/dragonfly/Mojo/test:all
```
