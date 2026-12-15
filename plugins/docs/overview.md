<!-- rumdl-disable-file MD060 -->

# Hardware plugins overview

Using a new plugin architecture, any chip vendor can enable accelerated
inference and kernel programming with MAX by supplying four plugin pieces. It's
designed to require no changes to MAX or Mojo. All the other software (models,
serving, the graph compiler, etc) continues to work without changes.

This plugin design is functional now, but not all the currently supported
hardware and kernels have migrated. When the migration is complete, all generic
MAX kernels will compile for each new chip through the MAX and Mojo hooks alone
(although they might need chip-specific optimizations for peak performance).

## The plugin design

Each layer of the MAX stack has one place where a vendor plugin provides
hardware-specific knowledge. Two pieces are written in Mojo. The other two are
shared libraries the vendor builds from its existing compiler and runtime.

The vendor's plugin provides the four colored boxes on the right. Nothing in the
shared MAX stack changes to support new hardware.

![The MAX stack and its four hardware plug points](images/stack-and-plug-points.svg)

### Why it matters

Today, adding a new chip to most AI software stacks means forking that stack.
Every upstream release then has to be merged—the fork falls behind and
optimizations are not shared by all. A plugin design removes that complexity:
the vendor writes only what is specific to its hardware, against MAX
interfaces.

![Fork, overlay and plugin compared](images/fork-overlay-plugin.svg)

For a hardware vendor, building a plugin requires a smaller team, enables faster
bring-up, and new MAX and Mojo features arrive on its chip automatically. For
the ecosystem, it means improvements to shared components benefit every vendor
instead of being split across forks.

## What a vendor ships

The end state is simple: a vendor creates one folder that holds the chip's
targets, its standard library, MAX and driver hooks, and the shared libraries
for the compiler and driver plugins.

![The plugin bundle and the tools that load it](images/plugin-bundle.svg)

Crucially, a vendor builds these pieces mostly from what it already has:

- The **driver plugin** wraps the vendor's existing runtime. Its
  **driver hooks**, a small piece of Mojo shipped with it, tell MAX how kernels
  launch on the chip and which extra features the plugin offers.
- The **compiler plugin** wraps the vendor's existing compiler (built on LLVM or
  MLIR).
- The **targets and hooks** are the one genuinely new piece, and they are small:
  - **Targets** state facts about the chip. Each target is a few lines of Mojo,
    giving the instruction set (LLVM-style target triple), the architecture
    name, optional features, and sizes such as vector width. Each target also
    names the hooks that go with it.
  - **Hooks** for MAX and the Mojo standard library are small chunks of Mojo
    that override the built-in implementation of operations only where this chip
    needs something different (such as math functions, memory allocation, thread
    numbering, and synchronization)—the APIs that kernels call stay the same.
    The required minimum is tiny: the standard library hooks must state only the
    kind of device (CPU, GPU or other), and the MAX hooks only how many threads
    run in lockstep (the warp size) and the shape of a launch (the execution
    config), plus, for a GPU-like chip, how those threads exchange values (a
    warp shuffle). To launch a kernel, the driver hooks must also implement
    the launch itself. A chip whose memory is reached
    through handles rather than plain pointers also needs **layout hooks**,
    which control how tiles of data address memory, along with matching changes
    to how memory is allocated and how kernel arguments are passed and launched.
    The design supports this through build-time layout hooks, but registering
    them still requires an overlay; standalone plugin bundles do not support it
    yet.

## How the pieces work together

The plugins do their work at two different moments:

- When a program is built, the **targets** tell the Mojo compiler what the chip
  is (its architecture, instruction set, and features such as vector width), and
  the **hooks** tell the Mojo program how to do common operations on that chip.
  Because each target carries its standard library and MAX hooks, compiling for
  a target selects them everywhere, with no registry and no separate build of
  the standard library. The **driver hooks** are also compiled in at this
  point, matched to the same target.
- The **compiler plugin** receives the program from the Mojo compiler in a
  standard compiler format (LLVM or MLIR), already tailored to the chip by the
  hooks. The plugin turns it into the chip's machine code.
- Each time the program runs and needs the chip (such as to run a kernel), it
  calls the **driver plugin** to find the chip, move data into its memory, load
  a piece of code, run it, and collect the results.

![Build time and run time](images/build-time-and-run-time.svg)

For MAX developers, the goal is that very little changes: ideally they write the
same MAX models and Mojo kernels they would for other hardware and choose the
chip as the target. How much kernel code carries over from chip to chip is still
being worked out. However, kernel developers can also check the available
hardware and call bespoke functions that take advantage of special hardware
features (more about this below).

## The MAX driver: client API and vendor API

This section zooms in on the run-time side: where the **driver plugin** goes.

To receive each vendor's driver plugin, we're building a new driver (code-named
"NeoDriver"). It's a plugin-friendly successor to the way MAX talks to GPUs
today. The driver has two faces:

- On top is its **client API**: this is the Mojo API that the MAX runtime, the
  graph compiler, and kernel authors will use to drive any chip. It's built from
  the same few objects everywhere, such as a `Device`, a `Context` on it, a
  `Queue` of work and memory buffers (`Buffer`), plus the functions to run. The
  client API is still incubating and isn't publicly documented yet. Today,
  kernel developers use the familiar
  [`DeviceContext`](https://max.modular.com/api/mojo/max/gpu/host/device_context/DeviceContext/)
  API, which the driver also provides on top of its client API so existing code
  keeps working.
- Underneath is its **vendor API**: the C interface for hardware vendors. It is
  a set of `M_driver_*` C functions, listed in
  [`M_driver_hal_symbols.inc`](../../SDK/include/HAL/M_driver_hal_symbols.inc),
  each wrapping a call in the vendor's own runtime. Every driver plugin must
  provide the required `core` group, and provides each optional capability group
  in full or not at all. The driver carries out each client API call by calling
  these functions in whichever plugin is loaded, much like a table of callbacks,
  so the MAX runtime never needs to know which chip is underneath.

![MAX driver layers · client API, vendor API, driver plugins](images/max-driver-layers.svg)

Building a driver plugin is deliberately small: the vendor writes bridge code
from each vendor API function to the matching call in its own SDK, compiles it
into a shared library, and points MAX at it. Every driver plugin is checked
against a shared conformance test suite, and the CPU, CUDA, HIP and Metal
plugins serve as working examples.

## Unlocking chip-specific features

No part of the driver specifies chip-specific features. The client API is
just the portable surface MAX calls, and the vendor API's core functions only
cover what each chip has in common: devices, memory, queues and launching work.
If those core functions were the only way to reach a chip, its distinctive
features, such as special memory or data-movement engines, would go unused, and
MAX would run slower than the chip allows.

To enable hardware specialization, the driver interface has three tiers, from
most portable to most specialized:

- **Core functions.** The required C functions every driver plugin implements.
  Code written against it runs on every chip.
- **Capabilities.** Named, versioned features that several chips share but not
  all, such as copying memory directly between two devices. A plugin offers one
  by exporting the extra C functions that feature defines and listing the
  feature in its **driver hooks**: a small piece of Mojo code, shipped with the
  plugin, that tells MAX how kernels launch on the chip, which extra features
  the plugin has, and where their functions are (see
  [Capability-based extensions](../../max/mojo/max/_driver/max_license/README.md#capability-based-extensions)).
  MAX code checks whether a chip has the capability before using it; the check
  happens at compile time, so costs nothing at runtime.
- **Bespoke functions.** Features unique to one chip. The vendor exports its own
  C functions from the plugin and lists them in the same **driver hooks** as the
  capabilities. Mojo code written specifically for that chip, such as the code
  that sets up and launches a hand-tuned kernel, calls them through the device's
  extensions, and each call goes straight to the plugin's function. On any other
  chip those functions simply don't exist, so the compiler rejects such code
  rather than letting it fail at run time.

The diagram below shows how Mojo code reaches each tier of the driver. Any use
of a capability or bespoke function is resolved at compile time. Code can ask
whether the chip has a feature and provide a compile-time fallback for chips
that don't. Code that uses a feature without asking won't compile for a chip
that lacks it, so the problem shows up at build time instead of at run time.

![How code reaches core functions, capabilities and bespoke functions](images/driver-tiers.svg)

Everything a vendor adds lives in its own plugin and its driver hooks. All three
tiers are driver calls made from the host, such as moving memory and launching
kernels; inside a kernel, chip-specific instructions come from the build-time
hooks and compiler plugin instead.

This works because Mojo can reach low-level code directly. It can call C
functions in any shared library, which is how the driver itself talks to driver
plugins and how a vendor's extensions reach its runtime. And inside a kernel,
Mojo can directly call the chip's own instructions with compiler intrinsics,
inline assembly, and the vendor's hooks. A kernel never has to leave Mojo to use
features that make a chip fast.

## How to get started

Bring-up follows a set order, and the compiler side needs no hardware, so a
vendor can start before its silicon is in hand. The
[hardware bring-up workflow](bring-up.md) lists the steps, each with a
check, from a copy of the example plugin to the first kernel on the device.
Registering kernels for MAX graph ops with `@extensibility.register` comes
after that, and isn't documented yet.

## What's stable and what will change

Most of the design on this page is still in development. The build side is in
place, the run side is underway, and the single-folder bundle is the goal.

The unfinished work is marked in the documentation with one of four labels:

- **Changing**: the interface exists, but it changes without notice.
- **Interim**: a workaround that will be removed.
- **Legacy**: don't build on it. A replacement exists.
- **Not yet documented**: we don't know the procedure yet. Stop and ask.

The following table lists each labeled area, what's expected to change, and
where the code shows it, so you can check a row against your checkout.

| Area                                        | Label              | Expected change                                                                                                                                                                                                                            | Where the code shows it                                                                                                                                                                                  |
|---------------------------------------------|--------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `M_driver_*` C interface                    | Changing           | The interface is at version 0.1 and changes without notice. Its launch configuration for devices other than GPUs is provisional.                                                                                                           | `M_DRIVER_INTERFACE_VERSION_*` in `SDK/include/HAL/M_driver_common.h`; the Status section of `max/mojo/max/_driver/max_license/README.md`                                                                |
| The MAX driver's client API                 | Changing           | It isn't publicly documented yet. A driver API for Mojo and Python, `max.sys`, is planned.                                                                                                                                                 | `device_context_dispatch/_hal_launch.mojo` still imports its launch types from `max.gpu.host._legacy`                                                                                                    |
| Capabilities                                | Changing           | Capabilities beyond the core functions are still being designed, such as graph capture.                                                                                                                                                    | "Example: graph capture (proposed)" in `max/mojo/max/_driver/max_license/README.md`                                                                                                                      |
| The MAX driver as an opt-in                 | Interim            | The CUDA, HIP, Metal, and CPU driver plugins work on the MAX driver, but MAX runs on its existing GPU runtime by default. A plugin's platform turns on the MAX driver, and that setting goes away when the MAX driver becomes the default. | `HAL_DEVICE_CONTEXT` defaults to `False` in `max/mojo/max/_driver/max_license/device_context_dispatch/backend_selection.mojo`; `build:hal-device-context` in `oss/modular/bazel/internal/common.bazelrc` |
| Registration overlays                       | Interim            | A vendor registers its targets, and any layout hooks, by replacing an `_overlay.mojo` file. Plugin bundles remove this step.                                                                                                               | `TARGETS` in `max/mojo/max/_plugin/_overlay.mojo`; `LAYOUT_PLUGINS` in `max/kernels/src/layout/_plugin/_overlay.mojo`                                                                                    |
| Building inside a Modular checkout          | Interim            | A compiler plugin must be built from the same commit and build configuration as the compiler that loads it. Bundles that the stock `mojo` and `max` tools load replace this.                                                               | Compiler plugin entry points return C++ objects ("Codegen backend plugin" in `max/mojo/max/_plugin/README.md`)                                                                                           |
| Hardware-specific kernels                   | Interim            | Generic MAX kernels compile for a new chip through the hooks, but some kernels, and the models that use them, are still written for specific hardware. They're moving to generic versions, so a new chip can't run every model yet.        | `is_nvidia_gpu()` and `is_amd_gpu()` branches in `max/kernels/src/`                                                                                                                                      |
| MAX hooks `enqueue_function_fn`             | Legacy             | Only the existing GPU runtime reads it. On the MAX driver, the MAX hooks' `enqueue` and `ArgPacker` control launch.                                                                                                                        | `DeviceContext.enqueue_function()` in `device_context_dispatch/device_context.mojo` calls `MaxPluginHooks.enqueue_function_fn` only when `use_legacy_backend()` is true                                  |
| Existing GPU runtime and its driver plugins | Legacy             | The MAX driver replaces them.                                                                                                                                                                                                              | `max/mojo/max/gpu/host/_legacy/`; `Target/lib/DriverPlugin/`                                                                                                                                             |
| Layout hooks and handle-addressed memory    | Not yet documented | The design supports them, but no plugin bundle can register them yet.                                                                                                                                                                      | No layout hooks in `plugins/example/`                                                                                                                                                                    |
