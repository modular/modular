<!-- rumdl-disable-file MD060 -->

# Troubleshoot a hardware bring-up

Most bring-up failures are quiet: a plugin that doesn't load is skipped, and a
lookup that finds nothing falls back to a default. This page lists each symptom
and its likely causes, so you can find a failure by what you see. Each step's
Verify section in [bring-up.md](bring-up.md) names the evidence
that rules these out.

## Symptoms

The following table lists symptoms in the order a bring-up usually meets them,
with causes in the order to check them.

| Symptom | Likely causes | How to check |
|---|---|---|
| The plugin's Mojo tests are skipped | `--config=<name>` is missing, or a later `--platforms` from another config overrides it, such as a `remote-*` config or another plugin's config. | Run with `--config=<name>` alone and name the target, not a wildcard. |
| `too many specified target accelerators, expected exactly one` | The plugin's platform parents `@mojo_host_platform` instead of `@platforms//host`, so a host with a GPU adds a second `--target-accelerator`. | Compare the `platform()` in your `BUILD.bazel` with the template's. |
| The compiler doesn't load your compiler plugin | The path the compiler used names a file that doesn't exist or isn't a compiler plugin. The compiler skips such a path without an error. Outside Bazel, the compiler reads the paths in `modular.cfg` unless `MODULAR_COMPILER_PLUGINS` is non-empty. The `modular.cfg` that `//:install` generates always names a path. If a path in `MODULAR_COMPILER_PLUGINS` fails, the compiler doesn't try `modular.cfg` instead. If `modular.cfg` exists but can't be read, the compiler loads no plugins. | Find the source the compiler read, as [step 3](bring-up.md#step-3-compiler-plugin) describes. On Linux, `LD_DEBUG=files mojo build --print-supported-targets 2>&1 \| grep -i plugin` shows each path: a plugin that loaded has a `calling init:` line, and a path with only a `file=` line didn't open. |
| `compiler plugins '<a>' and '<b>' both provide target '<target>'; using '<a>'` | Two compiler plugins that the compiler loaded register the same target: two copies of your plugin at different paths, or a plugin in the compiler plugin directory that provides your target. The compiler uses the first one in its list. | Check that `<a>` is the plugin you built. Name your plugin as [step 3](bring-up.md#step-3-compiler-plugin) describes, so it loads before the plugin directory, and remove any other copy from the list. |
| The compiler plugin loads, but a build fails with an unrelated error, such as `the Mojo compiler ran out of memory` | The compiler plugin and `mojo` come from different revisions or configs. | Rebuild the plugin from the checkout and with the `--config` that built `mojo`, and rerun `//:install` after you update the checkout. |
| `target lookup must match exactly one target entry` | Your `TargetAcceleratorCollection` is listed twice in `TARGETS`; your target's `arch` matches another target's; another collection's `normalize_target_arch` rewrites your arch into one of its names, such as an `sm` substring that the CUDA normalizer turns into `sm_`. | Check `TARGETS` in your `_overlay.mojo` and give the target an `arch` that no other collection matches. See [step 4](bring-up.md#step-4-target-and-hooks). |
| A kernel that can assert doesn't compile under `./bazelw test`, which builds Mojo tests with assertions enabled | The device has no usable `printf`, and the standard library hooks set neither `printf_emit_fn` nor `_handles_debug_assert` with `debug_assert_emit_fn`. | Set them as [step 4](bring-up.md#step-4-target-and-hooks) describes. |
| `print()`, a timer, or `time.sleep()` in a kernel fails with an unsupported-target error | The device kind is `gpu`, and the standard library hook that the call reads is `None`. | Set that hook in your standard library hooks, or remove the call from the kernel. |
| `GPU architecture '<arch>' is not supported.` | No `TARGETS` entry matches the `--target-accelerator` arch. | Add your collection to `TARGETS`. See [registration overlays](bring-up.md#registration-overlays). |
| A kernel that reads `thread_idx` doesn't compile | A `gpu` device's standard library hooks don't set `gpu_id_fn`. The error says the plugin "does not provide `gpu_id_fn`". | Set `gpu_id_fn` in your standard library hooks. |
| Every warp shuffle is rejected at compile time | The MAX hooks don't lower `shuffle_idx_fn`. The other shuffles default to it. | Implement `shuffle_idx_fn` in your MAX hooks. |
| `Total available devices: 0`, with no error | The `name@` prefix in `MODULAR_DRIVER_PLUGINS` doesn't match `GPUInfo.api`; `M_driver_create` or `M_driver_device_count` returns a status other than `SUCCESS`; `M_driver_create` writes back an incompatible interface version; the `.so` fails to open, for example because a `dynamic_deps` library isn't staged; `arch` names another vendor's processor. | Construct `DeviceContext(api="<api>")`. Unlike `number_of_devices()`, it raises the load error instead of returning 0. |
| A Mojo device test finds 0 devices, but the C++ driver tests pass | The vendor runtime links its own shared LLVM, which binds to the copy that the Mojo test process loads, so the runtime fails to open. The C++ tests don't load that LLVM. Or the test doesn't receive the runtime's path, because Bazel scrubs the test environment. | Read the `dlerror()` output in the test log. See [loading the vendor library](driver-plugin.md#loading-the-vendor-library). |
| `driver plugin '<path>' implements driver interface <version>, which is incompatible` | The plugin was built against a driver interface version whose major version differs from MAX's, or whose minor version is lower. | Rebuild the plugin against the `SDK/include/HAL/` headers of the same commit as MAX. See [how the driver loads the `.so`](driver-plugin.md#how-the-driver-loads-the-so). |
| `Requested API <api> not provided by MODULAR_DRIVER_PLUGINS` | No `MODULAR_DRIVER_PLUGINS` entry has a `name@` prefix that matches `<api>`, case-insensitively. | Print `MODULAR_DRIVER_PLUGINS` in the test and compare its prefix with `GPUInfo.api`. |
| `required symbol <name> was not present in plugin .so <path>` | The driver plugin doesn't export a symbol of the required `core` group. The loader rejects the plugin, and every conformance test fails with `plugin does not export <name> of the 'core' group`. | Export every `core` symbol in `SDK/include/HAL/M_driver_hal_symbols.inc`, as a stub if necessary. |
| Every conformance test fails with `MODULAR_DRIVER_PLUGINS is unset or empty` or `names <n> plugins` | The test target doesn't set `MODULAR_DRIVER_PLUGINS` to exactly one driver plugin. | Run the plugin's `<Name>DriverConformanceTest` target, which sets the variable. See [conformance suite](driver-plugin.md#conformance-suite). |
| The `DriverPluginBundleTest` cases fail with `set MODULAR_DRIVER_TEST_KERNEL, ...` | The conformance target names no test kernel. | Set the three `MODULAR_DRIVER_TEST_KERNEL` variables in the target's `env`. See [conformance suite](driver-plugin.md#conformance-suite). |
| A launch fails to compile with ``constraint failed: this plugin's `MaxPluginHooks` doesn't implement `enqueue` `` or `` `_normalize_config` `` | Your MAX hooks don't implement a launch hook, and its default is a `comptime assert`. The template implements neither. | Implement both. See [execution config](bring-up.md#execution-config). |
| A kernel launch fails with `Out of memory` or another status that doesn't fit | The HAL has no device-fault status, so a kernel that faults reports whatever status the driver maps its vendor code to. | Print the raw vendor code to `stderr` in the driver, and check the kernel for an out-of-bounds access or an `abort()`. See [loading the vendor library](driver-plugin.md#loading-the-vendor-library). |
| `plugin .so <path> exports <symbols> of the '<group>' group but not <symbols>` | The driver plugin exports only part of an optional capability group. The conformance suite reports `plugin does not export <name> of the '<group>' group`. | Export every symbol of the group in `M_driver_hal_symbols.inc`, or none of them. |
| A standalone `mojo` run passes, but `./bazelw test` fails | The prebuilt `std` and `max` packages shadow your source edits, so the standalone run didn't compile your change. | Trust only `./bazelw test`. |
| A hardware test passes, but you aren't sure it reached the device | `has_accelerator()` is a compile-time constant, so a test that doesn't assert a device count measures the platform, not the hardware. | Run the uncached negative control in [hardware tests](bring-up.md#hardware-tests). |

## Environment variables and flags

The following table lists the settings a bring-up most often reads or changes.

| Setting | What it controls |
|---|---|
| `--config=<name>` | Selects the plugin's platform, which selects its toolchains, its `max` package, and its tests, and turns on the MAX driver's `DeviceContext`. |
| `MODULAR_DRIVER_PLUGINS` | The driver plugins to load, as `;`-separated `name@<absolute path>` entries. The plugin's toolchain sets it for tests. |
| `MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS` | The compiler plugins to load, as `;`-separated paths. Overrides `mojo_plugin_paths` in `modular.cfg`, even when set to an empty string. Unset it to use the `modular.cfg` value again. Ignored when `MODULAR_COMPILER_PLUGINS` is non-empty. |
| `MODULAR_COMPILER_PLUGINS` | The compiler plugins to load, as `;`-separated paths. Overrides `MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS` and `mojo_plugin_paths` in `modular.cfg`. An empty value counts as unset. |
| `MODULAR_MOJO_MAX_COMPILER_PLUGIN_DIR` | The compiler plugin directory. The compiler loads every plugin in it after the plugins that the two settings above name. Overrides `compiler_plugin_dir` in `modular.cfg` and the directory that a Bazel-built compiler finds in its runfiles. |
| `MODULAR_DRIVER_REPORT_GROUPS` | Set to any non-empty value to print the optional groups each driver plugin exports, to stderr, when its first device opens. |
| `MODULAR_DRIVER_TEST_SHARE_CONTEXTS` | Set to `1` to make the conformance suite share one driver and its contexts across tests. |
| `MODULAR_DRIVER_TEST_MAX_DEVICES` | Limits how many devices the conformance suite uses. |
| `MODULAR_DRIVER_TEST_KERNEL`, `MODULAR_DRIVER_TEST_KERNEL_FILE_TYPE`, `MODULAR_DRIVER_TEST_KERNEL_FUNCTION` | The code bundle, its `file_type`, and a function in it, which the conformance suite's code-loading cases load. Those cases fail until all three are set. |
| `--nocache_test_results` | Reruns a test that Bazel would otherwise report from cache. Use it for a negative control. |
| `--test_env=<VAR>` | Forwards a variable from your shell into a test. Bazel scrubs the test environment, so an `export` alone never reaches a test. See [per-device Bazel configs](bazel-device-configs.md). |
| `bazel-testlogs` | Follows the configuration you built last. To find a device run's test outputs after another build, run `./bazelw info bazel-testlogs --config=<name>`. |
