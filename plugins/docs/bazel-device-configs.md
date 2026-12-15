# Per-device Bazel configs

Read this page when your plugin targets more than one device or runtime. The
template has one device constraint, one platform, and one `--config=<name>`.
That is enough for one device. A second device needs its own config as soon
as anything differs between them: the arch passed to the compiler, the
runtime library, or the tests that apply. Count every runtime target, not
only every product: a CPU runtime of your API, or a portable open-source
runtime used for development, is a device here. Set this up in step 2 of the
[bring-up workflow](bring-up.md#step-2-bazel-wiring), before you write
device tests.

## Rules

1. Add a second `constraint_setting` for the device, with one
   `constraint_value` per device. Keep the plugin's accelerator constraint as
   it is. Values of one setting can't both be on a platform, so no platform
   can name two devices.
2. Add one `platform` per device. Each carries the accelerator constraint and
   its device value, sets `--//:hal_device_context=true`, and parents
   `@platforms//host` for the reason that step 2 gives.
3. Add one `mojo_copts_toolchain` per device. Each passes
   `--target-accelerator=<api>:<arch>` for its device, and its `toolchain()`
   requires both the accelerator constraint and the device value. One
   `mojo_toolchain` gated on the accelerator constraint alone still serves
   all devices.
4. Keep the accelerator flag out of `precompile_copts`. With it there, the
   precompile steps of `std` and `max` resolve the default device too early,
   instead of for the binary that consumes them. Leave `precompile_copts`
   empty.
5. Add one `.bazelrc` config per device, in a file under your plugin that the
   root `.bazelrc` and `oss/modular/.bazelrc` import. Each config sets
   `--platforms=` and `--extra_execution_platforms=` to its platform and clears
   `--remote_executor=`, as step 2 describes.
6. Forward the runtime environment through its own config. Bazel removes the
   environment from tests, so an `export` never reaches one. Add a config with
   one valueless flag, `test:<name>-runtime --test_env=<VARIABLE>`, and include
   it from each device config's `test:` line. Keep it separate so that the C++
   driver tests, which need no platform, can use it alone. Put a per-machine
   value in `local.bazelrc` on that config. A bare `test --test_env=` line
   doesn't work, because the config's valueless flag expands later and wins.
7. Tag device tests and keep them compiling:
   - Tag every test that reaches the real runtime, Mojo or C++, with
     `local`, `no-remote`, and `no-sandbox`. A remote executor has no runtime,
     and a sandbox hides a library opened by absolute path, so either one turns
     the device cases into silent skips.
   - Also tag it `manual`, so that CI's `//...` doesn't run it.
   - Collect the device tests in a `test_suite` tagged `manual`, and run that
     suite with each device config.
   - Add a `build_test` over the manual C++ tests, so that CI still compiles
     them.
8. Gate each test to the devices it supports. A test that a device can't run
   adds that device's constraint to `target_compatible_with`, through a
   `select` that returns `@platforms//:incompatible`. Keep these in a named
   list with a TODO that names the reason and the condition for removing it.
9. If the driver can see more than one device type on one host, filter
   devices by the selected device constraint, so that each build exposes
   exactly the device it targets.

The template's single-device form doesn't show this pattern yet. A two-device
version with synthetic devices is being added to the example plugin; until it
lands, use the worked example below.

## Worked example

`plugins/opencl` has three device configs: a discrete GPU, a portable
CPU runtime, and a vendor CPU runtime. Read these files:

- `plugins/opencl/BUILD.bazel`: the `accelerator` and `opencl_device`
  constraint settings and the three platforms.
- `plugins/opencl/bazel/toolchain/BUILD.bazel`: one `mojo_toolchain` and
  three `mojo_copts_toolchain`s, each with an empty `precompile_copts`.
- `plugins/opencl/bazel/opencl.bazelrc`: the device configs and
  `test:opencl-runtime`, imported from the root `.bazelrc` and
  `oss/modular/.bazelrc`.
- `plugins/opencl/max/test/BUILD.bazel`: `_DEVICE_TESTS`, the
  `device_tests` suite, and the per-device lists `_NOT_ON_INTEL_CPU_TESTS`
  and `_B580_ONLY_TESTS`, each with a TODO.
- `plugins/opencl/Target/BUILD.bazel`: the device filter in the
  `local_defines` of `OpenCLDriverPlugin`, the tagged C++ tests, and
  `device_tests_build`.

## Verify

1. Each platform resolves its own copts toolchain:

   ```bash
   ./bazelw cquery --config=<name>-<device> \
     --toolchain_resolution_debug='copts_toolchain_type' \
     //plugins/<name>/max/test:all
   ```

2. Without a config, `./bazelw test //plugins/<name>/...` runs no device test
   and still builds the C++ device tests through the `build_test`.
3. With each device config, the device suite passes on that device:

   ```bash
   ./bazelw test --config=<name>-<device> //plugins/<name>/max/test:device_tests \
     --test_output=all --nocache_test_results
   ```

4. A test gated away from a device shows as skipped under that device's
   config, not as passed.

## Checklist

- [ ] One device constraint value, platform, copts toolchain, and config per
      device or runtime.
- [ ] `precompile_copts` is empty in every copts toolchain.
- [ ] A separate runtime config forwards the runtime environment.
- [ ] Device tests are `manual`, `local`, `no-remote`, and `no-sandbox`, and
      a `build_test` keeps the C++ ones compiling.
- [ ] Every device exclusion is in a named list with a TODO.
