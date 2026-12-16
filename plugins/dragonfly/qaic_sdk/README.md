# Qualcomm Cloud AI SDK declarations

The files under `include/` and `qaic_sdk/` reproduce declarations from the
Qualcomm Cloud AI SDK headers, and a small amount of code derived from them,
so that Dragonfly matches the binary interface of the SDK runtime and device
libraries. They remain under the Qualcomm SDK license, not the MAX License,
and carry Qualcomm's original notice. `packaging/NOTICE` lists them. Never add
Modular code here: Modular modules import these files and re-export the names
they need.

This directory has two parts:

- `include/qaic_sdk/`: C++ headers for the driver in
  `runtime/lib/QAICDriver/`, which includes them as `qaic_sdk/<file>` through
  the `:headers` target. They are textual headers, because they only compile
  when included inside namespace `M::Driver`.
- `qaic_sdk/`: the `qaic_sdk` Mojo package, built by the `:qaic_sdk` target.
  It depends only on the Mojo standard library. `qaic_sdk.host` holds the
  runtime declarations that `qaic_max` uses, and `qaic_sdk.device` holds the
  device declarations and code that `qaic_std` and the QAIC kernels use.

| File                                        | Source headers                                                   |
|---------------------------------------------|------------------------------------------------------------------|
| `include/qaic_sdk/QAicSdkTypes.h`           | `QAicApi.h`, `QAicApiJit.h`, `QAicRuntimeTypes.h`, `QAicTypes.h` |
| `include/qaic_sdk/QAicSdkFunctions.inc`     | `QAicApi.h`, `QAicApiJit.h`                                      |
| `include/qaic_sdk/QAicSdkHardware.h`        | `QAicMLTypes.h`                                                  |
| `qaic_sdk/host/qaic_runtime_types.mojo`     | `QAicApi.h`, `QAicApiJit.h`, `QAicRuntimeTypes.h`, `QAicTypes.h` |
| `qaic_sdk/host/qaic_api_jit.mojo`           | `QAicApiJit.h`                                                   |
| `qaic_sdk/device/jit_qshim_api.mojo`        | `jit_qshim_api.h`                                                |
| `qaic_sdk/device/jit_qshmem_api.mojo`       | `jit_qshmem_api.h`                                               |
| `qaic_sdk/device/jit_dev_exe_function.mojo` | `jit_dev_exe_function.h`                                         |
| `qaic_sdk/device/qaic_hexagon_hmx.mojo`     | `QAicHexagonHMX.h`                                               |
| `qaic_sdk/device/hexagon_activations.mojo`  | Code derived from `QAicHexagonActivations.h`                     |

`BUILD.bazel` and this README are Modular files.
