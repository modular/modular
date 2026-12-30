# Vulkan plugin: agent guide

A Modular hardware plugin for Vulkan compute, targeting Mesa RADV (`rdna`,
64-lane subgroups) and Mesa Lavapipe (`lavapipe`, 8-lane subgroups). Read
`plugins/docs/AGENTS.md` and `plugins/docs/bring-up.md` first; this plugin
follows the same plugin layout as `plugins/opencl/`.

- Do not combine `--config=vulkan-*` with another plugin's config: the last
  `--platforms` wins silently.
- Device tests (`VulkanDriverPluginTest`, `VulkanDriverConformanceTest`) and
  `device_tests` are `manual`; run them with the matching device config and
  set `VK_ICD_FILENAMES` when both RADV and Lavapipe are installed.
- The compiler plugin claims only logical SPIR-V triples with a Vulkan OS
  (`spirv1.6-unknown-vulkan1.3-compute`); the OpenCL plugin claims the
  physical OpenCL SPIR-V triples.
- The driver executes the `mojo.vulkan.abi` launch description embedded in
  every module; keep `LaunchDescription.h` and `docs/compiler-plugin.md` in
  sync with `VulkanKernelABI.cpp`.
- The target arch selects the Mojo warp size and the runtime subgroup-size
  pin: `rdna` = 64, `lavapipe` = 8. A new arch needs an entry in
  `max/mojo/max/_plugin/vulkan/targets.mojo`, a Bazel constraint value and
  copts toolchain, and a classification rule in `VulkanExecutor.c`.
- The driver must not link a Vulkan library; use the loader at run time and
  `@vulkan_headers` for headers only.
