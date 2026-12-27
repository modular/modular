# Driver test fixtures

`vadd.spv` is a Vulkan 1.3 compute shader that mirrors the kernel ABI the
Vulkan compiler plugin emits for a one-kernel module: the three pointer
arguments are storage buffers at descriptor bindings 0..2, the `Int32` length
goes in slot 0 of the `i64` params buffer at binding 3, the workgroup size is
specialization constants 0..2, and the launch description is embedded as
`OpModuleProcessed "mojo.vulkan.abi ..."`.

`vadd.spvasm` is its source. Regenerate with:

```bash
spirv-as --target-env vulkan1.3 vadd.spvasm -o vadd.spv
spirv-val --target-env vulkan1.3 vadd.spv
```

The driver test and the shared HAL conformance suite load it through
`M_driver_bundle_load` / `M_driver_function_load`, and the driver test launches
it with `c[i] = a[i] + b[i]` for `i < 1000`.
