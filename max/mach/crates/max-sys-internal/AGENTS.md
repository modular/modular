# max-sys-internal

This crate is being retired (#107050). `//:lint` rejects new `m_ext_*`
functions. The `device-context-boundary` skill has the three rules it cannot
check:

1. Delete, don't rewrite: never rebuild an `m_ext_*` function on `M_Driver*`.
   Port its caller to `engine-rt/src/driver` and delete the function.
2. A conversion between an engine object and a driver handle goes in the engine
   C API, next to `M_getTensorDriverBuffer`.
3. The consumer owns the sequence: give it C interface primitives, and keep
   one consumer's lifecycle out of `DeviceContext` and the memory manager.
