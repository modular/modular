"""Driver plugin runtime data and env for Dragonfly Python targets."""

# The HAL DeviceContext serves the host from the CPU plugin as well.
DRAGONFLY_DRIVER_PLUGIN_DATA = select({
    "//plugins/dragonfly:hal_device_context_dragonfly": [
        "//Target:CPUPlugin.so",
        "//plugins/dragonfly/Target:DragonflyPlugin.so",
    ],
    "//conditions:default": ["//plugins/dragonfly:dragonfly_plugin"],
})

DRAGONFLY_DRIVER_PLUGIN_ENV = select({
    "//plugins/dragonfly:hal_device_context_dragonfly": {
        "MODULAR_DRIVER_PLUGINS": "qaic@./$(rootpath //plugins/dragonfly/Target:DragonflyPlugin.so);CPU@./$(rootpath //Target:CPUPlugin.so)",
    },
    "//conditions:default": {
        "MODULAR_DRIVER_PLUGINS": "./$(rootpath //plugins/dragonfly:dragonfly_plugin)",
    },
})
