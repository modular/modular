"""Ties the devices a dragonfly test claims to the devices it requests remotely."""

# The remote test pool is AI100 Ultra hardware: each executor holds one
# AI100 Ultra card and advertises it as `gpu-count: 1`.
_DEVICES_PER_EXECUTOR = 4

def qaic_device_exec_properties(env):
    """Returns the BuildBuddy request for the devices `qaic_device_wrapper` claims.

    Each device is a share of the AI100 Ultra executor's `gpu-count`, so
    BuildBuddy only co-schedules tests whose devices fit on the card and the
    wrapper finds its devices free.

    Args:
        env: The test's `env`. `QAIC_DEVICE_COUNT` defaults to 1, as in the
            wrapper.

    Returns:
        `exec_properties` entries for the test action.
    """
    count = int(env.get("QAIC_DEVICE_COUNT", "1"))
    return {"test.resources:gpu-count": str(float(count) / _DEVICES_PER_EXECUTOR)}
