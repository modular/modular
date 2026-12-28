"""The remote-execution container image shared by every Dragonfly target."""

# The plain build env plus the QAIC SDK under `/opt/qti-aic`. Mojo compile
# actions need it to find `hexagon-link` and the SDK headers, which is what lets
# them run on a device-less CPU executor. Keep in sync with the image
# `@@//:ai100-platform` hands the executors that own the hardware.
DRAGONFLY_CONTAINER_IMAGE = "docker://381491890578.dkr.ecr.us-east-1.amazonaws.com/modular-build-env:ubuntu2204-skye-1.24.0.38-a757cec"
