# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Orchestrate the QCCL communication-performance sweep.

Holds flock-based **exclusive access to every QAIC device on the box** for the
whole run (so no other tenant can grab a device mid-sweep), then drives the
`bench_qccl` Mojo binary across a configuration matrix, selecting the physical
devices for each configuration via `QAIC_VISIBLE_DEVICES`. Each `bench_qccl`
invocation prints `QCCLBENCH,...` CSV rows; this script tags them with the
physical device set and appends them to `<out>/qccl_perf.csv`.

Experiments (see `--help` for knobs):

* `scaling`     — each collective over message sizes at communicator sizes
                  2,4,8,16,32. Covers latency, throughput, data-size, and
                  communicator-size scaling. The n_ranks=2 rows are the
                  size-sweep baseline.
* `p2p_size`    — send/recv latency + bandwidth vs message size (devices 0,1).
* `pairwise`    — send/recv between specific device pairs (a dense KxK block
                  plus a fan-out from device 0) → device-to-device matrix.
* `concurrency` — k independent 2-rank communicators all firing at once
                  (k = 1,2,4,8,16) → contention / aggregate bandwidth.

The flock indices and `QAIC_VISIBLE_DEVICES` indices are the same 0-based
device indices the in-tree `qaic_device_wrapper.sh` uses (index into
`/dev/accel/accel*`).

Usage:
    run_qccl_perf.py [--out DIR] [--quick] [--ops ...] [--ranks ...]
                     [--dry-run] ...
Run from anywhere; bazel commands execute from the monorepo root.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import glob
import os
import subprocess
import sys
import time
from datetime import datetime

# <monorepo>/plugins/dragonfly/max/kernels/benchmarks/qaic/qccl/run_qccl_perf.py
# Five levels up from this dir reaches the dragonfly submodule root.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DRAGONFLY_ROOT = os.path.abspath(os.path.join(_THIS_DIR, *([".."] * 5)))
MONOREPO_ROOT = os.path.dirname(os.path.dirname(DRAGONFLY_ROOT))

TARGET = "//plugins/dragonfly/max/kernels/benchmarks/qaic/qccl:bench_qccl"
LOCK_DIR = "/tmp/qaic_device_locks"

KIB = 1024
MIB = 1024 * 1024

# Default message sizes (payload bytes per rank).
SIZES_FULL = [
    4 * KIB,
    16 * KIB,
    64 * KIB,
    256 * KIB,
    MIB,
    4 * MIB,
    16 * MIB,
    64 * MIB,
]
SIZES_QUICK = [16 * KIB, 256 * KIB, 4 * MIB]
SIZES_PAIRWISE = [4 * KIB, MIB, 64 * MIB]
SIZES_CONCURRENCY = [MIB, 16 * MIB]

# Per-device device-memory budget; payloads whose footprint exceeds this are
# dropped from a config (keeps big all_gather buffers from OOMing the device).
MEM_BUDGET = 2 * 1024 * 1024 * 1024  # 2 GiB

ALL_COLLECTIVES = [
    "all_reduce",
    "all_gather",
    "all_gather_discrete",
    "broadcast",
]
SCALING_RANKS = [2, 4, 8, 16, 32]
CONCURRENCY_K = [1, 2, 4, 8, 16]

# CSV header written by this orchestrator (bench fields + physical mapping).
CSV_HEADER = [
    "experiment",
    "op",
    "dtype",
    "n_groups",
    "group_id",
    "local_rank",
    "global_idx",
    "physical_device",
    "device_set",
    "n_ranks",
    "payload_bytes",
    "lat_iters",
    "lat_min_ns",
    "lat_med_ns",
    "lat_mean_ns",
    "lat_p99_ns",
    "pipe_depth",
    "pipe_min_ns",
    "pipe_med_ns",
]


def num_devices() -> int:
    return len(glob.glob("/dev/accel/accel*"))


def footprint(op: str, n_ranks: int, payload: int) -> int:
    """Peak device-buffer bytes a single rank allocates for this op/size."""
    if op == "all_gather":
        return n_ranks * payload  # one [n*S] buffer
    if op == "all_gather_discrete":
        return n_ranks * payload  # n buffers of S
    return 2 * payload  # src + dst (all_reduce, broadcast, send_recv)


def fit_sizes(op: str, n_ranks: int, sizes: list[int]) -> list[int]:
    return [s for s in sizes if footprint(op, n_ranks, s) <= MEM_BUDGET]


def pipe_depth_for(n_ranks: int) -> int:
    """Pipelined burst depth, capped so a burst stays under the per-command-
    buffer dispatch limit (~100); a collective costs more dispatches as ranks
    grow."""
    if n_ranks <= 4:
        return 16
    if n_ranks <= 16:
        return 8
    return 4


# ===----------------------------------------------------------------------=== #
# Device locking
# ===----------------------------------------------------------------------=== #


def acquire_all_devices(n: int) -> list:
    """Flock every device lock file; return the held fds (keep them open)."""
    os.makedirs(LOCK_DIR, exist_ok=True)
    fds = []
    print(f"Acquiring exclusive flock on all {n} QAIC devices ...", flush=True)
    for i in range(n):
        path = os.path.join(LOCK_DIR, f"device_{i}.lock")
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as e:
            os.close(fd)
            for f in fds:
                fcntl.flock(f, fcntl.LOCK_UN)
                os.close(f)
            sys.exit(f"error: could not flock device {i}: {e}")
        fds.append(fd)
    print(f"  Held locks on devices 0..{n - 1}.", flush=True)
    return fds


def release_all_devices(fds: list) -> None:
    for fd in fds:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
        except OSError:
            pass
    print("Released all device locks.", flush=True)


# ===----------------------------------------------------------------------=== #
# Running one config
# ===----------------------------------------------------------------------=== #


class Config:
    def __init__(
        self,
        experiment: str,
        op: str,
        devices: list[int],
        n_groups: int,
        ranks_per_group: int,
        sizes: list[int],
        per_iter_barrier: bool = False,
        dtype: str = "float16",
        warmup: int = 5,
        lat_iters: int = 30,
        pipe_depth: int = 16,
        pipe_reps: int = 5,
    ) -> None:
        self.experiment = experiment
        self.op = op
        self.devices = devices  # ordered physical device ids -> logical 0..n-1
        self.n_groups = n_groups
        self.ranks_per_group = ranks_per_group
        self.sizes = sizes
        self.per_iter_barrier = per_iter_barrier
        self.dtype = dtype
        self.warmup = warmup
        self.lat_iters = lat_iters
        self.pipe_depth = pipe_depth
        self.pipe_reps = pipe_reps

    def label(self) -> str:
        return (
            f"{self.experiment}/{self.op}/groups={self.n_groups}/"
            f"rpg={self.ranks_per_group}/devs={','.join(map(str, self.devices))}"
        )


def run_config(cfg: Config, timeout: int, dry_run: bool) -> list[dict]:
    viz = ",".join(str(d) for d in cfg.devices)
    sizes_arg = ",".join(str(s) for s in cfg.sizes)
    bench_args = [
        f"--op={cfg.op}",
        f"--dtype={cfg.dtype}",
        f"--experiment={cfg.experiment}",
        f"--n_groups={cfg.n_groups}",
        f"--ranks_per_group={cfg.ranks_per_group}",
        f"--sizes={sizes_arg}",
        f"--warmup={cfg.warmup}",
        f"--lat_iters={cfg.lat_iters}",
        f"--pipe_depth={cfg.pipe_depth}",
        f"--pipe_reps={cfg.pipe_reps}",
        f"--per_iter_barrier={'true' if cfg.per_iter_barrier else 'false'}",
    ]
    cmd = [
        "./bazelw",
        "run",
        f"--run_under=env QAIC_VISIBLE_DEVICES={viz}",
        TARGET,
        "--",
        *bench_args,
    ]
    print(f"\n=== {cfg.label()} | sizes={sizes_arg} ===", flush=True)
    if dry_run:
        print("  [dry-run] " + " ".join(cmd), flush=True)
        return []

    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=MONOREPO_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        print(
            f"  TIMEOUT after {timeout}s — skipping (possible device hang).",
            flush=True,
        )
        return []
    dt = time.time() - t0
    rows = parse_rows(proc.stdout, cfg, viz)
    status = "ok" if rows else "no-rows"
    if proc.returncode != 0 and not rows:
        status = f"rc={proc.returncode}"
        tail = "\n".join(proc.stdout.splitlines()[-8:])
        print(f"  bench failed ({status}). stdout tail:\n{tail}", flush=True)
        err_tail = "\n".join(proc.stderr.splitlines()[-6:])
        if err_tail.strip():
            print(f"  stderr tail:\n{err_tail}", flush=True)
    print(f"  {status}: {len(rows)} rows in {dt:.1f}s", flush=True)
    return rows


def parse_rows(stdout: str, cfg: Config, viz: str) -> list[dict]:
    dev_list = [int(x) for x in viz.split(",")]
    out = []
    for line in stdout.splitlines():
        if not line.startswith("QCCLBENCH,"):
            continue
        f = line.split(",")
        # QCCLBENCH,experiment,op,dtype,n_groups,group_id,local_rank,
        #   global_idx,n_ranks,payload_bytes,lat_iters,lat_min,lat_med,
        #   lat_mean,lat_p99,pipe_depth,pipe_min,pipe_med
        if len(f) != 18:
            print(f"  WARN: malformed CSV ({len(f)} cols): {line}", flush=True)
            continue
        global_idx = int(f[7])
        physical = dev_list[global_idx] if global_idx < len(dev_list) else -1
        out.append(
            {
                "experiment": f[1],
                "op": f[2],
                "dtype": f[3],
                "n_groups": f[4],
                "group_id": f[5],
                "local_rank": f[6],
                "global_idx": f[7],
                "physical_device": physical,
                "device_set": viz,
                "n_ranks": f[8],
                "payload_bytes": f[9],
                "lat_iters": f[10],
                "lat_min_ns": f[11],
                "lat_med_ns": f[12],
                "lat_mean_ns": f[13],
                "lat_p99_ns": f[14],
                "pipe_depth": f[15],
                "pipe_min_ns": f[16],
                "pipe_med_ns": f[17],
            }
        )
    return out


# ===----------------------------------------------------------------------=== #
# Building the config matrix
# ===----------------------------------------------------------------------=== #


def build_matrix(args: argparse.Namespace, ndev: int) -> list[Config]:
    sizes = SIZES_QUICK if args.quick else SIZES_FULL
    ranks = [r for r in (args.ranks or SCALING_RANKS) if r <= ndev]
    if args.quick:
        ranks = [r for r in ranks if r <= 4]
    ops = args.ops or ALL_COLLECTIVES
    warmup = 2 if args.quick else 5
    lat_iters = 10 if args.quick else 30
    pipe_reps = 3 if args.quick else 5

    def pd(n_ranks: int) -> int:
        return 1 if args.no_pipeline else pipe_depth_for(n_ranks)

    cfgs: list[Config] = []

    if "scaling" in args.experiments:
        for op in ops:
            for n in ranks:
                fit = fit_sizes(op, n, sizes)
                if not fit:
                    continue
                cfgs.append(
                    Config(
                        "scaling",
                        op,
                        list(range(n)),
                        1,
                        n,
                        fit,
                        warmup=warmup,
                        lat_iters=lat_iters,
                        pipe_depth=pd(n),
                        pipe_reps=pipe_reps,
                    )
                )

    if "p2p_size" in args.experiments and ndev >= 2:
        cfgs.append(
            Config(
                "p2p_size",
                "send_recv",
                [0, 1],
                1,
                2,
                fit_sizes("send_recv", 2, sizes),
                per_iter_barrier=True,
                warmup=warmup,
                lat_iters=lat_iters,
                pipe_depth=pd(2),
                pipe_reps=pipe_reps,
            )
        )

    if "pairwise" in args.experiments and ndev >= 2:
        pw_sizes = SIZES_QUICK if args.quick else SIZES_PAIRWISE
        k = min(3 if args.quick else args.pairwise_k, ndev)
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        # Fan out from device 0 to farther devices to expose topology.
        far = (
            []
            if args.quick
            else sorted({ndev // 4, ndev // 2, (3 * ndev) // 4, ndev - 1})
        )
        for j in far:
            if j >= k and (0, j) not in pairs:
                pairs.append((0, j))
        for i, j in pairs:
            cfgs.append(
                Config(
                    "pairwise",
                    "send_recv",
                    [i, j],
                    1,
                    2,
                    pw_sizes,
                    per_iter_barrier=True,
                    warmup=warmup,
                    lat_iters=lat_iters,
                    pipe_depth=pd(2),
                    pipe_reps=pipe_reps,
                )
            )

    if "concurrency" in args.experiments and ndev >= 2:
        cc_sizes = SIZES_QUICK[:1] if args.quick else SIZES_CONCURRENCY
        ks = [k for k in (args.concurrency_k or CONCURRENCY_K) if 2 * k <= ndev]
        if args.quick:
            ks = [k for k in ks if k <= 2]
        for op in args.concurrency_ops:
            for k in ks:
                cfgs.append(
                    Config(
                        "concurrency",
                        op,
                        list(range(2 * k)),
                        k,
                        2,
                        cc_sizes,
                        warmup=warmup,
                        lat_iters=lat_iters,
                        pipe_depth=pd(2),
                        pipe_reps=pipe_reps,
                    )
                )

    return cfgs


# ===----------------------------------------------------------------------=== #
# Main
# ===----------------------------------------------------------------------=== #


def main() -> None:
    p = argparse.ArgumentParser(
        description="QCCL communication-performance sweep (holds all devices).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--out",
        default=os.path.join(_THIS_DIR, "results"),
        help="output directory for the CSV.",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="small smoke matrix (few sizes, ranks<=4, k<=2).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan without running anything.",
    )
    p.add_argument(
        "--experiments",
        nargs="+",
        default=["scaling", "p2p_size", "pairwise", "concurrency"],
        help="which experiments to run.",
    )
    p.add_argument(
        "--ops",
        nargs="+",
        default=None,
        help="collective ops for scaling (default: all).",
    )
    p.add_argument(
        "--ranks",
        nargs="+",
        type=int,
        default=None,
        help="communicator sizes for scaling.",
    )
    p.add_argument(
        "--pairwise-k",
        type=int,
        default=6,
        help="dense KxK device block for the pairwise matrix.",
    )
    p.add_argument(
        "--concurrency-k",
        nargs="+",
        type=int,
        default=None,
        help="concurrent-communicator counts.",
    )
    p.add_argument(
        "--concurrency-ops",
        nargs="+",
        default=["all_reduce"],
        help="ops for the concurrency experiment.",
    )
    p.add_argument(
        "--no-pipeline",
        action="store_true",
        help="skip the pipelined-peak throughput measurement.",
    )
    p.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="per-config timeout (s); guards against device hangs.",
    )
    p.add_argument(
        "--max-devices",
        type=int,
        default=None,
        help="cap devices used (still locks all physical devices).",
    )
    args = p.parse_args()

    ndev_phys = num_devices()
    if ndev_phys == 0:
        sys.exit("error: no QAIC devices found in /dev/accel/")
    ndev = (
        ndev_phys
        if args.max_devices is None
        else min(args.max_devices, ndev_phys)
    )
    print(
        f"Physical QAIC devices: {ndev_phys}; using up to {ndev}.", flush=True
    )

    cfgs = build_matrix(args, ndev)
    print(f"Planned configurations: {len(cfgs)}", flush=True)
    for c in cfgs:
        print(f"  - {c.label()} sizes={[s for s in c.sizes]}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "qccl_perf.csv")

    if args.dry_run:
        for c in cfgs:
            run_config(c, args.timeout, dry_run=True)
        print(f"\n[dry-run] would write {csv_path}", flush=True)
        return

    # Always flock the full physical pool — dedicated access to the whole box.
    fds = acquire_all_devices(ndev_phys)
    n_rows = 0
    try:
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_HEADER)
            writer.writeheader()
            for idx, cfg in enumerate(cfgs):
                print(f"[{idx + 1}/{len(cfgs)}]", end=" ", flush=True)
                rows = run_config(cfg, args.timeout, dry_run=False)
                for r in rows:
                    writer.writerow(r)
                fh.flush()
                n_rows += len(rows)
    finally:
        release_all_devices(fds)

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    print(f"\nDone at {stamp}: {n_rows} rows -> {csv_path}", flush=True)
    print("Generate plots with:", flush=True)
    print(
        f"  python3 {os.path.join(_THIS_DIR, 'plot_qccl_perf.py')} {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
