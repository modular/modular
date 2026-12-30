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
"""Render plots from a QCCL perf sweep CSV (`run_qccl_perf.py` output).

Reads `<folder>/qccl_perf.csv` and writes PNGs into the same folder:

  qccl_latency_vs_size.png    median latency vs message size (per op, 2 ranks)
  qccl_busbw_vs_size.png      bus bandwidth vs message size (per op, 2 ranks)
  qccl_scaling_<op>.png       bus bandwidth vs size, one line per comm size
  qccl_busbw_vs_ranks.png     bus bandwidth vs communicator size (per op)
  qccl_pairwise_bw.png        device-to-device bandwidth heatmap (send/recv)
  qccl_pairwise_lat.png       device-to-device latency heatmap (send/recv)
  qccl_concurrency_bw.png     aggregate bandwidth vs # concurrent comms
  qccl_concurrency_slowdown.png  per-comm slowdown vs # concurrent comms
  qccl_summary.txt            peak bandwidth + latency floor per op

Bandwidth conventions follow nccl-tests: algbw = payload_bytes / time;
busbw = algbw * factor, with factor 2(n-1)/n for all_reduce, (n-1)/n for
all_gather[_discrete], and 1 for broadcast / send_recv.

Each plot carries a footer with the date and the monorepo + dragonfly
commit hashes. Existing PNGs of the same name are overwritten.

Usage: plot_qccl_perf.py <folder>
Requires matplotlib (e.g. /home/ubuntu/.qccl_plot_venv/bin/python).
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DRAGONFLY_ROOT = os.path.abspath(os.path.join(_THIS_DIR, *([".."] * 5)))
MONOREPO_ROOT = os.path.dirname(os.path.dirname(DRAGONFLY_ROOT))

OP_COLORS = {
    "all_reduce": "#4C72B0",
    "all_gather": "#DD8452",
    "all_gather_discrete": "#937860",
    "broadcast": "#55A868",
    "send_recv": "#C44E52",
}
RANK_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


# ===----------------------------------------------------------------------=== #
# Loading + metrics
# ===----------------------------------------------------------------------=== #


def load_rows(csv_path: str) -> list[dict]:
    if not os.path.isfile(csv_path):
        sys.exit(f"error: {csv_path!r} not found")
    int_cols = (
        "n_groups",
        "group_id",
        "local_rank",
        "global_idx",
        "physical_device",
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
    )
    rows = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            for c in int_cols:
                # Tolerate older CSVs lacking the pipelined columns.
                row[c] = int(row[c]) if row.get(c, "") != "" else 0
            rows.append(row)
    if not rows:
        sys.exit(f"error: no rows in {csv_path!r}")
    return rows


def bus_factor(op: str, n: int) -> float:
    if n <= 1:
        return 1.0
    if op == "all_reduce":
        return 2.0 * (n - 1) / n
    if op in ("all_gather", "all_gather_discrete"):
        return (n - 1) / n
    return 1.0  # broadcast, send_recv


def algbw_gbps(payload_bytes: int, lat_ns: float) -> float:
    if lat_ns <= 0:
        return 0.0
    return payload_bytes / (lat_ns * 1e-9) / 1e9


def rep_value_ns(rows: list[dict], op: str, field: str = "lat_med_ns") -> float:
    """Representative value of `field` over a set of same-config rows.

    For send/recv the receiver (highest local_rank) carries the transfer; for
    collectives all ranks are ~equal, so take the median across ranks.
    """
    if op == "send_recv":
        recv = max(rows, key=lambda r: r["local_rank"])
        return float(recv[field])
    return statistics.median(float(r[field]) for r in rows)


def human_bytes(n: int) -> str:
    units = [("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024), ("B", 1)]
    for name, size in units:
        if n >= size:
            v = n / size
            return f"{v:.0f}{name}" if v == int(v) else f"{v:.1f}{name}"
    return f"{n}B"


# ===----------------------------------------------------------------------=== #
# Provenance footer
# ===----------------------------------------------------------------------=== #


def _git_short_hash(repo: str) -> str:
    try:
        head = subprocess.run(
            ["git", "-C", repo, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    try:
        dirty = subprocess.run(
            ["git", "-C", repo, "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        dirty = ""
    return f"{head}-dirty" if dirty else head


def provenance() -> str:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    return (
        f"{stamp} | monorepo {_git_short_hash(MONOREPO_ROOT)} | "
        f"dragonfly {_git_short_hash(DRAGONFLY_ROOT)}"
    )


def add_footer(fig: plt.Figure, text: str) -> None:
    fig.text(
        0.99, 0.01, text, ha="right", va="bottom", fontsize=7, color="gray"
    )


def save(fig: plt.Figure, out_path: str, footer: str) -> None:
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    add_footer(fig, footer)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.basename(out_path)}")


# ===----------------------------------------------------------------------=== #
# Single-comm 2-rank curves: latency + bandwidth vs message size
# ===----------------------------------------------------------------------=== #


def single_comm_series(rows: list[dict], field: str = "lat_med_ns") -> dict:
    """{op: {payload: rep_value_ns(field)}} for the canonical 2-rank single-comm
    curves. Restricted to the `scaling` / `p2p_size` experiments so the
    `pairwise` device-pair variations don't pollute the per-op size curve."""

    def keep(r: dict) -> bool:
        return (
            r["experiment"] in ("scaling", "p2p_size")
            and r["n_ranks"] == 2
            and r["n_groups"] == 1
        )

    keys = {(r["op"], r["payload_bytes"]) for r in rows if keep(r)}
    out: dict = defaultdict(dict)
    for op, payload in keys:
        same = [
            r
            for r in rows
            if keep(r) and r["op"] == op and r["payload_bytes"] == payload
        ]
        out[op][payload] = rep_value_ns(same, op, field)
    return out


def plot_size_curves(rows: list[dict], folder: str, footer: str) -> None:
    series = single_comm_series(rows, "lat_med_ns")
    peak = single_comm_series(rows, "pipe_min_ns")  # pipelined per-op (0=off)
    if not series:
        return

    # Latency vs size.
    fig, ax = plt.subplots(figsize=(11, 7))
    for op in sorted(series):
        pts = sorted(series[op].items())
        xs = [p for p, _ in pts]
        ys = [lat / 1e3 for _, lat in pts]  # us
        ax.plot(
            xs, ys, marker="o", label=op, color=OP_COLORS.get(op, "#333333")
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Message size (bytes/rank, log2)")
    ax.set_ylabel("Median latency (us, log)")
    ax.set_title("QCCL op latency vs message size (2 ranks)")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(title="op")
    save(fig, os.path.join(folder, "qccl_latency_vs_size.png"), footer)

    # Bus bandwidth vs size: serialized effective (solid, o) and, where
    # measured, pipelined-peak (dashed, ^) per op.
    fig, ax = plt.subplots(figsize=(11, 7))
    have_peak = False
    for op in sorted(series):
        color = OP_COLORS.get(op, "#333333")
        pts = sorted(series[op].items())
        xs = [p for p, _ in pts]
        ys = [algbw_gbps(p, lat) * bus_factor(op, 2) for p, lat in pts]
        ax.plot(xs, ys, marker="o", label=op, color=color)
        ppts = sorted((p, v) for p, v in peak.get(op, {}).items() if v > 0)
        if ppts:
            have_peak = True
            pxs = [p for p, _ in ppts]
            pys = [algbw_gbps(p, v) * bus_factor(op, 2) for p, v in ppts]
            ax.plot(pxs, pys, marker="^", linestyle="--", color=color)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Message size (bytes/rank, log2)")
    ax.set_ylabel("Bus bandwidth (GB/s)")
    suffix = " (solid=serialized, dashed=pipelined peak)" if have_peak else ""
    ax.set_title("QCCL bus bandwidth vs message size (2 ranks)" + suffix)
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(title="op")
    save(fig, os.path.join(folder, "qccl_busbw_vs_size.png"), footer)


# ===----------------------------------------------------------------------=== #
# Communicator-size scaling
# ===----------------------------------------------------------------------=== #


def scaling_table(rows: list[dict]) -> dict:
    """{op: {n_ranks: {payload: rep_latency_ns}}} for experiment==scaling."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    keys = set()
    for r in rows:
        if r["experiment"] == "scaling":
            keys.add((r["op"], r["n_ranks"], r["payload_bytes"]))
    for op, n, payload in keys:
        same = [
            r
            for r in rows
            if r["experiment"] == "scaling"
            and r["op"] == op
            and r["n_ranks"] == n
            and r["payload_bytes"] == payload
        ]
        out[op][n][payload] = rep_value_ns(same, op)
    return out


def plot_scaling(rows: list[dict], folder: str, footer: str) -> None:
    table = scaling_table(rows)
    if not table:
        return

    for op in sorted(table):
        fig, ax = plt.subplots(figsize=(11, 7))
        for i, n in enumerate(sorted(table[op])):
            pts = sorted(table[op][n].items())
            xs = [p for p, _ in pts]
            ys = [algbw_gbps(p, lat) * bus_factor(op, n) for p, lat in pts]
            ax.plot(
                xs,
                ys,
                marker="o",
                label=f"{n} ranks",
                color=RANK_COLORS[i % len(RANK_COLORS)],
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Message size (bytes/rank, log2)")
        ax.set_ylabel("Bus bandwidth (GB/s)")
        ax.set_title(f"QCCL {op} bus bandwidth vs size, by communicator size")
        ax.grid(True, which="both", linestyle=":", alpha=0.4)
        ax.legend(title="comm size")
        save(fig, os.path.join(folder, f"qccl_scaling_{op}.png"), footer)

    # Bus bandwidth vs communicator size at the largest common payload per op.
    fig, ax = plt.subplots(figsize=(11, 7))
    plotted = False
    for op in sorted(table):
        # Largest payload present at every measured comm size for this op.
        ns = sorted(table[op])
        common = (
            set.intersection(*[set(table[op][n]) for n in ns]) if ns else set()
        )
        if not common:
            continue
        payload = max(common)
        xs = ns
        ys = [
            algbw_gbps(payload, table[op][n][payload]) * bus_factor(op, n)
            for n in ns
        ]
        ax.plot(
            xs,
            ys,
            marker="o",
            label=f"{op} @ {human_bytes(payload)}",
            color=OP_COLORS.get(op, "#333333"),
        )
        plotted = True
    if plotted:
        ax.set_xlabel("Communicator size (ranks)")
        ax.set_ylabel("Bus bandwidth (GB/s)")
        ax.set_title("QCCL bus bandwidth vs communicator size")
        ax.grid(True, which="both", linestyle=":", alpha=0.4)
        ax.legend()
        save(fig, os.path.join(folder, "qccl_busbw_vs_ranks.png"), footer)
    else:
        plt.close(fig)


# ===----------------------------------------------------------------------=== #
# Pairwise device matrix
# ===----------------------------------------------------------------------=== #


def plot_pairwise(rows: list[dict], folder: str, footer: str) -> None:
    pw = [
        r
        for r in rows
        if r["experiment"] == "pairwise" and r["op"] == "send_recv"
    ]
    if not pw:
        return
    payloads = sorted({r["payload_bytes"] for r in pw})
    big = max(payloads)
    small = min(payloads)

    def matrix_for(payload: int) -> tuple[dict, list[int]]:
        # device_set "i,j"; receiver row (local_rank max) -> i->j transfer.
        cell_lat: dict = {}
        devs = set()
        by_set = defaultdict(list)
        for r in pw:
            if r["payload_bytes"] == payload:
                by_set[r["device_set"]].append(r)
        for dset, rs in by_set.items():
            i, j = (int(x) for x in dset.split(","))
            devs.add(i)
            devs.add(j)
            recv = max(rs, key=lambda r: r["local_rank"])
            cell_lat[(i, j)] = float(recv["lat_med_ns"])
        return cell_lat, sorted(devs)

    def render(payload: int, mode: str, out_name: str, title: str) -> None:
        cell_lat, devs = matrix_for(payload)
        if not devs:
            return
        idx = {d: k for k, d in enumerate(devs)}
        m = np.full((len(devs), len(devs)), np.nan)
        for (i, j), lat in cell_lat.items():
            val = algbw_gbps(payload, lat) if mode == "bw" else lat / 1e3
            m[idx[i], idx[j]] = val
            m[idx[j], idx[i]] = val  # assume symmetric link
        fig, ax = plt.subplots(figsize=(9, 7.5))
        cmap = "viridis" if mode == "bw" else "viridis_r"
        im = ax.imshow(m, cmap=cmap)
        ax.set_xticks(range(len(devs)))
        ax.set_yticks(range(len(devs)))
        ax.set_xticklabels(devs)
        ax.set_yticklabels(devs)
        ax.set_xlabel("device")
        ax.set_ylabel("device")
        ax.set_title(title)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("GB/s" if mode == "bw" else "latency (us)")
        cell_fmt = "{:.1f}" if mode == "bw" else "{:.0f}"
        for a in range(len(devs)):
            for b in range(len(devs)):
                if not np.isnan(m[a, b]):
                    ax.text(
                        b,
                        a,
                        cell_fmt.format(m[a, b]),
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=6,
                    )
        save(fig, os.path.join(folder, out_name), footer)

    render(
        big,
        "bw",
        "qccl_pairwise_bw.png",
        f"send/recv bandwidth between devices @ {human_bytes(big)}",
    )
    render(
        small,
        "lat",
        "qccl_pairwise_lat.png",
        f"send/recv latency between devices @ {human_bytes(small)}",
    )


# ===----------------------------------------------------------------------=== #
# Concurrency
# ===----------------------------------------------------------------------=== #


def plot_concurrency(rows: list[dict], folder: str, footer: str) -> None:
    cc = [r for r in rows if r["experiment"] == "concurrency"]
    if not cc:
        return
    # {(op, payload): {k: [per-group median latency ns]}}
    table: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in cc:
        table[(r["op"], r["payload_bytes"])][r["n_groups"]][
            r["group_id"]
        ].append(float(r["lat_med_ns"]))

    fig_bw, ax_bw = plt.subplots(figsize=(11, 7))
    fig_sd, ax_sd = plt.subplots(figsize=(11, 7))
    any_data = False
    for ci, (op, payload) in enumerate(sorted(table)):
        ks = sorted(table[(op, payload)])
        agg, slow, xs = [], [], []
        per_comm = {}
        for k in ks:
            groups = table[(op, payload)][k]
            group_med = [statistics.median(v) for v in groups.values()]
            if not group_med:
                continue
            xs.append(k)
            agg.append(sum(algbw_gbps(payload, g) for g in group_med))
            per_comm[k] = statistics.median(group_med)
        base = per_comm.get(1) or (per_comm[xs[0]] if xs else None)
        for k in xs:
            slow.append(per_comm[k] / base if base else float("nan"))
        if not xs:
            continue
        any_data = True
        color = RANK_COLORS[ci % len(RANK_COLORS)]
        lbl = f"{op} @ {human_bytes(payload)}"
        ax_bw.plot(xs, agg, marker="o", label=lbl, color=color)
        ax_sd.plot(xs, slow, marker="o", label=lbl, color=color)

    if any_data:
        ax_bw.set_xlabel("# concurrent communicators (k, each 2 ranks)")
        ax_bw.set_ylabel("Aggregate algorithm bandwidth (GB/s)")
        ax_bw.set_title("QCCL aggregate bandwidth vs concurrent communicators")
        ax_bw.grid(True, which="both", linestyle=":", alpha=0.4)
        ax_bw.legend()
        save(fig_bw, os.path.join(folder, "qccl_concurrency_bw.png"), footer)

        ax_sd.axhline(1.0, color="gray", linestyle="--", alpha=0.6)
        ax_sd.set_xlabel("# concurrent communicators (k, each 2 ranks)")
        ax_sd.set_ylabel("Per-comm latency relative to k=1 (>1 = contention)")
        ax_sd.set_title(
            "QCCL per-communicator latency under concurrency "
            "(1.0 = no contention)"
        )
        ax_sd.grid(True, which="both", linestyle=":", alpha=0.4)
        ax_sd.legend()
        save(
            fig_sd,
            os.path.join(folder, "qccl_concurrency_slowdown.png"),
            footer,
        )
    else:
        plt.close(fig_bw)
        plt.close(fig_sd)


# ===----------------------------------------------------------------------=== #
# Text summary
# ===----------------------------------------------------------------------=== #


def write_summary(rows: list[dict], folder: str) -> None:
    series = single_comm_series(rows, "lat_med_ns")
    peak = single_comm_series(rows, "pipe_min_ns")
    lines = ["QCCL perf summary (2-rank single-comm)", "=" * 62, ""]
    lines.append(
        f"{'op':<22}{'lat floor (us)':>16}"
        f"{'serial busbw':>16}{'pipelined peak':>16}  (GB/s)"
    )
    for op in sorted(series):
        pts = series[op]
        floor_us = min(pts.values()) / 1e3
        serial = max(
            algbw_gbps(p, lat) * bus_factor(op, 2) for p, lat in pts.items()
        )
        ppts = [(p, v) for p, v in peak.get(op, {}).items() if v > 0]
        peak_bw = (
            max(algbw_gbps(p, v) * bus_factor(op, 2) for p, v in ppts)
            if ppts
            else float("nan")
        )
        lines.append(
            f"{op:<22}{floor_us:>16.1f}{serial:>16.2f}{peak_bw:>16.2f}"
        )
    out = os.path.join(folder, "qccl_summary.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"  wrote {os.path.basename(out)}")


# ===----------------------------------------------------------------------=== #
# Main
# ===----------------------------------------------------------------------=== #


def main() -> None:
    p = argparse.ArgumentParser(description="Plot a QCCL perf sweep CSV.")
    p.add_argument("folder", help="folder containing qccl_perf.csv")
    args = p.parse_args()

    csv_path = os.path.join(args.folder, "qccl_perf.csv")
    rows = load_rows(csv_path)
    footer = provenance()
    print(f"Loaded {len(rows)} rows from {csv_path}")

    plot_size_curves(rows, args.folder, footer)
    plot_scaling(rows, args.folder, footer)
    plot_pairwise(rows, args.folder, footer)
    plot_concurrency(rows, args.folder, footer)
    write_summary(rows, args.folder)
    print("Done.")


if __name__ == "__main__":
    main()
