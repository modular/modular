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
"""Regression gate: spec committed-token distribution vs its OWN verified target.

DISCLOSURE (cursor Round 11/12, mandatory): this validates the spec sampler against a
PREFILL-oracle-equivalent target (softmax of the captured fused slot-i logits). This is
a REPLACED criterion, not the original Slice-4 criterion (spec inside the eager 99%
envelope): the eager envelope was the WRONG reference (eager is a decode-path arm; the
spec verify-forward is prefill-like, and they differ by benign prefill-vs-decode
numerics). Prefill is NOT axiomatically canonical over incremental decode; residual
uncertainty about which forward path is "more correct" stands. This gate therefore
proves only that the spec SAMPLER faithfully reproduces the distribution of the logits
it is handed — NOT "no spec bug" in an absolute sense.

Redesign fixing the Round-12 REJECTED gate (vacuous: noise floor summed over ~262k tail
tokens made the TV threshold exceed the max possible TV=1.0, so it could never fail):
- PINNED prompt / prefix / position / min-N (never infer the modal prefix at test time).
- >= MIN_N conditioned samples required (default 10000; 20000 preferred) for power vs a
  ~2pp regression.
- BINNED statistic: target's top tokens to >=99% cumulative mass (cap TOP_CAP) PLUS one
  explicit REMAINDER bin, so a regression that reallocates tail mass without moving a
  top token is still caught, and the noise floor is over ~K+1 bins (has power at feasible n).
- Parametric-bootstrap-calibrated TV threshold, PLUS a chi-square GOF p-value,
  PLUS multiplicity-corrected per-bin z. Sub-tests use a conservative alpha/10
  allocation so the Monte Carlo clean false-fail rate stays near the requested
  familywise alpha.
- Verifies EVERY matching target-logit row is identical (not just the first).
- Cross-checks the live-capture target against a PINNED GOLDEN target (npy + sha256) so a
  future forward-pass regression cannot move target and observations together and self-cancel.

Path-preserving fixture (Round-8h): use prompt `2,106,1645,108,236798`, condition on
generated pos0 == `236789`, and test generated pos1. Pos1 is provenance-confirmed as a
K>0 speculative commit (accepted draft or residual), not the K=0 prefill/bonus token that
invalidated the earlier extended-prompt pos0 gate. Fixture pins prompt/prefix/pos/N + the
golden target npy+hash.

CI harness command:
  # Small debug-MEF run (live target/phase check).
  MACH_SPEC_PROVENANCE=1 \
  MACH_TARGET_LOGITS_FILE=<live_logits.bin> \
  spec_dist_harness --spec --model <debuglogits nu5 MEF> \
    --spec-model-path <assistant> --weights <dir> \
    --num-speculative-tokens 3 --prompt-tokens 2,106,1645,108,236798 \
    --num-seeds 700 --seed-base <S1> --max-new-tokens 4 \
    --temperature 1.0 --top-k 262144 --top-p 1.0 \
    --output <live_committed.jsonl> 2><live_prov.stderr>
  # Large production-MEF run (distribution statistic; logits off).
  MACH_SPEC_PROVENANCE=1 \
  spec_dist_harness --spec --model <prod nu5 MEF> \
    --spec-model-path <assistant> --weights <dir> \
    --num-speculative-tokens 3 --prompt-tokens 2,106,1645,108,236798 \
    --num-seeds 15000 --seed-base <S2> --max-new-tokens 4 \
    --temperature 1.0 --top-k 262144 --top-p 1.0 \
    --output <committed.jsonl> 2><prov.stderr>
  python3 max/mach/crates/engine-benchmark/scripts/regression_spec_vs_target.py \
    --committed <committed.jsonl> --prov <prov.stderr> \
    --live-committed <live_committed.jsonl> --live-prov <live_prov.stderr> \
    --live-logits <live_logits.bin> \
    --golden <pathfix_pos1_golden.npy> \
    --golden-sha256 1d0e8cf8d143af7245e8092acb78642fa6756fc232ac2745531a1b03d11cd563 \
    --prefix 236789 --pos 1 --min-n 10000

Exit non-zero on FAIL (CI-runnable). Run with --selftest for the no-GPU calibration+power check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from spec_io import (
    LogitsRecord,
    SpecRequest,
    emitted_stream,
    load_logits_dump,
    load_provenance,
    logits_by_tag,
    to_prob,
)

TOP_CAP = 32
CUM_MASS = 0.99
DEFAULT_GOLDEN = Path(__file__).with_name("pathfix_pos1_golden.npy")


def build_bins(target: np.ndarray) -> np.ndarray:
    """Token ids for top-mass bins; the remainder bin is implicit."""
    order = np.argsort(target)[::-1]
    cum = np.cumsum(target[order])
    k = int(np.searchsorted(cum, CUM_MASS) + 1)
    k = min(max(k, 1), TOP_CAP)
    return order[:k]


def to_binned(p: np.ndarray, bin_tokens: np.ndarray) -> np.ndarray:
    """[p(bin_0)..p(bin_{K-1}), remainder]."""
    head = p[bin_tokens]
    return np.append(head, max(0.0, 1.0 - head.sum()))


def tv(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * float(np.abs(a - b).sum())


def bootstrap_tv_threshold(
    target_binned: np.ndarray,
    n: int,
    alpha: float,
    B: int = 200_000,
    seed: int = 12345,
) -> float:
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, target_binned, size=B) / n
    tvs = 0.5 * np.abs(draws - target_binned).sum(axis=1)
    return float(np.quantile(tvs, 1.0 - alpha))


def _chi2_crit(df: int, a: float) -> float:
    """Wilson-Hilferty critical value: chi2 upper-a quantile for `df` d.o.f."""
    if df <= 0:
        return float("inf")
    z = statistics.NormalDist().inv_cdf(1.0 - a)
    return df * (1.0 - 2.0 / (9 * df) + z * math.sqrt(2.0 / (9 * df))) ** 3


def gate_thresholds(
    target_binned: np.ndarray, n: int, alpha: float
) -> tuple[float, float, float, float, int]:
    """Precompute thresholds once; reuse across Monte Carlo replicates."""
    a3 = alpha / 10.0
    tv_thresh = bootstrap_tv_threshold(target_binned, n, a3)
    z_thresh = float(
        statistics.NormalDist().inv_cdf(1.0 - a3 / (2.0 * len(target_binned)))
    )
    df = int((target_binned * n > 0).sum()) - 1
    return tv_thresh, a3, z_thresh, _chi2_crit(df, a3), df


def eval_with(
    obs_binned: np.ndarray,
    target_binned: np.ndarray,
    n: int,
    tv_thresh: float,
    a3: float,
    z_thresh: float,
    chi2_crit: float,
    df: int,
) -> tuple[bool, str]:
    exp = target_binned * n
    keep = exp > 0
    chi2_stat = float(
        np.sum((obs_binned[keep] * n - exp[keep]) ** 2 / exp[keep])
    )
    observed_tv = tv(obs_binned, target_binned)
    se = np.sqrt(target_binned * (1 - target_binned) / n)
    z = np.zeros_like(obs_binned)
    np.divide(obs_binned - target_binned, se, out=z, where=se > 0)
    worst_z = float(np.max(np.abs(z)))
    ok = (
        observed_tv <= tv_thresh
        and chi2_stat <= chi2_crit
        and worst_z <= z_thresh
    )
    msg = (
        f"n={n} bins={len(target_binned)} TV={observed_tv:.5f} "
        f"thresh(a_sub={a3:.1e})={tv_thresh:.5f} "
        f"chi2={chi2_stat:.1f}(crit {chi2_crit:.1f},df {df}) "
        f"worst|z|={worst_z:.2f}(cap {z_thresh:.2f}) "
        f"[familywise alpha<={a3 * 3:.0e}]"
    )
    return ok, msg


def evaluate(
    obs_binned: np.ndarray, target_binned: np.ndarray, n: int, alpha: float
) -> tuple[bool, str]:
    tt, a3, zt, cc, df = gate_thresholds(target_binned, n, alpha)
    return eval_with(obs_binned, target_binned, n, tt, a3, zt, cc, df)


def _fail_count_vec(
    draws: np.ndarray,
    tb: np.ndarray,
    n: int,
    tv_thresh: float,
    z_thresh: float,
    chi2_crit: float,
) -> int:
    """Vectorized fail-count over many binned draws (rows). fail = any sub-test trips."""
    exp = tb * n
    keep = exp > 0
    tv_all = 0.5 * np.abs(draws - tb).sum(axis=1)
    chi2_all = (((draws[:, keep] * n - exp[keep]) ** 2) / exp[keep]).sum(axis=1)
    se = np.sqrt(tb * (1 - tb) / n)
    z = np.zeros_like(draws)
    np.divide(draws - tb, se, out=z, where=se > 0)
    zmax = np.max(np.abs(z), axis=1)
    fail = (tv_all > tv_thresh) | (chi2_all > chi2_crit) | (zmax > z_thresh)
    return int(fail.sum())


def extract_target(
    reqs: Sequence[SpecRequest],
    recs: Sequence[LogitsRecord],
    prefix: tuple[int, ...],
    pos: int,
    committed: Mapping[int, Sequence[int]],
) -> tuple[np.ndarray | None, int, float | None, int]:
    """PHASE-AWARE live target extraction. Returns (softmax, n_rows, max|dev|, phase).

    - pos == 0 : the token is the PREFILL bonus (K=0), whose pre-sampling logits live in
      a phase-0 record (deterministic for a fixed prompt). Round-13 lesson: pos0 is NOT a
      speculative commit; do not read a phase-1 decode row for it.
    - pos >= 1 : a K>0 spec-decode commit; read the phase-1 record for that step at the
      committed verify_slot (via emitted_stream, which numbers spec tokens from pos1).
    Every matching row must be byte-identical (deterministic forward) or we refuse.
    """
    if pos == 0:
        pre = [r for r in recs if r.phase == 0]
        if not pre:
            return None, 0, None, 0
        A = np.stack(
            [r.logits[-1] for r in pre]
        )  # prefill next-token = last row
        return to_prob(A[0]), len(pre), float(np.abs(A - A[0]).max()), 0
    logmap = logits_by_tag(recs, phase=1)
    rows = []
    for req in reqs:
        stream = {e.out_pos: e for e in emitted_stream(req)}
        et = stream.get(pos)
        if et is None:
            continue
        toks = committed.get(req.seed)
        if toks is None or tuple(toks[: len(prefix)]) != prefix:
            continue
        rec = logmap.get(et.step)
        if rec is not None and rec.nrows > et.verify_slot:
            rows.append(rec.logits[et.verify_slot])
    if not rows:
        return None, 0, None, 1
    A = np.stack(rows)
    return to_prob(A[0]), len(rows), float(np.abs(A - A[0]).max()), 1


def _as_prob(arr: np.ndarray) -> np.ndarray:
    return to_prob(arr) if arr.ndim == 1 and float(arr.max()) > 1.5 else arr


def validate_spec_path(
    reqs: Sequence[SpecRequest],
    prefix: tuple[int, ...],
    pos: int,
    committed: Mapping[int, Sequence[int]],
) -> tuple[int, set[str]]:
    """Returns the producing paths for conditioned samples at `pos`."""
    paths: set[str] = set()
    checked = 0
    for req in reqs:
        toks = committed.get(req.seed)
        if (
            toks is None
            or len(toks) <= pos
            or tuple(toks[: len(prefix)]) != prefix
        ):
            continue
        stream = {e.out_pos: e for e in emitted_stream(req)}
        et = stream.get(pos)
        if et is None:
            continue
        checked += 1
        paths.add(et.path)
    return checked, paths


def run_gate(args: argparse.Namespace) -> int:
    committed: dict[int, list[int]] = {}
    with open(args.committed, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                committed[int(r["seed"])] = [int(t) for t in r["tokens"]]
    # Empty --prefix == no post-hoc conditioning (extended-prompt mode: the
    # conditioning prefix is baked into the prompt, so every request qualifies at pos).
    prefix = (
        tuple(int(x) for x in args.prefix.split(","))
        if args.prefix.strip()
        else ()
    )
    golden = np.load(args.golden)
    gp = _as_prob(golden)
    gh = hashlib.sha256(np.ascontiguousarray(golden).tobytes()).hexdigest()
    if args.golden_sha256 and gh != args.golden_sha256:
        print(
            f"FAIL: golden sha256 mismatch {gh} != {args.golden_sha256}",
            file=sys.stderr,
        )
        return 2

    live_committed_path = args.live_committed or args.committed
    live_prov_path = args.live_prov or args.prov
    live_logits_path = args.live_logits or args.logits
    if not args.prov or not live_prov_path or not live_logits_path:
        print(
            "FAIL: --prov plus --live-prov/--live-logits are required",
            file=sys.stderr,
        )
        return 2

    # K>0 path check on the large statistical run.
    stat_reqs = load_provenance(args.prov)
    path_n, paths = validate_spec_path(stat_reqs, prefix, args.pos, committed)
    if path_n == 0:
        print(
            "FAIL: no provenance rows for conditioned samples", file=sys.stderr
        )
        return 2
    if "bonus" in paths:
        print(
            f"FAIL: tested pos includes K=0 bonus path rows: {sorted(paths)}",
            file=sys.stderr,
        )
        return 2
    print(f"path check OK: {path_n} conditioned rows via {sorted(paths)}")

    # LIVE cross-check (Round-13 requirement): actually read the intended row from the
    # capture and confirm it equals the golden BEFORE running stats. A golden hash alone
    # is not a live cross-check. Phase-aware: pos0 reads phase-0, pos>=1 reads phase-1.
    live_committed: dict[int, list[int]] = {}
    with open(live_committed_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                live_committed[int(r["seed"])] = [int(t) for t in r["tokens"]]
    live_reqs = load_provenance(live_prov_path)
    recs = load_logits_dump(live_logits_path)
    live, nrows, maxdev, phase = extract_target(
        live_reqs, recs, prefix, args.pos, live_committed
    )
    if live is None:
        print(
            "FAIL: no live target rows (wrong phase/prefix/pos?)",
            file=sys.stderr,
        )
        return 2
    if maxdev != 0.0:
        print(
            f"FAIL: live target rows differ (max|dev|={maxdev:.3e})",
            file=sys.stderr,
        )
        return 2
    if tv(live, gp) > 1e-6:
        print(
            f"FAIL: live target != golden (TV={tv(live, gp):.2e}); phase={phase} "
            f"live_argmax={int(np.argmax(live))} golden_argmax={int(np.argmax(gp))}",
            file=sys.stderr,
        )
        return 2
    print(
        f"live cross-check OK: {nrows} identical phase-{phase} rows, live==golden "
        f"(argmax {int(np.argmax(gp))}, sha {gh[:12]})"
    )

    bins = build_bins(gp)
    tb = to_binned(gp, bins)
    hist: dict[int, int] = {}
    n = 0
    for toks in committed.values():
        if len(toks) <= args.pos or tuple(toks[: len(prefix)]) != prefix:
            continue
        n += 1
        hist[toks[args.pos]] = hist.get(toks[args.pos], 0) + 1
    if n < args.min_n:
        print(
            f"FAIL: only n={n} conditioned samples (< min_n={args.min_n})",
            file=sys.stderr,
        )
        return 2
    if path_n != n:
        print(
            f"FAIL: provenance rows ({path_n}) != conditioned samples ({n})",
            file=sys.stderr,
        )
        return 2
    obs = np.zeros(len(gp))
    for k, v in hist.items():
        obs[k] = v / n
    ok, msg = evaluate(to_binned(obs, bins), tb, n, args.alpha)
    print(msg)
    print(
        ("PASS" if ok else "FAIL")
        + " - spec committed matches its OWN verified target"
    )
    return 0 if ok else 1


def selftest(args: argparse.Namespace) -> int:
    """No-GPU calibration + MONTE-CARLO POWER check on the golden target.

    Round-13 fix: report POWER as a detection RATE over many replicate draws, NOT a
    single draw per shift (one draw is not a power estimate). Calibration: the clean
    false-fail RATE must be <= familywise alpha. Power: inject each shift in the
    WORST-CASE location (between the two largest bins = max SE) and report the fraction
    of replicates the gate FAILS (detects). Requirement: clean false-fail-rate <= alpha
    AND power(2pp) high.
    """
    golden = np.load(args.golden)
    gp = _as_prob(golden)
    bins = build_bins(gp)
    tb = to_binned(gp, bins)
    n = args.selftest_n
    R = args.selftest_reps
    big = np.argsort(tb)[::-1][:2]

    tv_thresh, _a3, z_thresh, chi2_crit, df = gate_thresholds(tb, n, args.alpha)

    def fails(dist: np.ndarray, reps: int, seed: int) -> int:
        c = np.random.default_rng(seed)
        draws = c.multinomial(n, dist, size=reps) / n
        return _fail_count_vec(draws, tb, n, tv_thresh, z_thresh, chi2_crit)

    print(
        f"[selftest n={n}] bins={len(tb)} top_bin_p={tb[0]:.4f} "
        f"remainder_p={tb[-1]:.4f} worst-case shift between bins {big.tolist()} "
        f"(p={tb[big[0]]:.3f}/{tb[big[1]]:.3f}) familywise alpha={args.alpha:.0e} "
        f"tv_thresh={tv_thresh:.4f} z_thresh={z_thresh:.2f} "
        f"chi2_crit={chi2_crit:.1f}(df {df})"
    )
    # CALIBRATION: estimate the clean false-fail rate with enough reps to resolve alpha.
    cal_reps = max(
        R, int(50 / args.alpha)
    )  # ~50 expected failures at the target rate
    cf = fails(tb, cal_reps, 202)
    ff = cf / cal_reps
    # one-sided 99% Poisson upper bound on the true rate (honest CI, MC noise aware)
    ub = (cf + 2.33 * math.sqrt(cf) + 1) / cal_reps
    print(
        f"  CALIBRATION clean false-fail: {cf}/{cal_reps} = {ff:.2e} "
        f"(99% upper bound {ub:.2e}; Bonferroni target familywise {args.alpha:.0e})"
    )
    # POWER: detection rate over R replicates at each worst-case shift.
    power = {}
    for shift in (0.01, 0.015, 0.017, 0.02, 0.03):
        corr = tb.copy()
        corr[big[0]] -= shift
        corr[big[1]] += shift
        corr = np.clip(corr, 0, None)
        corr /= corr.sum()
        power[shift] = fails(corr, R, 303) / R
        print(
            f"  POWER @ {shift * 100:.1f}pp worst-case = "
            f"{power[shift] * 100:.1f}%  (reps={R})"
        )
    # Allow Monte Carlo noise around the target while still requiring a tight upper bound.
    calib_ok = ub <= 2 * args.alpha
    good = calib_ok and power.get(0.02, 0) >= 0.90
    print(
        f"SELFTEST {'OK' if good else 'BROKEN'}: calibration near Bonferroni target "
        f"(99%UB<=2a) AND power(2pp)>=90%"
    )
    return 0 if good else 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--committed", default="")
    ap.add_argument("--prov", default="")
    ap.add_argument(
        "--logits", default="", help="deprecated alias for --live-logits"
    )
    ap.add_argument("--live-committed", default="")
    ap.add_argument("--live-prov", default="")
    ap.add_argument("--live-logits", default="")
    ap.add_argument(
        "--golden",
        default=str(DEFAULT_GOLDEN),
        help="pinned golden target npy (logits or probs)",
    )
    ap.add_argument("--golden-sha256", default="")
    ap.add_argument(
        "--prefix", default="", help="comma prefix to condition on (PINNED)"
    )
    ap.add_argument("--pos", type=int)
    ap.add_argument("--min-n", type=int, default=10000)
    ap.add_argument(
        "--alpha",
        type=float,
        default=1e-4,
        help="target clean false-fail rate; sub-tests use conservative alpha/10",
    )
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-n", type=int, default=15000)
    ap.add_argument(
        "--selftest-reps",
        type=int,
        default=2000,
        help="Monte-Carlo replicates for the power estimate",
    )
    args = ap.parse_args()
    if args.selftest:
        return selftest(args)
    if not args.committed:
        print("need --committed (or --selftest)", file=sys.stderr)
        return 2
    if not args.prefix or args.pos is None:
        print("need --prefix and --pos for gate mode", file=sys.stderr)
        return 2
    return run_gate(args)


if __name__ == "__main__":
    sys.exit(main())
