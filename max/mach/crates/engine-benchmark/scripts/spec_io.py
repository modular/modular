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
"""Shared parsers for speculative-distribution gate artifacts.

The parsers cover the three formats emitted by `spec_dist_harness` and the
env-gated logits/provenance taps:

1. Harness committed-token JSONL (`spec_dist_harness --output`):
   one line per request `{"seed": <u64>, "tokens": [<i64>, ...]}`.
   `tokens[0]` = the prefill next-token (pos0). `tokens[1:]` = the concatenation
   of per-step committed chunks (pos1..). See `run_one` in `spec_dist_harness.rs`.

2. Provenance stderr (`MACH_SPEC_PROVENANCE=1`), emitted from
   `engine-spec-step/src/lib.rs:assemble_committed_tokens`:
     SPECPROV_REQ_START seed=<u64>
     SPECPROV step=<i> row=<r> k=<k> num_accepted=<n> verified_drafts=[..] \
       next_token=<t> committed=[..] last_verify_slot=<n> last_path=<bonus|residual>
     SPECPROV_REQ_END seed=<u64> tokens=[..]
   The decode `step` counter is GLOBAL across requests (a static AtomicU64) and
   equals the decode `tag` in the logits dump below.

3. Target-logits binary dump (`MACH_TARGET_LOGITS_FILE` / `MACH_EAGER_LOGITS_FILE`),
   written by `write_logits_record` in `gemma_mtp_spec_step_executor.rs`. Repeated
   records, little-endian, all rows:
     u64 tag | u8 phase (0=prefill,1=decode) | i64 nrows | i64 vocab |
     nrows*vocab f32   (row-major; decode row i == verify slot i)
   Logits are post-softcap (30*tanh(x/30)), pre-temperature/top-k/top-p/softmax.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field

import numpy as np

VOCAB = 262_144

# ---- 1. committed-token JSONL ------------------------------------------------


def load_committed_jsonl(path: str) -> dict[int, list[int]]:
    """seed -> committed token list (tokens[0]=prefill next-token, tokens[1:]=spec)."""
    out: dict[int, list[int]] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[int(rec["seed"])] = [int(t) for t in rec["tokens"]]
    return out


# ---- 2. provenance stderr ----------------------------------------------------

_STEP_RE = re.compile(
    r"SPECPROV step=(\d+) row=(\d+) k=(\d+) num_accepted=(\d+) "
    r"verified_drafts=\[([^\]]*)\] next_token=(-?\d+) committed=\[([^\]]*)\] "
    r"last_verify_slot=(\d+) last_path=(\w+)"
)
_REQ_START_RE = re.compile(r"SPECPROV_REQ_START seed=(\d+)")
_REQ_END_RE = re.compile(r"SPECPROV_REQ_END seed=(\d+) tokens=\[([^\]]*)\]")


def _parse_int_list(s: str) -> list[int]:
    s = s.strip()
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",")]


@dataclass
class SpecStep:
    step: int  # global decode step == logits-dump tag
    row: int
    k: int
    num_accepted: int
    verified_drafts: list[int]
    next_token: int
    committed: list[int]
    last_verify_slot: int
    last_path: str  # "bonus" | "residual"


@dataclass
class SpecRequest:
    seed: int
    steps: list[SpecStep] = field(default_factory=list)
    end_tokens: list[int] = field(default_factory=list)


def load_provenance(path: str) -> list[SpecRequest]:
    """Parse the SPECPROV stderr stream into per-request step sequences.

    bs=1 harness => one row per step; steps are appended to the currently-open
    request between REQ_START/REQ_END.
    """
    reqs: list[SpecRequest] = []
    cur: SpecRequest | None = None
    with open(path, errors="replace") as f:
        for line in f:
            m = _REQ_START_RE.search(line)
            if m:
                cur = SpecRequest(seed=int(m.group(1)))
                reqs.append(cur)
                continue
            m = _REQ_END_RE.search(line)
            if m and cur is not None:
                cur.end_tokens = _parse_int_list(m.group(2))
                cur = None
                continue
            m = _STEP_RE.search(line)
            if m and cur is not None:
                cur.steps.append(
                    SpecStep(
                        step=int(m.group(1)),
                        row=int(m.group(2)),
                        k=int(m.group(3)),
                        num_accepted=int(m.group(4)),
                        verified_drafts=_parse_int_list(m.group(5)),
                        next_token=int(m.group(6)),
                        committed=_parse_int_list(m.group(7)),
                        last_verify_slot=int(m.group(8)),
                        last_path=m.group(9),
                    )
                )
    return reqs


@dataclass
class EmittedToken:
    """One committed token located in the emitted stream + its provenance."""

    out_pos: (
        int  # global output position (pos0=prefill; spec tokens start pos1)
    )
    token: int
    step: int  # global decode step
    verify_slot: int  # local slot within the step's committed chunk
    path: str  # "accepted_draft" | "residual" | "bonus"


def emitted_stream(req: SpecRequest) -> list[EmittedToken]:
    """Reconstruct the per-request emitted spec stream (pos1..) with provenance.

    For a step with committed=[d0..d_{n-1}, next] (n=num_accepted):
      - the first n tokens are accepted drafts: verify_slot=j, path=accepted_draft
      - the final token is next_token: verify_slot=n, path=last_path (residual|bonus)
    pos0 (prefill next-token) is NOT covered by provenance; spec positions start at 1.
    """
    toks: list[EmittedToken] = []
    pos = 1
    for st in req.steps:
        n = st.num_accepted
        for j in range(n):
            toks.append(
                EmittedToken(pos, st.committed[j], st.step, j, "accepted_draft")
            )
            pos += 1
        # final committed token = next_token at slot n
        toks.append(
            EmittedToken(pos, st.committed[-1], st.step, n, st.last_path)
        )
        pos += 1
    return toks


# ---- 3. target-logits binary dump -------------------------------------------

_HDR = struct.Struct("<Qbqq")  # tag u64, phase i8, nrows i64, vocab i64


@dataclass
class LogitsRecord:
    tag: int
    phase: int  # 0=prefill, 1=decode
    nrows: int
    vocab: int
    logits: np.ndarray  # shape [nrows, vocab], f32, post-softcap


def load_logits_dump(path: str) -> list[LogitsRecord]:
    """Parse the append-only MACH_*_LOGITS_FILE binary into records.

    NOTE header packs u8 phase; struct '<QbqQ' would misalign — the writer emits
    exactly: 8B tag, 1B phase, 8B nrows, 8B vocab, then nrows*vocab*4 B.
    """
    recs: list[LogitsRecord] = []
    with open(path, "rb") as f:
        data = f.read()
    off = 0
    n = len(data)
    while off < n:
        if off + _HDR.size > n:
            break
        tag, phase, nrows, vocab = _HDR.unpack_from(data, off)
        off += _HDR.size
        need = nrows * vocab * 4
        if off + need > n:
            raise ValueError(
                f"truncated logits record at tag={tag} (want {need}B)"
            )
        arr = np.frombuffer(
            data, dtype="<f4", count=nrows * vocab, offset=off
        ).reshape(nrows, vocab)
        off += need
        recs.append(LogitsRecord(tag, phase, nrows, vocab, arr.copy()))
    return recs


def logits_by_tag(
    recs: list[LogitsRecord], phase: int = 1
) -> dict[int, LogitsRecord]:
    """Index decode records by tag (== global decode step)."""
    return {r.tag: r for r in recs if r.phase == phase}


# ---- sampler-space projection (match the fused sampler's transform) ---------


def to_prob(
    logits_row: np.ndarray,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float = 1.0,
) -> np.ndarray:
    """Project a post-softcap logit row to the sampled probability distribution.

    Mirrors the sampler order used by both arms: temperature scale, top-k mask,
    top-p (nucleus) mask, softmax. With the phase2 landmine config (temp=1,
    top_k>=vocab, top_p=1) this reduces to a plain softmax over post-softcap
    logits. Do NOT re-apply softcap (already applied per the MEF sidecar).
    """
    x = logits_row.astype(np.float64)
    if temperature != 1.0:
        x = x / temperature
    if top_k is not None and top_k < x.shape[0]:
        thresh = np.partition(x, -top_k)[-top_k]
        x = np.where(x >= thresh, x, -np.inf)
    x = x - np.max(x)
    p = np.exp(x)
    p /= p.sum()
    if top_p < 1.0:
        order = np.argsort(p)[::-1]
        csum = np.cumsum(p[order])
        cut = np.searchsorted(csum, top_p) + 1
        keep = order[:cut]
        mask = np.zeros_like(p)
        mask[keep] = p[keep]
        p = mask / mask.sum()
    return p


def tv(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.abs(p - q).sum())


def kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    m = p > 0
    return float(np.sum(p[m] * np.log((p[m] + eps) / (q[m] + eps))))
