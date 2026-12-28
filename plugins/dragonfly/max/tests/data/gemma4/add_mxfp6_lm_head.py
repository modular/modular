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

"""Add a packed MXFP6 `lm_head` to an existing MXFP6-crouton Gemma 4 checkpoint.

Gemma ties `lm_head` to `embed_tokens`, so a source checkpoint has no
`lm_head` tensor of any kind and `convert_fp16_to_crouton_to_mxfp6.py`'s
selection patterns (which match per-layer projections only) leave the vocab
projection in fp16. That makes it the one matmul in the model still reading
fp16 weights, and at `262144 x hidden` the largest single weight read in a
decode step.

This script un-ties it: it quantizes and packs the fp16 `embed_tokens.weight`
into `lm_head.mxfp6_caller_packed_crouton`, which
`weight_adapters.has_mxfp6_packed_lm_head` detects and
`Mxfp6VocabProjection` consumes. The embedding table itself is left
untouched and exact -- its gather reads one row per token on the host, so
compressing it would buy nothing and would perturb every layer's input.

`convert_fp16_to_crouton_to_mxfp6.py` emits this tensor itself, so a
checkpoint converted from scratch already carries it. This script is for the
ones that predate that, and it is ADDITIVE: it writes one new shard and one
new `weight_map` entry and leaves the (tens of GB of) existing shards alone,
so such a checkpoint is upgraded in minutes rather than reconverted in hours.
The packing is the converter's own `write_packed_lm_head`, so both routes
write the same bytes under the same name.

Usage:

    # Upgrade a checkpoint in place. This is the normal path: it keeps one
    # checkpoint per model, so nothing downstream has to pick between two.
    python3 add_mxfp6_lm_head.py --ckpt /path/to/mxfp6-crouton

    # Build a sibling instead, sharing the base shards by symlink and
    # carrying only the new tensor as real bytes. For a temporary A/B of the
    # packed head against the fp16 one; delete it afterwards, because a
    # lingering sibling is a second variant of the same model.
    python3 add_mxfp6_lm_head.py --ckpt /path/to/mxfp6-crouton \\
        --out-dir /tmp/mxfp6-crouton-packed-head
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from convert_fp16_to_crouton_to_mxfp6 import (
    INDEX_NAME,
    MXFP6_LM_HEAD_SHARD_NAME,
    _verify_bvonhofe_quantize_matches_scalar_reference,
    _verify_pack_caller_packed_crouton_roundtrip,
    resolve_lm_head_source,
    shard_of_tensor,
    write_packed_lm_head,
)


def _write_index(ckpt: Path, out_dir: Path, lm_head: str) -> None:
    """Copies the source index with one added `weight_map` entry.

    The `metadata` block is unchanged: it describes the packed FORMAT (layout
    version, chunk geometry), which this tensor shares with every other packed
    tensor in the checkpoint.
    """
    index = json.loads((ckpt / INDEX_NAME).read_text())
    index["weight_map"][lm_head] = MXFP6_LM_HEAD_SHARD_NAME
    (out_dir / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n")


def _link_source_files(ckpt: Path, out_dir: Path) -> None:
    """Symlinks everything but the index, which is rewritten."""
    for path in sorted(ckpt.iterdir()):
        if not path.is_file() or path.name in (
            INDEX_NAME,
            MXFP6_LM_HEAD_SHARD_NAME,
        ):
            continue
        link = out_dir / path.name
        if not link.exists():
            link.symlink_to(path.resolve())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--ckpt",
        required=True,
        help="MXFP6-crouton checkpoint dir to read the embedding table from.",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help=(
            "Where to write the new shard and index. Defaults to --ckpt (an "
            "in-place upgrade); anything else gets symlinks to --ckpt's other "
            "files, so only the new tensor costs disk."
        ),
    )
    args = ap.parse_args()

    # The converter's own self-checks for the two things this script uses: that
    # the vectorized quantizer still reproduces bvonhofe's scalar reference,
    # and that the bit-pack round-trips. Both are pure numpy, so a numpy
    # version drift is exactly the way this could silently write a subtly wrong
    # tensor -- cheap to rule out before spending minutes on the real table.
    _verify_bvonhofe_quantize_matches_scalar_reference()
    _verify_pack_caller_packed_crouton_roundtrip()

    ckpt = Path(args.ckpt).expanduser()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else ckpt
    # Resolve before creating anything, so a checkpoint this cannot upgrade
    # leaves no half-built sibling behind.
    head_src = resolve_lm_head_source(shard_of_tensor(ckpt))

    print(f"src:  {ckpt}\ndst:  {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir != ckpt:
        _link_source_files(ckpt, out_dir)
    _write_index(ckpt, out_dir, write_packed_lm_head(out_dir, *head_src))
    print(f"updated {out_dir / INDEX_NAME}")


if __name__ == "__main__":
    main()
