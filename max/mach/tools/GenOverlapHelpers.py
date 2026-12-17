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
"""Build and export the overlap-scheduling decode-feedback helper MEFs.

Overlap scheduling (Linear DISTINF-134) keeps step N's sampled token
device-resident so step N+1's decode input is realized on-device instead of via
a host round-trip. This tool builds each helper graph and exports it as its own
``.mef``.

Most graphs are *functional* (a scatter returns a new tensor rather than mutating
in place): the buffers are sized by sequence count, not vocab, so a one-tensor
handle swap per step is negligible and avoids buffer-input plumbing. Shapes are
symbolic (``n_slots``/``batch``) so a single MEF works across batch sizes.

``realize_future_tokens_inplace`` is the exception, and the reason is graph
capture: a captured forward bakes its input addresses, so the token input has to
keep the address the graph was captured against instead of being handed a fresh
per-step output tensor. See ``max/mach/docs/overlap-scheduling.md``.

``gen_mef`` calls :func:`export_beside` after every export, so the helpers sit
beside the model MEF under the names engine-cli looks for. ``main`` is the
standalone generator for a directory of older exports.

The producer side of DISTINF-146. The consumer (invoking these in the GPU
sampler + PersistentInputMap hot path) is DISTINF-138.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from max._artifact.overlap_helpers import (
    REALIZE_DRAFTS_MEF,
    REALIZE_INPLACE_MEF,
    REALIZE_SPEC_TOKENS_MEF,
    SPEC_REALIZE_INPLACE_MEF,
    SPEC_REALIZE_MIXED_INPLACE_MEF,
    UPDATE_CACHE_LENGTHS_MEF,
    SpecFeed,
    attention_cache_count,
    helper_builds,
)
from max.driver import CPU, Accelerator, Device, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph
from max.nn.kv_cache import CacheLeafParamInterface

logger = logging.getLogger("gen_overlap_helpers")


def shared_cache_feed(
    n_devices: int, data_parallel_degree: int, draft_scores: bool = False
) -> SpecFeed:
    """Returns the feed of an engine that shares one cache-length buffer per
    device across its KV groups.

    It is the replica-sliced feed at one KV group. The registry engine that
    shares its cache lengths requires it under its M3 name, which the
    replica count is spelled into, since the input count is the same at
    every degree. ``draft_scores`` adds the scores scatter a per-row verify
    boot demands, and the ``_scores`` suffix its gate checks.
    """
    dp = max(data_parallel_degree, 1)
    scores = "_scores" if draft_scores else ""
    return SpecFeed(
        tp=n_devices,
        kv_groups=1,
        dp=dp,
        draft_scores=draft_scores,
        graph_name=f"m3_dp{dp}_spec_realize_inplace{scores}",
    )


def export_spec_feeds(
    kv_params: CacheLeafParamInterface,
    *,
    n_devices: int,
    data_parallel_degree: int,
    next_draft_dtype: DType,
    may_share_cache_lengths: bool,
    kv_groups: int | None = None,
    positions: bool = False,
    per_row_verify: bool = False,
) -> tuple[SpecFeed, SpecFeed | None]:
    """Sizes the in-place spec feeds a speculative registry export's engine
    may load.

    The first is sized by the export's devices, KV groups and draft dtype.
    The second is the shared-cache feed (:func:`shared_cache_feed`). The
    export cannot tell which of the two its engine takes, so one that may
    share its cache lengths ships both, and the engine loads the one its
    geometry names. Only an eight-device export can take the shared-cache
    feed.

    Args:
        kv_params: The export's KV parameter tree.
        n_devices: The devices the export is compiled for.
        data_parallel_degree: The export's attention replicas.
        next_draft_dtype: The dtype of the fused graph's
            ``next_draft_tokens`` output.
        may_share_cache_lengths: Whether the export's engine may share its
            cache lengths across KV groups.
        kv_groups: The KV groups its engine feeds, for an export that
            records a count of its own. Defaults to the attention caches in
            ``kv_params``.
        positions: Whether the fused graph takes 3-axis (M-RoPE) positions,
            which the tensor-parallel feed then advances too.
        per_row_verify: Whether the export verifies a per-row prefix of its
            drafts from their scores. The data-parallel and shared-cache
            feeds then scatter them; the tensor-parallel feed has no scores
            destination, and its engine loads it without them.

    Returns:
        The feed sized by the export's geometry, and the shared-cache feed
        or ``None``.
    """
    feed = SpecFeed(
        tp=n_devices,
        kv_groups=(
            attention_cache_count(kv_params) if kv_groups is None else kv_groups
        ),
        dp=data_parallel_degree if data_parallel_degree > 1 else 0,
        next_draft_dtype=next_draft_dtype,
        positions=positions,
        draft_scores=per_row_verify and data_parallel_degree > 1,
    )
    shared = (
        shared_cache_feed(
            n_devices, data_parallel_degree, draft_scores=per_row_verify
        )
        if may_share_cache_lengths
        and n_devices == 8
        and 8 % max(data_parallel_degree, 1) == 0
        else None
    )
    return feed, shared


def _export(
    device: str,
    device_ids: Sequence[int],
    build: Callable[[list[DeviceRef]], Graph],
    path: Path,
) -> None:
    """Compiles the graph ``build`` returns on the GPUs ``device_ids`` name
    (or on the CPU) and exports its MEF to ``path``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    devices: list[Device] = (
        [Accelerator(id=i) for i in device_ids] if device == "gpu" else [CPU()]
    )
    graph = build([DeviceRef.from_device(d) for d in devices])
    logger.info("compiling %s", graph.name)
    InferenceSession(devices=devices).compile(graph).export_mef(str(path))
    logger.info("exported %s → %s", graph.name, path)


def _export_atomic(
    device: str,
    device_ids: Sequence[int],
    build: Callable[[list[DeviceRef]], Graph],
    path: Path,
) -> None:
    """Exports like :func:`_export` through a temporary file, so an engine
    never loads a half-written helper that another export is replacing."""
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    _export(device, device_ids, build, temp)
    os.replace(temp, path)


def export_beside(
    model_mef: Path,
    *,
    device: str,
    device_ids: Sequence[int] = (0,),
    spec_feed: SpecFeed | None,
    shared_feed: SpecFeed | None = None,
) -> list[Path]:
    """Exports every overlap helper an engine serving ``model_mef`` may load
    into the MEF's directory, under the names engine-cli finds them by: each
    helper's name behind the MEF's stem, so that another export into the
    directory, for another device, cannot replace them.

    Runs in this process, after the model compile, so a compile-only export on
    virtual devices compiles its helpers for the same target.

    Args:
        model_mef: The exported model MEF the helpers go beside.
        device: ``"gpu"`` or ``"cpu"``, the device the model was compiled for.
        device_ids: The GPUs the model was compiled for, in order. Each helper
            compiles on the first of them it spans, so a pinned export never
            touches a GPU outside its own.
        spec_feed: The in-place spec feed's geometry for a speculative export,
            or ``None``.
        shared_feed: The shared-cache feed an engine that shares its cache
            lengths loads instead, or ``None``.

    Returns:
        The paths written.
    """
    directory = model_mef.parent
    jobs = [
        (
            device_ids[: helper.n_devices],
            helper.build,
            directory / f"{model_mef.stem}.{helper.name}",
        )
        for helper in helper_builds(spec_feed, shared_feed)
    ]
    for ids, build, path in jobs:
        _export_atomic(device, ids, build, path)
    return [path for _, _, path in jobs]


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        prog="gen_overlap_helpers",
        description="Export the overlap decode-feedback helper MEFs.",
    )
    parser.add_argument(
        "--mefs-dir",
        default="~/mefs",
        help="Directory for the helper MEF outputs.",
    )
    parser.add_argument(
        "--realize-inplace-output",
        default=None,
        help="Output path for realize_future_tokens_inplace.mef "
        "(default <mefs-dir>/overlap-realize-future-tokens-inplace.mef). "
        "Required to run --overlap without --spec.",
    )
    parser.add_argument(
        "--realize-draft-output",
        default=None,
        help="Output path for realize_draft_tokens.mef "
        "(default <mefs-dir>/overlap-realize-draft-tokens.mef).",
    )
    parser.add_argument(
        "--update-cache-lengths-output",
        default=None,
        help="Output path for update_cache_lengths.mef "
        "(default <mefs-dir>/overlap-update-cache-lengths.mef).",
    )
    parser.add_argument(
        "--realize-spec-tokens-output",
        default=None,
        help="Output path for realize_spec_next_tokens.mef "
        "(default <mefs-dir>/overlap-realize-spec-next-tokens.mef).",
    )
    parser.add_argument(
        "--spec-realize-inplace-output",
        default=None,
        help="Output path for spec_realize_inplace.mef "
        "(default <mefs-dir>/overlap-spec-realize-inplace-tp<N>-kv<G>.mef; "
        "both counts are in the name because a TP<N> file alone would be "
        "overwritten by a build with a different --kv-groups). "
        "Required to run --overlap and --device-graph-capture together with "
        "--spec.",
    )
    parser.add_argument(
        "--device",
        default="gpu",
        choices=["cpu", "gpu"],
        help="Device the helper graphs target (must match the engine).",
    )
    parser.add_argument(
        "--tp",
        type=int,
        default=1,
        help=(
            "Tensor-parallel degree of the engine that will load "
            "spec_realize_inplace. It fixes the number of per-device "
            "cache-length destinations, so it must equal the engine's "
            "--devices count."
        ),
    )
    parser.add_argument(
        "--kv-groups",
        type=int,
        default=2,
        help=(
            "KV cache groups of the served model, which fixes how many "
            "cache-length destinations spec_realize_inplace bumps (2 for "
            "Gemma 4: sliding-window + global)."
        ),
    )
    parser.add_argument(
        "--positions",
        action="store_true",
        help=(
            "Build the tensor-parallel spec_realize_inplace that also "
            "advances the verify step's 3-axis (M-RoPE) positions, for a "
            "decoder that takes them."
        ),
    )
    parser.add_argument(
        "--m3-dp",
        type=int,
        default=0,
        help=(
            "Build the EP8 shared-cache feedback helper for this many "
            "attention replicas: 2, 4 or 8 for M3, 1 for GLM-5.3 MTP."
        ),
    )
    parser.add_argument(
        "--m3-dp2",
        action="store_const",
        const=2,
        dest="m3_dp",
        help="Same as --m3-dp 2.",
    )
    parser.add_argument(
        "--dp",
        type=int,
        default=0,
        help=(
            "Build the block spec in-place feed for this many attention "
            "replicas, each device's cache-length destinations bumped with "
            "its own replica's rows-portion of the increment. The replica "
            "count must divide --tp, and --kv-groups must equal the served "
            "model's KV groups (6 for DeepSeek-V4.1-Flash)."
        ),
    )
    parser.add_argument(
        "--next-draft-dtype",
        choices=["int64", "int32"],
        default="int64",
        help=(
            "The dtype the served model's fused graph emits its "
            "next_draft_tokens at, which the DP feed's draft source takes: "
            "int32 for DeepSeek-V4.1-Flash, int64 (the default) for "
            "everything else. Requires --dp; the default build is unchanged."
        ),
    )
    parser.add_argument(
        "--draft-scores",
        action="store_true",
        help=(
            "Also scatter the previous step's per-draft scores beside its "
            "drafts, for a per-row verify export whose graph picks each "
            "row's checked prefix from those scores. Requires --dp or "
            "--m3-dp; the default build is unchanged."
        ),
    )
    args = parser.parse_args(argv)
    if args.next_draft_dtype != "int64" and not args.dp:
        parser.error("--next-draft-dtype requires --dp (the block DP feed)")
    if args.draft_scores and not (args.dp or args.m3_dp):
        parser.error("--draft-scores requires --dp or --m3-dp")
    if args.m3_dp and (args.tp != 8 or args.device != "gpu"):
        parser.error("--m3-dp requires --tp 8 --device gpu")
    if args.m3_dp and (args.m3_dp < 1 or 8 % args.m3_dp):
        parser.error("--m3-dp must be a replica count dividing eight")
    if args.m3_dp and args.dp:
        parser.error("--m3-dp and --dp name different helpers; pass one")
    if args.positions and (args.dp or args.m3_dp):
        parser.error(
            "--positions builds the tensor-parallel feed; it does not combine "
            "with --dp or --m3-dp"
        )
    if args.dp and (args.dp < 1 or args.tp % args.dp):
        parser.error("--dp must be a replica count dividing --tp")
    if args.tp < 1:
        parser.error("--tp must be at least 1")
    if args.kv_groups < 1:
        parser.error("--kv-groups must be at least 1")

    mefs_dir = Path(args.mefs_dir).expanduser()
    realize_inplace_path = (
        Path(args.realize_inplace_output).expanduser()
        if args.realize_inplace_output
        else mefs_dir / REALIZE_INPLACE_MEF
    )
    realize_draft_path = (
        Path(args.realize_draft_output).expanduser()
        if args.realize_draft_output
        else mefs_dir / REALIZE_DRAFTS_MEF
    )
    update_cache_lengths_path = (
        Path(args.update_cache_lengths_output).expanduser()
        if args.update_cache_lengths_output
        else mefs_dir / UPDATE_CACHE_LENGTHS_MEF
    )
    realize_spec_tokens_path = (
        Path(args.realize_spec_tokens_output).expanduser()
        if args.realize_spec_tokens_output
        else mefs_dir / REALIZE_SPEC_TOKENS_MEF
    )
    spec_realize_inplace_path = (
        Path(args.spec_realize_inplace_output).expanduser()
        if args.spec_realize_inplace_output
        else mefs_dir
        / (
            f"overlap-m3-dp{args.m3_dp}-spec-realize-inplace.mef"
            if args.m3_dp
            else (
                f"overlap-spec-realize-inplace-dp{args.dp}-kv{args.kv_groups}.mef"
                if args.dp
                else f"overlap-spec-realize-inplace-tp{args.tp}-kv{args.kv_groups}.mef"
            )
        )
    )
    if args.draft_scores and not args.spec_realize_inplace_output:
        spec_realize_inplace_path = spec_realize_inplace_path.with_name(
            spec_realize_inplace_path.name.replace(
                "inplace-dp", "inplace-scores-dp"
            ).replace("inplace.mef", "inplace-scores.mef")
        )

    if args.device == "gpu" and accelerator_count() < args.tp:
        raise SystemExit(
            f"--tp {args.tp} requested but only {accelerator_count()} "
            "accelerators are visible"
        )
    if args.device == "cpu" and args.tp != 1:
        raise SystemExit("--device cpu supports --tp 1 only")

    # The single-device helpers compile against device 0 alone; giving their
    # session every shard would put an unused device in their MEFs.
    # `spec_realize_inplace` writes one cache-length destination per shard, so
    # it is the one helper whose graph spans every device.
    spec_feed = (
        shared_cache_feed(args.tp, args.m3_dp, draft_scores=args.draft_scores)
        if args.m3_dp
        else SpecFeed(
            tp=args.tp,
            kv_groups=args.kv_groups,
            dp=args.dp,
            next_draft_dtype=(
                DType.int64 if args.next_draft_dtype == "int64" else DType.int32
            ),
            positions=args.positions,
            draft_scores=args.draft_scores,
        )
    )
    paths = {
        REALIZE_INPLACE_MEF: realize_inplace_path,
        REALIZE_DRAFTS_MEF: realize_draft_path,
        UPDATE_CACHE_LENGTHS_MEF: update_cache_lengths_path,
        REALIZE_SPEC_TOKENS_MEF: realize_spec_tokens_path,
        SPEC_REALIZE_INPLACE_MEF: spec_realize_inplace_path,
        SPEC_REALIZE_MIXED_INPLACE_MEF: mefs_dir
        / (
            f"overlap-spec-realize-mixed-inplace-scores-dp{args.dp}"
            f"-kv{args.kv_groups}.mef"
            if args.draft_scores
            else f"overlap-spec-realize-mixed-inplace-dp{args.dp}"
            f"-kv{args.kv_groups}.mef"
        ),
    }
    jobs = [
        (list(range(helper.n_devices)), helper.build, paths[helper.name])
        for helper in helper_builds(spec_feed)
    ]
    for _, _, path in jobs:
        path.parent.mkdir(parents=True, exist_ok=True)
    # A process compiles one graph at a time, so the helpers compile together
    # only in processes of their own. Spawned, not forked: the parent has
    # already initialized the driver.
    with ProcessPoolExecutor(
        len(jobs), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(_export, args.device, ids, build, path)
            for ids, build, path in jobs
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
