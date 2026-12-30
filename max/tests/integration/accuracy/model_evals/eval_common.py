# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Shared scaffolding for the de-embedded dataset evals.

The individual eval modules (``aime_eval``, ``gpqa_eval``, ``hle_eval``,
``aa_lcr_eval``, ``aa_omniscience_eval``) were de-embedded from
``minimaxM3NonAgenticTextDatasetEval.yaml`` inline heredocs. This module
factors out the scaffolding they share — client construction, ``<think>``
stripping, chat-kwargs assembly, subsampling, parallel execution, exact-match
scoring, output writing, gated-dataset skipping, MCQ parsing, and LLM-judge
helpers — so each eval only holds its dataset-specific logic.

Everything here is pure or takes an injected client, so the evals unit-test
without a server or network.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence, Sized
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol, TextIO

from openai import (
    BadRequestError,
    OpenAI,
    RateLimitError,
    UnprocessableEntityError,
)
from tqdm import tqdm

# Root identity preamble that MiniMax prepends to every request in their own
# dataset evals (verified byte-identical across sampled production traces).
# Model-specific; kept as a CLI default so an eval can target other models by
# overriding it (or passing an empty string to drop the ``root`` turn).
DEFAULT_ROOT_PREAMBLE = (
    "Your model version is MiniMax-M3, developed by MiniMax. "
    "Knowledge cutoff: January 2026. Founded in early 2022, MiniMax is "
    "a global AI foundation model company committed to advancing the "
    "frontiers of AI towards AGI."
)
# MiniMax's own traces use the generic assistant system prompt.
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

#: Asks the server for each completion's token IDs, saved beside the decoded
#: text. :func:`chat_completion` stops asking for the rest of a run once a
#: server rejects the field; ``EVAL_RETURN_TOKEN_IDS=0`` never asks.
RETURN_TOKEN_IDS = os.environ.get("EVAL_RETURN_TOKEN_IDS", "1") != "0"

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_YESNO_FIELD_RE = re.compile(r"correct\s*:\s*\**\s*(yes|no)")
_YESNO_BARE_RE = re.compile(r"\b(yes|no)\b")


class ChatClient(Protocol):
    """Minimal structural type for the OpenAI chat-completions client.

    Declared so the eval drivers can be exercised with a fake client in tests.
    """

    @property
    def chat(self) -> Any: ...


@dataclass
class GenParams:
    """Generation and sampling parameters for a single request.

    ``top_p``, ``seed``, and ``chat_template_kwargs`` are ``Optional``: ``None``
    omits the field entirely (server default). Judges pass ``top_p=None`` since
    they send no ``top_p``. ``return_token_ids`` changes what the server
    returns, not what it generates. ``rate_limit_retry_s`` is how long
    :func:`chat_completion` keeps resending a request that the endpoint
    refused with HTTP 429; 0 sends it once.
    """

    max_tokens: int = 98304
    temperature: float = 1.0
    top_p: float | None = 0.95
    seed: int | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    return_token_ids: bool = RETURN_TOKEN_IDS
    rate_limit_retry_s: float = 0.0


def make_client(base_url: str, api_key: str | None = None) -> OpenAI:
    """Builds the OpenAI-compatible client used by every eval.

    No client timeout: a request must only ever end by the server hitting
    ``max_tokens``, never a client-side deadline (which would drop the hardest,
    longest-reasoning problems and inflate accuracy). ``max_retries=0``: a retry
    opens a new request while the original generation keeps running and holding
    KV cache, piling the server up toward OOM.

    Args:
        base_url: Server base URL; ``/v1`` is appended.
        api_key: Credential for an authenticated endpoint. Falls back to
            ``$OPENAI_API_KEY``, then to ``"dummy"`` — a local MAX Serve
            ignores it, but an authenticated deployment 401s without it.
    """
    return OpenAI(
        base_url=base_url.rstrip("/") + "/v1",
        api_key=api_key or os.environ.get("OPENAI_API_KEY") or "dummy",
        timeout=None,
        max_retries=0,
    )


def strip_think(content: str | None) -> str:
    """Removes any ``<think>...</think>`` span and surrounding whitespace.

    Args:
        content: Raw assistant message content. ``None`` (returned by some
            backends when a response is truncated mid-reasoning) is treated as
            empty rather than raising.

    Returns:
        The think-stripped, stripped text.
    """
    return _THINK_RE.sub("", content or "").strip()


def build_chat_kwargs(
    model: str, messages: Sequence[Mapping[str, Any]], params: GenParams
) -> dict[str, Any]:
    """Assembles ``chat.completions.create`` kwargs.

    ``messages`` is typed permissively (``Mapping`` values are ``Any``) so both
    the text evals' plain ``str`` content and the multimodal evals' list-of-parts
    content type-check through the same helper. Omits ``top_p`` when ``None``
    (judges send no ``top_p``) and ``seed`` when ``None`` (server default).
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": params.max_tokens,
        "temperature": params.temperature,
    }
    if params.top_p is not None:
        kwargs["top_p"] = params.top_p
    if params.seed is not None:
        kwargs["seed"] = params.seed
    extra_body: dict[str, Any] = {}
    if params.chat_template_kwargs is not None:
        extra_body["chat_template_kwargs"] = params.chat_template_kwargs
    if params.return_token_ids:
        extra_body["return_token_ids"] = True
    if extra_body:
        kwargs["extra_body"] = extra_body
    return kwargs


def chat_completion(
    client: ChatClient,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    params: GenParams,
) -> Any:
    """Sends one request to the model under test.

    A server that rejects ``return_token_ids``, as a third-party endpoint may,
    gets the request again without it. The field is also turned off in
    ``params``, which every request of a run shares, so the run goes on
    without token IDs instead of failing every request.

    With ``params.rate_limit_retry_s`` set, a request refused with HTTP 429 is
    sent again after a backoff until that many seconds have passed. A 429
    means the gateway or the server refused the request before it started,
    so unlike other retries this one cannot leave a generation running.
    """
    sent_token_ids = params.return_token_ids
    try:
        return _create_retrying_429(client, model, messages, params)
    except (BadRequestError, UnprocessableEntityError) as e:
        if not sent_token_ids or "return_token_ids" not in str(e):
            raise
        print(f"::warning::Continuing without token IDs: {e}")
        params.return_token_ids = False
        return _create_retrying_429(client, model, messages, params)


#: First and largest wait between HTTP 429 retries; the wait doubles.
RATE_LIMIT_BACKOFF_S = (5.0, 60.0)


def _create_retrying_429(
    client: ChatClient,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    params: GenParams,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Any:
    deadline = clock() + params.rate_limit_retry_s
    delay, max_delay = RATE_LIMIT_BACKOFF_S
    while True:
        try:
            return client.chat.completions.create(
                **build_chat_kwargs(model, messages, params)
            )
        except RateLimitError:
            remaining = deadline - clock()
            if remaining <= 0:
                raise
            sleep(min(delay, remaining))
            delay = min(delay * 2, max_delay)


def reasoning_text(message: Any) -> str | None:
    """Reads the reasoning a server returns beside ``content``, if any.

    MAX names the field ``reasoning`` and other OpenAI-compatible servers
    ``reasoning_content``. Returns ``None`` when the reasoning is inline in
    ``content`` (inside ``<think>``) or absent.
    """
    return getattr(message, "reasoning", None) or getattr(
        message, "reasoning_content", None
    )


def response_fields(choice: Any) -> dict[str, Any]:
    """Returns a completion choice's full output as row fields.

    ``response`` is the raw ``content`` (any inline ``<think>`` span kept),
    ``reasoning`` the separately returned reasoning, if any, and
    ``completion_token_ids`` the ID of every generated token, reasoning
    included. The IDs are ``None`` when the server didn't return them, as
    for a request sent without ``return_token_ids``.
    """
    message = choice.message
    return {
        "response": message.content,
        "reasoning": reasoning_text(message),
        "completion_token_ids": getattr(choice, "token_ids", None),
    }


def dump_config(
    out_dir: str,
    base_url: str,
    params: GenParams,
    selected: Sized,
    dataset: Sized,
    *,
    system_prompt: str | None = None,
    root_preamble: str | None = None,
) -> None:
    """Writes ``config.json``: the endpoint and request parameters of a run.

    The results uploader reads it for the run's provenance. Written before
    the first request, so a run that dies midway still has it.

    Args:
        out_dir: The eval's output directory.
        base_url: Server base URL the eval sends requests to.
        params: Generation parameters every request is sent with.
        selected: The questions evaluated, from :func:`select_rows`.
        dataset: The full dataset they were selected from.
        system_prompt: System turn sent with every request, if any.
        root_preamble: Root turn sent with every request, if any.
    """
    os.makedirs(out_dir, exist_ok=True)
    # return_token_ids is left out: chat_completion can turn it off after this
    # is written, so each row's completion_token_ids records what came back.
    # rate_limit_retry_s changes how the client waits, not what it sends.
    sent = {
        k: v
        for k, v in dataclasses.asdict(params).items()
        if k not in ("return_token_ids", "rate_limit_retry_s")
    }
    config = {
        "argv": sys.argv[1:],
        "base_url": base_url,
        **sent,
        "system_prompt": system_prompt or None,
        "root_preamble": root_preamble or None,
        "sample_size": (
            len(selected) if len(selected) != len(dataset) else None
        ),
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)


def subsample(
    dataset: list[dict[str, Any]], sample_size: int | None
) -> list[dict[str, Any]]:
    """Takes ``sample_size`` items evenly across the dataset (``None`` = all)."""
    if not sample_size:
        return dataset
    step = max(1, len(dataset) // sample_size)
    return dataset[::step][:sample_size]


def make_repeat_samples(
    dataset: list[dict[str, Any]], repeats: int
) -> list[tuple[int, int, dict[str, Any]]]:
    """Expands ``dataset`` into ``(repeat_index, prompt_index, item)`` tuples.

    Every output row can then be tied back to its problem and repeat regardless
    of completion order.
    """
    return [
        (rep, i, item)
        for rep in range(repeats)
        for i, item in enumerate(dataset)
    ]


def select_rows(
    dataset: list[dict[str, Any]],
    sample_size: int | None,
    row_ids: str | None,
) -> list[tuple[int, dict[str, Any]]]:
    """Selects which rows of ``dataset`` to evaluate, keeping original indices.

    Pass at most one of ``sample_size`` (an evenly-strided subset) or
    ``row_ids`` (explicit comma-separated indices into the full dataset,
    order and duplicates preserved) — passing both is an error. Neither set
    returns the full dataset. Every row comes back as
    ``(original_index, item)`` so it stays traceable to the same dataset row
    regardless of which selection switch was used — e.g. to re-run exactly
    the rows that looked wrong last time via ``row_ids``.

    Raises:
        ValueError: ``sample_size`` and ``row_ids`` are both set, or a
            ``row_ids`` index is out of range.
    """
    if sample_size and row_ids:
        raise ValueError(
            "sample_size and row_ids are mutually exclusive — set only one."
        )
    if row_ids:
        ids = [int(x) for x in row_ids.split(",") if x.strip()]
        bad = [i for i in ids if not (0 <= i < len(dataset))]
        if bad:
            raise ValueError(
                f"row_ids {bad} out of range for dataset of size {len(dataset)}"
            )
        return [(i, dataset[i]) for i in ids]
    if sample_size:
        step = max(1, len(dataset) // sample_size)
        return list(enumerate(dataset))[::step][:sample_size]
    return list(enumerate(dataset))


def expand_repeats(
    indexed_dataset: list[tuple[int, dict[str, Any]]], repeats: int
) -> list[tuple[int, int, dict[str, Any]]]:
    """Expands ``(index, item)`` pairs into ``(repeat_index, index, item)``.

    Like :func:`make_repeat_samples`, but for a dataset already narrowed by
    :func:`select_rows`, so ``index`` stays the original full-dataset index
    instead of a position in the narrowed subset.
    """
    return [
        (rep, idx, item)
        for rep in range(repeats)
        for idx, item in indexed_dataset
    ]


RUN_CONFIG_FILE = "run_config.json"

#: CLI options that change how a run executes but not what it asks the model,
#: so a resumed run may change them (e.g. a redeployed endpoint's new URL, or
#: a dataset copy downloaded to a different path).
RESUME_NEUTRAL_OPTIONS = frozenset(
    {
        "base_url",
        "workers",
        "out_dir",
        "resume",
        "metric_prefix",
        "dataset_file",
        "rate_limit_retry_s",
    }
)


def resumable_config(params: Mapping[str, object]) -> dict[str, object]:
    """Returns the CLI ``params`` a resumed run must repeat exactly."""
    return {k: v for k, v in params.items() if k not in RESUME_NEUTRAL_OPTIONS}


def prepare_out_dir(
    out_dir: str, config: Mapping[str, object], resume: bool
) -> None:
    """Records ``config`` in ``out_dir``, first checking it when resuming.

    A resumed run pools rows from two processes, which is only sound if both
    sent the same requests. GPQA, for one, shuffles answer options by seed, so
    a letter predicted under another seed names a different option.

    Raises:
        ValueError: ``resume`` is set, ``out_dir`` already holds results, and
            the config they were produced with is missing or differs.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, RUN_CONFIG_FILE)
    normalized = json.loads(json.dumps(config, sort_keys=True))
    if resume and os.path.exists(os.path.join(out_dir, "results.jsonl")):
        if not os.path.exists(path):
            raise ValueError(
                f"--resume: {out_dir} has results but no {RUN_CONFIG_FILE}, "
                "so there is no way to check they came from the same config. "
                "Use a fresh --out-dir or drop --resume."
            )
        with open(path) as f:
            recorded = json.load(f)
        differing = sorted(
            k
            for k in recorded.keys() | normalized.keys()
            if recorded.get(k) != normalized.get(k)
        )
        if differing:
            raise ValueError(
                f"--resume: {out_dir} was produced with different "
                f"{', '.join(differing)}. Use a fresh --out-dir or drop "
                "--resume."
            )
    with open(path, "w") as f:
        json.dump(normalized, f, indent=2, sort_keys=True)


def _item_key(item: Sequence[Any]) -> tuple[object, object]:
    # Items are ``(repeat_index, prompt_index, sample)`` from expand_repeats or
    # ``(prompt_index, sample)`` from select_rows.
    if len(item) == 3:
        return item[0], item[1]
    return None, item[0]


def _row_key(row: Mapping[str, Any]) -> tuple[object, object]:
    return row.get("repeat_index"), row.get("prompt_index")


def _load_rows(path: str) -> list[dict[str, Any]]:
    """Reads the rows of a previous run."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # The last line of a killed run can be cut off mid-write.
                continue
    return rows


def _replace_rows(path: str, rows: Sequence[Mapping[str, Any]]) -> TextIO:
    """Replaces ``path`` with ``rows`` and opens it to append more.

    The rows go to a temporary file that then replaces ``path``, so a kill
    during the write leaves the old file whole.
    """
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)
    return open(path, "a")


#: Retry rounds :func:`run_parallel` runs after its main pass, for the items
#: that errored; ``EVAL_RETRY_ROUNDS`` overrides it and 0 turns retries off.
DEFAULT_RETRY_ROUNDS = 3

#: Wait before the first retry round; it doubles each round. A request that
#: failed at the client can leave its generation running on the server, so
#: retrying at once would hold KV cache twice (see :func:`make_client`).
RETRY_FIRST_WAIT_S = 60.0


def count_retried(results: Sequence[Mapping[str, Any]]) -> int:
    """Counts the rows that took more than one attempt in :func:`run_parallel`.

    A retried row that then answered scores like any other, so this is how a
    run shows that its endpoint failed requests.
    """
    return sum(1 for r in results if r.get("attempts", 1) > 1)


def run_parallel(
    items: list[Any],
    fn: Callable[[Any], dict[str, Any]],
    on_error: Callable[[Any, Exception], dict[str, Any]],
    workers: int,
    desc: str,
    out_dir: str | None = None,
    resume: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[list[dict[str, Any]], int]:
    """Runs ``fn`` over ``items`` on a thread pool with a tqdm progress bar.

    On error, ``on_error(item, exc)`` builds a row that is RECORDED (never
    dropped) so dropping the hardest items can't inflate accuracy.

    After the main pass, the items that errored run again from the start, in
    up to ``EVAL_RETRY_ROUNDS`` rounds (:data:`DEFAULT_RETRY_ROUNDS`). Each
    round first waits :data:`RETRY_FIRST_WAIT_S`, doubled each round. A seeded
    item sends the same request again, so a failure the request itself causes
    comes back. An item that still errors after the last round keeps its
    error row.

    Every row gets a ``timestamp``: when a worker picked up its item, which
    is when its request was sent, as a UTC ISO 8601 string. Every row also
    gets ``attempts``, the number of finished sends of its item (1 for the
    first try); a send still in flight when the process dies leaves no row and
    is not counted. :func:`count_retried` counts the rows that needed more
    than one.

    When ``out_dir`` is set, each row is written to ``results.jsonl`` and
    flushed as soon as its future resolves, so a killed/crashed run still
    leaves every completed sample on disk rather than losing everything
    because the file would otherwise only be written after the slowest
    request finishes. An item sent again keeps its errored row in the file
    until the round ends, so a kill keeps its attempt count; the file is then
    rewritten to the last row of each item.

    With ``resume``, rows already in ``results.jsonl`` that finished without
    an error are kept, with their ``attempts``, and their items skipped;
    errored rows are retried, and their items' attempts count on from the
    errored row's. Items match rows by ``(repeat_index, prompt_index)``
    counted as a multiset, so duplicated ``--row-ids`` resume correctly.
    Check the run's config with :func:`prepare_out_dir` first.

    Returns:
        A ``(results, errors)`` tuple. ``errors`` counts the rows that still
        errored after the last round.

    Raises:
        ValueError: ``resume`` is set without ``out_dir``, or
            ``EVAL_RETRY_ROUNDS`` is negative.
    """
    rounds = int(os.environ.get("EVAL_RETRY_ROUNDS") or DEFAULT_RETRY_ROUNDS)
    if rounds < 0:
        # A negative count would skip the main pass too.
        raise ValueError(f"EVAL_RETRY_ROUNDS must be 0 or more, not {rounds}.")
    kept: list[dict[str, Any]] = []
    # Errored rows of a previous run, kept until their items answer again.
    stale: list[dict[str, Any]] = []
    tried: dict[tuple[object, object], int] = {}
    path = None
    if resume and out_dir is None:
        raise ValueError("resume needs an out_dir to resume from.")
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "results.jsonl")
        if resume:
            wanted = Counter(_item_key(it) for it in items)
            for row in _load_rows(path):
                key = _row_key(row)
                if "error" in row:
                    if key in wanted:
                        stale.append(row)
                    tried[key] = max(tried.get(key, 0), row.get("attempts", 1))
                elif wanted[key] > 0:
                    wanted[key] -= 1
                    kept.append(row)
            finished = Counter(_row_key(r) for r in kept)
            pending = []
            for it in items:
                key = _item_key(it)
                if finished[key] > 0:
                    finished[key] -= 1
                else:
                    pending.append(it)
            print(
                f"{desc}: resuming with {len(kept)} finished samples, "
                f"{len(pending)} to go"
            )
            items = pending
    # Only a resumed run matches items to rows, so other items need no key.
    attempts = (
        [tried.get(_item_key(it), 0) + 1 for it in items]
        if tried
        else [1] * len(items)
    )
    rows: list[dict[str, Any] | None] = [None] * len(items)
    todo = list(range(len(items)))
    out_f = None
    sent_at: dict[int, str] = {}

    def send(i: int) -> dict[str, Any]:
        sent_at[i] = datetime.now(timezone.utc).isoformat()
        return fn(items[i])

    try:
        if path is not None:
            # Rewritten rather than appended to, to drop rows no item asks
            # for and any line cut off by a kill.
            out_f = _replace_rows(path, kept + stale)
        wait = RETRY_FIRST_WAIT_S
        for round_index in range(rounds + 1):
            label = desc
            if round_index:
                if not todo:
                    break
                print(
                    f"{desc}: {len(todo)} samples errored; retry round "
                    f"{round_index}/{rounds} in {wait:.0f} s"
                )
                sleep(wait)
                wait *= 2
                label = f"{desc} (retry {round_index})"
                for i in todo:
                    attempts[i] += 1
            errored = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {ex.submit(send, i): i for i in todo}
                for fut in tqdm(
                    as_completed(futures), total=len(futures), desc=label
                ):
                    i = futures[fut]
                    try:
                        r = fut.result()
                    except Exception as e:
                        errored.append(i)
                        print(f"Error: {e}")
                        r = on_error(items[i], e)
                    r["timestamp"] = sent_at[i]
                    r["attempts"] = attempts[i]
                    rows[i] = r
                    if out_f is not None:
                        out_f.write(json.dumps(r) + "\n")
                        out_f.flush()
            todo = sorted(errored)
            if out_f is not None and (round_index or stale):
                assert path is not None
                out_f.close()
                out_f = _replace_rows(
                    path, kept + [r for r in rows if r is not None]
                )
                stale = []
    finally:
        if out_f is not None:
            out_f.close()
    return kept + [r for r in rows if r is not None], len(todo)


def token_stats(results: list[dict[str, Any]]) -> tuple[float, float]:
    """Computes ``(mean, p50)`` output tokens over non-error, tokened rows."""
    otoks = [
        r["completion_tokens"]
        for r in results
        if "completion_tokens" in r and "error" not in r
    ]
    mean_output_tokens = round(statistics.mean(otoks), 1) if otoks else 0.0
    p50_output_tokens = round(statistics.median(otoks), 1) if otoks else 0.0
    return mean_output_tokens, p50_output_tokens


def truncation_stats(
    results: list[dict[str, Any]],
) -> tuple[int, float, float]:
    """Counts cap-truncated rows and token stats over the finished rows.

    A row is truncated when generation hit the token cap
    (``finish_reason == "length"``). On a reasoning model these are typically
    runaway-reasoning samples that never emitted a visible answer; they score
    wrong and dominate the mean token count, so reporting them separately lets
    a mean-vs-reference gap be attributed to the tail rather than to typical
    generations.
    """
    truncated_rows = [r for r in results if r.get("finish_reason") == "length"]
    finished = [r for r in results if r.get("finish_reason") != "length"]
    mean_finished, p50_finished = token_stats(finished)
    return len(truncated_rows), mean_finished, p50_finished


def _graded_correct(row: dict[str, Any]) -> bool:
    """Reads the correctness flag most evals record directly on the row."""
    return bool(row.get("correct"))


def finish_stats(
    results: list[dict[str, Any]],
    is_correct: Callable[[dict[str, Any]], bool] = _graded_correct,
) -> dict[str, Any]:
    """Counts finish reasons and splits accuracy by how generation ended.

    ``stop_ratio`` is the share of completed responses that finished with
    ``stop`` rather than by hitting the token cap (``length``), mirroring how
    the vendor reference reports it. Rows that errored have no finish reason
    and stay out of the ratio.

    ``accuracy_given_stop`` and ``accuracy_given_length`` are accuracy over the
    stopped and the truncated rows, so accuracy over the completed rows factors
    exactly::

        completed = accuracy_given_stop   * stop_ratio
                  + accuracy_given_length * (1 - stop_ratio)

    Reporting the factors rather than only their sum keeps a shift in how often
    the model fails to terminate from reading as a regression in answer
    quality: on a reasoning model at a high token cap the runaway tail is
    concentrated on a handful of prompts and moves far more easily than quality
    does, so the two move independently and a single number cannot say which
    one did.

    ``accuracy_given_length`` is normally ``0.0``, because a response truncated
    mid-reasoning carries no parseable answer. That holds because of what the
    endpoint returns, though, not because of anything enforced here -- the
    graders parse whatever content came back without consulting
    ``finish_reason``, so a truncated response that happens to contain a
    parseable answer does grade correct. Reporting the term measures that per
    run instead of assuming it, and leaves the identity above exact either way.

    Errored rows sit outside it entirely. :func:`exact_match_score` keeps them
    in the denominator of the headline ``accuracy`` so that dropping the hardest
    problems cannot inflate it, so the two agree only on an error-free run.
    Otherwise ``accuracy`` is the completed-row figure scaled by the
    ``answered / total`` completion factor, whose terms that summary reports
    alongside it.

    The reported ratios are rounded, so reconstruct from ``correct_given_stop``
    and ``correct_given_length`` when the identity has to hold to the last bit.

    Args:
        results: The graded rows, including any that errored.
        is_correct: Reads whether a row was graded correct. Defaults to the
            ``correct`` flag; evals that grade into some other field (such as
            AA-Omniscience's four-way ``verdict``) pass their own reader rather
            than duplicating the grade onto the row.

    Returns:
        The finish-reason counts, ``stop_ratio``, and the correct-count and
        accuracy conditioned on each finish reason. An accuracy is ``None``
        when its finish reason never occurred, so that "no such rows" stays
        distinguishable from "those rows all graded wrong".
    """
    stop_rows = [r for r in results if r.get("finish_reason") == "stop"]
    length_rows = [r for r in results if r.get("finish_reason") == "length"]
    stop = len(stop_rows)
    length = len(length_rows)
    completed = stop + length
    correct_given_stop = sum(1 for r in stop_rows if is_correct(r))
    correct_given_length = sum(1 for r in length_rows if is_correct(r))
    return {
        "finish_stop": stop,
        "finish_length": length,
        "stop_ratio": round(stop / completed, 4) if completed else None,
        "correct_given_stop": correct_given_stop,
        "accuracy_given_stop": (
            round(correct_given_stop / stop, 4) if stop else None
        ),
        "correct_given_length": correct_given_length,
        "accuracy_given_length": (
            round(correct_given_length / length, 4) if length else None
        ),
    }


def p90_output_tokens(results: list[dict[str, Any]]) -> float:
    """Returns the 90th percentile of output tokens over non-error rows."""
    otoks = [
        r["completion_tokens"]
        for r in results
        if "completion_tokens" in r and "error" not in r
    ]
    if len(otoks) < 2:
        return float(otoks[0]) if otoks else 0.0
    return round(statistics.quantiles(otoks, n=10, method="inclusive")[8], 1)


def binomial_stderr(accuracy: float, n: int) -> float | None:
    """Returns ``sqrt(p(1-p)/n)``, the SE that treats each row as independent.

    Repeats of one question are correlated, so on a multi-repeat run this
    understates the uncertainty that :func:`clustered_stderr` measures.
    """
    if n <= 0:
        return None
    return round((accuracy * (1 - accuracy) / n) ** 0.5, 6)


def clustered_stderr(results: list[dict[str, Any]], total: int) -> float | None:
    """Returns the SE of accuracy with the rows clustered by question.

    Each question's accuracy over its repeats is one observation, so the SE
    includes how much the score would move with a different draw of
    questions, which repeats cannot average away. Errored rows count as
    incorrect, as in the headline accuracy.

    Returns:
        The SE, or ``None`` when a row has no ``prompt_index``, when the rows
        do not cover ``total``, or with fewer than two questions.
    """
    if len(results) != total or any("prompt_index" not in r for r in results):
        return None
    per_question: dict[Any, list[bool]] = {}
    for r in results:
        per_question.setdefault(r["prompt_index"], []).append(
            bool(r.get("correct"))
        )
    q = len(per_question)
    if q < 2:
        return None
    accuracy = sum(sum(v) for v in per_question.values()) / total
    mean_size = total / q
    # Weighted by repeats, so unequal repeat counts still center on the
    # headline accuracy.
    ss = sum(
        (len(v) / mean_size * (sum(v) / len(v) - accuracy)) ** 2
        for v in per_question.values()
    )
    return round((ss / (q * (q - 1))) ** 0.5, 6)


def exact_match_score(
    results: list[dict[str, Any]], total: int, errors: int
) -> dict[str, Any]:
    """Computes the accuracy + token-stats summary over every submitted sample.

    Errors/timeouts count as incorrect (they stay in ``results`` as rows with an
    ``error`` key) so dropping the hardest problems cannot inflate accuracy.
    ``retried`` counts the rows that took more than one attempt, answered or
    not (:func:`count_retried`).
    """
    correct = sum(1 for r in results if r.get("correct"))
    accuracy = correct / total if total else 0.0
    mean_output_tokens, p50_output_tokens = token_stats(results)
    truncated, mean_finished, p50_finished = truncation_stats(results)
    return {
        "accuracy": accuracy,
        "stderr_binomial": binomial_stderr(accuracy, total),
        "stderr_clustered": clustered_stderr(results, total),
        "correct": correct,
        "total": total,
        "answered": total - errors,
        "errors": errors,
        "retried": count_retried(results),
        "mean_output_tokens": mean_output_tokens,
        "p50_output_tokens": p50_output_tokens,
        "p90_output_tokens": p90_output_tokens(results),
        "truncated": truncated,
        "stop_ratio": round((total - errors - truncated) / (total - errors), 4)
        if (total - errors) > 0
        else 0.0,
        "mean_output_tokens_finished": mean_finished,
        "p50_output_tokens_finished": p50_finished,
        **finish_stats(results),
    }


def dump_jsonl(out_dir: str, results: list[dict[str, Any]]) -> None:
    """Writes ``results.jsonl`` (one JSON object per line) into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in results))


#: The fraction of samples that may still error after the retry rounds; see
#: :func:`enforce_error_budget`. Parsed at import so a typo fails fast.
MAX_ERROR_RATE = float(os.environ.get("EVAL_MAX_ERROR_RATE") or 0)
if not 0 <= MAX_ERROR_RATE <= 1:
    raise ValueError(
        f"EVAL_MAX_ERROR_RATE must be between 0 and 1, not {MAX_ERROR_RATE}."
    )


def enforce_error_budget(summary: dict[str, Any]) -> None:
    """Exits nonzero when samples still errored after the retry rounds.

    A score is valid only when every sample has a real answer: errors count
    as incorrect, which lowers the score, and leaving them out would raise it
    when they fall on the hardest questions. So by default one remaining
    error fails the run. ``EVAL_MAX_ERROR_RATE`` sets the fraction of samples
    that may still error, for a run that is lossy on purpose; 1 turns the
    check off.

    Hooked into :func:`dump_score` so it covers every eval that writes its
    summary there. Summaries reporting no error count are left alone rather
    than guessed at.
    """
    total = summary.get("total")
    errors = summary.get("errors", summary.get("errored"))
    if not isinstance(total, int) or not isinstance(errors, int) or total <= 0:
        return
    rate = errors / total
    if rate <= MAX_ERROR_RATE:
        return
    print(
        f"::error::{errors}/{total} samples still errored after the retry "
        f"rounds ({rate:.1%}), above the {MAX_ERROR_RATE:.0%} budget. Errors score as "
        f"incorrect, so this run's score reflects infrastructure, not model "
        f"quality."
    )
    raise SystemExit(1)


#: Minimum share of completed responses that finish with ``stop`` rather than
#: the token cap. Nothing sets this yet; floors are dataset-specific, so each
#: dataset opts in via its workflow env. Parsed at import so typos fail fast.
_MIN_STOP_RATIO_ENV = os.environ.get("EVAL_MIN_STOP_RATIO") or ""
MIN_STOP_RATIO = float(_MIN_STOP_RATIO_ENV) if _MIN_STOP_RATIO_ENV else None


def enforce_stop_ratio(summary: dict[str, Any]) -> None:
    """Exits nonzero when too many responses hit the token cap to trust the run.

    Off unless ``EVAL_MIN_STOP_RATIO`` is set, and skipped for summaries that
    report no usable ``stop_ratio``.
    """
    if MIN_STOP_RATIO is None:
        return
    ratio = summary.get("stop_ratio")
    if not isinstance(ratio, (int, float)):
        return
    floor = MIN_STOP_RATIO
    if ratio >= floor:
        return
    print(
        f"::error::stop_ratio {ratio:.4f} is below the {floor:.4f} floor: "
        f"{summary.get('finish_length')} of "
        f"{summary.get('finish_stop', 0) + summary.get('finish_length', 0)} "
        f"completed responses hit the token cap instead of stopping."
    )
    raise SystemExit(1)


def dump_score(out_dir: str, summary: dict[str, Any]) -> None:
    """Writes ``score.json`` (pretty-printed) into ``out_dir``.

    Writes before enforcing the error budget so a rejected run still leaves its
    artifacts behind for diagnosis.
    """
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "score.json"), "w") as f:
        json.dump(summary, f, indent=2)
    enforce_error_budget(summary)
    enforce_stop_ratio(summary)


def append_github_env(
    metric_prefix: str, score: float, mean_tokens: float, p50_tokens: float
) -> None:
    """Appends the ``<PREFIX>_SCORE/_MEAN_TOKENS/_P50_TOKENS`` CI metric keys.

    A no-op when ``GITHUB_ENV`` is unset (local runs), matching the historical
    inline behavior.
    """
    env_file = os.environ.get("GITHUB_ENV")
    if not env_file:
        return
    with open(env_file, "a") as f:
        f.write(f"{metric_prefix}_SCORE={score:.4f}\n")
        f.write(f"{metric_prefix}_MEAN_TOKENS={mean_tokens:.0f}\n")
        f.write(f"{metric_prefix}_P50_TOKENS={p50_tokens:.0f}\n")


def write_outputs(
    out_dir: str,
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    metric_prefix: str,
    label: str | None = None,
) -> None:
    """Writes ``results.jsonl`` + ``score.json`` and appends CI env metrics.

    The standard-eval convenience for exact-match-style summaries (produced by
    :func:`exact_match_score`). ``label`` defaults to ``metric_prefix`` and only
    affects the human-readable stdout line.
    """
    label = label or metric_prefix
    dump_jsonl(out_dir, results)
    dump_score(out_dir, summary)
    print(
        f"{label}: {summary['accuracy']:.4f} "
        f"({summary['correct']}/{summary['total']}, {summary['errors']} "
        f"errors/timeouts, {summary['retried']} retried) "
        f"mean_output_tokens={summary['mean_output_tokens']} "
        f"p50_output_tokens={summary['p50_output_tokens']}"
    )
    append_github_env(
        metric_prefix,
        summary["accuracy"],
        summary["mean_output_tokens"],
        summary["p50_output_tokens"],
    )


def is_hf_access_error(exc: BaseException) -> bool:
    """Reports whether ``exc`` (or its cause chain) is a gated-repo access error."""
    chain = ""
    e: BaseException | None = exc
    while e is not None:
        chain += str(e)
        e = getattr(e, "__cause__", None) or getattr(e, "__context__", None)
    return (
        "gated" in chain.lower()
        or "403" in chain
        or "enable access" in chain.lower()
    )


def load_gated(
    loader: Callable[[], list[dict[str, Any]]], *, label: str, dataset_id: str
) -> list[dict[str, Any]]:
    """Runs ``loader`` for a gated dataset, failing the eval on access denial.

    Exits nonzero rather than skipping: the suite qualifies a release branch on
    all its datasets having run, so a lane that silently disappears reads as a
    pass when nothing was measured. Fix the token's gated-repo access instead.
    Other errors propagate.
    """
    try:
        return loader()
    except Exception as e:
        if is_hf_access_error(e):
            print(
                f"::error::{label} could not run — HF token does not have "
                f"access to {dataset_id} (gated). Visit "
                f"https://huggingface.co/datasets/{dataset_id} "
                f"to request access and enable gated-repo permissions on your token."
            )
            raise SystemExit(1) from None
        raise


def stable_seed(key: str) -> int:
    """Derives a reproducible 32-bit seed from ``key`` via md5.

    Python's built-in ``hash()`` on ``str`` is salted by ``PYTHONHASHSEED`` and
    varies run-to-run, so it cannot drive a reproducible shuffle; md5 can.
    """
    return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) & 0xFFFFFFFF


def parse_mcq_letter(raw: str, labels: str) -> str:
    """Extracts the chosen multiple-choice letter from a think-stripped answer.

    Takes the first standalone label stated after the last answer cue ("the
    answer is ...", "correct choice ..."); falls back to the last standalone
    label on the final non-empty line, then anywhere. Avoids grabbing a letter
    out of a word like "choices"/"definitely" or from a trailing distractor
    mention ("A, not B").

    Args:
        raw: Think-stripped response text.
        labels: The option letters, e.g. ``"ABCD"``.

    Returns:
        The uppercased chosen letter, or ``""`` when nothing parseable is found.
    """
    cls = f"[{''.join(labels)}]"
    cues = list(
        re.finditer(r"\b(?:answer|correct choice)\b", raw, re.IGNORECASE)
    )
    if cues:
        m = re.search(rf"\b({cls})\b", raw[cues[-1].end() :])
        if m:
            return m.group(1).upper()
    last_line = next((l for l in reversed(raw.splitlines()) if l.strip()), "")
    matches = re.findall(rf"\b({cls})\b", last_line) or re.findall(
        rf"\b({cls})\b", raw
    )
    return matches[-1].upper() if matches else ""


def parse_yes_no_verdict(text: str) -> bool:
    """Parses an LLM judge verdict into a boolean.

    Prefers the official ``correct: yes/no`` field; falls back to the last bare
    ``yes``/``no`` token. Defaults to ``False`` (incorrect) when nothing is
    parseable.
    """
    lowered = text.lower()
    m = _YESNO_FIELD_RE.search(lowered)
    if m:
        return m.group(1) == "yes"
    tokens = _YESNO_BARE_RE.findall(lowered)
    return bool(tokens) and tokens[-1] == "yes"


def judge(
    client: ChatClient,
    model: str,
    prompt: str,
    seed: int | None = None,
    max_tokens: int = 16384,
) -> str:
    """Runs a single-turn judge request and returns its think-stripped text.

    Uses ``temperature=0.0`` and no ``top_p``. ``max_tokens`` budgets a
    reasoning judge to finish thinking and still emit its verdict.
    """
    params = GenParams(
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=None,
        seed=seed,
        return_token_ids=False,
    )
    resp = client.chat.completions.create(
        **build_chat_kwargs(
            model, [{"role": "user", "content": prompt}], params
        )
    )
    return strip_think(resp.choices[0].message.content or "")


def self_judge(
    client: ChatClient,
    model: str,
    prompt: str,
    seed: int | None = None,
    max_tokens: int = 16384,
) -> bool:
    """Runs :func:`judge` and parses a yes/no verdict from its response."""
    return parse_yes_no_verdict(
        judge(client, model, prompt, seed=seed, max_tokens=max_tokens)
    )
