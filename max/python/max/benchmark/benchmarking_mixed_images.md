# Mix generated images into any benchmark workload

This guide describes how to mix generated images into any `benchmark_serving.py`
workload.

## Overview

Every dataset that `benchmark_serving.py` supports (`sonnet`, `sharegpt`,
`instruct-coder`, `arxiv-summarization`, and so on) can now have images mixed
into a fraction of its requests or chat turns. Image mixing runs as a
post-sampling step, so it works the same way regardless of which dataset
you choose.

This is separate from the `random` dataset's own `--random-image-count` and
`--random-image-size` flags, which generate a fixed number and size of images
for every request. Use the general flags described here when you want images
mixed into a fraction of requests, with configurable size and count
distributions, on any dataset. The two mechanisms are mutually exclusive—if
you set both, the benchmark raises an error at startup.

## Quick start

Mix images into 50% of a `sonnet` benchmark's requests:

```bash
max benchmark \
  --model google/gemma-4-31B-it \
  --backend modular \
  --endpoint /v1/chat/completions \
  --dataset-name sonnet \
  --num-prompts 100 \
  --image-fraction 0.5 \
  --image-count 1 \
  --image-long-side 512 \
  --image-aspect-ratio 1.0
```

This selects 50% of requests to carry one generated 512x512 image each. The
remaining requests are unchanged.

## Flag reference

| Flag                      | Description                                                                                                                                                                        | Default |
|---------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------|
| `--image-fraction`        | Fraction (`0.0`-`1.0`) of requests (single-turn) or chat sessions (multi-turn) that get at least one image.                                                                        | `0.0`   |
| `--image-count`           | Distribution for the number of images on a selected request or turn. Accepts a constant or a distribution string such as `DU(1,4)`.                                                | `1`     |
| `--image-long-side`       | Distribution for each image's longer side, in pixels. Accepts a constant or a distribution string such as `U(224,1024)`.                                                           | `512`   |
| `--image-aspect-ratio`    | Distribution for each image's width divided by height. `1.0` produces square images; values above `1.0` produce landscape images; values below `1.0` produce portrait images.      | `1.0`   |
| `--image-turn`            | Which user turn(s) in a multi-turn chat session get images: `first`, `last`, or `every`. Ignored for single-turn requests.                                                         | `first` |
| `--image-num-turns`       | Distribution for the number of user turns in a chat session that gets images. A longer session is cut to the drawn length; a shorter one is kept. Unset keeps sessions as sampled. | unset   |
| `--image-reuse-fraction`  | Fraction (`0.0`-`1.0`) of the requests or sessions with images whose images come from a shared pool instead of being drawn fresh.                                                  | `0.0`   |
| `--image-reuse-pool-size` | Number of distinct images in the shared pool.                                                                                                                                      | `64`    |

`--image-fraction` defaults to `0.0`, so none of these flags change behavior
unless you set it above zero. Setting `--image-reuse-fraction` above 0
without it is an error.

## Multi-turn sessions

For multi-turn datasets (for example `sharegpt` with `--num-turns` set),
`--image-turn` controls which user turn in each selected session carries the
image:

```bash
max benchmark \
  --model google/gemma-4-31B-it \
  --backend modular-chat \
  --endpoint /v1/chat/completions \
  --dataset-name sharegpt \
  --num-prompts 50 \
  --image-fraction 1.0 \
  --image-turn last
```

This attaches an image to the last user turn of every session. Use `every` to
attach an image to every user turn instead of just one.

### What the fraction counts

In a multi-turn run `--image-fraction` selects *sessions*, not requests. That
matters when you are calibrating against a per-request production figure,
because the chat driver resends a session's history: once a turn carries an
image, every later turn of that session carries it again.

The first `n` sessions hold the fraction's share of `n` to within about two for
every `n`, so each concurrency in a sweep gets its share, and the picked
sessions are spread through the run rather than bunched. A session that can't
carry images (no user turn, or over the max chat length) passes its place to
the next one that can, so the share falls short only when too few sessions can
carry images.

With `--image-turn every` and `--image-count 1` the two coincide — newly encoded
images per request and the share of requests carrying one are equal, and match
`--image-fraction` on average, which is what makes that combination the one to
reach for when matching production. In a single run they're weighted by how many
turns the picked sessions have, so a run that picks long sessions lands above
the fraction. With `first` or `last` one image is encoded per session, so the
encoder rate falls by roughly the average turn count. The share of requests
carrying an image then depends on where that image lands, because only the image
turn and the turns after it resend it:

- `first`: every turn of a selected session carries the image, so the share
  matches `--image-fraction` on average.
- `last`: only the final request of a selected session carries it, so the share
  falls by the same factor as the encoder rate.

The run reports the realized share as `image_request_rate`, in the "Request
Mix" section of its results.

This is deliberately unlike `--response-format-fraction`, which draws per
request and per turn. A structured-output constraint applies only to the
request that sets it, so a per-turn draw lands directly on the share of
requests that set `response_format`. The rule for both: draw per session when
the payload persists into later turns, per turn when it does not.

### Image sessions shorter than the rest

Under `--image-turn every`, an image-bearing request carries more image parts
the longer its session runs, because history is resent. In production,
image-bearing sessions are often shorter than text-only ones.
`--image-num-turns` cuts sessions that get images to a drawn length, which
lowers the parts per image-bearing request. Under `every` and `first` it also
lowers the share of requests carrying an image, so raise `--image-fraction` to
compensate. The run's log reports both, over the turns it sampled.

### `--image-turn first` on a warmed session

`first` is the default, and it is safe on sessions that start mid-conversation
(`--warmup-multiturn`, on by default). Those sessions build their opening
turns locally, but the driver splices the images into the history it sends, so
an image on a replayed turn still reaches the server on the first measured
request.

`--response-format-turn first` needs an extra step: a `response_format` is a
per-request field the prefix loop never sets, so the benchmark moves the
constraint from the opening turn to the first turn the session sends. An image
is part of the message history, so it needs no such move.

## Reuse images across sessions

Production clients often send the same image in more than one session, and
the server's preprocess cache serves the repeats. By default every session
draws new images, so a benchmark puts more vision load on the server than
production does. `--image-reuse-fraction` sets the share of image-bearing
requests or sessions that take their images from a shared pool instead:

```bash
max benchmark \
  --model google/gemma-4-31B-it \
  --backend modular-chat \
  --endpoint /v1/chat/completions \
  --dataset-name sharegpt \
  --num-prompts 200 \
  --image-fraction 0.3 \
  --image-reuse-fraction 0.5 \
  --image-reuse-pool-size 64
```

A pooled session keeps its drawn image count, but each image is a seeded pool
entry with that entry's size and bytes. The share holds in every block of
image-bearing sessions, apart from refusals: a session whose pooled images
would exceed the max chat length keeps its fresh images, and the next untried
image session takes its place (at a share of `1.0`, none can). With
`--image-turn every`, a session can also repeat a pool entry on a later turn.

Pooled images take their sizes from the pool's entries, so with
`--image-long-side` or `--image-aspect-ratio` distributions the pooled sizes are
a pool-size sample of the distribution, not a fresh draw per image. For a wide
or heavy-tailed distribution, a small pool can shift the mean image tokens, and
so the encoder load, of the pooled sessions.

A production server has already seen the images that clients send again, so
their first use in a run hits its preprocess cache. To match that, the benchmark
primes the pool before each measured run (each load point and `--num-iters`
iteration): it sends each pool entry that the sampled requests carry once (at
most `--image-reuse-pool-size` requests per run), in a request with one image, a
short text prompt, and a one-token output, at up to `--warmup-concurrency`
requests in flight. Priming also warms the vision encoder cache, which lowers
TTFT for pooled images. Priming finishes before the benchmark captures its
baseline server metrics, so the priming requests count in neither the results
nor the server metric deltas.

After priming, with no eviction and one server process, every pooled image
hits, so the extra hit rate is at most pooled images / all image parts sent,
history resends included. The server drops preprocess cache entries that stay
idle longer than `max_media_preprocess_cache_idle_seconds` (300 s by default).
Keep the preprocessed pool within the cache budget,
`max_vision_preprocess_cache_bytes` (10 GiB by default, capped by host memory);
a pool that overflows it evicts its own entries, and fresh images compete for
the same space. Priming removes most of the effect of the pool size on the hit
rate, but not all of it: in a short run, a pool of 256 still hits a few points
less often than a pool of 64. So pick the pool size once, then raise
`--image-reuse-fraction` until the server's images encoded per request match
production's.

A pooled session takes all its images from the pool, and other image sessions
draw all of theirs fresh, but a real client can mix reused and new images in one
request. For the same number of fresh images, the total encoder work is the same
either way, but fresh images arrive in larger bursts per request, so the spread
of encoder work across requests, and with it the tail latency of image requests,
can differ from production's.

## Matching a real image-size distribution

`--image-count`, `--image-long-side`, and `--image-aspect-ratio` each accept
any distribution string supported by this codebase's distribution
grammar—not just a constant. Beyond the usual parametric shapes (`N(mean,std)`,
`U(lower,upper)`, `DU(lower,upper)`, `NB(n,p)`, `G(shape,scale)`,
`LN(mean,std)`, `Burr12(c,d,scale)`), there's `Cat(v1:w1, v2:w2, ...)`: an
explicit, weighted set of values, such as image sizes observed in production
traffic.

For example, to draw 70% of images at 1024px, 20% at 512px, and 10% at
2048px on the long side:

```bash
max benchmark \
  --model google/gemma-4-31B-it \
  --dataset-name sonnet \
  --num-prompts 100 \
  --image-fraction 0.1 \
  --image-long-side "Cat(1024:0.7, 512:0.2, 2048:0.1)" \
  --image-aspect-ratio 1.0
```

The `:weight` suffix is optional per entry—omit it for a uniform choice among
the listed values, so `Cat(1,2,3)` picks each of `1`, `2`, and `3` with equal
probability. Weights don't need to sum to `1`; they're normalized
automatically, so `Cat(1024:7, 512:2, 2048:1)` behaves identically to the
example above.

`Cat(...)` isn't image-specific—it works with any distribution-accepting flag
in this codebase, including `--random-input-len`, `--random-output-len`, and
`--random-num-turns`.

## Checking your workload before running live

Use `--dry-run` to sample the workload and print distribution statistics
without sending any requests to a server. When a workload has images, the
output includes an image-count distribution table, plus a decoded
image-long-side-pixel table when the images are data URIs:

```bash
max benchmark \
  --model google/gemma-4-31B-it \
  --dataset-name sonnet \
  --num-prompts 100 \
  --image-fraction 0.5 \
  --image-count 1 \
  --image-long-side 512 \
  --image-aspect-ratio 1.0 \
  --dry-run
```

```output
================ Workload Statistics ================
  Total requests:                100
  ...

  Image count (per request):
    count     min       mean      std       p5        p25       p50       p75       p90       p95       p99       max
    100       0.00      0.48      0.50      0.00      0.00      0.00      1.00      1.00      1.00      1.00      1.00

  Image long side (px):
    count     min       mean      std       p5        p25       p50       p75       p90       p95       p99       max
    48        512.00    512.00    0.00      512.00    512.00    512.00    512.00    512.00    512.00    512.00    512.00
=======================================================
```

The image tables are only printed when the workload actually has images—a run
without `--image-fraction` (or with `--image-fraction 0.0`) shows no image
section. Use this to confirm your flags produce the mix you expect before
spending time against a live server.

> [!NOTE]
> The reported image-count and pixel distributions describe the generated
> workload, not vision-token cost for any specific model. Real token
> accounting for images is architecture-specific (for example, patch-budget
> resizing differs between model families), so treat these tables as a
> workload-shaping tool, not an exact token forecast.
