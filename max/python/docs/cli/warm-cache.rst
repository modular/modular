:title: max warm-cache


Preloads and compiles the model to optimize initialization time by:

- Pre-compiling models before deployment
- Warming up the Hugging Face cache

This command is useful to run before serving a model.

For example, compile and cache a model hosted on Hugging Face:

.. code-block:: bash

    max warm-cache \
      --model Qwen/Qwen3.8-27B \
      --max-length 8192

To compile for a target API and architecture without requiring matching
physical hardware, pass ``--target`` (for example, ``cuda``,
``cuda:sm_90``, or ``hip:gfx942``). MAX compiles the model on virtual
devices, so the machine running ``max warm-cache`` doesn't need the target
GPU:

.. code-block:: bash

    max warm-cache \
      --model Qwen/Qwen3.8-27B \
      --target cuda:sm_90

.. raw:: markdown

    :::note

    MAX compiles each of a model's graphs into a Modular Executable Format
    (MEF) file and caches it on the machine that compiled it, so a later run
    of the same model with the same devices skips compilation.

    To compile on one machine and run on another, pass a directory to
    `--export-mefs` and set `--target` to the architecture of the GPU that
    runs the model. Then pass the same directory to `max serve` or
    `max generate` with `--precompiled-mefs`.

    The run that reuses an artifact checks it against the graph claiming it.
    A compile under virtual devices records a different memory plan and
    weight staging than a run on the real hardware, so pass
    `--no-precompiled-mefs-verify-body` to `max serve` or `max generate` when
    the two runs are split this way. Without it, the check can reject an
    artifact that is in fact the right one.

    Weight transformations and hashing during MEF caching can impact
    performance.

    :::

.. click:: max._entrypoints.pipelines:cli_warm_cache
  :prog: max warm-cache
  :hide-description:
