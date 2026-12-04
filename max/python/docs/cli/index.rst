:title: max
:sidebar_position: 1

.. raw:: markdown

    The `max` command line tool runs, benchmarks, and quantizes MAX pipelines.
    Use `max serve` to host an OpenAI-compatible endpoint, `max generate` or
    `max encode` to run a model directly, `max benchmark` to load-test a
    running server, and `max list` to discover the architectures MAX supports.

    To prepare a deployment, use `max warm-cache` to compile and cache a model,
    `max warm-interpreter-cache` to compile the eager interpreter's operations
    for the current machine, and `max export` to write a compiled pipeline
    artifact. Use `max quantize` to write a quantized checkpoint and
    `max quantize-report` to print the per-layer quantization error from the
    directory a run with `--error-report-dir` wrote.

    To install the `max` CLI, follow the [install guide](/install/).


.. click:: max._entrypoints.pipelines:main
  :prog: max
  :hide-description:


.. toctree::
   :hidden:

   benchmark.rst
   encode.rst
   export.rst
   generate.rst
   list.rst
   quantize.rst
   quantize-report.rst
   serve.rst
   warm-cache.rst
   warm-interpreter-cache.rst
