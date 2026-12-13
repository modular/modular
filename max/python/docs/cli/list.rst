:title: max list

Lists every pipeline architecture registered with MAX, along with example
Hugging Face repository IDs and the data-type encodings each architecture
supports. Use this command to discover what you can pass to ``max serve``,
``max generate``, or ``max encode``.

For example, list all available architectures:

.. code-block:: bash

    max list

The command prints one entry per registered architecture, with the example
repos and supported encodings under each entry. For example, this is the
entry for ``LlamaForCausalLM``:

.. code-block:: text

    Architecture: LlamaForCausalLM

         Example Huggingface Repo Ids:
              meta-llama/Llama-3.1-8B-Instruct
              deepseek-ai/DeepSeek-R1-Distill-Llama-8B
              meta-llama/Llama-Guard-3-8B
              meta-llama/Llama-3.2-1B-Instruct
              meta-llama/Llama-3.2-3B-Instruct
              deepseek-ai/deepseek-coder-6.7b-instruct
              modularai/Llama-3.1-8B-Instruct-GGUF

         Encoding Supported: float32
         Encoding Supported: float4_e2m1fnx2
         Encoding Supported: gptq
         Encoding Supported: q6_k
         Encoding Supported: q4_k
         Encoding Supported: bfloat16
         Encoding Supported: float8_e4m3fn
         Encoding Supported: q4_0

``max list`` prints the encoding lines of an entry in no particular order.

To get the same information as JSON (for use in scripts or other tooling),
pass the ``--json`` flag:

.. code-block:: bash

    max list --json

The JSON output uses the structure
``{"architectures": {<name>: {"example_repo_ids": [...], "supported_encodings": [...]}}}``.

.. click:: max._entrypoints.pipelines:cli_list
  :prog: max list
  :hide-description:
