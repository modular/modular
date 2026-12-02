:title: max quantize

Quantizes the linear layers you select in a model and writes the result as a
new checkpoint directory.

.. note::

    ``max quantize`` is experimental, and its options can change between
    releases.

For example, quantize every linear layer in each decoder layer of a Qwen3.8
model to MXFP8:

.. code-block:: bash

    max quantize \
      --model Qwen/Qwen3.8-27B \
      --quantization-format mxfp8 \
      --targets 'layers\.\d+\.(mlp|self_attn|linear_attn)\.\w*proj\w*$' \
      --export-path qwen38-mxfp8

``--quantization-format`` accepts ``nvfp4``, ``mxfp8``, and ``mxfp4``, and
defaults to ``nvfp4``.

The command quantizes only models that MAX loads with a ModuleV3 pipeline
model. For any other model, it fails before quantizing and names the pipeline
model class it loaded:

.. code-block:: text

    TypeError: Qwen3EmbeddingPipelineModel is not a ModuleV3 pipeline model, so layer quantizers cannot be inserted

The output directory holds the weights as safetensors, a ``config.json``
whose ``quantization_config`` names the format, and every other non-weight
file from the source model, such as the tokenizer files. Weights that no
pattern matches are copied unchanged, and the ``ignore`` list in
``quantization_config`` names the decoder modules that stay unquantized.

Select the layers to quantize
-----------------------------

Each ``--targets`` value is a Python regular expression that MAX searches for
in the module path of each linear layer in the MAX model, such as
``layers.0.mlp.down_proj``. The module path can differ from the tensor name
in the checkpoint, which is ``model.language_model.layers.0.mlp.down_proj`` for
the same Qwen3.8 layer. Pass ``--targets`` more than once to quantize the layers
any pattern matches. To print the model's module tree, add ``--verbose``.

A layer that MAX fuses into one matmul is quantized whole: the patterns must
match all of ``q_proj``, ``k_proj``, and ``v_proj``, or all of ``gate_proj``
and ``up_proj``, or none of them.

When the patterns match no layer, the command writes no checkpoint and exits
with status 0. The log reports the count:

.. code-block:: text

    INFO: Quantizing 0 weight tensors.
    INFO: Exporting quantized weights to qwen38-mxfp8
    INFO: No quantizers inserted, aborting export.

.. click:: max._entrypoints.pipelines:quantize
  :prog: max quantize
  :hide-description:
