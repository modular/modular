:title: max.nn
:type: module
:lang: python
:wrapper_class: rst-module-autosummary

max.nn
===================

.. automodule:: max.nn
   :no-members:

.. currentmodule:: max.nn

Submodules
----------

.. autosummary::
   :nosignatures:

   max.nn.ep
   max.nn.kernels
   max.nn.kv_cache
   max.nn.legacy
   max.nn.norm
   max.nn.rope

.. toctree::
   :maxdepth: 1
   :hidden:

   nn.ep
   nn.kernels
   nn.kv_cache
   nn.legacy
   nn.norm
   nn.rope

Base classes
------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   Module
   ModuleDict
   ModuleList
   PinnedDeviceTensor
   Sequential
   TransparentModule

Linear layers
-------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   ~max.nn.common_layers.linear.ColumnParallelLinear
   Conv2d
   Embedding
   Linear
   ~max.nn.common_layers.linear.QKVLinear
   ~max.nn.common_layers.linear.RowParallelLinear

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   ~max.nn.common_layers.linear.col_parallel
   ~max.nn.common_layers.linear.row_parallel

Attention and rotary embeddings
-------------------------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   ~max.nn.common_layers.attention.AttentionWithRope
   ~max.nn.common_layers.rotary_embedding.RotaryEmbedding
   ~max.nn.common_layers.rotary_embedding.YarnRotaryEmbedding

Feed-forward layers
-------------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   ~max.nn.common_layers.mlp.MLP

LoRA
----

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   LoRA

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   lora_layers
   lora_parameters

Hyper-connection
----------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   HyperConnection

Functions
---------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   as_subgraph
   module_dataclass

Mesh axes
---------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/data.rst

   ~max.nn.common_layers.mesh_axis.DCP
   ~max.nn.common_layers.mesh_axis.DP
   ~max.nn.common_layers.mesh_axis.EP
   ~max.nn.common_layers.mesh_axis.TP

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   ~max.nn.common_layers.mesh_axis.dcp_axis
   ~max.nn.common_layers.mesh_axis.replica_size

Parallelism modes
-----------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   ~max.nn.parallelism.ParallelismMode

Context parallelism
-------------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/data.rst

   ~max.nn.common_layers.context_parallel.PCP_MAX_BATCH_CONTEXT
   ~max.nn.common_layers.context_parallel.PCP_MIN_ROWS_PER_REQUEST
   ~max.nn.common_layers.context_parallel.PCP_MIN_STEP_TOKENS

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   ~max.nn.common_layers.context_parallel.check_dcp_mesh
   ~max.nn.common_layers.context_parallel.combine_partial_attention
   ~max.nn.common_layers.context_parallel.dcp_group_heads
   ~max.nn.common_layers.context_parallel.dcp_rank_tensor
   ~max.nn.common_layers.context_parallel.dcp_ranks
   ~max.nn.common_layers.context_parallel.dcp_view
   ~max.nn.common_layers.context_parallel.gather_columns
   ~max.nn.common_layers.context_parallel.merge_topk
   ~max.nn.common_layers.context_parallel.split_selection
   ~max.nn.common_layers.context_parallel.to_dcp_mesh

Mixture of experts
------------------

Layers passed to ``moe_forward`` declare their accepted input layouts with
``accepts_input_mapping``. Return additive contributions with a ``Partial``
placement on each axis that needs summation. For a custom combination, perform
it in ``forward`` and return the completed tensor with its resulting mapping.

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   ~max.nn.common_layers.stored_experts.StackedExpertWeights
   ~max.nn.common_layers.stored_experts.StoredExpert
   ~max.nn.common_layers.stored_experts.StoredExpertProjection
   ~max.nn.common_layers.stored_experts.StoredExperts
   ~max.nn.common_layers.moe_exchange.SupportsInputMapping

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   ~max.nn.common_layers.moe_exchange.moe_forward

Quantized tensors
-----------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   ~max.nn.common_layers.quant_tensor.FP8BlockActivation
   ~max.nn.common_layers.quant_tensor.FP8BlockTensor
   ~max.nn.common_layers.quant_tensor.Int8Quantizer
   ~max.nn.common_layers.quant_tensor.Int8Tensor
   ~max.nn.common_layers.quant_tensor.MXFP4Tensor
   ~max.nn.common_layers.quant_tensor.MXFP8Activation
   ~max.nn.common_layers.quant_tensor.MXFP8Tensor
   ~max.nn.common_layers.quant_tensor.NVFP4Activation
   ~max.nn.common_layers.quant_tensor.NVFP4Tensor
   ~max.nn.common_layers.quant_tensor.QTensor
   ~max.nn.common_layers.quant_tensor.QuantAwareTensor

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   ~max.nn.common_layers.quant_tensor.values_shape

KV cache inputs
---------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   ~max.nn.common_layers.kv_cache.PagedCacheValues
   ~max.nn.common_layers.kv_cache.TensorLike

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   ~max.nn.common_layers.kv_cache.cache_tensor
   ~max.nn.common_layers.kv_cache.kv_input_values
   ~max.nn.common_layers.kv_cache.per_device_caches
