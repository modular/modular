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
   ~max.nn.common_layers.context_parallel.dcp_view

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
