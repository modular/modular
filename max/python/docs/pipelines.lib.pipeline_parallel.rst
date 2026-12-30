:title: max.pipelines.lib.pipeline_parallel
:type: module
:lang: python
:wrapper_class: rst-module-autosummary

max.pipelines.lib.pipeline\_parallel
====================================

.. automodule:: max.pipelines.lib.pipeline_parallel
   :no-members:

.. currentmodule:: max.pipelines.lib.pipeline_parallel

Models
------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   PipelinedModel
   StageTraced

Partitioning
------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   ArchConfigWithPartitionSpec
   PartitionSpec
   PipelineStage

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   partition_spec
   pipeline_stages
   split_layers
   stage_layers
   stage_pipeline_config

Stage graphs
------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   raise_stage_traced
   stage_graph
   stage_input_types
   stage_outputs
