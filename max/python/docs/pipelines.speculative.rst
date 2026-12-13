:title: max.pipelines.speculative
:type: module
:lang: python
:wrapper_class: rst-module-autosummary

max.pipelines.speculative
=========================

.. automodule:: max.pipelines.speculative
   :no-members:

.. currentmodule:: max.pipelines.speculative

Submodules
----------

.. autosummary::
   :nosignatures:

   max.pipelines.speculative.cross_attention
   max.pipelines.speculative.dfly
   max.pipelines.speculative.draft_contracts
   max.pipelines.speculative.driver
   max.pipelines.speculative.eagle
   max.pipelines.speculative.gated_delta_rollback
   max.pipelines.speculative.spec_adapters
   max.pipelines.speculative.spec_width_policy

.. toctree::
   :maxdepth: 1
   :hidden:

   pipelines.speculative.cross_attention
   pipelines.speculative.dfly
   pipelines.speculative.draft_contracts
   pipelines.speculative.driver
   pipelines.speculative.eagle
   pipelines.speculative.gated_delta_rollback
   pipelines.speculative.spec_adapters
   pipelines.speculative.spec_width_policy

Configuration
-------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   SpeculativeConfig
   SpeculativeMethod
   VerifyWidthRange

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/data.rst

   MAGIC_DRAFT_TOKEN_ID

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   ~max.pipelines.speculative.decoder_replay.checkpoint_decoder_replay

Draft weights
-------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   DraftAliases
   DrafterExport

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/data.rst

   NO_ALIASES

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   sampleable_vocab_size
   validate_draft_state_dict

Block drafts
------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/class.rst

   ~max.pipelines.speculative.dflash.DFlashModuleV3Draft
   ~max.pipelines.speculative.dflash.DFlashModuleV3Proposer
   ~max.pipelines.speculative.unified_graph_ops.DraftRowParameters
   ~max.pipelines.speculative.dspark.DSparkModuleV3Draft
   ~max.pipelines.speculative.dspark.DSparkModuleV3Proposer
