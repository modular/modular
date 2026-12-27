:title: max.nn.kernels
:type: module
:lang: python
:wrapper_class: rst-module-autosummary

max.nn.kernels
==============

.. automodule:: max.nn.kernels
   :no-members:

.. currentmodule:: max.nn.kernels

Attention
---------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   cross_attention_ragged
   flash_attention
   flash_attention_gpu
   flash_attention_ragged
   flash_attention_ragged_gpu
   fused_chunked_qkv_rope_store_ragged
   fused_k_rope_v_store_ragged
   fused_qk_ragged_rope
   fused_rope_qkv_store_ragged
   masked_flash_attention_gpu
   rms_norm_key_cache
   rope_ragged
   rope_ragged_with_position_ids
   rope_split_store_ragged
   store_k_cache_ragged
   store_k_scale_cache_ragged
   store_v_cache_ragged

Hyper-connections
-----------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   hyper_connection_gates
   ~max.nn.kernels.hyper_connection.ihc_pre
   ~max.nn.kernels.hyper_connection.ihc_pre_fused
   ~max.nn.kernels.hyper_connection.ihc_pre_write_back
   mega_mhc
   mhc_post
   mhc_pre

Linear algebra
--------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   row_invariant_matmul

Multi-head latent attention
---------------------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   cp_merge_partials
   cp_merge_topk
   cp_pack_partials
   flare_mla_prefill_plan
   hisparse_gather_group
   hisparse_resolve
   indexer_k_norm_quant_store
   indexer_k_quantize_store
   indexer_q_rope_quantize
   indexer_q_rope_weights_quantize
   indexer_q_ssmax_rope_quantize
   kv_cache_pack_owned_rows
   kv_cache_row_bytes
   kv_cache_unpack_prefix_rows
   mla_decode_graph
   mla_decode_graph_cp
   mla_fp8_index_top_k
   mla_fp8_index_top_k_physical
   mla_fp8_index_top_k_physical_cp
   mla_fp8_index_top_k_with_physical
   mla_kpool_append
   mla_kpool_compress
   mla_kpool_expand_topk
   mla_kpool_pool_store
   mla_kpool_ring_close
   mla_kpool_seed_tail
   mla_prefill_decode_graph
   mla_prefill_graph
   mla_sparse_selection_rows
   store_mla_latent_ragged

Mixture of experts
------------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   fused_silu
   fused_silu_quantized
   grouped_matmul_ragged
   ~max.nn.kernels.moe.grouped_matmul_weight_only
   mixed_gemv_epilogue
   moe_create_indices
   moe_create_indices_packed
   moe_expert_ffn
   moe_finalize
   moe_router_group_limited
   moe_sigmoid_gemv_group_limited_router_packed
   moe_sigmoid_gemv_router
   moe_single_group_router_packed
   moe_topk_router
   router_gate_mixed_gemv

Normalization
-------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   mtp_eh_norm

Quantization
------------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   apple_int8_w8a8_matmul
   apple_weight_only_block_scaled_matmul
   block_scales_interleave
   dynamic_block_scaled_matmul
   dynamic_block_scaled_matmul_amd
   dynamic_scaled_matmul
   grouped_dynamic_block_scaled_matmul_amd
   grouped_dynamic_scaled_fp8_matmul
   grouped_ffn_blockwise_fp8_amd
   grouped_matmul_block_scaled
   grouped_matmul_blocked_swiglu
   grouped_quantize_dynamic_block_scaled
   layer_norm_quantize_dynamic_scaled_float8
   moe_fp8_host_usage_stats
   mxfp4_dequant
   mxfp8_dequant
   nvfp4_dequant
   preshuffle_blockwise_fp8_b
   quantize_block_scaled_with_amax
   quantize_dynamic_block_scaled
   quantize_dynamic_block_scaled_mxfp4
   quantize_dynamic_scaled_float8
   quantize_static_scaled_float8
   quantized_matmul
   rms_norm_quantize_dynamic_scaled_float8
   rms_norm_quantize_dynamic_scaled_float8_dual
   silu_quantize_fp8
   stack_blockwise_mega_ffn_b

Scatter
-------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   scatter_nd_skip_oob_indices

State space
-----------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   gated_delta_conv1d_fwd
   gated_delta_conv1d_verify_fwd
   gated_delta_recurrence_fwd
   gated_delta_recurrence_verify_ring_fwd
   kda_chunk
   kda_chunk_conv
   kda_chunk_rows
   kda_decode
   kda_gate_up
   kda_state_fold
   kda_verify_ring
   kda_verify_ring_kgroup_conv

Vision
------

.. autosummary::
   :nosignatures:
   :toctree: generated
   :template: autosummary/function.rst

   spatial_merge
