// The builtin kernels registered for the sm_10x family resolve to the same
// kernel on each sm_10x device. An older CUDA device gets the registration for
// all devices, or no kernel when the op has none. The fused matmul, matmul
// reduce-scatter and cooperative top-k kernels have not run on B300, so B300
// gets the same fallback as an older device for those.
// RUN: mo-opt %s --mogg-import-packages --mogg-test-kernel-registrations -o /dev/null 2>&1 | grep -E '^resolve "(attention\.|mo\.composite\.(matmul_|mega_ffn_nvfp4|distributed\.matmul_reduce_scatter))' | FileCheck %s

// CHECK-DAG: resolve "attention.mla.decode.ragged.paged" on "b200" -> {{.*}}.Struct_mla_decode_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.graph.prefill.decode.paged.fp8" on "b200" -> {{.*}}.Struct_mla_prefill_graph_decode_paged_fp8_sm100{{$}}
// CHECK-DAG: resolve "attention.latent_sparse.ragged.paged" on "b200" -> {{.*}}.Struct_latent_sparse_attention_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.prefill.ragged.paged" on "b200" -> {{.*}}.Struct_mla_prefill_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "mo.composite.matmul_add" on "b200" -> {{.*}}.FusedMatmulAdd{{$}}
// CHECK-DAG: resolve "mo.composite.matmul_swiglu" on "b200" -> {{.*}}.CompositeMatmulSwiGLU{{$}}
// CHECK-DAG: resolve "mo.composite.matmul_swiglu_bias" on "b200" -> {{.*}}.CompositeMatmulSwiGLUBias{{$}}
// CHECK-DAG: resolve "mo.composite.distributed.matmul_reduce_scatter.sum" on "b200" -> {{.*}}.DistributedMatmulReduceScatterSum{{$}}
// CHECK-DAG: resolve "attention.mla.indexer.ragged.float8.paged" on "b200" -> {{.*}}.MLAIndexerRaggedFloat8PagedCoopTopk{{$}}
// CHECK-DAG: resolve "attention.mla.indexer.ragged.float8.paged.remap" on "b200" -> {{.*}}.MLAIndexerRaggedFloat8PagedRemapCoopTopk{{$}}

// CHECK-DAG: resolve "attention.mla.decode.ragged.paged" on "b300" -> {{.*}}.Struct_mla_decode_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.graph.prefill.decode.paged.fp8" on "b300" -> {{.*}}.Struct_mla_prefill_graph_decode_paged_fp8_sm100{{$}}
// CHECK-DAG: resolve "attention.latent_sparse.ragged.paged" on "b300" -> {{.*}}.Struct_latent_sparse_attention_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.prefill.ragged.paged" on "b300" -> {{.*}}.Struct_mla_prefill_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "mo.composite.matmul_add" on "b300" -> error: no kernel matching device info
// CHECK-DAG: resolve "mo.composite.matmul_swiglu" on "b300" -> error: no kernel matching device info
// CHECK-DAG: resolve "mo.composite.matmul_swiglu_bias" on "b300" -> error: no kernel matching device info
// CHECK-DAG: resolve "mo.composite.distributed.matmul_reduce_scatter.sum" on "b300" -> error: no kernel matching device info
// CHECK-DAG: resolve "attention.mla.indexer.ragged.float8.paged" on "b300" -> {{.*}}.MLAIndexerRaggedFloat8Paged{{$}}
// CHECK-DAG: resolve "attention.mla.indexer.ragged.float8.paged.remap" on "b300" -> {{.*}}.MLAIndexerRaggedFloat8PagedRemap{{$}}

// CHECK-DAG: resolve "attention.mla.decode.ragged.paged" on "rubin" -> {{.*}}.Struct_mla_decode_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.graph.prefill.decode.paged.fp8" on "rubin" -> {{.*}}.Struct_mla_prefill_graph_decode_paged_fp8_sm100{{$}}
// CHECK-DAG: resolve "attention.latent_sparse.ragged.paged" on "rubin" -> {{.*}}.Struct_latent_sparse_attention_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.prefill.ragged.paged" on "rubin" -> {{.*}}.Struct_mla_prefill_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "mo.composite.matmul_add" on "rubin" -> {{.*}}.FusedMatmulAdd{{$}}
// CHECK-DAG: resolve "mo.composite.matmul_swiglu" on "rubin" -> {{.*}}.CompositeMatmulSwiGLU{{$}}
// CHECK-DAG: resolve "mo.composite.matmul_swiglu_bias" on "rubin" -> {{.*}}.CompositeMatmulSwiGLUBias{{$}}
// CHECK-DAG: resolve "mo.composite.distributed.matmul_reduce_scatter.sum" on "rubin" -> {{.*}}.DistributedMatmulReduceScatterSum{{$}}
// CHECK-DAG: resolve "attention.mla.indexer.ragged.float8.paged" on "rubin" -> {{.*}}.MLAIndexerRaggedFloat8PagedCoopTopk{{$}}
// CHECK-DAG: resolve "attention.mla.indexer.ragged.float8.paged.remap" on "rubin" -> {{.*}}.MLAIndexerRaggedFloat8PagedRemapCoopTopk{{$}}

// CHECK-DAG: resolve "attention.mla.decode.ragged.paged" on "h100" -> {{.*}}.Struct_mla_decode_ragged_paged{{$}}
// CHECK-DAG: resolve "attention.mla.graph.prefill.decode.paged.fp8" on "h100" -> {{.*}}.Struct_mla_prefill_graph_decode_paged_fp8{{$}}
// CHECK-DAG: resolve "attention.latent_sparse.ragged.paged" on "h100" -> {{.*}}.Struct_latent_sparse_attention_ragged_paged{{$}}
// CHECK-DAG: resolve "attention.mla.prefill.ragged.paged" on "h100" -> {{.*}}.Struct_mla_prefill_ragged_paged{{$}}
// CHECK-DAG: resolve "mo.composite.matmul_add" on "h100" -> error: no kernel matching device info
// CHECK-DAG: resolve "mo.composite.matmul_swiglu" on "h100" -> error: no kernel matching device info
// CHECK-DAG: resolve "mo.composite.matmul_swiglu_bias" on "h100" -> error: no kernel matching device info
// CHECK-DAG: resolve "mo.composite.distributed.matmul_reduce_scatter.sum" on "h100" -> error: no kernel matching device info
// CHECK-DAG: resolve "attention.mla.indexer.ragged.float8.paged" on "h100" -> {{.*}}.MLAIndexerRaggedFloat8Paged{{$}}
// CHECK-DAG: resolve "attention.mla.indexer.ragged.float8.paged.remap" on "h100" -> {{.*}}.MLAIndexerRaggedFloat8PagedRemap{{$}}

// `mo.composite.mega_ffn_nvfp4` launches a grid of the B200 SM count, so it
// stays registered for sm_100a only.
// CHECK-DAG: resolve "mo.composite.mega_ffn_nvfp4" on "b200" -> {{.*}}.Struct_mega_ffn_nvfp4{{$}}
// CHECK-DAG: resolve "mo.composite.mega_ffn_nvfp4" on "b300" -> error: no kernel matching device info
// CHECK-DAG: resolve "mo.composite.mega_ffn_nvfp4" on "rubin" -> error: no kernel matching device info
// CHECK-DAG: resolve "mo.composite.mega_ffn_nvfp4" on "h100" -> error: no kernel matching device info

module attributes {
  mo.device_info_mapping = {
    b200 = #M.device_info<"gpu", "cuda", "sm_100a", "NVIDIA B200">,
    b300 = #M.device_info<"gpu", "cuda", "sm_103a", "NVIDIA B300">,
    rubin = #M.device_info<"gpu", "cuda", "sm_107a", "NVIDIA Rubin">,
    h100 = #M.device_info<"gpu", "cuda", "sm_90a", "NVIDIA H100">
  }
} {
}
