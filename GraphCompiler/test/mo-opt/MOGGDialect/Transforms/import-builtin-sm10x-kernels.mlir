// The builtin attention kernels registered for the sm_10x family resolve to
// the same kernel on each sm_10x device, and an older CUDA device gets the
// registration for all devices.
// RUN: mo-opt %s --mogg-import-packages --mogg-test-kernel-registrations -o /dev/null 2>&1 | grep '^resolve "attention\.' | FileCheck %s

// CHECK-DAG: resolve "attention.mla.decode.ragged.paged" on "b200" -> {{.*}}.Struct_mla_decode_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.graph.prefill.decode.paged.fp8" on "b200" -> {{.*}}.Struct_mla_prefill_graph_decode_paged_fp8_sm100{{$}}
// CHECK-DAG: resolve "attention.latent_sparse.ragged.paged" on "b200" -> {{.*}}.Struct_latent_sparse_attention_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.prefill.ragged.paged" on "b200" -> {{.*}}.Struct_mla_prefill_ragged_paged_sm100{{$}}

// CHECK-DAG: resolve "attention.mla.decode.ragged.paged" on "b300" -> {{.*}}.Struct_mla_decode_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.graph.prefill.decode.paged.fp8" on "b300" -> {{.*}}.Struct_mla_prefill_graph_decode_paged_fp8_sm100{{$}}
// CHECK-DAG: resolve "attention.latent_sparse.ragged.paged" on "b300" -> {{.*}}.Struct_latent_sparse_attention_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.prefill.ragged.paged" on "b300" -> {{.*}}.Struct_mla_prefill_ragged_paged_sm100{{$}}

// CHECK-DAG: resolve "attention.mla.decode.ragged.paged" on "rubin" -> {{.*}}.Struct_mla_decode_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.graph.prefill.decode.paged.fp8" on "rubin" -> {{.*}}.Struct_mla_prefill_graph_decode_paged_fp8_sm100{{$}}
// CHECK-DAG: resolve "attention.latent_sparse.ragged.paged" on "rubin" -> {{.*}}.Struct_latent_sparse_attention_ragged_paged_sm100{{$}}
// CHECK-DAG: resolve "attention.mla.prefill.ragged.paged" on "rubin" -> {{.*}}.Struct_mla_prefill_ragged_paged_sm100{{$}}

// CHECK-DAG: resolve "attention.mla.decode.ragged.paged" on "h100" -> {{.*}}.Struct_mla_decode_ragged_paged{{$}}
// CHECK-DAG: resolve "attention.mla.graph.prefill.decode.paged.fp8" on "h100" -> {{.*}}.Struct_mla_prefill_graph_decode_paged_fp8{{$}}
// CHECK-DAG: resolve "attention.latent_sparse.ragged.paged" on "h100" -> {{.*}}.Struct_latent_sparse_attention_ragged_paged{{$}}
// CHECK-DAG: resolve "attention.mla.prefill.ragged.paged" on "h100" -> {{.*}}.Struct_mla_prefill_ragged_paged{{$}}

module attributes {
  mo.device_info_mapping = {
    b200 = #M.device_info<"gpu", "cuda", "sm_100a", "NVIDIA B200">,
    b300 = #M.device_info<"gpu", "cuda", "sm_103a", "NVIDIA B300">,
    rubin = #M.device_info<"gpu", "cuda", "sm_107a", "NVIDIA Rubin">,
    h100 = #M.device_info<"gpu", "cuda", "sm_90a", "NVIDIA H100">
  }
} {
}
