// RUN: mo-opt %s --mogg-verify-kernels --verify-diagnostics

!DType = !lit.struct<@std::@builtin::@dtype::@DType>
!SIMDLength = !lit.struct<@std::@builtin::@simd_length::@SIMDLength>
#Coord = #lit<symbol@std::@utils::@coord::@Coord>
#SIMD = #lit<symbol@std::@simd::@SIMD>

// expected-error @+1 {{Elementwise kernels must have SIMD operands}}
mogg.kernel.decl @elementwise_with_coord registration = "elementwise_with_coord" elementwise = <<!lit.generator<<"dtype": !DType, "width": !SIMDLength>("input": !lit.struct<#SIMD <:!DType *(0,0), :!SIMDLength *(0,1)>>, "indices": !lit.struct<#Coord>) -> !lit.struct<#SIMD <:!DType *(0,0), :!SIMDLength *(0,1)>>>>, [#kgen<param.decl dtype : !DType>, #kgen<param.decl width : !SIMDLength>], [{dtype = #kgen.param.decl.ref<"dtype"> : !DType, size = #kgen.param.decl.ref<"width"> : !SIMDLength}, unit], [{dtype = #kgen.param.decl.ref<"dtype"> : !DType, size = #kgen.param.decl.ref<"width"> : !SIMDLength}]> struct_params = [] is_user_defined = true
