// RUN: iree-opt --split-input-file --iree-gpu-test-target=gfx950 --pass-pipeline='builtin.module(iree-llvmgpu-select-lowering-strategy)' %s | FileCheck %s
// RUN: iree-opt --split-input-file --iree-gpu-test-target=sm_89 --pass-pipeline='builtin.module(iree-llvmgpu-select-lowering-strategy)' %s | FileCheck %s --check-prefix=CUDA

// CHECK:   #iree_gpu.pipeline<TileAndFuse>
#map = affine_map<(d0, d1) -> (d0)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
func.func @elementwise_broadcast(%3: tensor<128256x4096xf16>, %4: tensor<1024xi64>) -> tensor<1024x4096xf16> {
  %5 = tensor.empty() : tensor<1024x4096xf16>
  %6 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<1024xi64>) outs(%5 : tensor<1024x4096xf16>) {
  ^bb0(%in: i64, %out: f16):
    %7 = linalg.index 1 : index
    %8 = arith.index_cast %in : i64 to index
    %extracted = tensor.extract %3[%8, %7] : tensor<128256x4096xf16>
    linalg.yield %extracted : f16
  } -> tensor<1024x4096xf16>
  return %6 : tensor<1024x4096xf16>
}

// -----

#target = #hal.executable.target<"cuda", "cuda-nvptx-fb">
#layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>,
  #hal.pipeline.binding<storage_buffer>
]>

// CUDA: {{// -+}}
// CUDA: #iree_gpu.pipeline<TileAndFuse>
// CUDA-LABEL: func.func @indirect_reduction
func.func @indirect_reduction() attributes {hal.executable.target = #target} {
  %weights_binding = hal.interface.binding.subspan layout(#layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x2048xbf16>>
  %vector_binding = hal.interface.binding.subspan layout(#layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x64x32xbf16>>
  %ids_binding = hal.interface.binding.subspan layout(#layout) binding(2) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xi64>>
  %out_binding = hal.interface.binding.subspan layout(#layout) binding(3) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x64x32xf32>>
  %weights = iree_tensor_ext.dispatch.tensor.load %weights_binding, offsets = [0, 0, 0], sizes = [16, 64, 2048], strides = [1, 1, 1]
      : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x2048xbf16>> -> tensor<16x64x2048xbf16>
  %vector = iree_tensor_ext.dispatch.tensor.load %vector_binding, offsets = [0, 0, 0], sizes = [4, 64, 32], strides = [1, 1, 1]
      : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x64x32xbf16>> -> tensor<4x64x32xbf16>
  %ids = iree_tensor_ext.dispatch.tensor.load %ids_binding, offsets = [0], sizes = [4], strides = [1]
      : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xi64>> -> tensor<4xi64>
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x64x32xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x64x32xf32>) -> tensor<4x64x32xf32>
  %partials = linalg.generic {
    indexing_maps = [affine_map<(b, n, lane, chunk) -> (b, chunk, lane)>,
                     affine_map<(b, n, lane, chunk) -> (b)>,
                     affine_map<(b, n, lane, chunk) -> (b, n, lane)>],
    iterator_types = ["parallel", "parallel", "parallel", "reduction"]
  } ins(%vector, %ids : tensor<4x64x32xbf16>, tensor<4xi64>)
    outs(%init : tensor<4x64x32xf32>) {
  ^bb0(%input: bf16, %id: i64, %acc: f32):
    %expert = arith.index_cast %id : i64 to index
    %row = linalg.index 1 : index
    %lane = linalg.index 2 : index
    %chunk = linalg.index 3 : index
    %k = affine.apply affine_map<(chunk, lane) -> (chunk * 32 + lane)>(%chunk, %lane)
    %weight = tensor.extract %weights[%expert, %row, %k] : tensor<16x64x2048xbf16>
    %weight_f32 = arith.extf %weight : bf16 to f32
    %input_f32 = arith.extf %input : bf16 to f32
    %product = arith.mulf %input_f32, %weight_f32 : f32
    %sum = arith.addf %acc, %product : f32
    linalg.yield %sum : f32
  } -> tensor<4x64x32xf32>
  iree_tensor_ext.dispatch.tensor.store %partials, %out_binding, offsets = [0, 0, 0], sizes = [4, 64, 32], strides = [1, 1, 1]
      : tensor<4x64x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x64x32xf32>>
  return
}
