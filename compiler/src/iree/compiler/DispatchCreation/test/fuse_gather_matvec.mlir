// RUN: iree-opt --iree-dispatch-creation-elementwise-op-fusion="fuse-gather-matvec=true" --split-input-file %s | FileCheck %s
// RUN: iree-opt --iree-dispatch-creation-elementwise-op-fusion --split-input-file %s | FileCheck %s --check-prefix=DISABLED

// CHECK-LABEL: func.func @gather_matvec(
// CHECK-SAME:    %[[WEIGHTS:[^: ,]+]]:
// CHECK-NOT:   tensor<4x64x512xbf16>
// CHECK:       tensor.expand_shape {{.*}}tensor<4x32x16xbf16>
// CHECK:       linalg.generic
// CHECK-SAME:    iterator_types = ["parallel", "parallel", "parallel", "reduction"]
// CHECK:         affine.apply
// CHECK:         arith.select
// CHECK:         tensor.extract %[[WEIGHTS]]
// CHECK:       linalg.generic
// CHECK-SAME:    iterator_types = ["parallel", "parallel", "reduction"]
// CHECK-NOT:   linalg.batch_matmul
// DISABLED-LABEL: func.func @gather_matvec(
// DISABLED:       linalg.batch_matmul
func.func @gather_matvec(%weights: tensor<16x64x512xbf16>, %indices: tensor<4xi64>,
                         %vector: tensor<4x512x1xbf16>) -> tensor<4x64x1xf32> {
  %c0 = arith.constant 0 : i64
  %c16 = arith.constant 16 : i64
  %zero = arith.constant 0.0 : f32
  %gather_init = tensor.empty() : tensor<4x64x512xbf16>
  %gather = linalg.generic {
    indexing_maps = [affine_map<(b, n, k) -> (b)>, affine_map<(b, n, k) -> (b, n, k)>],
    iterator_types = ["parallel", "parallel", "parallel"]
  } ins(%indices : tensor<4xi64>) outs(%gather_init : tensor<4x64x512xbf16>) {
  ^bb0(%index: i64, %unused: bf16):
    %negative = arith.cmpi slt, %index, %c0 : i64
    %wrapped = arith.addi %index, %c16 : i64
    %normalized = arith.select %negative, %wrapped, %index : i64
    %expert = arith.index_cast %normalized : i64 to index
    %row = linalg.index 1 : index
    %column = linalg.index 2 : index
    %weight = tensor.extract %weights[%expert, %row, %column] : tensor<16x64x512xbf16>
    linalg.yield %weight : bf16
  } -> tensor<4x64x512xbf16>
  %empty = tensor.empty() : tensor<4x64x1xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x64x1xf32>) -> tensor<4x64x1xf32>
  %out = linalg.batch_matmul ins(%gather, %vector : tensor<4x64x512xbf16>, tensor<4x512x1xbf16>)
                             outs(%init : tensor<4x64x1xf32>) -> tensor<4x64x1xf32>
  return %out : tensor<4x64x1xf32>
}

// -----

// CHECK-LABEL: func.func @multiple_gather_uses(
// CHECK:       %[[GATHER:.*]] = linalg.generic
// CHECK:       linalg.batch_matmul ins(%[[GATHER]],
func.func @multiple_gather_uses(%weights: tensor<16x64x512xbf16>, %indices: tensor<4xindex>,
                                 %vector: tensor<4x512x1xbf16>)
    -> (tensor<4x64x1xf32>, tensor<4x64x512xbf16>) {
  %zero = arith.constant 0.0 : f32
  %gather_init = tensor.empty() : tensor<4x64x512xbf16>
  %gather = linalg.generic {
    indexing_maps = [affine_map<(b, n, k) -> (b)>, affine_map<(b, n, k) -> (b, n, k)>],
    iterator_types = ["parallel", "parallel", "parallel"]
  } ins(%indices : tensor<4xindex>) outs(%gather_init : tensor<4x64x512xbf16>) {
  ^bb0(%expert: index, %unused: bf16):
    %row = linalg.index 1 : index
    %column = linalg.index 2 : index
    %weight = tensor.extract %weights[%expert, %row, %column] : tensor<16x64x512xbf16>
    linalg.yield %weight : bf16
  } -> tensor<4x64x512xbf16>
  %empty = tensor.empty() : tensor<4x64x1xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x64x1xf32>) -> tensor<4x64x1xf32>
  %out = linalg.batch_matmul ins(%gather, %vector : tensor<4x64x512xbf16>, tensor<4x512x1xbf16>)
                             outs(%init : tensor<4x64x1xf32>) -> tensor<4x64x1xf32>
  return %out, %gather : tensor<4x64x1xf32>, tensor<4x64x512xbf16>
}

// -----

// CHECK-LABEL: func.func @multiple_columns(
// CHECK:       linalg.batch_matmul
func.func @multiple_columns(%weights: tensor<16x64x512xbf16>, %indices: tensor<4xindex>,
                            %vectors: tensor<4x512x2xbf16>) -> tensor<4x64x2xf32> {
  %zero = arith.constant 0.0 : f32
  %gather_init = tensor.empty() : tensor<4x64x512xbf16>
  %gather = linalg.generic {
    indexing_maps = [affine_map<(b, n, k) -> (b)>, affine_map<(b, n, k) -> (b, n, k)>],
    iterator_types = ["parallel", "parallel", "parallel"]
  } ins(%indices : tensor<4xindex>) outs(%gather_init : tensor<4x64x512xbf16>) {
  ^bb0(%expert: index, %unused: bf16):
    %row = linalg.index 1 : index
    %column = linalg.index 2 : index
    %weight = tensor.extract %weights[%expert, %row, %column] : tensor<16x64x512xbf16>
    linalg.yield %weight : bf16
  } -> tensor<4x64x512xbf16>
  %empty = tensor.empty() : tensor<4x64x2xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x64x2xf32>) -> tensor<4x64x2xf32>
  %out = linalg.batch_matmul ins(%gather, %vectors : tensor<4x64x512xbf16>, tensor<4x512x2xbf16>)
                             outs(%init : tensor<4x64x2xf32>) -> tensor<4x64x2xf32>
  return %out : tensor<4x64x2xf32>
}
