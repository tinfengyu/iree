// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===--- ElementwiseOpFusion.cpp --- Pass to fuse elementwise ops --------===//
//
// This pass applies the elementwise operation fusion transformation in Linalg
// with a IREE-custom cost function.
//
//===----------------------------------------------------------------------===//

#include "iree/compiler/Dialect/Flow/Transforms/RegionOpUtils.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/LinalgExt/Transforms/Transforms.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/IndexingUtils.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/Utils.h"
#include "iree/compiler/DispatchCreation/FusionUtils.h"
#include "iree/compiler/DispatchCreation/Passes.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "iree-dispatch-creation-elementwise-op-fusion"

namespace mlir::iree_compiler::DispatchCreation {

#define GEN_PASS_DEF_ELEMENTWISEOPFUSIONPASS
#include "iree/compiler/DispatchCreation/Passes.h.inc"

namespace {
struct ElementwiseOpFusionPass final
    : impl::ElementwiseOpFusionPassBase<ElementwiseOpFusionPass> {
  using Base::Base;
  void runOnOperation() override;
};
} // namespace

template <typename T>
static SmallVector<T> applyProjectedPermutation(const SmallVectorImpl<T> &input,
                                                ArrayRef<int64_t> projPerm) {
  SmallVector<T> result;
  result.reserve(projPerm.size());
  for (int64_t idx : projPerm) {
    result.push_back(input[idx]);
  }
  return result;
}

static bool wouldBroadcastAwayAttentionDimGroup(OpOperand *fusedOperand) {
  Operation *consumer = fusedOperand->getOwner();
  FailureOr<IREE::LinalgExt::AttentionOpDetail> maybeOpInfo =
      TypeSwitch<Operation *, FailureOr<IREE::LinalgExt::AttentionOpDetail>>(
          consumer)
          .Case<IREE::LinalgExt::AttentionOp,
                IREE::LinalgExt::OnlineAttentionOp>([](auto attentionOp) {
            return IREE::LinalgExt::AttentionOpDetail::get(
                attentionOp.getQueryMap(), attentionOp.getKeyMap(),
                attentionOp.getValueMap(), attentionOp.getOutputMap());
          })
          .Default({});
  if (failed(maybeOpInfo)) {
    return false;
  }
  IREE::LinalgExt::AttentionOpDetail opInfo = std::move(*maybeOpInfo);

  auto producer = dyn_cast_if_present<linalg::LinalgOp>(
      fusedOperand->get().getDefiningOp());
  if (!producer || !IREE::LinalgExt::isBroadcastingOp(producer)) {
    return false;
  }

  AffineMap producerInputMap =
      producer.getMatchingIndexingMap(producer.getDpsInputOperand(0));
  AffineMap producerResultMap =
      producer.getMatchingIndexingMap(producer.getDpsInitOperand(0));
  AffineMap consumerInputMap =
      cast<IREE::LinalgExt::LinalgFusionOpInterface>(consumer)
          .getMatchingIndexingMap(fusedOperand);
  AffineMap fusedInputMap =
      producerInputMap.compose(inversePermutation(producerResultMap))
          .compose(consumerInputMap);

  auto broadcastsAwayDimGroup = [&](ArrayRef<int64_t> dims) {
    auto usesAnyDim = [](AffineMap map, ArrayRef<int64_t> dims) {
      return llvm::any_of(map.getResults(), [&](AffineExpr expr) {
        auto dimExpr = dyn_cast<AffineDimExpr>(expr);
        return dimExpr && llvm::any_of(dims, [&](int64_t dim) {
                 return dimExpr.getPosition() == dim;
               });
      });
    };
    return !dims.empty() && usesAnyDim(consumerInputMap, dims) &&
           !usesAnyDim(fusedInputMap, dims);
  };

  SmallVector<ArrayRef<int64_t>> importantDimGroups = {
      opInfo.getBatchDims(), opInfo.getMDims(), opInfo.getK1Dims(),
      opInfo.getK2Dims(), opInfo.getNDims()};
  return llvm::any_of(importantDimGroups, broadcastsAwayDimGroup);
}

//===----------------------------------------------------------------------===//
// Gather fusion
//===----------------------------------------------------------------------===//

namespace {
// Fuse a gather of complete weight matrices into the consuming matvec. Keep
// contiguous positions along K parallel in the first reduction so GPU threads
// read consecutive elements of each selected weight row.
struct FuseGatherMatvec final : OpRewritePattern<linalg::BatchMatmulOp> {
  FuseGatherMatvec(MLIRContext *context, int64_t maxBindingSize)
      : OpRewritePattern(context), maxBindingSize(maxBindingSize) {}

  LogicalResult matchAndRewrite(linalg::BatchMatmulOp matmul,
                                PatternRewriter &rewriter) const override {
    // Sixteen adjacent bf16 weights cover one 32-byte memory sector. This
    // also keeps the merge reduction smaller than a CUDA subgroup.
    constexpr int64_t kPartialCount = 16;
    auto isStaticPlainTensor = [](Type type) {
      auto shaped = dyn_cast<RankedTensorType>(type);
      return shaped && shaped.hasStaticShape() && !shaped.getEncoding();
    };
    if (!matmul.hasPureTensorSemantics() ||
        !llvm::all_of(matmul->getOperandTypes(), isStaticPlainTensor) ||
        matmul.getIndexingMapsArray() !=
            linalg::BatchMatmulOp::getDefaultIndexingMaps(getContext()) ||
        !matmul->getDiscardableAttrs().empty()) {
      return failure();
    }
    Value gatheredWeights = matmul.getDpsInputs()[0];
    Value vector = matmul.getDpsInputs()[1];
    Value init = matmul.getDpsInits()[0];
    auto gatheredType = cast<RankedTensorType>(gatheredWeights.getType());
    auto vectorType = cast<RankedTensorType>(vector.getType());
    auto resultType = cast<RankedTensorType>(init.getType());
    auto fill = init.getDefiningOp<linalg::FillOp>();
    if (vectorType.getDimSize(2) != 1 || !resultType.getElementType().isF32() ||
        !gatheredType.getElementType().isBF16() ||
        !vectorType.getElementType().isBF16() || !fill ||
        !matchPattern(fill.getInputs()[0], m_PosZeroFloat())) {
      return failure();
    }

    int64_t batch = gatheredType.getDimSize(0);
    int64_t rows = gatheredType.getDimSize(1);
    int64_t width = gatheredType.getDimSize(2);
    // Partial sums use f32, so require at least a 4x reduction in temporary
    // bytes compared with materializing the gathered bf16 weights.
    if (batch == 0 || rows == 0 || width < 8 * kPartialCount ||
        width % kPartialCount != 0) {
      return failure();
    }
    auto gather = gatheredWeights.getDefiningOp<linalg::GenericOp>();
    if (!gather || !gatheredWeights.hasOneUse() ||
        !IREE::Flow::isNonNullAndOutsideDispatch({gather, matmul}) ||
        gather->getBlock() != matmul->getBlock() ||
        !gather.hasPureTensorSemantics() || gather.getNumDpsInputs() != 1 ||
        gather.getNumDpsInits() != 1 || gather.getNumParallelLoops() != 3 ||
        gather.getNumLoops() != 3) {
      return failure();
    }
    SmallVector<AffineMap> gatherMaps = gather.getIndexingMapsArray();
    AffineExpr b = rewriter.getAffineDimExpr(0);
    AffineExpr n = rewriter.getAffineDimExpr(1);
    AffineExpr lane = rewriter.getAffineDimExpr(2);
    AffineExpr chunk = rewriter.getAffineDimExpr(3);
    AffineExpr zero = rewriter.getAffineConstantExpr(0);
    if (gatherMaps[0] != AffineMap::get(3, 0, b) ||
        !gatherMaps[1].isIdentity()) {
      return failure();
    }

    Block *body = gather.getBody();
    auto yield = cast<linalg::YieldOp>(body->getTerminator());
    auto extract = yield.getValues()[0].getDefiningOp<tensor::ExtractOp>();
    if (!extract || extract->getBlock() != body ||
        extract.getIndices().size() != 3 ||
        extract.getTensor().getParentRegion() == &gather.getRegion()) {
      return failure();
    }
    auto row = extract.getIndices()[1].getDefiningOp<linalg::IndexOp>();
    auto column = extract.getIndices()[2].getDefiningOp<linalg::IndexOp>();
    if (!row || row->getBlock() != body || row.getDim() != 1 ||
        !row->hasOneUse() || !column || column->getBlock() != body ||
        column.getDim() != 2 || !column->hasOneUse() ||
        !body->getArgument(1).use_empty()) {
      return failure();
    }
    for (Operation &op : body->without_terminator()) {
      if (&op == extract || &op == row || &op == column) {
        continue;
      }
      // The leading index may be normalized by scalar arithmetic, as in
      // Torch's handling of negative indices. It must not depend on a row or
      // column, or read another tensor.
      if (!isa<arith::ConstantOp, arith::IndexCastOp, arith::IndexCastUIOp,
               arith::CmpIOp, arith::AddIOp, arith::SelectOp>(op)) {
        return failure();
      }
    }
    Value indices = gather.getDpsInputs()[0];
    if (!isStaticPlainTensor(indices.getType()) ||
        !isStaticPlainTensor(extract.getTensor().getType())) {
      return failure();
    }
    auto indexType = cast<RankedTensorType>(indices.getType());
    if (!indexType.getElementType().isIntOrIndex()) {
      return failure();
    }
    auto weightType = cast<RankedTensorType>(extract.getTensor().getType());
    if (weightType.getDimSize(1) != rows || weightType.getDimSize(2) != width) {
      return failure();
    }
    IREE::Flow::CloneableIntoDispatchOptions cloneOptions;
    cloneOptions.maxDispatchBindingSize = maxBindingSize;
    if (IREE::Flow::wouldFusionExceedMaxDispatchBindingSize(
            matmul.getOperation(), gather, cloneOptions)) {
      return failure();
    }

    Location loc = matmul.getLoc();
    Type bf16 = rewriter.getBF16Type();
    Type f32 = rewriter.getF32Type();
    int64_t chunks = width / kPartialCount;
    Value flatVector = tensor::CollapseShapeOp::create(
        rewriter, loc, vector, SmallVector<ReassociationIndices>{{0}, {1, 2}});
    auto expandedType =
        RankedTensorType::get({batch, chunks, kPartialCount}, bf16);
    Value expandedVector = tensor::ExpandShapeOp::create(
        rewriter, loc, expandedType, flatVector,
        SmallVector<ReassociationIndices>{{0}, {1, 2}});
    Value partialEmpty = tensor::EmptyOp::create(
        rewriter, loc, {batch, rows, kPartialCount}, f32);
    Value partialInit =
        linalg::FillOp::create(rewriter, loc, fill.getInputs()[0], partialEmpty)
            .getResult(0);
    using Iterator = utils::IteratorType;
    auto partials = linalg::GenericOp::create(
        rewriter, loc, TypeRange{partialInit.getType()},
        ValueRange{expandedVector, indices}, ValueRange{partialInit},
        ArrayRef<AffineMap>{
            AffineMap::get(4, 0, {b, chunk, lane}, getContext()),
            AffineMap::get(4, 0, b),
            AffineMap::get(4, 0, {b, n, lane}, getContext())},
        ArrayRef<Iterator>{Iterator::parallel, Iterator::parallel,
                           Iterator::parallel, Iterator::reduction},
        [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
          IRMapping mapping;
          mapping.map(body->getArgument(0), args[1]);
          Value rowIndex = linalg::IndexOp::create(builder, bodyLoc, 1);
          Value laneIndex = linalg::IndexOp::create(builder, bodyLoc, 2);
          Value chunkIndex = linalg::IndexOp::create(builder, bodyLoc, 3);
          AffineMap columnMap = AffineMap::get(2, 0, b * kPartialCount + n);
          Value columnIndex = affine::AffineApplyOp::create(
              builder, bodyLoc, columnMap, ValueRange{chunkIndex, laneIndex});
          mapping.map(row.getResult(), rowIndex);
          mapping.map(column.getResult(), columnIndex);
          for (Operation &op : body->without_terminator()) {
            if (&op != row && &op != column) {
              builder.clone(op, mapping);
            }
          }
          Value weight = arith::ExtFOp::create(
              builder, bodyLoc, f32, mapping.lookup(extract.getResult()),
              arith::FastMathFlagsAttr());
          Value input = arith::ExtFOp::create(builder, bodyLoc, f32, args[0],
                                              arith::FastMathFlagsAttr());
          Value product =
              arith::MulFOp::create(builder, bodyLoc, weight, input);
          Value sum = arith::AddFOp::create(builder, bodyLoc, args[2], product);
          linalg::YieldOp::create(builder, bodyLoc, sum);
        });
    rewriter.replaceOpWithNewOp<linalg::GenericOp>(
        matmul, TypeRange{resultType}, partials.getResults(), ValueRange{init},
        ArrayRef<AffineMap>{rewriter.getMultiDimIdentityMap(3),
                            AffineMap::get(3, 0, {b, n, zero}, getContext())},
        ArrayRef<Iterator>{Iterator::parallel, Iterator::parallel,
                           Iterator::reduction},
        [](OpBuilder &builder, Location bodyLoc, ValueRange args) {
          Value sum = arith::AddFOp::create(builder, bodyLoc, args[1], args[0]);
          linalg::YieldOp::create(builder, bodyLoc, sum);
        });
    return success();
  }

private:
  int64_t maxBindingSize;
};

// A gather implemented as a generic can capture its source in tensor.extract,
// so ordinary elementwise fusion cannot see the producer-consumer edge.
struct GatherFusionPattern final : OpRewritePattern<tensor::ExtractOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(tensor::ExtractOp extractOp,
                                PatternRewriter &rewriter) const override {
    // Check if extractOp is inside a generic op.
    auto consumerOp =
        dyn_cast_if_present<linalg::GenericOp>(extractOp->getParentOp());
    if (!consumerOp) {
      return rewriter.notifyMatchFailure(
          extractOp, "expected extract op to be inside a generic op");
    }

    auto producerOp = extractOp.getTensor().getDefiningOp<linalg::GenericOp>();
    if (!producerOp) {
      return rewriter.notifyMatchFailure(
          consumerOp, "expected extract operand to be a generic op");
    }

    // Check if the producerOp is fusible.
    // Allow bit extend ops or transpose ops.
    bool isBitExtend = IREE::LinalgExt::isBitExtendOp(producerOp);
    bool isTranspose = IREE::LinalgExt::isaTransposeOpInterface(producerOp);
    if (producerOp.getNumResults() != 1 || !isElementwise(producerOp) ||
        (!isBitExtend && !isTranspose)) {
      return rewriter.notifyMatchFailure(producerOp,
                                         "producer op is not fusible");
    }

    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPoint(extractOp);

    auto result = cast<OpResult>(extractOp.getTensor());
    auto resultMap = producerOp.getIndexingMapMatchingResult(result);
    SmallVector<Value> extractOps;
    for (OpOperand &operand : producerOp->getOpOperands()) {
      // A scalar operand is invariant over the iteration space, so there is no
      // index to permute and nothing to extract: the body sees the value
      // itself. Bit width classification ignores non-tensor inputs, so a
      // producer that qualifies here can still have them.
      if (!isa<RankedTensorType>(operand.get().getType())) {
        extractOps.push_back(operand.get());
        continue;
      }
      auto inputMap = producerOp.getMatchingIndexingMap(&operand);
      auto composedMap = inputMap.compose(inversePermutation(resultMap));
      auto perm = llvm::map_to_vector<4>(
          composedMap.getResults(), [](AffineExpr expr) -> int64_t {
            return cast<AffineDimExpr>(expr).getPosition();
          });
      SmallVector<Value, 4> indices = extractOp.getIndices();
      indices = applyProjectedPermutation(indices, perm);
      auto newExtract = tensor::ExtractOp::create(rewriter, extractOp.getLoc(),
                                                  operand.get(), indices);
      extractOps.push_back(newExtract);
    }
    rewriter.cloneRegionBefore(producerOp.getRegion(), consumerOp.getRegion(),
                               consumerOp.getRegion().begin());
    Block &clonedBlock = consumerOp.getRegion().front();

    // Replace `linalg.index` ops with the value of the index from `indices`.
    SmallVector<Value, 4> indices = extractOp.getIndices();
    indices = applyPermutationMap(resultMap, ArrayRef(indices));
    SmallVector<linalg::IndexOp> indexOps(
        clonedBlock.getOps<linalg::IndexOp>());
    for (linalg::IndexOp indexOp : indexOps) {
      rewriter.replaceOp(indexOp, indices[indexOp.getDim()]);
    }
    auto producerTermOp = clonedBlock.getTerminator();

    rewriter.inlineBlockBefore(&clonedBlock, extractOp->getNextNode(),
                               extractOps);

    // Replace the the all references to the original extract result with the
    // result from the inlined producerOp.
    extractOp.getResult().replaceAllUsesWith(producerTermOp->getOperand(0));
    rewriter.eraseOp(producerTermOp);
    rewriter.eraseOp(extractOp);

    return success();
  }
};
} // namespace

void ElementwiseOpFusionPass::runOnOperation() {
  MLIRContext *context = &getContext();

  // Only fuse operations where all uses of the producer are generic
  // operations. If an operation is used in a named op, it will be computed
  // anyway, so the consumers can just use that value.
  linalg::ControlFusionFn fuseElementwiseOpsControlFn =
      [&](OpOperand *fusedOperand) {
        Operation *producer = fusedOperand->get().getDefiningOp();
        Operation *consumer = fusedOperand->getOwner();
        if (!producer || !consumer) {
          return false;
        }

        // If `intraDispatch` is false, make sure that the producer and consumer
        // are outside dispatch.
        if (!intraDispatch &&
            !IREE::Flow::isNonNullAndOutsideDispatch({producer, consumer})) {
          return false;
        }

        // Limit the number of operands to avoid exceeding backend binding
        // limits.
        DenseSet<Value> operands;
        operands.insert(producer->operand_begin(), producer->operand_end());
        operands.insert(consumer->operand_begin(),
                        std::next(consumer->operand_begin(),
                                  fusedOperand->getOperandNumber()));
        operands.insert(std::next(consumer->operand_begin(),
                                  fusedOperand->getOperandNumber() + 1),
                        consumer->operand_end());
        if (operands.size() >= kIreeMaxOperandCount) {
          return false;
        }
        // Likewise for the bytes a dispatch binds. Fusion within a dispatch
        // does not change what the dispatch binds.
        if (!intraDispatch) {
          IREE::Flow::CloneableIntoDispatchOptions cloneOptions;
          cloneOptions.maxDispatchBindingSize = maxDispatchBindingSize;
          if (IREE::Flow::wouldFusionExceedMaxDispatchBindingSize(
                  consumer, producer, cloneOptions)) {
            return false;
          }
        }

        ElementwiseOpsFusabilityOptions options;
        options.fuseMultiReduction = fuseMultiReduction;
        options.fuseTruncateOps = fuseTruncateOps;
        options.fuseBroadcastConsumers = fuseBroadcastOps;
        return areFusableAsElementwiseOps(context, fusedOperand, options);
      };

  RewritePatternSet linalgFusionPatterns(context);
  linalgFusionPatterns.insert<GatherFusionPattern>(context);
  if (fuseGatherMatvec && !intraDispatch) {
    linalgFusionPatterns.insert<FuseGatherMatvec>(context,
                                                  maxDispatchBindingSize);
  }
  linalg::populateElementwiseOpsFusionPatterns(linalgFusionPatterns,
                                               fuseElementwiseOpsControlFn);

  GreedyRewriteConfig rewriteConfig;
  rewriteConfig.setMaxIterations(GreedyRewriteConfig::kNoLimit);
  if (failed(applyPatternsGreedily(
          getOperation(), std::move(linalgFusionPatterns), rewriteConfig))) {
    getOperation()->emitOpError(
        "Failed to fuse elementwise ops with upstream patterns.");
    return signalPassFailure();
  }

  // Try fuse with linalgExt patterns.
  linalg::ControlFusionFn foldTransposeControlFn = [](OpOperand *fusedOperand) {
    Operation *producer = fusedOperand->get().getDefiningOp();
    Operation *consumer = fusedOperand->getOwner();

    if (!IREE::Flow::isNonNullAndOutsideDispatch({producer, consumer})) {
      return false;
    }
    if (wouldBroadcastAwayAttentionDimGroup(fusedOperand)) {
      return false;
    }
    return true;
  };
  RewritePatternSet linalgExtFusionPatterns(context);
  IREE::LinalgExt::populateFuseLinalgExtOpsWithTransposes(
      linalgExtFusionPatterns, foldTransposeControlFn);
  if (failed(applyPatternsGreedily(
          getOperation(), std::move(linalgExtFusionPatterns), rewriteConfig))) {
    getOperation()->emitOpError(
        "Failed to fuse elementwise ops with linalgExt patterns.");
    return signalPassFailure();
  }
}

} // namespace mlir::iree_compiler::DispatchCreation
