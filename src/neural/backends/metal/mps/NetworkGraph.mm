/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2021 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

#import <cmath>
#import <string>
#import <vector>
#import "neural/network_legacy.h"
#import "neural/tables/attention_policy_map.h"
#import "neural/tables/policy_map.h"
#import "utils/exception.h"
#import "utils/fp16_utils.h"
#import "NetworkGraph.h"

static MPSGraphConvolution2DOpDescriptor * __nonnull convolution2DDescriptor = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                                                                                                strideInY:1
                                                                                                                          dilationRateInX:1
                                                                                                                          dilationRateInY:1
                                                                                                                                   groups:1
                                                                                                                             paddingStyle:MPSGraphPaddingStyleTF_SAME
                                                                                                                               dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                                                                                            weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];

static MPSGraphPooling2DOpDescriptor * __nonnull averagePoolingDescriptor = [MPSGraphPooling2DOpDescriptor descriptorWithKernelWidth:8
                                                                                                                        kernelHeight:8
                                                                                                                           strideInX:8
                                                                                                                           strideInY:8
                                                                                                                        paddingStyle:MPSGraphPaddingStyleTF_VALID
                                                                                                                          dataLayout:MPSGraphTensorNamedDataLayoutNCHW];

static const NSUInteger kNumPolicyOutputs = 1858;

@implementation MPSGraphTensor(Lc0Extensions)

-(NSUInteger) size {
    NSUInteger size = 1;
    for (NSNumber * dim in self.shape) {
        size *= [dim intValue];
    }
    return size;
}

-(NSUInteger) sizeOfDimensions:(NSArray<NSNumber *> *)dimensions {
    NSUInteger size = 1;
    for (NSNumber * dim in dimensions) {
        if ((NSUInteger)[dim intValue] < [self.shape count])
            size *= [self.shape[(NSUInteger)[dim intValue]] intValue];
    }
    return size;
}

-(NSUInteger) sizeOfDimensionsFrom:(NSNumber *)dimension {
    NSUInteger size = 1;
    for (NSUInteger dim = [dimension intValue]; dim < [self.shape count]; dim++) {
        size *= [self.shape[dim] intValue];
    }
    return size;
}

@end

@implementation Lc0NetworkGraph

-(nonnull instancetype) initWithDevice:(id<MTLDevice> __nonnull)device
{
    self = [super init];
    _device = [MPSGraphDevice deviceWithMTLDevice:device];
    _queue = [device newCommandQueue];
    _resultTensors = @[];
    [self setMaxBatchSize:1024];
    _executables = [NSMutableDictionary dictionary];

    return self;
}

-(void) setMaxBatchSize:(NSUInteger)maxBatchSize
{
    // Batch sizes are padded to a bucket, because MPSGraph compiles a new
    // executable (seconds for large nets) for every input shape it has not
    // seen, which otherwise stalls the search whenever the batch size varies.
    _batchBuckets.clear();
    for (NSUInteger size : {1, 2, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128}) {
        if (size < maxBatchSize) _batchBuckets.push_back(size);
    }
    for (NSUInteger size = 160; size < maxBatchSize; size += 32) {
        _batchBuckets.push_back(size);
    }
    _batchBuckets.push_back(maxBatchSize);
}

-(NSUInteger) paddedBatchSize:(NSUInteger)batchSize
{
    for (NSUInteger size : _batchBuckets) {
        if (size >= batchSize) return size;
    }
    return batchSize;
}

-(nonnull MPSGraphExecutable *) executableForBatchSize:(NSUInteger)batchSize
{
    @synchronized (self) {
        MPSGraphExecutable * executable = _executables[@(batchSize)];
        if (executable != nil) return executable;

        MPSShape * shape = @[@(batchSize), _inputTensor.shape[1], _inputTensor.shape[2]];
        MPSGraphCompilationDescriptor * compilationDescriptor = [[MPSGraphCompilationDescriptor alloc] init];
        // Keep the whole graph on the GPU. The default level also tries the
        // ANE, which fails for transformer graphs ("Failed to import MPS
        // module") after spending compile time on it.
        compilationDescriptor.optimizationLevel = MPSGraphOptimizationLevel0;
        executable = [self compileWithDevice:_device
                                       feeds:@{
                                           _inputTensor : [[MPSGraphShapedType alloc] initWithShape:shape dataType:_inputTensor.dataType],
                                           _maskTensor : [[MPSGraphShapedType alloc] initWithShape:shape dataType:MPSDataTypeUInt64],
                                       }
                               targetTensors:_resultTensors
                            targetOperations:nil
                       compilationDescriptor:compilationDescriptor];
        _executables[@(batchSize)] = executable;
        return executable;
    }
}

-(nonnull NSArray<MPSGraphTensor *> *) runInferenceWithBatchSize:(NSUInteger)batchSize
                                                          inputs:(float * __nonnull)inputs
                                                           masks:(uint64_t * __nonnull)masks
                                                         outputs:(float * __nonnull * __nonnull)outputBuffers
{
    // Rows past batchSize hold stale data; their outputs are discarded.
    const NSUInteger paddedSize = [self paddedBatchSize:batchSize];
    const NSUInteger planes = [_inputTensor sizeOfDimensionsFrom:@1];

    MPSShape * shape = @[@(paddedSize), _inputTensor.shape[1], _inputTensor.shape[2]];

    NSData * inputData = [NSData dataWithBytesNoCopy:inputs
                                              length:paddedSize * planes * sizeof(float)
                                        freeWhenDone:NO];
    MPSGraphTensorData * inputTensorData = [[MPSGraphTensorData alloc] initWithDevice:_device
                                                                                 data:inputData
                                                                                shape:shape
                                                                             dataType:_inputTensor.dataType];

    NSData * maskData = [NSData dataWithBytesNoCopy:masks
                                             length:paddedSize * planes * sizeof(uint64_t)
                                       freeWhenDone:NO];
    MPSGraphTensorData * inputMaskData = [[MPSGraphTensorData alloc] initWithDevice:_device
                                                                               data:maskData
                                                                              shape:shape
                                                                           dataType:MPSDataTypeUInt64];

    MPSGraphExecutable * executable = [self executableForBatchSize:paddedSize];

    // Feeds must be passed in the executable's own placeholder order.
    NSMutableArray<MPSGraphTensorData *> * feeds = [NSMutableArray arrayWithCapacity:2];
    for (MPSGraphTensor * feed in executable.feedTensors) {
        [feeds addObject:(feed == _inputTensor ? inputTensorData : inputMaskData)];
    }

    NSArray<MPSGraphTensorData *> * results = [executable runWithMTLCommandQueue:_queue
                                                                     inputsArray:feeds
                                                                    resultsArray:nil
                                                             executionDescriptor:nil];

    for (NSUInteger rsIdx = 0; rsIdx < [_resultTensors count]; rsIdx++) {
        [[results[rsIdx] mpsndarray] readBytes:outputBuffers[rsIdx] strideBytes:nil];
    }

    return _resultTensors;
}

-(void) setResultTensors:(NSArray<MPSGraphTensor *> * __nonnull)results
{
    // Set the results we're interested in.
    _resultTensors = results;

}

-(nonnull MPSGraphTensor *) inputPlaceholderWithInputChannels:(NSUInteger)channels
                                                        label:(NSString * __nullable)label
{
    _inputTensor = [self placeholderWithShape:@[@(-1), @(channels), @1]
                                     dataType:MPSDataTypeFloat32
                                         name:label];
    return _inputTensor;
}

-(nonnull MPSGraphTensor *) maskPlaceholderWithInputChannels:(NSUInteger)channels
                                                       label:(NSString * __nullable)label
{
    _maskTensor = [self placeholderWithShape:@[@(-1), @(channels), @1]
                                    dataType:MPSDataTypeUInt64
                                        name:label];
    return _maskTensor;
}

-(nonnull MPSGraphTensor *) expandInputTensorWithMask:(MPSGraphTensor * __nonnull)maskTensor
                                                input:(MPSGraphTensor * __nonnull)valueTensor
                                                label:(NSString * __nonnull)label
{
    // 64 values to form the bitboard indices.
    uint64_t bitIndices[64];
    for (int i = 0; i < 64; i++) {
        bitIndices[i] = 1ULL << i;
    }
    NSData * bitIndicesData = [NSData dataWithBytesNoCopy:bitIndices
                                                   length:64 * sizeof(uint64_t)
                                             freeWhenDone:NO];

    MPSGraphTensor * bitIndicesTensor = [self constantWithData:bitIndicesData
                                                         shape:@[@1, @1, @64]
                                                      dataType:MPSDataTypeUInt64];

    // Broadcast mask and bit index tensors to [N,C,64]
    maskTensor = [self broadcastByStackingTensor:maskTensor
                                            axis:3
                                           times:64
                                            name:[NSString stringWithFormat:@"%@/mask/broadcast", label]];

    MPSGraphTensor * expandedMaskTensor;
    if (@available(macOS 13.0, *)) {
        // Expand the bitmap using the masks and values.
        expandedMaskTensor = [self bitwiseANDWithPrimaryTensor:maskTensor
                                               secondaryTensor:bitIndicesTensor
                                                          name:[NSString stringWithFormat:@"%@/mask/bitwise_and", label]];

        MPSGraphTensor * zeroTensor = [self constantWithScalar:0.0
                                                         shape:@[@1]
                                                      dataType:MPSDataTypeUInt64];

        expandedMaskTensor = [self notEqualWithPrimaryTensor:expandedMaskTensor
                                             secondaryTensor:zeroTensor
                                                        name:[NSString stringWithFormat:@"%@/zero_equals", label]];
    } else {
        // Alternative method: bitwise ops not available in earlier macos versions, so using integer division and modulo.
        // Divide by the bit index, which is also a power of 2, to shift the desired bit to position 0.
        expandedMaskTensor = [self divisionWithPrimaryTensor:maskTensor
                                             secondaryTensor:bitIndicesTensor
                                                        name:[NSString stringWithFormat:@"%@/mask/divide", label]];

        // Take modulo 2 to extract the least significant bit
        MPSGraphTensor * twoTensor = [self constantWithScalar:2.0
                                                        shape:@[@1]
                                                     dataType:MPSDataTypeUInt64];

        expandedMaskTensor = [self moduloWithPrimaryTensor:expandedMaskTensor
                                           secondaryTensor:twoTensor
                                                      name:[NSString stringWithFormat:@"%@/mask/modulo", label]];
    }

    // Broadcast input tensor values to match the expanded dimensions.
    valueTensor = [self broadcastByStackingTensor:valueTensor
                                             axis:3
                                            times:64
                                             name:[NSString stringWithFormat:@"%@/input/broadcast", label]];

    expandedMaskTensor = [self castTensor:expandedMaskTensor
                                   toType:MPSDataTypeFloat32
                                     name:[NSString stringWithFormat:@"%@/input/cast", label]];

    // Final multiplication: value * mask
    expandedMaskTensor = [self multiplicationWithPrimaryTensor:expandedMaskTensor
                                               secondaryTensor:valueTensor
                                                          name:[NSString stringWithFormat:@"%@/input/multiply", label]];

    // Reshape to final output format [batch_size, kInputPlanes, 8, 8]
    return [self reshapeTensor:expandedMaskTensor
                     withShape:@[@(-1), valueTensor.shape[1], @8, @8]
                          name:[NSString stringWithFormat:@"%@/input/reshape", label]];
}

- (nonnull MPSGraphTensor *) broadcastByStackingTensor:(MPSGraphTensor * __nonnull)input
                                                  axis:(NSInteger)axis
                                                 times:(NSUInteger)times
                                                  name:(NSString * __nonnull)name
{
    NSMutableArray<MPSGraphTensor *> * stackedTensors = [NSMutableArray array];
    for (NSUInteger i = 0; i < times; i++) {
        [stackedTensors addObject:input];
    }
    return [self stackTensors:stackedTensors axis:axis name:name];
}

-(nonnull MPSGraphTensor *) constantWithFloats:(const float * __nonnull)values
                                         shape:(MPSShape * __nonnull)shape
                                      dataType:(MPSDataType)dataType
{
    // Weights are copied into constants (not variables), so MPSGraph can fold
    // and fuse them. Because of the copy, the caller's weight buffers only need
    // to live until the graph is built.
    NSUInteger count = 1;
    for (NSNumber * dim in shape) {
        count *= [dim unsignedIntegerValue];
    }
    NSData * data;
    if (dataType == MPSDataTypeFloat16) {
        NSMutableData * halfData = [NSMutableData dataWithLength:count * sizeof(uint16_t)];
        uint16_t * halves = (uint16_t *)halfData.mutableBytes;
        for (NSUInteger i = 0; i < count; i++) {
            halves[i] = lczero::FP32toFP16(values[i]);
            // A finite weight that rounds to infinity is beyond FP16's range.
            if ((halves[i] & 0x7fff) == 0x7c00 && std::isfinite(values[i])) {
                throw lczero::Exception("Weight " + std::to_string(values[i]) +
                                        " is out of FP16 range; use the Metal "
                                        "backend option precision=fp32.");
            }
        }
        data = halfData;
    }
    else {
        data = [NSData dataWithBytes:values length:count * sizeof(float)];
    }
    return [self constantWithData:data shape:shape dataType:dataType];
}

-(nonnull MPSGraphTensor *) castTensor:(MPSGraphTensor * __nonnull)tensor
                                toType:(MPSDataType)dataType
                                 label:(NSString * __nonnull)label
{
    if (tensor.dataType == dataType) return tensor;
    return [self castTensor:tensor toType:dataType name:label];
}

-(nonnull MPSGraphTensor *) addConvolutionBlockWithParent:(MPSGraphTensor * __nonnull)parent
                                           outputChannels:(NSUInteger)outputChannels
                                               kernelSize:(NSUInteger)kernelSize
                                                  weights:(float * __nonnull)weights
                                                   biases:(float * __nonnull)biases
                                               activation:(NSString * __nullable)activation
                                                    label:(NSString * __nonnull)label
{
    NSUInteger inputChannels = [parent.shape[1] intValue];

    MPSGraphTensor * weightsTensor = [self constantWithFloats:weights
                                                        shape:@[@(outputChannels), @(inputChannels), @(kernelSize), @(kernelSize)]
                                                     dataType:parent.dataType];

    MPSGraphTensor * biasTensor = [self constantWithFloats:biases
                                                     shape:@[@(outputChannels), @1, @1]
                                                  dataType:parent.dataType];

    MPSGraphTensor * convTensor = [self convolution2DWithSourceTensor:parent
                                                        weightsTensor:weightsTensor
                                                           descriptor:convolution2DDescriptor
                                                                 name:[NSString stringWithFormat:@"%@/conv", label]];

    MPSGraphTensor * convBiasTensor = [self additionWithPrimaryTensor:convTensor
                                                      secondaryTensor:biasTensor
                                                                 name:[NSString stringWithFormat:@"%@/bias_add", label]];

    return [self applyActivationWithTensor:convBiasTensor activation:activation label:label];
}

-(nonnull MPSGraphTensor *) addResidualBlockWithParent:(MPSGraphTensor * __nonnull)parent
                                        outputChannels:(NSUInteger)outputChannels
                                            kernelSize:(NSUInteger)kernelSize
                                              weights1:(float * __nonnull)weights1
                                               biases1:(float * __nonnull)biases1
                                              weights2:(float * __nonnull)weights2
                                               biases2:(float * __nonnull)biases2
                                                 label:(NSString * __nonnull)label
                                                 hasSe:(BOOL)hasSe
                                            seWeights1:(float * __nullable)seWeights1
                                             seBiases1:(float * __nullable)seBiases1
                                            seWeights2:(float * __nullable)seWeights2
                                             seBiases2:(float * __nullable)seBiases2
                                           seFcOutputs:(NSUInteger)seFcOutputs
                                            activation:(NSString * __nullable)activation
{
    MPSGraphTensor * conv1Tensor = [self addConvolutionBlockWithParent:parent
                                                        outputChannels:outputChannels
                                                            kernelSize:kernelSize
                                                               weights:weights1
                                                                biases:biases1
                                                            activation:activation
                                                                 label:[NSString stringWithFormat:@"%@/conv1", label]];

    MPSGraphTensor * conv2Tensor = [self addConvolutionBlockWithParent:conv1Tensor
                                                        outputChannels:outputChannels
                                                            kernelSize:kernelSize
                                                               weights:weights2
                                                                biases:biases2
                                                            activation:nil
                                                                 label:[NSString stringWithFormat:@"%@/conv2", label]];

    if (hasSe) {
        // SE Unit.
        return [self addSEUnitWithParent:conv2Tensor
                                skipNode:parent
                          outputChannels:outputChannels
                             seFcOutputs:seFcOutputs
                                weights1:seWeights1
                                 biases1:seBiases1
                                weights2:seWeights2
                                 biases2:seBiases2
                              activation:activation
                                   label:[NSString stringWithFormat:@"%@/se", label]];
    }
    else {
        MPSGraphTensor * residualTensor = [self additionWithPrimaryTensor:parent
                                                          secondaryTensor:conv2Tensor
                                                                     name:[NSString stringWithFormat:@"%@/add", label]];

        return [self applyActivationWithTensor:residualTensor
                                    activation:activation
                                         label:label];
    }
}

-(nonnull MPSGraphTensor *) addFullyConnectedLayerWithParent:(MPSGraphTensor * __nonnull)parent
                                              outputChannels:(NSUInteger)outputChannels
                                                     weights:(float * __nonnull)weights
                                                      biases:(float * __nullable)biases
                                                  activation:(NSString * __nullable)activation
                                                       label:(NSString * __nonnull)label
{
    NSUInteger inputChannels = [[parent.shape lastObject] intValue];

    // Leela weights are [out, in]; transpose on the CPU to [in, out] for matmul.
    std::vector<float> transposed(outputChannels * inputChannels);
    for (NSUInteger o = 0; o < outputChannels; o++) {
        for (NSUInteger i = 0; i < inputChannels; i++) {
            transposed[i * outputChannels + o] = weights[o * inputChannels + i];
        }
    }
    MPSGraphTensor * weightTensor = [self constantWithFloats:transposed.data()
                                                       shape:@[@(inputChannels), @(outputChannels)]
                                                    dataType:parent.dataType];

    parent = [self matrixMultiplicationWithPrimaryTensor:parent
                                         secondaryTensor:weightTensor
                                                    name:[NSString stringWithFormat:@"%@/matmul", label]];

    if (biases != nil) {
        MPSGraphTensor * biasTensor = [self constantWithFloats:biases
                                                         shape:@[@(outputChannels)]
                                                      dataType:parent.dataType];

        parent = [self additionWithPrimaryTensor:parent
                                 secondaryTensor:biasTensor
                                            name:[NSString stringWithFormat:@"%@/bias_add", label]];
    }
    return [self applyActivationWithTensor:parent activation:activation label:label];
}

-(nonnull MPSGraphTensor *) addSEUnitWithParent:(MPSGraphTensor * __nonnull)parent
                                       skipNode:(MPSGraphTensor * __nonnull)skipTensor
                                 outputChannels:(NSUInteger)outputChannels
                                    seFcOutputs:(NSUInteger)seFcOutputs
                                       weights1:(float * __nonnull)weights1
                                        biases1:(float * __nonnull)biases1
                                       weights2:(float * __nonnull)weights2
                                        biases2:(float * __nonnull)biases2
                                     activation:(NSString * __nullable) activation
                                          label:(NSString * __nonnull)label
{

    // 1. Global Average Pooling 2D. The SE unit runs in FP32.
    MPSGraphTensor * seunit = [self castTensor:parent
                                        toType:MPSDataTypeFloat32
                                         label:[NSString stringWithFormat:@"%@/cast_in", label]];
    seunit = [self avgPooling2DWithSourceTensor:seunit
                                                      descriptor:averagePoolingDescriptor
                                                            name:[NSString stringWithFormat:@"%@/pool", label]];

    // 2. FC Layer 1.
    seunit = [self flatten2DTensor:seunit
                              axis:1
                              name:[NSString stringWithFormat:@"%@/flatten", label]];

    seunit = [self addFullyConnectedLayerWithParent:seunit
                                     outputChannels:seFcOutputs
                                            weights:weights1
                                             biases:biases1
                                         activation:activation
                                              label:[NSString stringWithFormat:@"%@/fc1", label]];

    // 3. FC Layer 2.
    NSUInteger inputChannels = [parent.shape[1] intValue];
    seunit = [self addFullyConnectedLayerWithParent:seunit
                                     outputChannels:2 * inputChannels
                                            weights:weights2
                                             biases:biases2
                                         activation:nil
                                              label:[NSString stringWithFormat:@"%@/fc2", label]];

    // 4. Slice 1, gamma and multiply.
    MPSGraphTensor * gamma = [self sliceTensor:seunit
                                     dimension:1
                                         start:0
                                        length:inputChannels
                                          name:[NSString stringWithFormat:@"%@/slice1", label]];

    gamma = [self sigmoidWithTensor:gamma
                               name:[NSString stringWithFormat:@"%@/sigmoid", label]];

    gamma = [self castTensor:gamma toType:parent.dataType label:[NSString stringWithFormat:@"%@/cast_gamma", label]];

    gamma = [self reshapeTensor:gamma
                      withShape:@[@(-1), gamma.shape[1], @1, @1]
                           name:[NSString stringWithFormat:@"%@/reshape1", label]];

    gamma = [self multiplicationWithPrimaryTensor:parent
                                  secondaryTensor:gamma
                                             name:[NSString stringWithFormat:@"%@/multiply", label]];

    // 5. Slice 2 and add.
    seunit = [self sliceTensor:seunit
                     dimension:1
                         start:inputChannels
                        length:inputChannels
                          name:[NSString stringWithFormat:@"%@/slice2", label]];

    seunit = [self reshapeTensor:seunit
                       withShape:@[@(-1), seunit.shape[1], @1, @1]
                            name:[NSString stringWithFormat:@"%@/reshape2", label]];

    seunit = [self castTensor:seunit toType:parent.dataType label:[NSString stringWithFormat:@"%@/cast_beta", label]];

    seunit = [self additionWithPrimaryTensor:gamma
                             secondaryTensor:seunit
                                        name:[NSString stringWithFormat:@"%@/add1", label]];

    seunit = [self additionWithPrimaryTensor:seunit
                             secondaryTensor:skipTensor
                                        name:[NSString stringWithFormat:@"%@/add2", label]];

    // 6. Default activation.
    return [self applyActivationWithTensor:seunit
                                activation:activation
                                     label:label];
}

-(nonnull MPSGraphTensor *) addPolicyMapLayerWithParent:(MPSGraphTensor * __nonnull)parent
                                              policyMap:(const short * __nonnull)policyMap
                                                mapSize:(NSUInteger)mapSize
                                                  label:(NSString * __nonnull)label
{
    if ([parent sizeOfDimensionsFrom:@1] < mapSize) {
        [NSException raise:@"Invalid parent tensor shape"
                    format:@"Parent tensor non-batch dimensions (%zu) is less than mapping tensor size of (%zu) for policy mapping.",
                           [parent sizeOfDimensionsFrom:@1], mapSize];
    }

    // The mapping is an array of 64x?? squares, where each square contains a number from -1 to 1857.
    // The mapping is flattened to a 1D array of size 1858, where each index corresponds to a square
    // that had a value != -1.
    uint32_t mappingIndices[kNumPolicyOutputs];
    for (NSUInteger i = 0; i < mapSize; i++) {
        if (policyMap[i] == -1) continue;
        mappingIndices[policyMap[i]] = i;
    }

    NSData * policyMapIndexData = [NSData dataWithBytesNoCopy:mappingIndices
                                                       length:kNumPolicyOutputs * sizeof(uint32_t)
                                                 freeWhenDone:NO];

    MPSGraphTensor * indicesTensor = [self constantWithData:policyMapIndexData
                                                      shape:@[@(kNumPolicyOutputs)]
                                                   dataType:MPSDataTypeUInt32];

    parent = [self flatten2DTensor:parent axis:1 name:[NSString stringWithFormat:@"%@/flatten", label]];

    MPSGraphTensor * policyTensor = [self gatherWithUpdatesTensor:parent
                                                    indicesTensor:indicesTensor
                                                             axis:1
                                                  batchDimensions:0
                                                             name:[NSString stringWithFormat:@"%@/gather", label]];

    return policyTensor;
}

-(nonnull MPSGraphTensor *) addEncoderLayerWithParent:(MPSGraphTensor * __nonnull)parent
                                        legacyWeights:(lczero::MultiHeadWeights::EncoderLayer &)encoder
                                                heads:(NSUInteger)heads
                                        embeddingSize:(NSUInteger)embeddingSize
                                    smolgenActivation:(NSString * __nullable)smolgenActivation
                                        ffnActivation:(NSString * __nonnull)ffnActivation
                                                alpha:(float)alpha
                                              epsilon:(float)epsilon
                                             normtype:(NSString * __nonnull)normtype
                                                label:(NSString * __nonnull)label
{
    // Q, K, V (and the smolgen compression, when present) are computed with
    // one matmul over concatenated weights. The attention scale 1/sqrt(depth)
    // is folded into the Q weights and biases.
    const NSUInteger inputChannels = [[parent.shape lastObject] intValue];
    const NSUInteger dq = encoder.mha.q_b.size();
    const NSUInteger dk = encoder.mha.k_b.size();
    const NSUInteger dv = encoder.mha.v_b.size();
    const NSUInteger dsmol = encoder.mha.has_smolgen ? encoder.mha.smolgen.compress.size() / inputChannels : 0;
    const NSUInteger dtotal = dq + dk + dv + dsmol;
    const float qScale = 1.0f / sqrtf((float)(dq / heads));

    std::vector<float> fusedWeights;
    std::vector<float> fusedBiases;
    fusedWeights.reserve(dtotal * inputChannels);
    fusedBiases.reserve(dtotal);
    for (float w : encoder.mha.q_w) fusedWeights.push_back(w * qScale);
    for (float b : encoder.mha.q_b) fusedBiases.push_back(b * qScale);
    fusedWeights.insert(fusedWeights.end(), encoder.mha.k_w.begin(), encoder.mha.k_w.end());
    fusedBiases.insert(fusedBiases.end(), encoder.mha.k_b.begin(), encoder.mha.k_b.end());
    fusedWeights.insert(fusedWeights.end(), encoder.mha.v_w.begin(), encoder.mha.v_w.end());
    fusedBiases.insert(fusedBiases.end(), encoder.mha.v_b.begin(), encoder.mha.v_b.end());
    if (dsmol > 0) {
        fusedWeights.insert(fusedWeights.end(), encoder.mha.smolgen.compress.begin(), encoder.mha.smolgen.compress.end());
        fusedBiases.insert(fusedBiases.end(), dsmol, 0.0f);
    }

    MPSGraphTensor * qkv = [self addFullyConnectedLayerWithParent:parent
                                                   outputChannels:dtotal
                                                          weights:fusedWeights.data()
                                                           biases:fusedBiases.data()
                                                       activation:nil
                                                            label:[NSString stringWithFormat:@"%@/mhaqkv/fc", label]];

    const NSUInteger lastDim = [qkv.shape count] - 1;
    MPSGraphTensor * mhaQ = [self sliceTensor:qkv dimension:lastDim start:0 length:dq
                                         name:[NSString stringWithFormat:@"%@/mhaq/slice", label]];
    MPSGraphTensor * mhaK = [self sliceTensor:qkv dimension:lastDim start:dq length:dk
                                         name:[NSString stringWithFormat:@"%@/mhak/slice", label]];
    MPSGraphTensor * mhaV = [self sliceTensor:qkv dimension:lastDim start:dq + dk length:dv
                                         name:[NSString stringWithFormat:@"%@/mhav/slice", label]];
    MPSGraphTensor * smolgenCompressed = nil;
    if (dsmol > 0) {
        smolgenCompressed = [self sliceTensor:qkv dimension:lastDim start:dq + dk + dv length:dsmol
                                         name:[NSString stringWithFormat:@"%@/smolgen/compress/slice", label]];
    }

    MPSGraphTensor * mha = [self scaledMHAMatmulWithQueries:mhaQ
                                                   withKeys:mhaK
                                                 withValues:mhaV
                                                      heads:heads
                                          smolgenCompressed:smolgenCompressed
                                                    smolgen:encoder.mha.has_smolgen ? &encoder.mha.smolgen : nil
                                          smolgenActivation:smolgenActivation
                                                      label:[NSString stringWithFormat:@"%@/mha", label]];

    // MHA final dense layer.
    mha = [self addFullyConnectedLayerWithParent:mha
                                  outputChannels:embeddingSize
                                         weights:&encoder.mha.dense_w[0]
                                          biases:&encoder.mha.dense_b[0]
                                      activation:nil
                                           label:[NSString stringWithFormat:@"%@/mha/fc", label]];

    // Skip connection + Layer Norm 1.
    MPSGraphTensor * enc;
    if ([normtype isEqual:@"layernorm"]) {
        enc = [self addLayerNormalizationWithParent:parent
                              scaledSecondaryTensor:mha
                                             gammas:&encoder.ln1_gammas[0]
                                              betas:&encoder.ln1_betas[0]
                                              alpha:alpha
                                            epsilon:epsilon
                                              label:[NSString stringWithFormat:@"%@/ln1", label]];
    }
    else if ([normtype isEqual:@"rmsnorm"]) {
        enc = [self addRmsNormalizationWithParent:parent
                            scaledSecondaryTensor:mha
                                           gammas:&encoder.ln1_gammas[0]
                                            alpha:alpha
                                            label:[NSString stringWithFormat:@"%@/ln1", label]];
    }
    else if ([normtype isEqual:@"skipfirst"]) {
        enc = [self addSkipWithParent:parent scaledSecondaryTensor:mha alpha:alpha label:[NSString stringWithFormat:@"%@/skip1", label]];
        enc = [self castTensor:enc toType:parent.dataType label:[NSString stringWithFormat:@"%@/skip1/cast_out", label]];
    }
    else {
        [NSException raise:@"Invalid normalization type."
                    format:@"Invalid normalization type specified: %@", normtype];
    }

    // Feedforward network (FFN).
    MPSGraphTensor * ffn = [self addFullyConnectedLayerWithParent:enc
                                                   outputChannels:encoder.ffn.dense1_b.size()
                                                          weights:&encoder.ffn.dense1_w[0]
                                                           biases:&encoder.ffn.dense1_b[0]
                                                       activation:ffnActivation
                                                            label:[NSString stringWithFormat:@"%@/ffn1", label]];

    ffn = [self addFullyConnectedLayerWithParent:ffn
                                  outputChannels:encoder.ffn.dense2_b.size()
                                         weights:&encoder.ffn.dense2_w[0]
                                          biases:&encoder.ffn.dense2_b[0]
                                      activation:nil
                                           label:[NSString stringWithFormat:@"%@/ffn2", label]];

    // Skip connection + Layer Norm 2.
    if ([normtype isEqual:@"layernorm"]) {
        return [self addLayerNormalizationWithParent:enc
                               scaledSecondaryTensor:ffn
                                              gammas:&encoder.ln2_gammas[0]
                                               betas:&encoder.ln2_betas[0]
                                               alpha:alpha
                                             epsilon:epsilon
                                               label:[NSString stringWithFormat:@"%@/ln2", label]];
    }
    else if ([normtype isEqual:@"rmsnorm"] || [normtype isEqual:@"skipfirst"]) {
        return [self addRmsNormalizationWithParent:enc
                             scaledSecondaryTensor:ffn
                                            gammas:&encoder.ln2_gammas[0]
                                             alpha:alpha
                                             label:[NSString stringWithFormat:@"%@/ln2", label]];
    }
    else {
        [NSException raise:@"Invalid normalization type."
                    format:@"Invalid normalization type specified: %@", normtype];
        return nil;
    }
}

-(nonnull MPSGraphTensor *) addLayerNormalizationWithParent:(MPSGraphTensor * __nonnull)parent
                                      scaledSecondaryTensor:(MPSGraphTensor * __nullable)secondary
                                                     gammas:(float * __nonnull)gammas
                                                      betas:(float * __nonnull)betas
                                                      alpha:(float)alpha
                                                    epsilon:(float)epsilon
                                                      label:(NSString * __nonnull)label
{
    // The skip connection and the normalization statistics are computed in
    // FP32 even when the trunk runs in FP16, then cast back.
    const MPSDataType outType = parent.dataType;
    parent = [self addSkipWithParent:parent scaledSecondaryTensor:secondary alpha:alpha label:label];

    NSUInteger axis = [parent.shape count] - 1;
    NSUInteger channelSize = [[parent.shape lastObject] intValue];

    MPSGraphTensor * means = [self meanOfTensor:parent
                                           axes:@[@(axis)]
                                           name:[NSString stringWithFormat:@"%@/mean", label]];

    MPSGraphTensor * variances = [self varianceOfTensor:parent
                                             meanTensor:means
                                                   axes:@[@(axis)]
                                                   name:[NSString stringWithFormat:@"%@/variance", label]];

    MPSGraphTensor * gammaTensor = [self constantWithFloats:gammas
                                                      shape:@[@(channelSize)]
                                                   dataType:MPSDataTypeFloat32];

    MPSGraphTensor * betaTensor = [self constantWithFloats:betas
                                                     shape:@[@(channelSize)]
                                                  dataType:MPSDataTypeFloat32];

    parent = [self normalizationWithTensor:parent
                                meanTensor:means
                            varianceTensor:variances
                               gammaTensor:gammaTensor
                                betaTensor:betaTensor
                                   epsilon:epsilon
                                      name:[NSString stringWithFormat:@"%@/norm", label]];

    return [self castTensor:parent toType:outType label:[NSString stringWithFormat:@"%@/cast_out", label]];
}

-(nonnull MPSGraphTensor *) addSkipWithParent:(MPSGraphTensor * __nonnull)parent
                        scaledSecondaryTensor:(MPSGraphTensor * __nullable)secondary
                                        alpha:(float)alpha
                                        label:(NSString * __nonnull)label
{
    // Returns FP32 (parent + alpha * secondary).
    parent = [self castTensor:parent toType:MPSDataTypeFloat32 label:[NSString stringWithFormat:@"%@/cast_in", label]];
    if (secondary == nil) return parent;

    secondary = [self castTensor:secondary toType:MPSDataTypeFloat32 label:[NSString stringWithFormat:@"%@/cast_skip", label]];
    if (alpha != 1.0) {
        MPSGraphTensor * alphaTensor = [self constantWithScalar:alpha shape:@[@1] dataType:MPSDataTypeFloat32];
        secondary = [self multiplicationWithPrimaryTensor:secondary
                                          secondaryTensor:alphaTensor
                                                     name:[NSString stringWithFormat:@"%@/multiply", label]];
    }

    return [self additionWithPrimaryTensor:parent
                           secondaryTensor:secondary
                                      name:[NSString stringWithFormat:@"%@/add", label]];
}

-(nonnull MPSGraphTensor *) addRmsNormalizationWithParent:(MPSGraphTensor * __nonnull)parent
                                    scaledSecondaryTensor:(MPSGraphTensor * __nullable)secondary
                                                   gammas:(float * __nonnull)gammas
                                                    alpha:(float)alpha
                                                    label:(NSString * __nonnull)label
{
    const MPSDataType outType = parent.dataType;
    parent = [self addSkipWithParent:parent scaledSecondaryTensor:secondary alpha:alpha label:label];

    NSUInteger axis = [parent.shape count] - 1;
    NSUInteger channelSize = [[parent.shape lastObject] intValue];

    // x * gamma / sqrt(mean(x^2) + 1e-5), as RMSNorm in lczero-training.
    MPSGraphTensor * factor = [self squareWithTensor:parent
                                                name:[NSString stringWithFormat:@"%@/square", label]];

    factor = [self meanOfTensor:factor
                           axes:@[@(axis)]
                           name:[NSString stringWithFormat:@"%@/mean", label]];

    MPSGraphTensor * epsilonTensor = [self constantWithScalar:1e-5 shape:@[@1] dataType:MPSDataTypeFloat32];
    factor = [self additionWithPrimaryTensor:factor
                             secondaryTensor:epsilonTensor
                                        name:[NSString stringWithFormat:@"%@/add_epsilon", label]];

    factor = [self reciprocalSquareRootWithTensor:factor
                                             name:[NSString stringWithFormat:@"%@/rsqrt", label]];

    MPSGraphTensor * gammaTensor = [self constantWithFloats:gammas
                                                      shape:@[@(channelSize)]
                                                   dataType:MPSDataTypeFloat32];

    parent = [self multiplicationWithPrimaryTensor:parent
                                   secondaryTensor:factor
                                              name:[NSString stringWithFormat:@"%@/normalize", label]];

    parent = [self multiplicationWithPrimaryTensor:parent
                                   secondaryTensor:gammaTensor
                                              name:[NSString stringWithFormat:@"%@/gamma", label]];

    return [self castTensor:parent toType:outType label:[NSString stringWithFormat:@"%@/cast_out", label]];
}

-(nonnull MPSGraphTensor *) transposeChannelsWithTensor:(MPSGraphTensor * __nonnull)tensor
                                              withShape:(MPSShape * __nonnull)withShape
                                                  label:(NSString * __nonnull)label
{
    MPSGraphTensor * transposeTensor = [self transposeTensor:tensor
                                                   dimension:1
                                               withDimension:2
                                                        name:[NSString stringWithFormat:@"%@/weights_transpose_1", label]];
    transposeTensor = [self transposeTensor:transposeTensor
                                  dimension:2
                              withDimension:3
                                       name:[NSString stringWithFormat:@"%@/weights_transpose_2", label]];

    return [self reshapeTensor:transposeTensor
                     withShape:withShape
                          name:[NSString stringWithFormat:@"%@/reshape", label]];
}

-(nonnull MPSGraphTensor *) scaledMHAMatmulWithQueries:(MPSGraphTensor * __nonnull)queries
                                              withKeys:(MPSGraphTensor * __nonnull)keys
                                            withValues:(MPSGraphTensor * __nonnull)values
                                                 heads:(NSUInteger)heads
                                     smolgenCompressed:(MPSGraphTensor * __nullable)smolgenCompressed
                                               smolgen:(lczero::MultiHeadWeights::Smolgen * __nullable)smolgen
                                     smolgenActivation:(NSString * __nullable)smolgenActivation
                                                 label:(NSString * __nonnull)label
{
    // Split heads.
    const NSUInteger dmodel = [[queries.shape lastObject] intValue];
    const NSUInteger depth = dmodel / heads;

    queries = [self reshapeTensor:queries withShape:@[@(-1), @64, @(heads), @(depth)] name:[NSString stringWithFormat:@"%@/reshape_q", label]];
    queries = [self transposeTensor:queries dimension:1 withDimension:2 name:[NSString stringWithFormat:@"%@/transpose_q", label]];

    keys = [self reshapeTensor:keys withShape:@[@(-1), @64, @(heads), @(depth)] name:[NSString stringWithFormat:@"%@/reshape_k", label]];
    keys = [self transposeTensor:keys dimension:1 withDimension:2 name:[NSString stringWithFormat:@"%@/transpose_k", label]];

    values = [self reshapeTensor:values withShape:@[@(-1), @64, @(heads), @(depth)] name:[NSString stringWithFormat:@"%@/reshape_v", label]];
    values = [self transposeTensor:values dimension:1 withDimension:2 name:[NSString stringWithFormat:@"%@/transpose_v", label]];

    // Scaled attention matmul.
    keys = [self transposeTensor:keys dimension:2 withDimension:3 name:[NSString stringWithFormat:@"%@/transpose_k_2", label]];
    MPSGraphTensor * attn = [self matrixMultiplicationWithPrimaryTensor:queries
                                                        secondaryTensor:keys
                                                                   name:[NSString stringWithFormat:@"%@/matmul_qk", label]];
    // The 1/sqrt(depth) scale is already folded into the queries.
    // Smolgen.
    if (smolgen != nil) {
        // Smolgen weights.
        // 1. Compressed fully connected layer and reshape.
        MPSGraphTensor * smolgenWeights = smolgenCompressed;
        smolgenWeights = [self flatten2DTensor:smolgenWeights
                                          axis:1
                                          name:[NSString stringWithFormat:@"%@/smolgen/flatten", label]];

        // 2. Dense 1 with layer norm.
        smolgenWeights = [self addFullyConnectedLayerWithParent:smolgenWeights
                                                 outputChannels:smolgen->dense1_b.size()
                                                        weights:&smolgen->dense1_w[0]
                                                         biases:&smolgen->dense1_b[0]
                                                     activation:smolgenActivation
                                                          label:[NSString stringWithFormat:@"%@/smolgen/dense_1", label]];

        smolgenWeights = [self addLayerNormalizationWithParent:smolgenWeights
                                         scaledSecondaryTensor:nil
                                                        gammas:&smolgen->ln1_gammas[0]
                                                         betas:&smolgen->ln1_betas[0]
                                                         alpha:0.0
                                                       epsilon:1e-3
                                                         label:[NSString stringWithFormat:@"%@/smolgen/ln1", label]];

        // 3. Dense 2 with layer norm.
        smolgenWeights = [self addFullyConnectedLayerWithParent:smolgenWeights
                                                 outputChannels:smolgen->dense2_b.size()
                                                        weights:&smolgen->dense2_w[0]
                                                         biases:&smolgen->dense2_b[0]
                                                     activation:smolgenActivation
                                                          label:[NSString stringWithFormat:@"%@/smolgen/dense_2", label]];

        smolgenWeights = [self addLayerNormalizationWithParent:smolgenWeights
                                         scaledSecondaryTensor:nil
                                                        gammas:&smolgen->ln2_gammas[0]
                                                         betas:&smolgen->ln2_betas[0]
                                                         alpha:0.0
                                                       epsilon:1e-3
                                                         label:[NSString stringWithFormat:@"%@/smolgen/ln2", label]];

        smolgenWeights = [self reshapeTensor:smolgenWeights
                                   withShape:@[@(-1), @(heads), @(smolgen->dense2_b.size() / heads)]
                                        name:[NSString stringWithFormat:@"%@/smolgen/reshape_1", label]];

        // 4. Global smolgen weights
        // The global smolgen weights are shared by all encoder layers.
        if (_globalSmolgenTensor == nil || _globalSmolgenTensor.dataType != smolgenWeights.dataType) {
            const NSUInteger genSize = [[smolgenWeights.shape lastObject] intValue];
            std::vector<float> transposed(64 * 64 * genSize);
            for (NSUInteger o = 0; o < 64 * 64; o++) {
                for (NSUInteger i = 0; i < genSize; i++) {
                    transposed[i * 64 * 64 + o] = _globalSmolgenWeights[o * genSize + i];
                }
            }
            _globalSmolgenTensor = [self constantWithFloats:transposed.data()
                                                      shape:@[@(genSize), @(64 * 64)]
                                                   dataType:smolgenWeights.dataType];
        }
        smolgenWeights = [self matrixMultiplicationWithPrimaryTensor:smolgenWeights
                                                     secondaryTensor:_globalSmolgenTensor
                                                                name:[NSString stringWithFormat:@"%@/smolgen/global", label]];

        smolgenWeights = [self reshapeTensor:smolgenWeights
                                   withShape:@[@(-1), @(heads), @64, @64]
                                        name:[NSString stringWithFormat:@"%@/smolgen/reshape_2", label]];

        attn = [self additionWithPrimaryTensor:attn
                               secondaryTensor:smolgenWeights
                                          name:[NSString stringWithFormat:@"%@/smolgen_add", label]];
    }

    attn = [self applyActivationWithTensor:attn activation:@"softmax" label:label];

    // matmul(scaled_attention_weights, v).
    attn = [self matrixMultiplicationWithPrimaryTensor:attn
                                       secondaryTensor:values
                                                  name:[NSString stringWithFormat:@"%@/matmul_v", label]];

    attn = [self transposeTensor:attn dimension:1 withDimension:2 name:[NSString stringWithFormat:@"%@/transpose_a", label]];

    return [self reshapeTensor:attn withShape:@[@(-1), @64, @(dmodel)] name:[NSString stringWithFormat:@"%@/reshape_a", label]];
}

-(nonnull MPSGraphTensor *) scaledQKMatmulWithQueries:(MPSGraphTensor * __nonnull)queries
                                             withKeys:(MPSGraphTensor * __nonnull)keys
                                                scale:(float)scale
                                                label:(NSString * __nonnull)label
{
    queries = [self reshapeTensor:queries
                        withShape:@[@(-1), @64, [queries.shape lastObject]]
                             name:[NSString stringWithFormat:@"%@/reshape_q", label]];

    keys = [self reshapeTensor:keys
                     withShape:@[@(-1), @64, [keys.shape lastObject]]
                          name:[NSString stringWithFormat:@"%@/reshape_k", label]];

    keys = [self transposeTensor:keys
                       dimension:1
                   withDimension:2
                            name:[NSString stringWithFormat:@"%@/transpose_k", label]];

    MPSGraphTensor * qkMatmul = [self matrixMultiplicationWithPrimaryTensor:queries
                                                            secondaryTensor:keys
                                                                       name:[NSString stringWithFormat:@"%@/matmul", label]];

    qkMatmul = [self multiplicationWithPrimaryTensor:qkMatmul
                                     secondaryTensor:[self constantWithScalar:scale
                                                                        shape:@[@1]
                                                                     dataType:qkMatmul.dataType]
                                                name:[NSString stringWithFormat:@"%@/scale", label]];
    return qkMatmul;
}

-(nonnull MPSGraphTensor *) attentionPolicyPromoMatmulConcatWithParent:(MPSGraphTensor * __nonnull)parent
                                                              withKeys:(MPSGraphTensor * __nonnull)keys
                                                               weights:(float * __nonnull)weights
                                                             inputSize:(NSUInteger)inputSize
                                                            outputSize:(NSUInteger)outputSize
                                                             sliceFrom:(NSUInteger)sliceFrom
                                                           channelSize:(NSUInteger)channelSize
                                                                 label:(NSString * __nonnull)label
{
    keys = [self reshapeTensor:keys withShape:@[@(-1), @64, @(channelSize)] name:[NSString stringWithFormat:@"%@/slice", label]];

    keys = [self sliceTensor:keys dimension:1 start:sliceFrom length:inputSize name:[NSString stringWithFormat:@"%@/slice", label]];

    MPSGraphTensor * weightTensor = [self constantWithFloats:weights
                                                       shape:@[@(outputSize), @(channelSize)]
                                                    dataType:parent.dataType];

    keys = [self transposeTensor:keys dimension:1 withDimension:2 name:[NSString stringWithFormat:@"%@/transpose", label]];

    keys = [self matrixMultiplicationWithPrimaryTensor:weightTensor
                                       secondaryTensor:keys
                                                  name:[NSString stringWithFormat:@"%@/matmul", label]];

    MPSGraphTensor * offset1 = [self  sliceTensor:keys
                                        dimension:1
                                            start:0
                                           length:3
                                             name:[NSString stringWithFormat:@"%@/offset_slice_1", label]];

    MPSGraphTensor * offset2 = [self  sliceTensor:keys
                                        dimension:1
                                            start:3
                                           length:1
                                             name:[NSString stringWithFormat:@"%@/offset_slice_2", label]];

    MPSGraphTensor * promo = [self additionWithPrimaryTensor:offset1
                                             secondaryTensor:offset2
                                                        name:[NSString stringWithFormat:@"%@/offset_add", label]];

    NSMutableArray<MPSGraphTensor *> * stack = [NSMutableArray arrayWithCapacity:inputSize];
    for (NSUInteger i = 0; i < inputSize; i++) {
        [stack addObject:promo];
    }

    promo = [self stackTensors:stack axis:3 name:[NSString stringWithFormat:@"%@/offset_broadcast", label]];

    promo = [self transposeTensor:promo dimension:1 withDimension:3 name:[NSString stringWithFormat:@"%@/offset_transpose", label]];

    promo = [self reshapeTensor:promo withShape:@[@(-1), @3, @64] name:[NSString stringWithFormat:@"%@/offset_reshape", label]];

    parent = [self reshapeTensor:parent withShape:@[@(-1), @64, @64] name:[NSString stringWithFormat:@"%@/parent_reshape", label]];

    MPSGraphTensor * slice = [self sliceTensor:parent dimension:1 start:48 length:8 name:[NSString stringWithFormat:@"%@/slice_policy_1", label]];
    slice = [self sliceTensor:slice dimension:2 start:56 length:8 name:[NSString stringWithFormat:@"%@/slice_policy_2", label]];
    slice = [self reshapeTensor:slice withShape:@[@(-1), @64] name:[NSString stringWithFormat:@"%@/slice_reshape", label]];
    slice = [self broadcastByStackingTensor:slice axis:2 times:3 name:[NSString stringWithFormat:@"%@/slice_broadcast", label]];
    slice = [self transposeTensor:slice dimension:1 withDimension:2 name:[NSString stringWithFormat:@"%@/slice_transpose", label]];

    promo = [self additionWithPrimaryTensor:promo secondaryTensor:slice name:[NSString stringWithFormat:@"%@/offset_add", label]];

    return [self concatTensor:parent withTensor:promo dimension:1 name:[NSString stringWithFormat:@"%@/concat", label]];
}

-(nonnull MPSGraphTensor *) positionEncodingWithTensor:(MPSGraphTensor * __nonnull)tensor
                                             withShape:(MPSShape * __nonnull)shape
                                               weights:(const float * __nonnull)encodings
                                                  type:(NSString * __nullable)type
                                                 label:(NSString * __nonnull)label
{
    assert([shape count] == 2 && shape[0] == tensor.shape[1]);

    MPSGraphTensor * encodingTensor = [self constantWithFloats:encodings
                                                         shape:shape
                                                      dataType:tensor.dataType];

    MPSGraphTensor * shapeTensor = [self shapeOfTensor:tensor
                                                  name:[NSString stringWithFormat:@"%@/shape", label]];

    // # add positional encoding for each square to the input
    // positional_encoding = tf.broadcast_to(tf.convert_to_tensor(self.POS_ENC, dtype=self.model_dtype),
    //        [tf.shape(flow)[0], 64, tf.shape(self.POS_ENC)[2]])
    // flow = tf.concat([flow, positional_encoding], axis=2)

    // shapeTensor is (b, hw, c) and we want to make it (b, hw, hw). Since we don't know b yet, we have to manipulate this
    // tensor and use it for the broadcast op.
    // @todo look for a better way to do this.
    shapeTensor = [self sliceTensor:shapeTensor
                          dimension:0
                              start:0
                             length:2
                               name:[NSString stringWithFormat:@"%@/shape/slice", label]];

    shapeTensor = [self concatTensor:shapeTensor
                          withTensor:[self constantWithScalar:[[shape lastObject] intValue]
                                                        shape:@[@1]
                                                     dataType:shapeTensor.dataType]
                           dimension:0
                                name:[NSString stringWithFormat:@"%@/shape/concat", label]];

    encodingTensor = [self broadcastTensor:encodingTensor
                             toShapeTensor:shapeTensor
                                      name:[NSString stringWithFormat:@"%@/weights/broadcast", label]];

    encodingTensor = [self reshapeTensor:encodingTensor
                               withShape:@[@(-1), shape[0], shape[1]]
                                    name:[NSString stringWithFormat:@"%@/weights/reshape", label]];

    return [self concatTensor:tensor
                   withTensor:encodingTensor
                    dimension:[tensor.shape count] - 1
                         name:[NSString stringWithFormat:@"%@/concat", label]];
}


-(nonnull MPSGraphTensor *) dynamicPositionEncodingWithTensor:(MPSGraphTensor * __nonnull)tensor
                                                        width:(const NSUInteger)width
                                                      weights:(float * __nonnull)weights
                                                       biases:(float * __nonnull)biases
                                                        label:(NSString * __nonnull)label
{
    MPSGraphTensor * encodingTensor = [self sliceTensor:tensor
                                              dimension:2
                                                  start:0
                                                 length:12
                                                   name:[NSString stringWithFormat:@"%@/slice", label]];

    encodingTensor = [self flatten2DTensor:encodingTensor
                                      axis:1
                                      name:[NSString stringWithFormat:@"%@/flatten", label]];

    encodingTensor = [self addFullyConnectedLayerWithParent:encodingTensor
                                             outputChannels:[tensor.shape[1] intValue] * width
                                                    weights:weights
                                                     biases:biases
                                                 activation:nil
                                                      label:[NSString stringWithFormat:@"%@/dense", label]];

    encodingTensor = [self reshapeTensor:encodingTensor
                               withShape:@[@(-1), tensor.shape[1], @(width)]
                                    name:[NSString stringWithFormat:@"%@/reshape", label]];

    return [self concatTensor:tensor
                   withTensor:encodingTensor
                    dimension:[tensor.shape count] - 1
                         name:[NSString stringWithFormat:@"%@/concat", label]];
}


-(nonnull MPSGraphTensor *) addGatingLayerWithParent:(MPSGraphTensor * __nonnull)parent
                                             weights:(const float * __nonnull)weights
                                       withOperation:(NSString * __nonnull)op
                                               label:(NSString * __nonnull)label
{
    // Leela gating weights are [channels, squares]; transpose to [squares, channels].
    const NSUInteger squares = [parent.shape[1] intValue];
    const NSUInteger channels = [parent.shape[2] intValue];
    std::vector<float> transposed(squares * channels);
    for (NSUInteger c = 0; c < channels; c++) {
        for (NSUInteger q = 0; q < squares; q++) {
            transposed[q * channels + c] = weights[c * squares + q];
        }
    }
    MPSGraphTensor * weightsTensor = [self constantWithFloats:transposed.data()
                                                        shape:@[@(squares), @(channels)]
                                                     dataType:parent.dataType];

    if ([op isEqual:@"add"]) {
        return [self additionWithPrimaryTensor:parent
                               secondaryTensor:weightsTensor
                                          name:[NSString stringWithFormat:@"%@/add", label]];
    }
    else if ([op isEqual:@"mult"]) {
        return [self multiplicationWithPrimaryTensor:parent
                                     secondaryTensor:weightsTensor
                                                name:[NSString stringWithFormat:@"%@/multiply", label]];
    }

    return parent;
}


-(void) setGlobalSmolgenWeights:(float * __nonnull)weights
{
    _globalSmolgenWeights = weights;
}

-(nonnull MPSGraphTensor *) applyActivationWithTensor:(MPSGraphTensor * __nonnull)tensor
                                           activation:(NSString * __nullable)activation
                                                label:(NSString * __nullable)label
{
    if ([activation isEqual:@"relu"]) {
        return [self reLUWithTensor:tensor name:[NSString stringWithFormat:@"%@/relu", label]];
    }
    if ([activation isEqual:@"relu_2"]) {
        tensor = [self reLUWithTensor:tensor name:[NSString stringWithFormat:@"%@/relu", label]];
        return [self multiplicationWithPrimaryTensor:tensor
                                     secondaryTensor:tensor
                                                name:[NSString stringWithFormat:@"%@/square", label]];
    }
    else if ([activation isEqual:@"tanh"]) {
        return [self tanhWithTensor:tensor name:[NSString stringWithFormat:@"%@/tanh", label]];
    }
    else if ([activation isEqual:@"sigmoid"]) {
        return [self sigmoidWithTensor:tensor name:[NSString stringWithFormat:@"%@/sigmoid", label]];
    }
    else if ([activation isEqual:@"softmax"]) {
        return [self softMaxWithTensor:tensor axis:([tensor.shape count] - 1) name:[NSString stringWithFormat:@"%@/softmax", label]];
    }
    else if ([activation isEqual:@"selu"]) {
        return [self seluWithTensor:tensor label:[NSString stringWithFormat:@"%@/mish", label]];
    }
    else if ([activation isEqual:@"mish"]) {
        return [self mishWithTensor:tensor label:[NSString stringWithFormat:@"%@/mish", label]];
    }
    else if ([activation isEqual:@"swish"]) {
        return [self swishWithTensor:tensor beta:1.0 label:[NSString stringWithFormat:@"%@/swish", label]];
    }

    return tensor;
}

-(nonnull MPSGraphTensor *) mishWithTensor:(MPSGraphTensor * __nonnull)tensor
                                     label:(NSString * __nonnull)label
{
    // mish(x) = x * tanh(softplus(x)), computed in FP32.
    // Numerically stable softplus(x) = max(x, 0) + ln(1 + exp(-|x|)):
    // exp(-|x|) is in (0, 1], so no intermediate overflows to inf.
    const MPSDataType outType = tensor.dataType;
    tensor = [self castTensor:tensor toType:MPSDataTypeFloat32 label:[NSString stringWithFormat:@"%@/cast_in", label]];

    MPSGraphTensor * zeroTensor = [self constantWithScalar:0.0 shape:@[@1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor * oneTensor = [self constantWithScalar:1.0 shape:@[@1] dataType:MPSDataTypeFloat32];

    MPSGraphTensor * mishTensor = [self absoluteWithTensor:tensor
                                                      name:[NSString stringWithFormat:@"%@/abs", label]];
    mishTensor = [self negativeWithTensor:mishTensor name:[NSString stringWithFormat:@"%@/neg", label]];
    mishTensor = [self exponentWithTensor:mishTensor name:[NSString stringWithFormat:@"%@/exp", label]];
    mishTensor = [self additionWithPrimaryTensor:mishTensor
                                 secondaryTensor:oneTensor
                                            name:[NSString stringWithFormat:@"%@/add", label]];
    mishTensor = [self logarithmWithTensor:mishTensor name:[NSString stringWithFormat:@"%@/ln", label]];

    MPSGraphTensor * reluTensor = [self maximumWithPrimaryTensor:tensor
                                                 secondaryTensor:zeroTensor
                                                            name:[NSString stringWithFormat:@"%@/relu", label]];
    mishTensor = [self additionWithPrimaryTensor:reluTensor
                                 secondaryTensor:mishTensor
                                            name:[NSString stringWithFormat:@"%@/softplus", label]];

    mishTensor = [self tanhWithTensor:mishTensor name:[NSString stringWithFormat:@"%@/tanh", label]];

    mishTensor = [self multiplicationWithPrimaryTensor:mishTensor
                                       secondaryTensor:tensor
                                                  name:[NSString stringWithFormat:@"%@/multiply", label]];

    return [self castTensor:mishTensor toType:outType label:[NSString stringWithFormat:@"%@/cast_out", label]];
}

-(nonnull MPSGraphTensor *) swishWithTensor:(MPSGraphTensor * __nonnull)tensor
                                       beta:(float)beta
                                      label:(NSString * __nonnull)label
{
    // swish(x) = x * sigmoid(β * x)
    MPSGraphTensor * betaTensor = [self constantWithScalar:beta shape:@[@1] dataType:tensor.dataType];
    MPSGraphTensor * swish = [self multiplicationWithPrimaryTensor:tensor
                                                   secondaryTensor:betaTensor
                                                              name:[NSString stringWithFormat:@"%@/multiply", label]];
    swish = [self sigmoidWithTensor:swish
                               name:[NSString stringWithFormat:@"%@/sigmoid", label]];

    return [self multiplicationWithPrimaryTensor:tensor
                                 secondaryTensor:swish
                                            name:[NSString stringWithFormat:@"%@/multiply_2", label]];

}

-(nonnull MPSGraphTensor *) seluWithTensor:(MPSGraphTensor * __nonnull)tensor
                                     label:(NSString * __nonnull)label
{
    // SELU:
    // if x > 0: return scale * x
    // if x < 0: return scale * alpha * (exp(x) - 1)
    // alpha=1.67326324, scale=1.05070098
    MPSGraphTensor * zero = [self constantWithScalar:0.0 shape:@[@1] dataType:tensor.dataType];
    MPSGraphTensor * scale = [self constantWithScalar:1.05070098 shape:@[@1] dataType:tensor.dataType];
    MPSGraphTensor * alpha = [self constantWithScalar:1.67326324 shape:@[@1] dataType:tensor.dataType];

    MPSGraphTensor * lessThanZero = [self lessThanWithPrimaryTensor:tensor
                                                    secondaryTensor:zero
                                                               name:[NSString stringWithFormat:@"%@/ltzero", label]];

    MPSGraphTensor * greaterThanZero = [self greaterThanOrEqualToWithPrimaryTensor:tensor
                                                                   secondaryTensor:zero
                                                                              name:[NSString stringWithFormat:@"%@/gtzero", label]];

    MPSGraphTensor * scaled = [self multiplicationWithPrimaryTensor:tensor
                                                    secondaryTensor:scale
                                                               name:[NSString stringWithFormat:@"%@/scale", label]];

    scaled = [self multiplicationWithPrimaryTensor:scaled
                                   secondaryTensor:greaterThanZero
                                              name:[NSString stringWithFormat:@"%@/scale_mask", label]];

    MPSGraphTensor * exp = [self exponentWithTensor:tensor
                                               name:[NSString stringWithFormat:@"%@/exp", label]];

    MPSGraphTensor * one = [self constantWithScalar:1.0 shape:@[@1] dataType:tensor.dataType];
    exp = [self subtractionWithPrimaryTensor:exp
                             secondaryTensor:one
                                        name:[NSString stringWithFormat:@"%@/exp_1", label]];

    exp = [self multiplicationWithPrimaryTensor:exp
                                secondaryTensor:alpha
                                           name:[NSString stringWithFormat:@"%@/exp_alpha", label]];

    exp = [self multiplicationWithPrimaryTensor:exp
                                secondaryTensor:scale
                                           name:[NSString stringWithFormat:@"%@/exp_scale", label]];

    exp = [self multiplicationWithPrimaryTensor:exp
                                secondaryTensor:lessThanZero
                                           name:[NSString stringWithFormat:@"%@/exp_mask", label]];

    return [self additionWithPrimaryTensor:scaled secondaryTensor:exp name:[NSString stringWithFormat:@"%@/sum", label]];
}

-(nonnull MPSGraphTensor *) makePolicyHeadWithTensor:(MPSGraphTensor * __nonnull)policy
                                     attentionPolicy:(BOOL)attentionPolicy
                                   convolutionPolicy:(BOOL)convolutionPolicy
                                       attentionBody:(BOOL)attentionBody
                                   defaultActivation:(NSString * __nullable)defaultActivation
                                   smolgenActivation:(NSString * __nullable)smolgenActivation
                                       ffnActivation:(NSString * __nullable)ffnActivation
                                          policyHead:(lczero::MultiHeadWeights::PolicyHead &)head
                                               label:(NSString * __nonnull)label
{
    if (attentionPolicy) {
        // Not implemented yet!
        // tokens = tf.reverse(policy_tokens, axis=[1]) if opponent else policy_tokens

        // 2. Square Embedding: Dense with default activation (or SELU for old ap-mish nets).
        NSUInteger embeddingSize = head.ip_pol_b.size();
        NSUInteger policyDModel = head.ip2_pol_b.size();
        // ap-mish uses hardcoded SELU
        policy = [self addFullyConnectedLayerWithParent:policy
                                         outputChannels:embeddingSize
                                                weights:&head.ip_pol_w[0]
                                                 biases:&head.ip_pol_b[0]
                                             activation:attentionBody ? defaultActivation : @"selu"
                                                  label:[NSString stringWithFormat:@"%@/fc_embed", label]];

        // 3. Encoder layers
        for (NSUInteger i = 0; i < head.pol_encoder.size(); i++) {
            policy = [self addEncoderLayerWithParent:policy
                                       legacyWeights:head.pol_encoder[i]
                                               heads:head.pol_encoder_head_count
                                       embeddingSize:embeddingSize
                                   smolgenActivation:attentionBody ? smolgenActivation : nil
                                       ffnActivation:attentionBody ? ffnActivation : @"selu"
                                               alpha:1.0
                                             epsilon:1e-6
                                            normtype:@"layernorm"
                                               label:[NSString stringWithFormat:@"%@/encoder_%zu", label, i]];
        }

        // 4. Self-attention q and k.
        MPSGraphTensor * queries = [self addFullyConnectedLayerWithParent:policy
                                                           outputChannels:policyDModel
                                                                  weights:&head.ip2_pol_w[0]
                                                                   biases:&head.ip2_pol_b[0]
                                                               activation:nil
                                                                    label:[NSString stringWithFormat:@"%@/self_attention/q", label]];

        MPSGraphTensor * keys = [self addFullyConnectedLayerWithParent:policy
                                                        outputChannels:policyDModel
                                                               weights:&head.ip3_pol_w[0]
                                                                biases:&head.ip3_pol_b[0]
                                                            activation:nil
                                                                 label:[NSString stringWithFormat:@"%@/self_attention/k", label]];

        // 5. matmul(q,k) / sqrt(dk)
        policy = [self scaledQKMatmulWithQueries:queries
                                        withKeys:keys
                                           scale:1.0f / sqrt(policyDModel)
                                           label:[NSString stringWithFormat:@"%@/self_attention/kq", label]];

        // 6. Slice last 8 keys (k[:, 48:56, 56:64]) and matmul with policy promotion weights,
        //    add to promotion logits then concat to matmul_qk.
        policy = [self attentionPolicyPromoMatmulConcatWithParent:policy
                                                         withKeys:keys
                                                          weights:&head.ip4_pol_w[0]
                                                        inputSize:8
                                                       outputSize:4
                                                        sliceFrom:56
                                                      channelSize:policyDModel
                                                            label:[NSString stringWithFormat:@"%@/promo_logits", label]];

        policy = [self addPolicyMapLayerWithParent:policy
                                         policyMap:&lczero::kAttnPolicyMap[0]
                                           mapSize:(64 * 64 + 8 * 24)
                                             label:[NSString stringWithFormat:@"%@/policy_mapping", label]];

    }
    else if (convolutionPolicy) {
        if (attentionBody) {
            [NSException raise:@"Unsupported architecture."
                        format:@"Convolutional policy not supported with attention body."];
        }
        policy = [self addConvolutionBlockWithParent:policy
                                      outputChannels:head.policy1.biases.size()
                                          kernelSize:3
                                             weights:&head.policy1.weights[0]
                                              biases:&head.policy1.biases[0]
                                          activation:defaultActivation
                                               label:[NSString stringWithFormat:@"%@/conv1", label]];

        // No activation.
        policy = [self addConvolutionBlockWithParent:policy
                                      outputChannels:head.policy.biases.size()
                                          kernelSize:3
                                             weights:&head.policy.weights[0]
                                              biases:&head.policy.biases[0]
                                          activation:nil
                                               label:[NSString stringWithFormat:@"%@/conv2", label]];


        policy = [self addPolicyMapLayerWithParent:policy
                                         policyMap:&lczero::kConvPolicyMap[0]
                                           mapSize:(73 * 64)
                                             label:[NSString stringWithFormat:@"%@/policy_mapping", label]];
    }
    else {
        if (attentionBody) {
            [NSException raise:@"Unsupported architecture."
                        format:@"Classical policy not supported with attention body."];
        }

        const int policySize = head.policy.biases.size();

        policy = [self addConvolutionBlockWithParent:policy
                                      outputChannels:policySize
                                          kernelSize:1
                                             weights:&head.policy.weights[0]
                                              biases:&head.policy.biases[0]
                                          activation:defaultActivation
                                               label:[NSString stringWithFormat:@"%@/conv", label]];

        policy = [self flatten2DTensor:policy
                                  axis:1
                                  name:[NSString stringWithFormat:@"%@/conv/flatten", label]];

        // ip_pol_w and ip_pol_b as used here is for classical policy dense weights,
        // may be worth renaming to dismbiguate policy embedding weights in attention policy.
        policy = [self addFullyConnectedLayerWithParent:policy
                                         outputChannels:head.ip_pol_b.size()
                                                weights:&head.ip_pol_w[0]
                                                 biases:&head.ip_pol_b[0]
                                             activation:nil
                                                  label:[NSString stringWithFormat:@"%@/fc", label]];
    }
    return policy;
}

-(nonnull MPSGraphTensor *) makeValueHeadWithTensor:(MPSGraphTensor * __nonnull)value
                                      attentionBody:(BOOL)attentionBody
                                            wdlHead:(BOOL)wdl
                                  defaultActivation:(NSString * __nullable)defaultActivation
                                          valueHead:(lczero::MultiHeadWeights::ValueHead &)head
                                              label:(NSString * __nonnull)label
{
    if (attentionBody) {
        value = [self addFullyConnectedLayerWithParent:value
                                        outputChannels:head.ip_val_b.size()
                                               weights:&head.ip_val_w[0]
                                                biases:&head.ip_val_b[0]
                                            activation:defaultActivation
                                                 label:[NSString stringWithFormat:@"%@/embedding", label]];
    }
    else {
        value = [self addConvolutionBlockWithParent:value
                                     outputChannels:head.value.biases.size()
                                         kernelSize:1
                                            weights:&head.value.weights[0]
                                             biases:&head.value.biases[0]
                                         activation:defaultActivation
                                              label:[NSString stringWithFormat:@"%@/conv", label]];
    }

    value = [self flatten2DTensor:value
                             axis:1
                             name:@"value/flatten"];

    value = [self addFullyConnectedLayerWithParent:value
                                    outputChannels:head.ip1_val_b.size()
                                           weights:&head.ip1_val_w[0]
                                            biases:&head.ip1_val_b[0]
                                        activation:defaultActivation
                                             label:[NSString stringWithFormat:@"%@/fc1", label]];

    value = [self addFullyConnectedLayerWithParent:value
                                    outputChannels:head.ip2_val_b.size()
                                           weights:&head.ip2_val_w[0]
                                            biases:&head.ip2_val_b[0]
                                        activation:wdl ? @"softmax" : @"tanh"
                                             label:[NSString stringWithFormat:@"%@/fc2", label]];

    return value;
}

@end
