// Syntax-check stub (Linux only): declares the subset of Metal used by qe. Not shipped.
#pragma once
#import <Foundation/Foundation.h>
typedef struct { NSUInteger width, height, depth; } MTLSize;
static inline MTLSize MTLSizeMake(NSUInteger w, NSUInteger h, NSUInteger d) { MTLSize s = {w, h, d}; return s; }
typedef NSUInteger MTLResourceOptions;
enum { MTLResourceStorageModeShared = 0, MTLResourceStorageModePrivate = 32, MTLResourceCPUCacheModeWriteCombined = 1,
       MTLResourceHazardTrackingModeUntracked = 256 };
typedef NSInteger MTLGPUFamily;
enum { MTLGPUFamilyApple7 = 1007, MTLGPUFamilyApple8 = 1008, MTLGPUFamilyApple9 = 1009 };
typedef NSUInteger MTLDispatchType;
enum { MTLDispatchTypeSerial = 0, MTLDispatchTypeConcurrent = 1 };
typedef NSUInteger MTLCommandBufferStatus;
enum { MTLCommandBufferStatusCompleted = 4, MTLCommandBufferStatusError = 5 };
typedef struct { NSUInteger location, length; } NSRange;
typedef NSUInteger MTLLanguageVersion;
@interface MTLCompileOptions : NSObject
@property MTLLanguageVersion languageVersion;
+ (instancetype)new;
@end
@protocol MTLFunction <NSObject>
@end
@protocol MTLLibrary <NSObject>
- (id<MTLFunction>)newFunctionWithName:(NSString*)name;
@end
@protocol MTLComputePipelineState <NSObject>
@property(readonly) NSUInteger threadExecutionWidth;
@property(readonly) NSUInteger maxTotalThreadsPerThreadgroup;
@end
@protocol MTLResource <NSObject>
@end
@protocol MTLBuffer <MTLResource>
- (void*)contents;
@property(readonly) NSUInteger length;
- (uint64_t)gpuAddress;
@end
@protocol MTLEvent <NSObject>
@end
@protocol MTLSharedEvent <MTLEvent>
@property uint64_t signaledValue;
@end
@protocol MTLCommandEncoder <NSObject>
- (void)endEncoding;
@end
@protocol MTLComputeCommandEncoder <MTLCommandEncoder>
- (void)setComputePipelineState:(id<MTLComputePipelineState>)s;
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i;
- (void)setBytes:(const void*)p length:(NSUInteger)l atIndex:(NSUInteger)i;
- (void)setThreadgroupMemoryLength:(NSUInteger)l atIndex:(NSUInteger)i;
- (void)setBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i;
- (void)dispatchThreads:(MTLSize)t threadsPerThreadgroup:(MTLSize)tg;
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)tg;
- (void)memoryBarrierWithScope:(NSUInteger)scope;
- (void)useResource:(id<MTLResource>)r usage:(NSUInteger)u;
@end
enum { MTLBarrierScopeBuffers = 1 };
enum { MTLResourceUsageRead = 1, MTLResourceUsageWrite = 2 };
@protocol MTLCommandBuffer <NSObject>
- (id<MTLComputeCommandEncoder>)computeCommandEncoder;
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)t;
- (void)commit;
- (void)waitUntilCompleted;
- (void)encodeWaitForEvent:(id<MTLEvent>)e value:(uint64_t)v;
- (void)encodeSignalEvent:(id<MTLEvent>)e value:(uint64_t)v;
- (void)addCompletedHandler:(void (^)(id<MTLCommandBuffer>))h;
@property(readonly) CFTimeInterval GPUStartTime;
@property(readonly) CFTimeInterval GPUEndTime;
@property(readonly) MTLCommandBufferStatus status;
@property(readonly) NSError* error;
@end
@protocol MTLCommandQueue <NSObject>
- (id<MTLCommandBuffer>)commandBuffer;
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences;
@end
@protocol MTLDevice <NSObject>
@property(readonly) NSString* name;
@property(readonly) uint64_t recommendedMaxWorkingSetSize;
@property(readonly) NSUInteger maxBufferLength;
@property(readonly) BOOL hasUnifiedMemory;
@property(readonly) NSUInteger maxThreadgroupMemoryLength;
@property(readonly) NSUInteger currentAllocatedSize;
- (BOOL)supportsFamily:(MTLGPUFamily)f;
- (id<MTLLibrary>)newLibraryWithSource:(NSString*)src options:(id)opts error:(NSError**)err;
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)f error:(NSError**)err;
- (id<MTLCommandQueue>)newCommandQueue;
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)l options:(MTLResourceOptions)o;
- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void*)p length:(NSUInteger)l options:(MTLResourceOptions)o deallocator:(void (^)(void*, NSUInteger))d;
- (id<MTLSharedEvent>)newSharedEvent;
@end
id<MTLDevice> MTLCreateSystemDefaultDevice(void);
