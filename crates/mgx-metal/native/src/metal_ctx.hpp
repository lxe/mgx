#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <objc/runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace mgx {

enum PsoId : uint32_t {
    // 00_common.metal
    PSO_EMBED_NORM_BF16 = 0,
    PSO_RMSNORM_BF16_GSUM,
    PSO_POSTNORM_RES_PRENORM_GSUM,
    PSO_SWIGLU_BF16_GSUM,
    PSO_CAPTURE_TAP_BF16,
    PSO_COMPACT_TREE_TAPS,
    PSO_COMPACT_TREE_KV_BF16,

    // 01_fq4_gemm.metal
    PSO_REPACK_FQ4_TO_NAX,
    PSO_FQ4_GEMV_M1,
    PSO_FQ4_GEMV_M1_G6,
    PSO_FQ4_GEMV_M2,
    PSO_FQ4_GEMV_M3,
    PSO_FQ4_GEMV_M4,
    PSO_FQ4_GEMM_NAX_REG_16x32,
    PSO_FQ4_GEMM_NAX_REG_16x32_G6,
    PSO_FQ4_GEMM_NAX_REG_16x32_SK,
    PSO_FQ4_GEMM_NAX_REG_32x32,
    PSO_FQ4_GEMM_NAX_REG_32x32_G6,
    PSO_FQ4_GEMM_NAX_REG_32x32_SK,
    PSO_FQ4_GEMM_NAX_REG_32x32_PREFILL,
    PSO_FQ4_GEMM_NAX_REG_32x32_PREFILL_G3,
    PSO_FQ4_GEMM_NAX_32x128_BK64,
    PSO_FQ4_GEMM_NAX_32x128_BK64_SK,
    PSO_FQ4_GEMM_NAX_64x128_BK64,
    PSO_REDUCE_SPLITK_BF16,
    PSO_FQ4_LM_HEAD_GEMV_TOPK,
    PSO_FQ4_LM_HEAD_NAX_REG_16x32_TOPK,
    PSO_FQ4_LM_HEAD_NAX_REG_32x32_TOPK,
    PSO_TOPK64_STAGE2,

    // 02_attention.metal
    PSO_QK_NORM_ROPE_KV_WRITE_BF16,
    PSO_ATTN_GQA16_NAX_SPLITKV_M16,
    PSO_ATTN_MERGE_GATE_BF16_GSUM,
    PSO_ATTN_GQA16_NAX_PREFILL,
    PSO_ATTN_GQA16_NAX_SPLITKV,

    // 03_dflash2.metal
    PSO_DF_INIT_BLOCK_RES,
    PSO_DF_RMSNORM_BF16,
    PSO_DF_BF16_GSUM_ONLY,
    PSO_DF_BF16_GEMM_NAX_16x64_F32,
    PSO_DF_CONV_PREPARE_BF16_GSUM,
    PSO_DF_CONV_FINISH_ADD_RMSNORM,
    PSO_DF_CTX_KV_WRITE_BF16,
    PSO_DF_BLOCK_QK_NORM_ROPE_BF16,
    PSO_DF_BIDIR_ATTN_SPLITKV,
    PSO_DF_ATTN_MERGE_BF16_GSUM,
    PSO_DF_SELECTOR_SCORES,

    // 04_vision.metal
    PSO_VIS_BF16_GEMM_NAX_64x64,
    PSO_VIS_ADD_POS_LN_PRE_WIN,
    PSO_VIS_LAYERNORM_BF16,
    PSO_VIS_QKV_ROPE_TRANSPOSE,
    PSO_VIS_ATTN_NAX_HD96,
    PSO_VIS_REV_LN_POST_SHUFFLE,

    // 05_engram.metal
    PSO_ENGRAM_NORM_BF16,
    PSO_ENGRAM_BF16_GEMV,
    PSO_ENGRAM_BF16_GEMM_NAX,
    PSO_ENGRAM_GATE_ADD_PRENORM_GSUM,

    PSO_COUNT
};

static const char* kPsoNames[PSO_COUNT] = {
    "embed_norm_bf16",
    "rmsnorm_bf16_gsum",
    "postnorm_res_prenorm_gsum",
    "swiglu_bf16_gsum",
    "capture_tap_bf16",
    "compact_tree_taps",
    "compact_tree_kv_bf16",

    "repack_fq4_to_nax",
    "fq4_gemv_m1",
    "fq4_gemv_m1_g6",
    "fq4_gemv_m2",
    "fq4_gemv_m3",
    "fq4_gemv_m4",
    "fq4_gemm_nax_reg_16x32",
    "fq4_gemm_nax_reg_16x32_g6",
    "fq4_gemm_nax_reg_16x32_sk",
    "fq4_gemm_nax_reg_32x32",
    "fq4_gemm_nax_reg_32x32_g6",
    "fq4_gemm_nax_reg_32x32_sk",
    "fq4_gemm_nax_reg_32x32_prefill",
    "fq4_gemm_nax_reg_32x32_prefill_g3",
    "fq4_gemm_nax_32x128_bk64",
    "fq4_gemm_nax_32x128_bk64_sk",
    "fq4_gemm_nax_64x128_bk64",
    "reduce_splitk_bf16",
    "fq4_lm_head_gemv_topk",
    "fq4_lm_head_nax_reg_16x32_topk",
    "fq4_lm_head_nax_reg_32x32_topk",
    "topk64_stage2",

    "qk_norm_rope_kv_write_bf16",
    "attn_gqa16_nax_splitkv_m16",
    "attn_merge_gate_bf16_gsum",
    "attn_gqa16_nax_prefill",
    "attn_gqa16_nax_splitkv",

    "dflash_init_block_res",
    "dflash_rmsnorm_bf16",
    "dflash_bf16_gsum_only",
    "dflash_bf16_gemm_nax_16x64_f32",
    "dflash_conv_prepare_bf16_gsum",
    "dflash_conv_finish_add_rmsnorm",
    "dflash_ctx_kv_write_bf16",
    "dflash_block_qk_norm_rope_bf16",
    "dflash_bidir_attn_splitkv",
    "dflash_attn_merge_bf16_gsum",
    "dflash_selector_scores",

    "vis_bf16_gemm_nax_64x64",
    "vis_add_pos_ln_pre_window_perm",
    "vis_layernorm_bf16",
    "vis_qkv_rope_transpose",
    "vis_attn_nax_hd96",
    "vis_reverse_ln_post_shuffle",

    "engram_norm_bf16",
    "engram_bf16_gemv",
    "engram_bf16_gemm_nax",
    "engram_gate_add_prenorm_gsum",
};

struct MetalCtx {
    id<MTLDevice>        device = nil;
    id<MTLCommandQueue>  queue  = nil;
    id<MTLLibrary>       lib    = nil;
    id<MTLBinaryArchive> bin_archive = nil;
    std::string          cache_path;

    id<MTLComputePipelineState> psos[PSO_COUNT];
    std::vector<id<MTLBuffer>>  resident_bufs;
    id<MTLResidencySet>         res_set = nil;
    id<MTLBuffer>               keepalive_buf = nil;
    dispatch_source_t           keepalive_timer = nil;

    // Direct C IMP dispatch pointers (zero objc_msgSend / ARC overhead!)
    using SetPsoFn   = void (*)(__unsafe_unretained id, SEL, __unsafe_unretained id);
    using SetBufFn   = void (*)(__unsafe_unretained id, SEL, __unsafe_unretained id, NSUInteger, NSUInteger);
    using SetBytesFn = void (*)(__unsafe_unretained id, SEL, const void*, NSUInteger, NSUInteger);
    using DispTgFn   = void (*)(__unsafe_unretained id, SEL, MTLSize, MTLSize);
    using BarrierFn  = void (*)(__unsafe_unretained id, SEL, MTLBarrierScope);

    SetPsoFn   fn_set_pso   = nullptr; SEL sel_set_pso   = nullptr;
    SetBufFn   fn_set_buf   = nullptr; SEL sel_set_buf   = nullptr;
    SetBytesFn fn_set_bytes = nullptr; SEL sel_set_bytes = nullptr;
    DispTgFn   fn_disp_tg   = nullptr; SEL sel_disp_tg   = nullptr;
    BarrierFn  fn_barrier   = nullptr; SEL sel_barrier   = nullptr;

    ~MetalCtx() {
        if (keepalive_timer) dispatch_source_cancel(keepalive_timer);
        if (res_set) [res_set endResidency];
    }

    bool init(const char* shader_src, const char* cache_dir) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "[mgx-metal] No Metal GPU device found\n");
            return false;
        }
        queue = [device newCommandQueue];
        std::fprintf(stderr, "[mgx-metal] GPU: %s | WorkingSet: %.1f GiB | MaxBuf: %.1f GiB\n",
                     [[device name] UTF8String],
                     double([device recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0),
                     double([device maxBufferLength]) / (1024.0 * 1024.0 * 1024.0));

        std::string src(shader_src);
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 1); // Metal 4.1 + NAX!
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        lib = [device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                   options:opts
                                     error:&err];
        if (!lib) {
            std::fprintf(stderr, "[mgx-metal] Metal 4.1 compile failed:\n%s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        if (cache_dir && cache_dir[0] != '\0') {
            NSString* cdir = [NSString stringWithUTF8String:cache_dir];
            [[NSFileManager defaultManager] createDirectoryAtPath:cdir
                                      withIntermediateDirectories:YES
                                                       attributes:nil
                                                            error:nil];
            uint64_t h = 14695981039346656037ULL;
            for (unsigned char c : src) {
                h ^= c;
                h *= 1099511628211ULL;
            }
            char buf[64];
            std::snprintf(buf, sizeof(buf), "/mgx_pso_41_%016llx.metallib", (unsigned long long)h);
            cache_path = std::string(cache_dir) + buf;
            MTLBinaryArchiveDescriptor* bd = [MTLBinaryArchiveDescriptor new];
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cache_path.c_str()]];
            if ([[NSFileManager defaultManager] fileExistsAtPath:url.path]) {
                bd.url = url;
            }
            bin_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
        }

        // Capture direct C IMP function pointers once from a concurrent encoder
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            Class cls = [enc class];
            sel_set_pso   = @selector(setComputePipelineState:);
            sel_set_buf   = @selector(setBuffer:offset:atIndex:);
            sel_set_bytes = @selector(setBytes:length:atIndex:);
            sel_disp_tg   = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
            sel_barrier   = @selector(memoryBarrierWithScope:);
            fn_set_pso   = (SetPsoFn)class_getMethodImplementation(cls, sel_set_pso);
            fn_set_buf   = (SetBufFn)class_getMethodImplementation(cls, sel_set_buf);
            fn_set_bytes = (SetBytesFn)class_getMethodImplementation(cls, sel_set_bytes);
            fn_disp_tg   = (DispTgFn)class_getMethodImplementation(cls, sel_disp_tg);
            fn_barrier   = (BarrierFn)class_getMethodImplementation(cls, sel_barrier);
            [enc endEncoding];
        }

        // Parallel PSO compilation across CPU cores via dispatch_apply!
        __block bool ok = true;
        __block bool dirty = false;
        dispatch_queue_t lock_q = dispatch_queue_create("mgx.pso.archive", DISPATCH_QUEUE_SERIAL);
        dispatch_apply(PSO_COUNT, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            @autoreleasepool {
                NSString* fn_name = [NSString stringWithUTF8String:kPsoNames[i]];
                id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
                if (!fn) {
                    std::fprintf(stderr, "[mgx-metal] Missing shader function: %s\n", kPsoNames[i]);
                    ok = false;
                    return;
                }
                MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
                desc.computeFunction = fn;
                desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                if (bin_archive) desc.binaryArchives = @[bin_archive];
                NSError* perr = nil;
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithDescriptor:desc
                                                                                        options:MTLPipelineOptionNone
                                                                                     reflection:nil
                                                                                          error:&perr];
                if (!pso) {
                    std::fprintf(stderr, "[mgx-metal] PSO failed for %s: %s\n",
                                 kPsoNames[i], perr ? [[perr localizedDescription] UTF8String] : "unknown");
                    ok = false;
                    return;
                }
                psos[i] = pso;
                if (bin_archive) {
                    dispatch_sync(lock_q, ^{
                        NSError* aerr = nil;
                        if ([bin_archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                            dirty = true;
                        }
                    });
                }
            }
        });
        if (!ok) return false;
        if (bin_archive && dirty && !cache_path.empty()) {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cache_path.c_str()]];
            [bin_archive serializeToURL:url error:&err];
        }
        std::fprintf(stderr, "[mgx-metal] Ready: %u Metal 4.1 NAX PSOs\n", PSO_COUNT);
        return true;
    }

    // Transient staging buffer (NOT added to MTLResidencySet — zero double-pinning!)
    id<MTLBuffer> alloc_staging(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        return [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
    }

    // Shared CPU/GPU unified-memory buffer (default hazard tracking!)
    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        id<MTLBuffer> b = [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        resident_bufs.push_back(b);
        return b;
    }

    // Immutable read-only weight buffer (StorageModePrivate + HazardTrackingModeUntracked!)
    id<MTLBuffer> alloc_private_ro(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        id<MTLBuffer> b = [device newBufferWithLength:aligned
                                              options:(MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked)];
        resident_bufs.push_back(b);
        return b;
    }

    // Mutable GPU-only scratch / KV buffer (default hazard tracking — NEVER Untracked on RW!)
    id<MTLBuffer> alloc_private_rw(size_t bytes) {
        size_t aligned = (std::max<size_t>(bytes, 16) + 255ULL) & ~255ULL;
        id<MTLBuffer> b = [device newBufferWithLength:aligned options:MTLResourceStorageModePrivate];
        resident_bufs.push_back(b);
        return b;
    }

    // Upload host bytes into an immutable StorageModePrivate buffer via transient staging blit.
    id<MTLBuffer> upload_private_ro(const void* data, size_t bytes) {
        id<MTLBuffer> dst = alloc_private_ro(bytes);
        if (!dst) return nil;
        @autoreleasepool {
            id<MTLBuffer> stg = alloc_staging(bytes);
            std::memcpy([stg contents], data, bytes);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:stg sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        return dst;
    }

    // Upload & GPU-repack row-major FQ4 qw[N, K/8] -> M5-NAX-native qw_nax[N/32, K/256, 8, 32] uint4
    // Directly from transient staging buffer into StorageModePrivate -> 0 B extra resident RAM!
    id<MTLBuffer> upload_fq4_nax(const uint32_t* qw_src, uint32_t N, uint32_t K) {
        size_t bytes = size_t(N) * size_t(K / 8u) * 4u;
        id<MTLBuffer> dst = alloc_private_ro(bytes);
        if (!dst) return nil;
        @autoreleasepool {
            id<MTLBuffer> stg = alloc_staging(bytes);
            std::memcpy([stg contents], qw_src, bytes);
            struct { uint32_t n; uint32_t k; } rp{N, K};
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psos[PSO_REPACK_FQ4_TO_NAX]];
            [enc setBuffer:stg offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(N / 32u, K / 256u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        return dst;
    }

    bool commit_residency() {
        if (res_set) {
            [res_set endResidency];
            res_set = nil;
        }
        if (!keepalive_buf) {
            keepalive_buf = alloc_private_rw(256);
        }
        MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
        rd.label = @"mgx_residency";
        rd.initialCapacity = resident_bufs.size() + 8;
        NSError* err = nil;
        res_set = [device newResidencySetWithDescriptor:rd error:&err];
        if (!res_set) {
            std::fprintf(stderr, "[mgx-metal] MTLResidencySet failed: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        for (id<MTLBuffer> b : resident_bufs) {
            if (b) [res_set addAllocation:b];
        }
        [res_set commit];
        [res_set requestResidency];
        [queue addResidencySet:res_set];

        // 750 ms GCD keepalive prevents macOS AGX idle page demotion!
        if (!keepalive_timer) {
            keepalive_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
                                                     dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
            dispatch_source_set_timer(keepalive_timer,
                                      dispatch_time(DISPATCH_TIME_NOW, 750 * NSEC_PER_MSEC),
                                      750 * NSEC_PER_MSEC,
                                      100 * NSEC_PER_MSEC);
            id<MTLCommandQueue> q = queue;
            id<MTLBuffer> kb = keepalive_buf;
            dispatch_source_set_event_handler(keepalive_timer, ^{
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl fillBuffer:kb range:NSMakeRange(0, 64) value:0];
                    [bl endEncoding];
                    [cb commit];
                }
            });
            dispatch_resume(keepalive_timer);
        }
        return true;
    }

    // Direct C IMP hot-path encoder helpers
    inline void set_pso(__unsafe_unretained id<MTLComputeCommandEncoder> enc, PsoId id) const {
        fn_set_pso(enc, sel_set_pso, psos[id]);
    }
    inline void set_buf(__unsafe_unretained id<MTLComputeCommandEncoder> enc,
                        __unsafe_unretained id<MTLBuffer> buf, NSUInteger off, NSUInteger idx) const {
        fn_set_buf(enc, sel_set_buf, buf, off, idx);
    }
    inline void set_bytes(__unsafe_unretained id<MTLComputeCommandEncoder> enc,
                          const void* ptr, NSUInteger len, NSUInteger idx) const {
        fn_set_bytes(enc, sel_set_bytes, ptr, len, idx);
    }
    inline void disp_tg(__unsafe_unretained id<MTLComputeCommandEncoder> enc,
                        MTLSize grid, MTLSize tg) const {
        fn_disp_tg(enc, sel_disp_tg, grid, tg);
    }
    inline void barrier(__unsafe_unretained id<MTLComputeCommandEncoder> enc) const {
        fn_barrier(enc, sel_barrier, MTLBarrierScopeBuffers);
    }
};

} // namespace mgx
