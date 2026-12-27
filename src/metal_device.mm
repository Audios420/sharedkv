// Metal backend. Builds for macOS and iOS; compile with -fobjc-arc.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "sharedkv.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace skv {
namespace {
struct MetalBuffer : Buffer { id<MTLBuffer> b; };

struct MetalDevice : Device {
    id<MTLDevice> dev; id<MTLCommandQueue> queue; id<MTLLibrary> lib;
    id<MTLCommandBuffer> cmd; id<MTLComputeCommandEncoder> enc;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> * pipes;
    std::string dev_name;

    explicit MetalDevice(const std::string & dir) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error("sharedkv: no Metal device");
        dev_name = dev.name.UTF8String;
        queue = [dev newCommandQueue];
        pipes = [NSMutableDictionary new];
        NSError * err = nil;
        NSMutableString * src = [NSMutableString new];
        for (const char * f : { "/skv_params.h", "/sharedkv.metal" }) {
            NSString * s = [NSString stringWithContentsOfFile:@((dir + f).c_str()) encoding:NSUTF8StringEncoding error:&err];
            if (!s) throw std::runtime_error("sharedkv: cannot read " + dir + f);
            [src appendString:s];
        }
        MTLCompileOptions * opt = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opt.fastMathEnabled = NO;     // the kernels rely on infinities
#pragma clang diagnostic pop
        lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) throw std::runtime_error(std::string("sharedkv: shader error: ") + err.localizedDescription.UTF8String);
    }
    const char * name() const override { return dev_name.c_str(); }

    BufferP alloc(size_t n, const void * init) override {
        auto r = std::make_shared<MetalBuffer>();
        r->b = [dev newBufferWithLength:std::max<size_t>(n, 16) options:MTLResourceStorageModeShared];
        if (!r->b) throw std::runtime_error("sharedkv: out of GPU memory");
        r->ptr = r->b.contents; r->size = n;
        if (init) memcpy(r->ptr, init, n);
        return r;
    }
    id<MTLComputePipelineState> pipe(const char * k) {
        NSString * key = @(k);
        id<MTLComputePipelineState> p = pipes[key];
        if (p) return p;
        NSError * err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:key];
        if (fn) p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) throw std::runtime_error(std::string("sharedkv: cannot build kernel ") + k);
        pipes[key] = p;
        return p;
    }
    void dispatch(const char * k, const std::vector<Buffer *> & bufs, const SkvParams & p, uint x, uint y, uint z) override {
        id<MTLComputePipelineState> ps = pipe(k);
        if (!enc) {                    // default encoders are serial: each dispatch sees earlier writes
            cmd = [queue commandBuffer];
            enc = [cmd computeCommandEncoder];
        }
        [enc setComputePipelineState:ps];
        NSUInteger i = 0;
        for (Buffer * b : bufs) [enc setBuffer:static_cast<MetalBuffer *>(b)->b offset:0 atIndex:i++];
        [enc setBytes:&p length:sizeof(p) atIndex:i];
        const NSUInteger w = std::min<NSUInteger>(ps.threadExecutionWidth, x);
        const NSUInteger h = std::min<NSUInteger>(ps.maxTotalThreadsPerThreadgroup / w, y);
        [enc dispatchThreads:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
    }
    void finish() override {
        if (!enc) return;
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        NSError * e = cmd.error;
        const bool ok = cmd.status == MTLCommandBufferStatusCompleted;
        enc = nil; cmd = nil;
        if (!ok) throw std::runtime_error(std::string("sharedkv: GPU error: ") + (e ? e.localizedDescription.UTF8String : "unknown"));
    }
    ~MetalDevice() override { if (enc) [enc endEncoding]; }
};
}
std::unique_ptr<Device> make_metal_device(const std::string & dir) { return std::unique_ptr<Device>(new MetalDevice(dir)); }
}
