// Milestone 2 harness: run the fused Metal qlinear (Rademacher + blockwise Hadamard + Butterfly plate +
// fused 3/4-bit dequant matvec) on real modules of a mapped .ecqf/.hsos3 and write the outputs for
// comparison against the numpy reference (python/tests/m2_compare.py).
//
//   ecq_m2 JOB.json
//   JOB = {"model": path, "metallib": path, "time_iters": n,
//          "cases": [{"module": name, "x": f32 file, "n_tokens": n, "theta": f32 file or null, "y": out file,
//                     "fast": optional bool (opt-in --fast-prefill GEMM)}]}
#include "ecq_core.h"

#include <cstdio>
#include <vector>

using namespace ecq;

static NSData* read_file(NSString* p) {
    NSData* d = [NSData dataWithContentsOfFile:p];
    if (!d) {
        fprintf(stderr, "cannot read %s\n", p.UTF8String);
        exit(2);
    }
    return d;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc != 2) {
            fprintf(stderr, "usage: ecq_m2 JOB.json\n");
            return 2;
        }
        NSDictionary* job = [NSJSONSerialization JSONObjectWithData:read_file(@(argv[1])) options:0 error:nil];
        if (!job) { fprintf(stderr, "bad job json\n"); return 2; }
        std::string err;
        Gpu g;
        NSString* lib = job[@"metallib"];
        if (!g.init(lib ? lib.UTF8String : default_metallib_path(), err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        double t0 = now_seconds();
        Model m;
        if (!m.open([job[@"model"] UTF8String], g.dev, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        printf("device        %s, maxBufferLength %.2f GiB, page %d\n", g.dev.name.UTF8String,
               g.dev.maxBufferLength / 1073741824.0, getpagesize());
        printf("model         %s (%s), %.2f GiB mapped in %zu no-copy window(s), open %.3f s\n",
               [job[@"model"] UTF8String], m.kind.c_str(), m.file_size / 1073741824.0, m.window_count(),
               now_seconds() - t0);
        int iters = job[@"time_iters"] ? [job[@"time_iters"] intValue] : 0;
        QScratch s;
        for (NSDictionary* c in job[@"cases"]) {
            QLinear q;
            if (!resolve_qlinear(m, g, [c[@"module"] UTF8String], q, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
            uint32_t nt = [c[@"n_tokens"] unsignedIntValue];
            const bool fast = [c[@"fast"] boolValue];
            NSData* xd = read_file(c[@"x"]);
            if (xd.length != (size_t)nt * q.in * 4) { fprintf(stderr, "x size mismatch for %s\n", q.name.c_str()); return 1; }
            id th = c[@"theta"];
            if (th && th != [NSNull null]) {
                NSData* td = read_file(th);
                size_t expect = q.strides.size() * (q.in / 2) * 4;
                if (!q.has_plate || td.length != expect) { fprintf(stderr, "theta size mismatch for %s\n", q.name.c_str()); return 1; }
                q.theta_override = [g.dev newBufferWithBytes:td.bytes length:td.length options:MTLResourceStorageModeShared];
                const float* tv = (const float*)td.bytes;
                q.plate_active = false;
                for (size_t i = 0; i < td.length / 4; ++i) if (tv[i] != 0.0f) { q.plate_active = true; break; }
            }
            id<MTLBuffer> xb = [g.dev newBufferWithBytes:xd.bytes length:xd.length options:MTLResourceStorageModeShared];
            id<MTLBuffer> yb = [g.dev newBufferWithLength:(size_t)nt * q.out * 4 options:MTLResourceStorageModeShared];
            s.ensure(g.dev, nt, q.in);

            id<MTLCommandBuffer> cb = [g.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_qlinear(g, enc, q, s, xb, 0, yb, 0, nt, false, fast);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.description.UTF8String); return 1; }
            [[NSData dataWithBytes:yb.contents length:yb.length] writeToFile:c[@"y"] atomically:YES];

            double gpu_ms = 0;
            if (iters > 0) {
                id<MTLCommandBuffer> tb = [g.queue commandBuffer];
                id<MTLComputeCommandEncoder> te = [tb computeCommandEncoder];
                for (int i = 0; i < iters; ++i) encode_qlinear(g, te, q, s, xb, 0, yb, 0, nt, false, fast);
                [te endEncoding];
                [tb commit];
                [tb waitUntilCompleted];
                gpu_ms = (tb.GPUEndTime - tb.GPUStartTime) * 1e3 / iters;
            }
            double wbytes = (double)m.tensor([m.module(q.name)[@"qweight"] UTF8String]).nbytes +
                            2.0 * m.tensor([m.module(q.name)[@"scales"] UTF8String]).nbytes;
            printf("case          %-44s %u-bit %5ux%-5u tokens %u plate %s%s", q.name.c_str(), q.bits, q.out, q.in, nt,
                   q.plate_active ? "ON " : "off", fast ? " fast" : "");
            if (iters > 0) printf("  %.3f ms/call  %.1f GB/s", gpu_ms, wbytes / (gpu_ms * 1e-3) / 1e9);
            printf("\n");
        }
        printf("peak RSS      %.1f MiB\n", peak_rss_bytes() / 1048576.0);
    }
    return 0;
}
