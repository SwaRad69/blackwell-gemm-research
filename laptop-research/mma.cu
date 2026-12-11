// Compiled by NVRTC. No CUDA Toolkit headers or host compiler required.
struct HalfAccum { unsigned x, y; };
struct FloatAccum { float x, y, z, w; };

__device__ float unpack(unsigned bits) {
    float v;
    asm("cvt.f32.f16 %0,%1;" : "=f"(v) : "h"((unsigned short)bits));
    return v;
}
__device__ void init(HalfAccum &d, unsigned s) { d = {s,s}; }
__device__ void init(FloatAccum &d, unsigned s) {
    float v = unpack(s);
    d = {v,v,v,v};
}
__device__ void save(float *p, HalfAccum d) {
    p[0]=unpack(d.x); p[1]=unpack(d.x>>16);
    p[2]=unpack(d.y); p[3]=unpack(d.y>>16);
}
__device__ void save(float *p, FloatAccum d) {
    p[0]=d.x; p[1]=d.y; p[2]=d.z; p[3]=d.w;
}
__device__ void mma(HalfAccum &d, unsigned a, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1},{%2,%2,%2,%2},{%3,%3},{%0,%1};"
                 : "+r"(d.x), "+r"(d.y) : "r"(a), "r"(b));
}
__device__ void mma(FloatAccum &d, unsigned a, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
                 : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w) : "r"(a), "r"(b));
}
__device__ unsigned long long global_ns() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}
__device__ unsigned sm_id() {
    unsigned v;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(v));
    return v;
}

template<class Acc, int Chains>
__device__ __forceinline__ void run(const unsigned *args, float *out,
                                    unsigned long long *stamp, int loops) {
    unsigned a = args[0], b = args[1];
    Acc d[Chains];
    #pragma unroll
    for (int i=0; i<Chains; ++i) init(d[i], args[2+i]);
    unsigned long long c0=0, t0=0;
    unsigned sm0=0;
    __syncthreads();
    if (threadIdx.x == 0) { sm0=sm_id(); t0=global_ns(); c0=clock64(); }
    __syncthreads();
    #pragma unroll 1
    for (int loop=0; loop<loops; ++loop) {
        #pragma unroll
        for (int j=0; j<32; ++j) mma(d[j%Chains], a, b);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long c1=clock64(), t1=global_ns();
        auto *s = stamp + 6*blockIdx.x;
        s[0]=sm0; s[1]=sm_id(); s[2]=c0; s[3]=c1; s[4]=t0; s[5]=t1;
    }
    float *base = out + (blockIdx.x*blockDim.x+threadIdx.x)*Chains*4;
    #pragma unroll
    for (int i=0; i<Chains; ++i) save(base+4*i, d[i]);
}

#define ENTRY(TYPE, NAME, N) extern "C" __global__ void NAME##N( \
    const unsigned *args, float *out, unsigned long long *stamp, int loops) { \
    run<TYPE,N>(args,out,stamp,loops); }
#define PAIR(N) ENTRY(HalfAccum, half_, N) ENTRY(FloatAccum, single_, N)
PAIR(1)
PAIR(2)
PAIR(4)
PAIR(8)
