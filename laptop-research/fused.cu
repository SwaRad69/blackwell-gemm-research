// Dense row-major FP16 A, B, C. Fixed full tiles; host checks divisibility.
using hbits = unsigned short;
struct Stage {
    alignas(16) hbits a[64][40];
    alignas(16) hbits b[32][72];
};
__device__ void copy16(hbits *dst, const hbits *src) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::
                 "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ void fetch(Stage &s,const hbits *a,const hbits *b,int n,int k) {
    #pragma unroll
    for(int i=threadIdx.x;i<256;i+=128) {
        int ar=i/4, ac=(i%4)*8, br=i/8, bc=(i%8)*8;
        copy16(&s.a[ar][ac],a+ar*k+ac);
        copy16(&s.b[br][bc],b+br*n+bc);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ float widen(unsigned x) {
    float v;
    asm("cvt.f32.f16 %0,%1;" : "=f"(v) : "h"((hbits)x));
    return v;
}
__device__ hbits narrow(float x) {
    hbits v;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(v) : "f"(x));
    return v;
}
template<int Interval>
__device__ __forceinline__ void gemm(const hbits *a,const hbits *b,hbits *c,int n,int k,Stage *st) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int wr=32*(warp/2), wc=32*(warp%2);
    a+=blockIdx.y*64*k;
    b+=blockIdx.x*64;
    c+=blockIdx.y*64*n+blockIdx.x*64;
    float sum[2][4][4]={};
    unsigned part[2][4][2]={};
    fetch(st[0],a,b,n,k);
    for(int base=0;base<k;base+=32) {
        int cur=(base/32)%2;
        if(base+32<k) {
            fetch(st[1-cur],a+base+32,b+(base+32)*n,n,k);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        #pragma unroll
        for(int inner=0;inner<32;inner+=16) {
            unsigned af[2][4], bf[4][2];
            #pragma unroll
            for(int i=0;i<2;++i) {
                unsigned addr=__cvta_generic_to_shared(&st[cur].a[wr+16*i+lane%16][inner+8*(lane/16)]);
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                    : "=r"(af[i][0]),"=r"(af[i][1]),"=r"(af[i][2]),"=r"(af[i][3]) : "r"(addr));
            }
            #pragma unroll
            for(int j=0;j<4;++j) {
                unsigned addr=__cvta_generic_to_shared(&st[cur].b[inner+lane%16][wc+8*j]);
                asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
                    : "=r"(bf[j][0]),"=r"(bf[j][1]) : "r"(addr));
            }
            #pragma unroll
            for(int i=0;i<2;++i) {
                #pragma unroll
                for(int j=0;j<4;++j) {
                    auto &s=sum[i][j]; auto &p=part[i][j]; auto &x=af[i]; auto &y=bf[j];
                    if constexpr (Interval==0) {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
                            : "r"(x[0]),"r"(x[1]),"r"(x[2]),"r"(x[3]),"r"(y[0]),"r"(y[1]));
                    } else {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                            "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                            : "+r"(p[0]),"+r"(p[1])
                            : "r"(x[0]),"r"(x[1]),"r"(x[2]),"r"(x[3]),"r"(y[0]),"r"(y[1]));
                        if ((base+inner+16)%Interval==0) {
                            s[0]+=widen(p[0]); s[1]+=widen(p[0]>>16);
                            s[2]+=widen(p[1]); s[3]+=widen(p[1]>>16);
                            p[0]=p[1]=0;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<2;++i) {
        #pragma unroll
        for(int j=0;j<4;++j) {
            auto &s=sum[i][j];
            auto *dst=c+(wr+16*i+lane/4)*n+wc+8*j+2*(lane%4);
            dst[0]=narrow(s[0]); dst[1]=narrow(s[1]);
            dst[8*n]=narrow(s[2]); dst[8*n+1]=narrow(s[3]);
        }
    }
}
#define ENTRY(I) extern "C" __global__ void fused_##I(const hbits *a,const hbits *b,hbits *c,int n,int k) { \
    __shared__ Stage stages[2]; gemm<I>(a,b,c,n,k,stages); }
ENTRY(0)
ENTRY(16)
ENTRY(32)
ENTRY(64)
ENTRY(128)
ENTRY(256)
ENTRY(512)
ENTRY(1024)
