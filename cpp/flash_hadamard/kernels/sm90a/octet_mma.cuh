#pragma once

#include <type_traits>
#include <cuda_fp16.h>

namespace fhad::sm90a::octet_mma {

template<class T>
__device__ __forceinline__ float4 mma(unsigned a0,unsigned a1,unsigned a2,unsigned a3,
                                      unsigned b0,unsigned b1,float4 c) {
    float4 v;
    if constexpr (std::is_same_v<T,__half>)
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
            : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"f"(c.x),"f"(c.y),"f"(c.z),"f"(c.w));
    else
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
            : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"f"(c.x),"f"(c.y),"f"(c.z),"f"(c.w));
    return v;
}

__device__ __forceinline__ unsigned word(uint4 v,int j) {
    return j==0?v.x:j==1?v.y:j==2?v.z:v.w;
}

// H16 on bit 0 and the three axes supplied by the B fragment's t and
// k+8 coordinates. H8 on the remaining panel bits is register-local.
// MMA rows g,g+8 correspond to even/odd adjacent output channels.
template<class T,bool Norm>
__device__ __forceinline__ void rotate(const uint4 (&x)[4],const uint4 (&w)[4],float4 (&a)[8]) {
    int g=(threadIdx.x%32)/4,t=threadIdx.x%4;
    // For a raw unweighted group use 1/128 coefficients so even the H8
    // additions cannot overflow for full range BF16. Undo in epilogue.
    constexpr unsigned one = std::is_same_v<T, __half> ? 0x20002000u : 0x3c003c00u;
    unsigned s=(__popc(g&t)&1)*0x80008000u,s1=s^((g/4)*0x80008000u);
    #pragma unroll
    for(int p=0;p<8;p++) {
        unsigned u=(Norm?word(w[p/4],p%4):one)^s;
        unsigned v=(Norm?word(w[2+p/4],p%4):one)^s1;
        a[p]=mma<T>(u,u^0x80000000u,v,v^0x80000000u,word(x[p/4],p%4),word(x[p/4+2],p%4),make_float4(0,0,0,0));
    }
    #pragma unroll
    for(int bit=1;bit<8;bit*=2) {
        #pragma unroll
        for(int p=0;p<8;p++) if(!(bit&p)) {
            float4 v=a[p],w=a[p+bit];
            a[p]=make_float4(v.x+w.x,v.y+w.y,v.z+w.z,v.w+w.w);
            a[p+bit]=make_float4(v.x-w.x,v.y-w.y,v.z-w.z,v.w-w.w);
        }
    }
}

} // namespace fhad::sm90a::octet_mma
