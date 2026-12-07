#pragma once

#include "mma_warp.cuh"

namespace fhad::sm90a {

template<class T>
__device__ __forceinline__ void unpack_pair(unsigned w, float& a, float& b) {
    if constexpr (std::is_same_v<T,__half>) {
        a = __half2float(__ushort_as_half(static_cast<unsigned short>(w)));
        b = __half2float(__ushort_as_half(static_cast<unsigned short>(w>>16)));
    } else {
        a = __uint_as_float(w << 16);
        b = __uint_as_float(w & 0xffff0000u);
    }
}

// Form a strided m16n8k16 B fragment out of four source rows. Each
// scalar within a low column is an independent transform of the high bits.
template<class T>
__device__ __forceinline__ void high_word(uint4 h, unsigned a, unsigned b, unsigned c, unsigned d,
                                          unsigned& w0, unsigned& w1, unsigned& w2, unsigned& w3) {
    QuadF lo=left_mma<T>(h,__byte_perm(a,b,0x5410),__byte_perm(c,d,0x5410));
    QuadF hi=left_mma<T>(h,__byte_perm(a,b,0x7632),__byte_perm(c,d,0x7632));
    w0=pack_rn<T>(lo.x,hi.x); w1=pack_rn<T>(lo.y,hi.y);
    w2=pack_rn<T>(lo.z,hi.z); w3=pack_rn<T>(lo.w,hi.w);
}

template<class T,int Low,int Warps>
__device__ __forceinline__ void stage_high16(const uint4* x,uint4* s) {
    constexpr int pitch=Low/8;
    int lane=threadIdx.x%32,g=lane/4,t=lane%4;
    uint4 h=h_fragment<T,true,false>(lane);
    for (int strip=threadIdx.x/32; strip<Low/64; strip+=Warps) {
        const uint4* src=x+(2*t)*pitch+strip*8+g;
        uint4 a=src[0], b=src[pitch], c=src[8*pitch], d=src[9*pitch];
        uint4 o0,o1,o2,o3;
        high_word<T>(h,a.x,b.x,c.x,d.x,o0.x,o1.x,o2.x,o3.x);
        high_word<T>(h,a.y,b.y,c.y,d.y,o0.y,o1.y,o2.y,o3.y);
        high_word<T>(h,a.z,b.z,c.z,d.z,o0.z,o1.z,o2.z,o3.z);
        high_word<T>(h,a.w,b.w,c.w,d.w,o0.w,o1.w,o2.w,o3.w);
        // D owns rows g,g+8 and adjacent output columns. XOR the low
        // vector bit with row parity for eight distinct bank groups per STS.
        int col=((strip*8+2*t) ^ (g&1));
        s[g*pitch+col]=o0; s[g*pitch+(col^1)]=o1;
        s[(g+8)*pitch+col]=o2; s[(g+8)*pitch+(col^1)]=o3;
    }
}

// Short native upper transform for bandwidth-sensitive L2-resident rows.
// Predivide before any packed add/sub so the whole radix stays in range.
template<class T> __device__ __forceinline__ unsigned packed_eighth(unsigned x) {
    unsigned d;
    if constexpr (std::is_same_v<T,__half>) asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(d) : "r"(x),"r"(0x30003000u));
    else asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(d) : "r"(x),"r"(0x3e003e00u));
    return d;
}
template<class T> __device__ __forceinline__ void packed_pair(unsigned& a,unsigned& b) {
    unsigned s,d;
    if constexpr (std::is_same_v<T,__half>) {
        asm("add.rn.f16x2 %0,%1,%2;" : "=r"(s) : "r"(a),"r"(b));
        asm("sub.rn.f16x2 %0,%1,%2;" : "=r"(d) : "r"(a),"r"(b));
    } else {
        asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(s) : "r"(a),"r"(b));
        asm("sub.rn.bf16x2 %0,%1,%2;" : "=r"(d) : "r"(a),"r"(b));
    }
    a=s; b=d;
}

template<class T,int Low,int Warps>
__device__ __forceinline__ void stage_packed8(const uint4* x,uint4* stage) {
    constexpr int pitch=Low/8;
    for (int col=threadIdx.x;col<pitch;col+=Warps*32) {
        uint4 p[8];
        #pragma unroll
        for (int i=0;i<8;++i) {
            uint4 a=x[i*pitch+col];
            p[i]=make_uint4(packed_eighth<T>(a.x),packed_eighth<T>(a.y),packed_eighth<T>(a.z),packed_eighth<T>(a.w));
        }
        #pragma unroll
        for (int bit=1;bit<8;bit*=2) {
            #pragma unroll
            for (int i=0;i<8;++i) if (!(i&bit)) {
                packed_pair<T>(p[i].x,p[i+bit].x); packed_pair<T>(p[i].y,p[i+bit].y);
                packed_pair<T>(p[i].z,p[i+bit].z); packed_pair<T>(p[i].w,p[i+bit].w);
            }
        }
        #pragma unroll
        for (int i=0;i<8;++i) stage[i*pitch+col]=p[i];
    }
}

// Tile the row as High contiguous slabs. Producer warp: a strip of 256
// columns across the slabs. Consumer warp: one complete slab. Both views
// access uint4 packets at unit lane stride, so no SMEM padding is needed.
template<class T, int High, int Low, int Warps>
__global__ __launch_bounds__(Warps*32) void slab_cta(const uint4* x, uint4* y, float scale) {
    extern __shared__ uint4 stage[];
    constexpr int pitch = Low/8;
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int64_t base = int64_t(blockIdx.x) * (High*pitch);
    // At Low=2048 this cuts producer register pressure enough to reside
    // two CTAs per SM. At Low=4096 the 128 KiB footprint precludes that,
    // and the unit-stride register producer is faster.
    constexpr bool high_tc = High==16 && Low==2048;
    if constexpr (high_tc) {
        stage_high16<T,Low,Warps>(x+base,stage);
    } else if constexpr (High==8 && Low==1024) {
        stage_packed8<T,Low,Warps>(x+base,stage);
    } else for (int strip = warp; strip < Low/256; strip += Warps) {
        int col = 32*strip + lane;
        float f[High][8];
        #pragma unroll
        for (int i=0; i<High; ++i) {
            uint4 p = x[base + i*pitch + col];
            unpack_pair<T>(p.x,f[i][0],f[i][1]); unpack_pair<T>(p.y,f[i][2],f[i][3]);
            unpack_pair<T>(p.z,f[i][4],f[i][5]); unpack_pair<T>(p.w,f[i][6],f[i][7]);
        }
        register_wht(f);
        #pragma unroll
        for (int i=0; i<High; ++i) stage[i*pitch+col] = pack_scaled<T>(f[i], 1.f/High);
    }
    // All global reads (including in-place inputs) precede any output store.
    __syncthreads();
    for (int row = warp; row < High; row += Warps) {
        int col = row*pitch + lane;
        int scol = high_tc ? (col ^ (row&1)) : col;
        warp_finish<T,Low>(stage + scol, y + base + col, scale);
    }
}

template<class T, int High, int Low, int Warps>
cudaError_t slabs(const HadamardPow2Desc& d, cudaStream_t stream) {
    constexpr int bytes = High*Low*sizeof(T);
    if constexpr (bytes > 48*1024) {
        auto err = cudaFuncSetAttribute(slab_cta<T,High,Low,Warps>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (err != cudaSuccess) return err;
    }
    slab_cta<T,High,Low,Warps><<<int(d.rows),Warps*32,bytes,stream>>>(
        static_cast<const uint4*>(d.x_ptr), static_cast<uint4*>(d.out_ptr), d.scale*(16.f*High));
    return cudaGetLastError();
}

} // namespace fhad::sm90a
