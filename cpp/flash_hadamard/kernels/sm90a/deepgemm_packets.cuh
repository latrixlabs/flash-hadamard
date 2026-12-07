#pragma once

#include "group_quant.cuh"
#include "launch_utils.cuh"
#include "block_fp4.cuh"
#include <type_traits>
#include <cooperative_groups.h>

namespace fhad::sm90a::deepgemm {

enum Flags { Add=1, H128=2, UE8=4 };

template<class T>
__device__ __forceinline__ unsigned add2(unsigned a,unsigned b) {
    unsigned c;
    if constexpr (std::is_same_v<T,__half>) asm("add.rn.f16x2 %0,%1,%2;" : "=r"(c) : "r"(a),"r"(b));
    else asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(c) : "r"(a),"r"(b));
    return c;
}

template<class T>
__device__ __forceinline__ float2 floats(unsigned a) {
    if constexpr (std::is_same_v<T,__half>) return make_float2(__half2float(__ushort_as_half(a)), __half2float(__ushort_as_half(a>>16)));
    else return make_float2(__uint_as_float(a<<16),__uint_as_float(a&0xffff0000u));
}

template<class T>
__device__ __forceinline__ double4 values(uint2 v) {
    float2 a=floats<T>(v.x), b=floats<T>(v.y);
    return make_double4(a.x,a.y,b.x,b.y);
}

// B is a lane's four consecutive elements. With g=lane/4,t=lane%4,
// B[k=t+4*i,n=g] has logical column bits [i0,i1,t0,t1,g0,g1,g2].
// A1 is H16 with row bits permuted: m encodes [y0,y2,y3,y1]. A2 is
// block diagonal on the high bit of k and applies H8 on the remaining
// three bits. D1 can thus go straight into B2 without any shuffles and
// D2 is back in canonical lane-packet order. No low-precision rounding.
__device__ __forceinline__ double4 transform(double4 x,double s,double u) {
    double4 a,d;
    asm("mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 "
        "{%0,%1,%2,%3},{%4,%4,%5,%5,%4,%6,%5,%7},{%8,%9,%10,%11},{%12,%12,%12,%12};"
        : "=d"(a.x),"=d"(a.y),"=d"(a.z),"=d"(a.w)
        : "d"(s),"d"(u),"d"(-s),"d"(-u),"d"(x.x),"d"(x.y),"d"(x.z),"d"(x.w),"d"(0.));
    asm("mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 "
        "{%0,%1,%2,%3},{%4,%10,%5,%10,%10,%4,%10,%5},{%6,%7,%8,%9},{%10,%10,%10,%10};"
        : "=d"(d.x),"=d"(d.y),"=d"(d.z),"=d"(d.w)
        : "d"(s),"d"(u),"d"(a.x),"d"(a.y),"d"(a.z),"d"(a.w),"d"(0.));
    return d;
}

__device__ __forceinline__ double peak128(double4 v) {
    // Two full-warp REDUX operations compare all bits of positive binary64.
    double a[4]={v.x,v.y,v.z,v.w}; unsigned hi[4], top=0, lo=0;
    #pragma unroll
    for (int j=0;j<4;j++) { hi[j]=unsigned(__double2hiint(a[j]))&0x7fffffffu; top=max(top,hi[j]); }
    top=__reduce_max_sync(~0u,top);
    #pragma unroll
    for (int j=0;j<4;j++) lo=max(lo,(hi[j]==top)?unsigned(__double2loint(a[j])):0u);
    return __hiloint2double(top,__reduce_max_sync(~0u,lo));
}

__device__ __forceinline__ unsigned exponent448(double a) {
    unsigned h=unsigned(__double2hiint(a)),m=h&0xfffffu;
    int e=int(h>>20)-1023+127-8+(m>0xc0000 || (m==0xc0000 && __double2loint(a)!=0));
    return a==0. ? 0 : unsigned(max(1,min(254,e)));
}

template<int F>
__device__ __forceinline__ unsigned finish_group(const RmsNormHadamardQuantDesc& d,int64_t row,int q,double4 v,double peak,double fac) {
    double a=peak*fac, mul; unsigned scale;
    if constexpr (F&UE8) {
        scale=exponent448(a);
        mul=scale ? fac*__hiloint2double((1150-int(scale))<<20,0) : 0.;
    } else {
        float sc=fmaxf(float(a*(1./448.)),1e-12f);
        scale=__float_as_uint(sc);
        // sc is a positive float, so its reciprocal is a normal double.
        // Refine before f64 -> f32 -> e4m3 rounding.
        double den=double(sc), inv;
        asm("rcp.approx.ftz.f64 %0,%1;" : "=d"(inv) : "d"(den));
        mul=fac*fma(fma(-den,inv,1.),inv,inv);
    }
    unsigned ab=fp8_pair(float(v.x*mul),float(v.y*mul)),cd=fp8_pair(float(v.z*mul),float(v.w*mul));
    auto* dst=static_cast<uint8_t*>(d.out_ptr)+row*d.out_row_stride;
    reinterpret_cast<unsigned*>(dst)[q]=ab|(cd<<16);
    return scale;
}

template<class T,int F,bool Norm>
__device__ __forceinline__ double4 weighted_dots(const RmsNormHadamardQuantDesc& d,int q,double4 v) {
    if constexpr (Norm) {
        double4 w=values<T>(static_cast<const uint2*>(d.norm_weight_ptr)[q]);
        v.x*=w.x; v.y*=w.y; v.z*=w.z; v.w*=w.w;
    }
    if constexpr (F&H128) {
        int r=(threadIdx.x&31)>>2,t=threadIdx.x&3;
        double s=(__popc((r>>1)&t)&1)?-1.:1.;
        v=transform(v,s,(r&1)?-s:s);
    }
    return v;
}

template<class T,int F,bool Norm>
__device__ __forceinline__ unsigned quant_group(const RmsNormHadamardQuantDesc& d,int64_t row,int g,uint2 h,double fac) {
    int q=g*32+(threadIdx.x&31);
    auto v=weighted_dots<T,F,Norm>(d,q,values<T>(h));
    return finish_group<F>(d,row,q,v,peak128(v),fac);
}

template<int F>
__device__ __forceinline__ void scale_pair(const RmsNormHadamardQuantDesc& d,int64_t row,int g,unsigned s0,unsigned s1) {
    if (threadIdx.x&31) return;
    if constexpr (F&UE8) {
        unsigned pair=s0|(s1<<8);
        auto* dst=static_cast<unsigned*>(d.scales_ptr)+int64_t(g/4)*d.scale_stride+row;
        // Each warp owns an aligned halfword (or the entire tail word).
        if (!(g&2) && g+2==d.dim/128) *dst=pair;
        else reinterpret_cast<uint16_t*>(dst)[(g>>1)&1]=uint16_t(pair);
    } else {
        auto* dst=static_cast<float*>(d.scales_ptr)+int64_t(g)*d.scale_stride+row;
        dst[0]=__uint_as_float(s0); dst[d.scale_stride]=__uint_as_float(s1);
    }
}

template<class T,int F>
__device__ __forceinline__ uint4 read_pair(const RmsNormHadamardQuantDesc& d,int64_t row,int p) {
    int q=p+(p&~31);
    auto* x=reinterpret_cast<const uint2*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride)+q;
    uint2 a=x[0],b=x[32];
    if constexpr (F&Add) {
        auto* r=reinterpret_cast<const uint2*>(static_cast<const T*>(d.residual_ptr)+row*d.residual_row_stride)+q;
        auto* y=reinterpret_cast<uint2*>(static_cast<T*>(d.residual_out_ptr)+row*d.residual_out_row_stride)+q;
        uint2 c=r[0],e=r[32];
        a=make_uint2(add2<T>(a.x,c.x),add2<T>(a.y,c.y)); b=make_uint2(add2<T>(b.x,e.x),add2<T>(b.y,e.y));
        y[0]=a; y[32]=b;
    }
    return make_uint4(a.x,a.y,b.x,b.y);
}

template<class T>
__device__ __forceinline__ double squares(uint4 h,double sum) {
    double4 a=values<T>(make_uint2(h.x,h.y)),b=values<T>(make_uint2(h.z,h.w));
    sum=fma(a.x,a.x,sum); sum=fma(a.y,a.y,sum); sum=fma(a.z,a.z,sum); sum=fma(a.w,a.w,sum);
    sum=fma(b.x,b.x,sum); sum=fma(b.y,b.y,sum); sum=fma(b.z,b.z,sum); return fma(b.w,b.w,sum);
}

__device__ __forceinline__ double warp_sum(double x) {
    #pragma unroll
    for (int s=16;s>0;s>>=1) x+=__shfl_down_sync(~0u,x,s);
    return x;
}

// Split a row across a cluster. Only the true row reduction crosses
// ranks. The independent weighted Walsh and group maximum use registers
// while the arrive/wait barrier is in flight.
template<class T,int F,int R,int W,int P>
__global__ void __cluster_dims__(R,1,1) __launch_bounds__(W*32) cluster_packets(
        const __grid_constant__ RmsNormHadamardQuantDesc d) {
    static_assert((F&H128) && !(F&UE8));
    constexpr int Threads=W*32;
    int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    auto cluster=cooperative_groups::this_cluster();
    int64_t row=blockIdx.x/R;
    int offset=cluster.block_rank()*Threads*P+threadIdx.x;
    auto x=reinterpret_cast<const uint2*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride);
    __shared__ double totals[W+1];
    double sum=0.; uint2 h[P];
    #pragma unroll
    for (int p=0;p<P;p++) {
        int q=offset+p*Threads; uint2 v=x[q];
        if constexpr (F&Add) {
            auto r=reinterpret_cast<const uint2*>(static_cast<const T*>(d.residual_ptr)+row*d.residual_row_stride)[q];
            v=make_uint2(add2<T>(v.x,r.x),add2<T>(v.y,r.y));
            reinterpret_cast<uint2*>(static_cast<T*>(d.residual_out_ptr)+row*d.residual_out_row_stride)[q]=v;
        }
        h[p]=v; double4 z=values<T>(v);
        sum=fma(z.x,z.x,sum); sum=fma(z.y,z.y,sum); sum=fma(z.z,z.z,sum); sum=fma(z.w,z.w,sum);
    }
    sum=warp_sum(sum);
    if (!lane) totals[warp]=sum;
    __syncthreads();
    if (!warp) {
        sum=warp_sum(lane<W ? totals[lane] : 0.);
        if (!lane) totals[W]=sum;
    }
    cluster.barrier_arrive();
    double4 val[P]; double peaks[P];
    #pragma unroll
    for (int p=0;p<P;p++) {
        val[p]=weighted_dots<T,F,true>(d,offset+p*Threads,values<T>(h[p]));
        peaks[p]=peak128(val[p]);
    }
    cluster.barrier_wait();
    double rs=lane<R ? *cluster.map_shared_rank(totals+W,lane) : 0.;
    rs=warp_sum(rs);
    double fac=rsqrt(fma(__shfl_sync(~0u,rs,0),1./double(R*W*P*128),double(d.eps)))*(1./sqrt(128.));
    cluster.barrier_arrive(); // all remote reads finish before any rank exits
    #pragma unroll
    for (int p=0;p<P;p++) {
        int q=offset+p*Threads;
        unsigned s=finish_group<F>(d,row,q,val[p],peaks[p],fac);
        if (!lane) static_cast<unsigned*>(d.scales_ptr)[int64_t(q/32)*d.scale_stride+row]=s;
    }
    cluster.barrier_wait();
}

// Short immutable rows can be multicast by the L2 instead of synchronizing
// a grid. Norm warps reduce the complete row in canonical packet order;
// separate producer warps contract just the groups this CTA owns. The only
// rendezvous is local, after both the norm partials and H128 are ready.
// Do not use this for in-place residuals: a second reader could see a
// residual which has already been added to x.
template<class T,int F,int NW,int W,int P>
__global__ __launch_bounds__((NW+W)*32) void stripe_packets(const __grid_constant__ RmsNormHadamardQuantDesc d) {
    static_assert((F&H128) && !(F&UE8) && NW<=32);
    constexpr int K=NW*32*P*8;
    int lane=threadIdx.x&31, warp=threadIdx.x>>5, q=int(blockIdx.x)*32*W+threadIdx.x;
    int64_t row=blockIdx.y;
    const auto* x=static_cast<const T*>(d.x_ptr)+row*d.x_row_stride;
    __shared__ double totals[NW];
    double4 val; double peak;
    if (warp<W) {
        uint2 h=reinterpret_cast<const uint2*>(x)[q];
        if constexpr (F&Add) {
            uint2 b=reinterpret_cast<const uint2*>(static_cast<const T*>(d.residual_ptr)+row*d.residual_row_stride)[q];
            h=make_uint2(add2<T>(h.x,b.x),add2<T>(h.y,b.y));
            reinterpret_cast<uint2*>(static_cast<T*>(d.residual_out_ptr)+row*d.residual_out_row_stride)[q]=h;
        }
        val=weighted_dots<T,F,true>(d,q,values<T>(h));
        peak=peak128(val);
    } else {
        double sum=0.;
        #pragma unroll
        for (int p=0;p<P;++p) {
            int j=p*NW*32+int(threadIdx.x)-32*W;
            uint4 h=reinterpret_cast<const uint4*>(x)[j];
            if constexpr (F&Add) {
                uint4 b=reinterpret_cast<const uint4*>(static_cast<const T*>(d.residual_ptr)+row*d.residual_row_stride)[j];
                h=make_uint4(add2<T>(h.x,b.x),add2<T>(h.y,b.y),add2<T>(h.z,b.z),add2<T>(h.w,b.w));
            }
            sum+=squares<T>(h,0.);
        }
        sum=warp_sum(sum);
        if (!lane) totals[warp-W]=sum;
    }
    __syncthreads();
    if (warp<W) {
        double sum=warp_sum(lane<NW ? totals[lane] : 0.);
        double fac=rsqrt(fma(__shfl_sync(~0u,sum,0),1./double(K),double(d.eps)))*(1./sqrt(128.));
        unsigned s=finish_group<F>(d,row,q,val,peak,fac);
        if (!lane) static_cast<unsigned*>(d.scales_ptr)[int64_t(q/32)*d.scale_stride+row]=s;
    }
}

inline bool disjoint_rows(const void* a,const void* b,uintptr_t bytes) {
    uintptr_t p=uintptr_t(a),q=uintptr_t(b);
    return (p<q ? q-p : p-q)>=bytes;
}

// One CTA per row, with all rounded input packets held across a single row
// reduction. Normalization is linear: retain inv_rms as a common factor
// through the weight dot and apply it to the group scale and quantizer.
template<class T,int F,int P>
__global__ __launch_bounds__(P==1 ? 896 : 512) void reg_rows(const __grid_constant__ RmsNormHadamardQuantDesc d,double inv_k) {
    int t=threadIdx.x,l=t&31; int64_t row=blockIdx.x;
    uint4 h[P]; double sum=0.;
    #pragma unroll
    for (int i=0;i<P;i++) {
        h[i]=read_pair<T,F>(d,row,i*int(blockDim.x)+t);
        if constexpr (!(F&H128)) sum+=squares<T>(h[i],0.);
        else sum=squares<T>(h[i],sum);
    }
    __shared__ double part[32];
    sum=warp_sum(sum);
    if (!l) part[t>>5]=sum;
    __syncthreads();
    sum=warp_sum(l<blockDim.x/32 ? part[l] : 0.);
    double fac=rsqrt(fma(__shfl_sync(~0u,sum,0),inv_k,double(d.eps)));
    if constexpr (F&H128) fac*=1./sqrt(128.);
    #pragma unroll
    for (int i=0;i<P;i++) {
        int g=(i*int(blockDim.x)+t)/32*2;
        unsigned a=quant_group<T,F,true>(d,row,g,make_uint2(h[i].x,h[i].y),fac);
        unsigned b=quant_group<T,F,true>(d,row,g+1,make_uint2(h[i].z,h[i].w),fac);
        scale_pair<F>(d,row,g,a,b);
    }
}

// Unaligned rows still use the original four-scalar packet mapping.
template<class T>
__global__ __launch_bounds__(128) void plain_wide(const __grid_constant__ RmsNormHadamardQuantDesc d) {
    int64_t row=blockIdx.x; int p=128*int(blockIdx.y)+threadIdx.x,g=(p>>5)*2;
    if (p>=d.dim/8) return;
    uint4 h=read_pair<T,H128>(d,row,p); constexpr double fac=0.08838834764831844055;
    unsigned a=quant_group<T,H128,false>(d,row,g,make_uint2(h.x,h.y),fac);
    unsigned b=quant_group<T,H128,false>(d,row,g+1,make_uint2(h.z,h.w),fac);
    scale_pair<H128>(d,row,g,a,b);
}

// Convert the two interleaved half-warp groups back to full-warp B
// fragments whenever the native contraction would exceed its range.
template<class T,int F,bool Norm>
__device__ __forceinline__ unsigned wide_groups(const RmsNormHadamardQuantDesc& d,int64_t row,int p,uint4 h,double fac) {
    unsigned sc[2]; int lane=threadIdx.x%32;
    #pragma unroll
    for (int n=0;n<2;n++) {
        int src=lane/2+16*n;
        uint2 a=make_uint2(__shfl_sync(~0u,h.x,src),__shfl_sync(~0u,h.y,src));
        uint2 b=make_uint2(__shfl_sync(~0u,h.z,src),__shfl_sync(~0u,h.w,src));
        sc[n]=quant_group<T,F,Norm>(d,row,2*(p/32)+n,lane&1 ? b : a,fac);
    }
    return sc[lane>>4];
}
__device__ __forceinline__ unsigned tiny2(unsigned x) {
    // Exponent < 32 for a nonzero BF16 number.
    return __vcmpltu2(__vsub2(x&0x7fff7fffu,0x10001u),0x0fff0fffu);
}

__device__ __forceinline__ unsigned fp8_word(float4 v,double mul) {
    return fp8_pair(float(double(v.x)*mul),float(double(v.y)*mul)) |
          (fp8_pair(float(double(v.z)*mul),float(double(v.w)*mul))<<16);
}

// Interleave the two H16 submatrices at bit 2 (rather than bit 4).
// Permuting both inputs and outputs by that same axis exchange leaves H128
// unchanged, and allows a single naturally aligned uint4 load per lane.
template<class T>
__global__ __launch_bounds__(128) void plain_native(const __grid_constant__ RmsNormHadamardQuantDesc d) {
    int64_t row=blockIdx.y; int p=int(blockIdx.x)*128+threadIdx.x;
    if (p>=d.dim/8) return;
    auto h=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride)[p];
    if constexpr (std::is_same_v<T,__nv_bfloat16>) {
        if (__any_sync(~0u,tiny2(h.x)|tiny2(h.y)|tiny2(h.z)|tiny2(h.w))) {
            unsigned s=wide_groups<T,H128,false>(d,row,p,h,0.08838834764831844055);
            if (!(threadIdx.x&15)) static_cast<unsigned*>(d.scales_ptr)[(p/16)*d.scale_stride+row]=s;
            return;
        }
    }
    float4 a,b;
    block_fp4::walsh_pair<T,128>(make_uint2(h.x,h.y),make_uint2(h.z,h.w),a,b);
    block_fp4::high4(a); block_fp4::high4(b);
    float pk=fmaxf(block_fp4::peak4(a),block_fp4::peak4(b));
    unsigned mask=0xffffu<<(threadIdx.x&16);
    pk=__uint_as_float(__reduce_max_sync(mask,__float_as_uint(pk)));
    constexpr double fac=11.31370849898476039;
    float sc=fmaxf(float(double(pk)*(fac/448.)),1e-12f);
    double den=double(sc),inv;
    asm("rcp.approx.ftz.f64 %0,%1;" : "=d"(inv) : "d"(den));
    double mul=fac*fma(fma(-den,inv,1.),inv,inv);
    reinterpret_cast<uint2*>(static_cast<uint8_t*>(d.out_ptr)+row*d.out_row_stride)[p]=make_uint2(fp8_word(a,mul),fp8_word(b,mul));
    if (!(threadIdx.x&15)) static_cast<float*>(d.scales_ptr)[(p/16)*d.scale_stride+row]=sc;
}

#include "row_team.cuh"
#include "long_team.cuh"
#include "octet_h128.cuh"

// Prefill: stage four complete rows with contiguous uint4 accesses. Each
// row team reduces its own RMS. After the warp-local transforms, transpose
// just the scale tile: one vector store writes four consecutive M values.
template<class T,int F,int RW>
__global__ __launch_bounds__(128*RW) void staged_rows(const __grid_constant__ RmsNormHadamardQuantDesc d,double inv_k) {
    constexpr int Team=32*RW;
    int t=threadIdx.x,r=t/Team,local=t%Team,w=local/32,l=local%32;
    int64_t first=int64_t(blockIdx.x)*4,row=first+r;
    int groups=int(d.dim)/128, packs=groups*16;
    extern __shared__ uint4 storage[];
    uint4* stage=storage+r*packs;
    unsigned* codes=reinterpret_cast<unsigned*>(storage+4*packs);
    __shared__ double partial[4][RW];
    double sum=0.;
    if (row<d.rows) {
        auto* x=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride);
        for (int p=local;p<packs;p+=Team) {
            uint4 h=x[p];
            if constexpr (F&Add) {
                auto* res=reinterpret_cast<const uint4*>(static_cast<const T*>(d.residual_ptr)+row*d.residual_row_stride);
                auto* dst=reinterpret_cast<uint4*>(static_cast<T*>(d.residual_out_ptr)+row*d.residual_out_row_stride);
                uint4 b=res[p]; h=make_uint4(add2<T>(b.x,h.x),add2<T>(b.y,h.y),add2<T>(b.z,h.z),add2<T>(b.w,h.w));
                dst[p]=h;
            }
            stage[p]=h;
            sum=squares<T>(h,sum);
        }
    }
    sum=warp_sum(sum);
    if (!l) partial[r][w]=sum;
    __syncthreads();
    if (row<d.rows) {
        sum=warp_sum(l<RW ? partial[r][l] : 0.);
        double fac=rsqrt(fma(__shfl_sync(~0u,sum,0),inv_k,double(d.eps)));
        if constexpr (F&H128) fac*=1./sqrt(128.);
        // Keep the short-row team below 64 regs/lane so two 512-thread
        // CTAs fit per SM. The long-row team has only one resident CTA.
        constexpr int Unroll=(RW==8 && std::is_same_v<T,__nv_bfloat16>) ? 2 : 1;
        #pragma unroll Unroll
        for (int g=w;g<groups;g+=RW) {
            uint2 h=reinterpret_cast<uint2*>(stage)[g*32+l];
            unsigned code;
            if constexpr ((F&H128) && std::is_same_v<T,__nv_bfloat16>) code=compact_group<T,F>(d,row,g,h,fac);
            else code=quant_group<T,F,true>(d,row,g,h,fac);
            if (!l) codes[g*4+r]=code;
        }
    }
    __syncthreads();
    // No reads of the unpopulated rows in the last CTA.
    int cols=(F&UE8) ? (groups+3)/4 : groups;
    auto* out=static_cast<unsigned*>(d.scales_ptr)+first;
    for (int j=t;j<cols;j+=4*Team) {
        if (first+4<=d.rows) {
            uint4 a;
            if constexpr (F&UE8) {
                a=reinterpret_cast<uint4*>(codes)[4*j];
                #pragma unroll
                for (int b=1;b<4;b++) if (4*j+b<groups) {
                    uint4 v=reinterpret_cast<uint4*>(codes)[4*j+b];
                    a.x|=v.x<<(8*b); a.y|=v.y<<(8*b); a.z|=v.z<<(8*b); a.w|=v.w<<(8*b);
                }
            } else a=reinterpret_cast<uint4*>(codes)[j];
            *reinterpret_cast<uint4*>(out+j*d.scale_stride)=a;
        } else {
            for (int m=0;first+m<d.rows;m++) {
                unsigned a=0;
                if constexpr (F&UE8) {
                    for (int b=0;b<4 && j*4+b<groups;b++) a|=codes[(4*j+b)*4+m]<<(8*b);
                } else a=codes[4*j+m];
                out[j*d.scale_stride+m]=a;
            }
        }
    }
}

template<class T,int F,int RW>
bool stage(const RmsNormHadamardQuantDesc& d,cudaStream_t stream) {
    size_t bytes=size_t(d.dim)*8+size_t(d.dim/128)*16;
    if (bytes>47000 && cudaFuncSetAttribute(staged_rows<T,F,RW>,cudaFuncAttributeMaxDynamicSharedMemorySize,200*1024)!=cudaSuccess)
        return false;
    staged_rows<T,F,RW><<<int((d.rows+3)/4),128*RW,bytes,stream>>>(d,1./double(d.dim));
    return true;
}

template<class T,int F>
bool run_rows(const RmsNormHadamardQuantDesc& d,cudaStream_t stream) {
    int tiles=int(d.dim/256), rows=int(d.rows);
    double inv_k=1./double(d.dim);
    if constexpr ((F&H128) && !(F&UE8)) {
        if (rows<=32 && d.dim==7168) {
            uintptr_t bytes=uintptr_t(rows)*7168*sizeof(T);
            // One wave of independent stripes. Above this size repeated
            // L2 traffic costs more than the cluster rendezvous.
            bool immutable=rows*8<=128 && d.x_row_stride==7168 && !(uintptr_t(d.x_ptr)&15);
            if constexpr (F&Add) immutable=immutable && !(uintptr_t(d.residual_ptr)&15) &&
                d.residual_row_stride==7168 && d.residual_out_row_stride==7168 &&
                disjoint_rows(d.residual_out_ptr,d.x_ptr,bytes) && disjoint_rows(d.residual_out_ptr,d.residual_ptr,bytes);
            if (immutable) stripe_packets<T,F,14,7,2><<<dim3(8,rows),672,0,stream>>>(d);
            else cluster_packets<T,F,8,7,1><<<rows*8,224,0,stream>>>(d);
            return true;
        }
    }
    if constexpr (F&H128) {
        if (rows>=64 && d.eps>=0x1p-40f && !((uintptr_t(d.x_ptr)|uintptr_t(d.residual_ptr)|uintptr_t(d.residual_out_ptr)|uintptr_t(d.norm_weight_ptr))&15) &&
            !((d.x_row_stride|d.residual_row_stride|d.residual_out_row_stride|d.out_row_stride)&7) &&
            !((uintptr_t(d.out_ptr)|uintptr_t(d.scales_ptr))&7) && !(d.scale_stride&1)) {
            if constexpr(!(F&UE8)) {
                if(d.dim==18432) return octet::launch_late<T,F,144,16>(d,stream);
                if constexpr(F&Add) {
                    if(d.dim==7168) return octet::launch_late<T,F,56,14>(d,stream);
                    if(d.dim==5120) return octet::launch_late<T,F,40,10>(d,stream);
                }
            } else if(d.dim==18432) return octet::launch<T,F,24,6,8>(d,stream);
            if(d.dim==7168) return octet::launch<T,F,56,1,16>(d,stream);
            if(d.dim==5120) return octet::launch<T,F,40,1,16>(d,stream);
        }
    }
    if (rows>=256 && !((d.x_row_stride|d.residual_out_row_stride|d.residual_row_stride)&7) &&
        !((uintptr_t(d.x_ptr)|uintptr_t(d.residual_ptr)|uintptr_t(d.residual_out_ptr)|uintptr_t(d.scales_ptr))&15) &&
        !(d.scale_stride&3)) {
        // A four-row 16-bit cache over half the SM's capacity admits only
        // one CTA. In that case use more warps to cover the TC latency.
        if constexpr (F&H128) {
            if constexpr (!(F&UE8)) if (d.dim==18432) return long_tile<T,F,18432,2,8,1>(d,stream);
            if (d.dim>14336) return stage<T,F,8>(d,stream);
            return stage<T,F,4>(d,stream);
        }
    }
    if (rows<=32 && tiles<=28) reg_rows<T,F,1><<<rows,32*tiles,0,stream>>>(d,inv_k);
    else if (!(tiles%2) && tiles<=32) reg_rows<T,F,2><<<rows,16*tiles,0,stream>>>(d,inv_k);
    else if (!(tiles%4) && tiles<=64) reg_rows<T,F,4><<<rows,8*tiles,0,stream>>>(d,inv_k);
    else if (!(tiles%6) && tiles<=96) reg_rows<T,F,6><<<rows,32*(tiles/6),0,stream>>>(d,inv_k);
    else return false;
    return true;
}

template<class T>
bool try_launch(const RmsNormHadamardQuantDesc& d,cudaStream_t stream) {
    if (d.quant_mode!=QuantMode::FP8_E4M3 || d.group_size!=128 || d.dim%256 || d.dim>24576 || d.rows>INT_MAX || d.signs_ptr ||
        (d.norm_weight_ptr && d.norm_weight_dtype!=d.dtype)) return false;
    if ((uintptr_t(d.x_ptr)|uintptr_t(d.norm_weight_ptr))&7 || (d.x_row_stride&3) ||
        (uintptr_t(d.out_ptr)&3) || (d.out_row_stride&3)) return false;
    if (d.residual_ptr && (((uintptr_t(d.residual_ptr)|uintptr_t(d.residual_out_ptr))&7) ||
                           ((d.residual_row_stride|d.residual_out_row_stride)&3))) return false;
    const bool mn=d.scale_layout==ScaleLayout::DEEPGEMM_MN_MAJOR && d.scale_mode==ScaleMode::FP32_EXACT;
    const bool ue8=d.scale_layout==ScaleLayout::DEEPGEMM_UE8M0_PACKED && d.scale_mode==ScaleMode::UE8M0_POW2;
    if (!mn && !ue8) return false;
    if (d.hadamard_block_size==128 && mn && !d.norm_weight_ptr && !d.residual_ptr) {
        if (d.rows>65535 || (uintptr_t(d.x_ptr)&15) || (d.x_row_stride&7) || (uintptr_t(d.out_ptr)&7) || (d.out_row_stride&7))
            plain_wide<T><<<dim3(int(d.rows),int((d.dim+1023)/1024)),128,0,stream>>>(d);
        else if (d.rows>=8 && !(d.scale_stride&1) && !(uintptr_t(d.scales_ptr)&7))
            octet::plain<T><<<dim3(int((d.dim+511)/512),int((d.rows+7)/8)),128,0,stream>>>(d);
        else plain_native<T><<<dim3(int((d.dim+1023)/1024),int(d.rows)),128,0,stream>>>(d);
        return true;
    }
    if (!d.norm_weight_ptr || (d.hadamard_block_size!=0 && d.hadamard_block_size!=128)) return false;
    int f=(mn ? 0 : UE8) | (d.hadamard_block_size ? H128 : 0) | (d.residual_ptr ? Add : 0);
    switch (f) {
      case Add|H128: return run_rows<T,Add|H128>(d,stream);
      case Add|H128|UE8: return run_rows<T,Add|H128|UE8>(d,stream);
      case H128: return run_rows<T,H128>(d,stream);
      case Add: return run_rows<T,Add>(d,stream);
      default: return false;
    }
}

} // namespace fhad::sm90a::deepgemm
