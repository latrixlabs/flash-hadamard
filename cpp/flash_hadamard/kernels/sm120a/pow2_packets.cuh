#pragma once
#include "mma_primitives.cuh"

namespace fhad::sm120a::packets {

// A lane's A fragment of H16 (optionally divided by 16). Applying
// this to a packed B fragment exchanges the two triples of index bits
// held in the lane/element index. Two applications apply disjoint H16s
// and restore the original packet layout, without any warp shuffles.
template<class T, bool Average>
__device__ __forceinline__ uint4 matrix(int lane) {
    constexpr unsigned mag = std::is_same_v<T,__half>
        ? (Average ? 0x2c00u : 0x3c00u) : (Average ? 0x3d80u : 0x3f80u);
    unsigned row=lane/4, k=2*(lane%4);
    unsigned pair=(mag*0x10001u) ^ ((__popc(row & k) & 1u)*0x80008000u) ^ ((row & 1u)<<31);
    return make_uint4(pair,pair,pair,pair^0x80008000u);
}

template<class T>
__device__ __forceinline__ float4 dot(uint4 h, unsigned b0, unsigned b1) {
    return mma_m16n8k16<T>(h.x,h.y,h.z,h.w,b0,b1,make_float4(0,0,0,0));
}

template<class T>
__device__ __forceinline__ uint4 low_packet(uint4 v, uint4 h) {
    float4 a=dot<T>(h,v.x,v.y), b=dot<T>(h,v.z,v.w);
    float4 c=dot<T>(h,pack_pair<T>(a.x,a.y),pack_pair<T>(b.x,b.y));
    float4 d=dot<T>(h,pack_pair<T>(a.z,a.w),pack_pair<T>(b.z,b.w));
    return make_uint4(pack_pair<T>(c.x,c.y),pack_pair<T>(d.x,d.y),
                      pack_pair<T>(c.z,c.w),pack_pair<T>(d.z,d.w));
}

// XOR packet index with low row bits: both the contiguous producer
// stores and a transposing LDSM of a 16x8 tile use all 32 banks.
template<int Cols>
__device__ __forceinline__ int packet_of(int row, int packet_col) {
    return row*(Cols/8)+(packet_col ^ (row & 7));
}

__device__ __forceinline__ uint2 load_b(const uint4* tile) {
    uint2 b;
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(tile));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 {%0,%1},[%2];"
                 : "=r"(b.x),"=r"(b.y):"r"(addr));
    return b;
}

__device__ __forceinline__ void addsub(float& a, float& b) {
    float sum=a+b, diff=a-b; a=sum; b=diff;
}

template<int P>
__device__ __forceinline__ void outer_butterfly(float4 (&v)[P]) {
    #pragma unroll
    for(int s=1;s<P;s*=2) {
        #pragma unroll
        for(int j=0;j<P;j++) if(!(j&s)) {
            addsub(v[j].x,v[j+s].x); addsub(v[j].y,v[j+s].y);
            addsub(v[j].z,v[j+s].z); addsub(v[j].w,v[j+s].w);
        }
    }
}

template<class T,int N,int Cols,int W>
__device__ __forceinline__ void finish(const uint4* mid,unsigned* out,float scale,uint4 h) {
    constexpr int P=N/4096;
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    for(int slab=warp;slab<Cols/8;slab+=W) {
        float4 v[P];
        #pragma unroll
        for(int j=0;j<P;j++) {
            int row=j*16+(lane%16);
            uint2 b=load_b(mid+packet_of<Cols>(row,slab));
            v[j]=dot<T>(h,b.x,b.y);
        }
        outer_butterfly(v);
        int col=slab*4+lane%4,row=lane/4;
        #pragma unroll
        for(int j=0;j<P;j++) {
            out[(j*16+row)*128+col]=pack_pair<T>(v[j].x*scale,v[j].y*scale);
            out[(j*16+row+8)*128+col]=pack_pair<T>(v[j].z*scale,v[j].w*scale);
        }
    }
}

// Narrow out-of-place grids: each CTA owns one independent output slab
// and forms its signed high-axis sum before the local packet transform.
template<class T,int N,int Rep>
__device__ __forceinline__ uint4 slab_packet(const uint4* x,int off,int rank) {
    if constexpr(Rep==1) return x[off];
    else {
        float acc[8]; load8_vec<T>(x+off,acc);
        constexpr float sc=1.f/Rep;
        #pragma unroll
        for(int i=0;i<8;i++) acc[i]*=sc;
        #pragma unroll
        for(int s=1;s<Rep;s++) {
            float v[8]; load8_vec<T>(x+off+s*(N/8),v);
            float sign_scale=(__popc(s&rank)&1) ? -sc : sc;
            #pragma unroll
            for(int i=0;i<8;i++) acc[i]=fmaf(v[i],sign_scale,acc[i]);
        }
        return make_uint4(pack_pair<T>(acc[0],acc[1]),pack_pair<T>(acc[2],acc[3]),
                          pack_pair<T>(acc[4],acc[5]),pack_pair<T>(acc[6],acc[7]));
    }
}

// 64K: hold the upper 128 columns of each packet row in registers while
// sweeping the lower 128 columns in shared. This bounds scratch at
// 64 KiB, retaining a single read and write even for aliased tensors.
template<class T,int N,int W,int Rep>
__global__ __launch_bounds__(32*W) void packet_row(const uint4* x, uint4* y,float scale) {
    constexpr int R=N/256;
    constexpr bool split=N==65536;
    constexpr int C=split ? 128 : 256;
    static_assert(R%W==0 && N>=4096 && N<=65536 && (!split || Rep==1));
    extern __shared__ uint4 mid[];
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    auto xr=x+int64_t(blockIdx.x/Rep)*(Rep*N/8);
    auto yr=reinterpret_cast<unsigned*>(y+int64_t(blockIdx.x)*(N/8));
    uint2 saved[split ? R/W : 1];
    uint4 h=matrix<T,true>(lane),hlast=matrix<T,false>(lane);
    #pragma unroll
    for(int j=0;j<R/W;j++) {
        int row=j*W+warp;
        uint4 p;
        if constexpr(split) {
            auto src=reinterpret_cast<const uint2*>(xr+row*32)+lane;
            uint2 lo=src[0],hi=src[32];
            p=make_uint4(lo.x,lo.y,hi.x,hi.y);
        } else p=slab_packet<T,N,Rep>(xr,row*32+lane,blockIdx.x%Rep);
        p=low_packet<T>(p,h);
        if constexpr(split) {
            int dest=packet_of<C>(row,lane/2);
            reinterpret_cast<uint2*>(mid)[2*dest+lane%2]=make_uint2(p.x,p.y);
            saved[j]=make_uint2(p.z,p.w);
        } else mid[packet_of<C>(row,lane)]=p;
    }
    __syncthreads();
    finish<T,N,C,W>(mid,yr,scale,hlast);
    if constexpr(split) {
        __syncthreads();
        #pragma unroll
        for(int j=0;j<R/W;j++) {
            int row=j*W+warp;
            int dest=packet_of<C>(row,lane/2);
            reinterpret_cast<uint2*>(mid)[2*dest+lane%2]=saved[j];
        }
        __syncthreads();
        finish<T,N,C,W>(mid,yr+C/2,scale,hlast);
    }
}

template<class T,int N,int W,int Rep=1>
cudaError_t launch(const HadamardPow2Desc& d,cudaStream_t stream) {
    constexpr int bytes=(N==65536 ? N/2 : N)*sizeof(T);
    static_assert(bytes<=99*1024);
    if(d.rows>INT32_MAX/Rep) return cudaErrorNotSupported;
    if constexpr(bytes>48*1024) {
        auto err=cudaFuncSetAttribute(packet_row<T,N,W,Rep>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(err!=cudaSuccess) return err;
    }
    packet_row<T,N,W,Rep><<<int(d.rows)*Rep,32*W,bytes,stream>>>(
        static_cast<const uint4*>(d.x_ptr),static_cast<uint4*>(d.out_ptr),d.scale*(256.f*Rep));
    return cudaGetLastError();
}

} // namespace fhad::sm120a::packets
