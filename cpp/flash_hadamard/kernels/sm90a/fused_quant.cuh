#pragma once

#include "fused_packets.cuh"
#include "group_quant.cuh"
#include "packed_e2m1.cuh"
#include "octet_mma.cuh"
#include <cute/arch/mma_sm90_gmma.hpp>
#include <utility>
#include <cuda.h>

namespace fhad::sm90a {

// FP32 slab layout: two float4 planes per slab, one vector per lane in
// each plane. XOR of slab bits keeps both producer and consumer accesses
// bank-distinct within each eight-lane 128-byte shared transaction.
template<bool Group32,bool Rotate=false>
__device__ __forceinline__ int quant_slot(int slab,int col8) {
    // For the stride-four consumer fold column bits 3/4 down to
    // bank bits 0/1. These bits are constant on each producer strip.
    if constexpr (Group32) col8 ^= col8>>3;
    // Rotated producer columns vary in bits 0/1 across t, so place
    // the varying slab bit of each eight-lane transaction in bit 2.
    int swizzle=Rotate ? ((slab&1)*4+((slab>>1)&3)) : slab&7;
    return slab*64+(col8^swizzle);
}

__device__ __forceinline__ QuadF column_pair(QuadF z) {
    return {z.x+z.y,z.x-z.y,z.z+z.w,z.z-z.w};
}

template<bool Group32,bool Rotate=false>
__device__ __forceinline__ void put_dots(float4* stage,int strip,int t,int g,
                                         QuadF a,QuadF b,QuadF c,QuadF d) {
    if constexpr(Rotate) {
        a=column_pair(a); b=column_pair(b); c=column_pair(c); d=column_pair(d);
    }
    int col=strip*8+(Rotate?t:2*t);
    constexpr int stride=Rotate?4:1;
    stage[quant_slot<Group32,Rotate>(g,col)]=make_float4(a.x,b.x,c.x,d.x);
    stage[quant_slot<Group32,Rotate>(g,col+stride)]=make_float4(a.y,b.y,c.y,d.y);
    stage[quant_slot<Group32,Rotate>(g+8,col)]=make_float4(a.z,b.z,c.z,d.z);
    stage[quant_slot<Group32,Rotate>(g+8,col+stride)]=make_float4(a.w,b.w,c.w,d.w);
}

template<class T,int Perm>
__device__ __forceinline__ QuadF high_exact_input(uint4 h,unsigned a,unsigned b,unsigned c,unsigned d) {
    return left_mma<T>(h,__byte_perm(a,b,Perm),__byte_perm(c,d,Perm));
}

template<class T,bool Group32,bool Plain=false,bool Rotate=false>
__device__ __forceinline__ void produce_quant_high_native(float4* stage,const uint4* x,
                                                           const FusedHadamardDesc& d) {
    int lane=threadIdx.x&31,strip=threadIdx.x/32,g=lane/4,t=lane%4;
    // Move group bit col2 into the paired MMA output bit. The eight
    // packets of an input strip are still exactly the same addresses.
    int src=2*t*32+strip*8+(Rotate?(g/2+(g&1)*4):g);
    const auto* signs=Plain ? nullptr : d.signs_ptr;
    const auto* perm=Plain ? nullptr : d.perm_ptr;
    uint4 a=prologue_packet<T,false>(x,nullptr,signs,perm,src);
    uint4 b=prologue_packet<T,false>(x,nullptr,signs,perm,src+32);
    uint4 c=prologue_packet<T,false>(x,nullptr,signs,perm,src+8*32);
    uint4 e=prologue_packet<T,false>(x,nullptr,signs,perm,src+9*32);
    uint4 h=h_fragment<T,false,false>(lane);
    put_dots<Group32,Rotate>(stage,strip,t,g,
             high_exact_input<T,0x5410>(h,a.x,b.x,c.x,e.x),high_exact_input<T,0x7632>(h,a.x,b.x,c.x,e.x),
             high_exact_input<T,0x5410>(h,a.y,b.y,c.y,e.y),high_exact_input<T,0x7632>(h,a.y,b.y,c.y,e.y));
    put_dots<Group32,Rotate>(stage+32,strip,t,g,
             high_exact_input<T,0x5410>(h,a.z,b.z,c.z,e.z),high_exact_input<T,0x7632>(h,a.z,b.z,c.z,e.z),
             high_exact_input<T,0x5410>(h,a.w,b.w,c.w,e.w),high_exact_input<T,0x7632>(h,a.w,b.w,c.w,e.w));
}

template<class T>
__device__ __forceinline__ void unpack8(uint4 p,float (&v)[8]) {
    unpack_pair<T>(p.x,v[0],v[1]); unpack_pair<T>(p.y,v[2],v[3]);
    unpack_pair<T>(p.z,v[4],v[5]); unpack_pair<T>(p.w,v[6],v[7]);
}

// For gated quantization, rounding the SiLU product to a native MMA
// input can already change a nibble. Do this first H16 directly in f32.
template<class T,bool Group32>
__device__ __forceinline__ void produce_quant_high_gate(float4* stage,const uint4* x,const uint4* gate,
                                                         const FusedHadamardDesc& d) {
    int lane=threadIdx.x&31,strip=threadIdx.x/32,g=lane/4,t=lane%4;
    int col=strip*8+g;
    float v[4][8];
    #pragma unroll
    for (int i=0;i<4;++i) {
        int slab=2*t+(i&1)+4*(i&2),pos=slab*32+col;
        // A sign flip commutes with the elementwise multiplication, exactly.
        auto p=prologue_packet<T,false>(x,nullptr,d.signs_ptr,d.perm_ptr,pos);
        float gv[8]; unpack8<T>(p,v[i]); unpack8<T>(gate[pos],gv);
        #pragma unroll
        for (int j=0;j<8;++j) v[i][j]*=__fdividef(gv[j],1.f+__expf(-gv[j]));
    }
    register_wht(v);
    #pragma unroll
    for (int b=1;b<=2;b*=2) {
        float sign=(lane&b)?-1.f:1.f;
        #pragma unroll
        for (int i=0;i<4;++i) {
            #pragma unroll
            for (int j=0;j<8;++j) {
                float a=v[i][j];
                v[i][j]=fmaf(sign,a,__shfl_xor_sync(0xffffffff,a,b));
            }
        }
    }
    #pragma unroll
    for (int i=0;i<4;++i) {
        int pos=quant_slot<Group32>(2*t+(i&1)+4*(i&2),col);
        stage[pos]=make_float4(v[i][0],v[i][1],v[i][2],v[i][3]);
        stage[pos+32]=make_float4(v[i][4],v[i][5],v[i][6],v[i][7]);
    }
}

// A group of G lanes owns a full H256 slab. While each load is
// still an adjacent packet, the high packet-number bits are now in
// registers: they can be combined without any lane exchanges.
template<int G,bool Group32,bool Rotate=false>
__device__ __forceinline__ void quant_subslab(const float4* stage,int slab,int i,float (&v)[8]) {
    int lane=threadIdx.x%G,pos=quant_slot<Group32,Rotate>(slab,Group32 ? lane*4+i : i*G+lane);
    float4 a=stage[pos], b=stage[pos+32];
    v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w;
    v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w;
    #pragma unroll
    for (int s=1;s<8;s*=2) {
        #pragma unroll
        for (int j=0;j<8;++j) if (!(j&s)) {
            float p=v[j],q=v[j+s]; v[j]=p+q; v[j+s]=p-q;
        }
    }
    #pragma unroll
    for (int s=Rotate?2:1;s<G;s*=2) {
        float sign=(lane&s)?-1.f:1.f;
        #pragma unroll
        for (int j=0;j<8;++j) {
            float p=v[j]; v[j]=fmaf(sign,p,__shfl_xor_sync(0xffffffff,p,s));
        }
    }

}

template<class T,QuantMode Mode,bool Gate,int G=8,bool Group128=false>
__global__ __launch_bounds__(128) void quant_slabs(const __grid_constant__ FusedHadamardDesc d) {
    __shared__ float4 stage[16*64];
    constexpr bool Group32=Mode!=QuantMode::FP8_E4M3;
    static_assert(!Group32 || G==8);
    int64_t row=blockIdx.x;
    auto x=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride);
    if constexpr (Gate) {
        auto gate=reinterpret_cast<const uint4*>(static_cast<const T*>(d.gate_ptr)+row*d.gate_row_stride);
        produce_quant_high_gate<T,Group32>(stage,x,gate,d);
    } else produce_quant_high_native<T,Group32>(stage,x,d);
    __syncthreads();
    int warp=threadIdx.x/32,lane=threadIdx.x&31;
    auto* out=static_cast<uint8_t*>(d.out_ptr)+row*d.out_row_stride;
    constexpr int Parts=32/G;
    float v[4/Parts][Parts][8];
    #pragma unroll
    for (int k=0;k<4/Parts;++k) {
        int slab=threadIdx.x/G+k*(128/G);
        #pragma unroll
        for (int i=0;i<Parts;++i) quant_subslab<G,Group32>(stage,slab,i,v[k][i]);
        register_wht(v[k]);
        #pragma unroll
        for (int i=0;i<Parts;++i) {
            #pragma unroll
            for (int j=0;j<8;++j) v[k][i][j]*=d.scale;
        }
    }
    if constexpr (Group128) {
        static_assert(Mode==QuantMode::FP8_E4M3 && G==8);
        // Eight lanes span 64 consecutive columns in each packet plane.
        // Combine two planes per 128-group without another CTA exchange.
        int slab=threadIdx.x/G;
        auto* scales=static_cast<float*>(d.scales_ptr)+row*32;
        #pragma unroll
        for (int pair=0;pair<2;++pair) {
            float peak=fmaxf(packet_amax(v[0][2*pair]),packet_amax(v[0][2*pair+1]));
            #pragma unroll
            for (int s=1;s<G;s*=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,s));
            float sc=fmaxf(float(double(peak)*(1./448.)),1e-12f);
            if (!(lane%G)) scales[2*slab+pair]=sc;
            float inv=__frcp_rn(sc);
            #pragma unroll
            for (int p=0;p<2;++p) {
                int i=2*pair+p;
                write_fp8_packet(reinterpret_cast<uint2*>(out),slab*32+i*G+lane%G,v[0][i],sc,inv);
            }
        }
    } else if constexpr (Mode==QuantMode::FP8_E4M3) {
        // Entire-row group: each warp reduces its own live H256 packets.
        __shared__ float peaks[4];
        float peak=0.f;
        #pragma unroll
        for (int k=0;k<4/Parts;++k) {
            #pragma unroll
            for (int i=0;i<Parts;++i) peak=fmaxf(peak,packet_amax(v[k][i]));
        }
        auto wpeak=__reduce_max_sync(0xffffffff,__float_as_uint(peak));
        if (!lane) peaks[warp]=__uint_as_float(wpeak);
        __syncthreads();
        peak=fmaxf(fmaxf(peaks[0],peaks[1]),fmaxf(peaks[2],peaks[3]));
        float sc=fmaxf(float(double(peak)*(1./448.)),1e-12f);
        if (!threadIdx.x) static_cast<float*>(d.scales_ptr)[row]=sc;
        float inv=__frcp_rn(sc);
        #pragma unroll
        for (int k=0;k<4/Parts;++k) {
            int slab=threadIdx.x/G+k*(128/G);
            #pragma unroll
            for (int i=0;i<Parts;++i)
                write_fp8_packet(reinterpret_cast<uint2*>(out),slab*32+i*G+lane%G,v[k][i],sc,inv);
        }
    } else {
        constexpr int Ngrp=4096/GroupCodec<Mode>::kGroup;
        auto* scales=static_cast<uint8_t*>(d.scales_ptr)+row*Ngrp;
        write_fp4_group32<Mode>(reinterpret_cast<uint4*>(out),scales,threadIdx.x,v[0]);
    }
}

// Default, orthonormal full-row FP4. Keep the unscaled FP32 packets
// through H256; the common 1/64 belongs in each group's codec instead.
template<class T,QuantMode Mode>
__global__ __launch_bounds__(128) void plain_fp4_slabs(const __grid_constant__ FusedHadamardDesc d) {
    __shared__ float4 stage[16*64];
    int64_t row=blockIdx.x;
    auto* x=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride);
    produce_quant_high_native<T,true,true,true>(stage,x,d);
    __syncthreads();
    float v[4][8];
    #pragma unroll
    for(int i=0;i<4;i++) quant_subslab<8,true,true>(stage,threadIdx.x/8,i,v[i]);
    register_wht(v);
    auto* out=static_cast<uint8_t*>(d.out_ptr)+row*d.out_row_stride;
    auto* scales=static_cast<uint8_t*>(d.scales_ptr)+row*(4096/GroupCodec<Mode>::kGroup);
    write_folded_fp4<Mode>(reinterpret_cast<uint4*>(out),scales,threadIdx.x,v);
}

#include "fp8_quartet.cuh"
#include "fused_high128.cuh"
#include "fused_wg64.cuh"

template<class T,QuantMode Mode>
cudaError_t quant_packets(const FusedHadamardDesc& d,cudaStream_t stream) {
    if constexpr (Mode==QuantMode::MXFP4 || Mode==QuantMode::NVFP4) {
        if (!d.perm_ptr && !d.signs_ptr && !d.gate_ptr && d.scale==1.f/64.f) {
            if(!launch_wg64<T,Mode>(d,stream)) high128_row<T,Mode><<<int(d.rows),128,0,stream>>>(d);
            return cudaGetLastError();
        }
    }
    if constexpr (Mode==QuantMode::FP8_E4M3) {
        if (d.group_size==128) {
            if (!d.perm_ptr && !d.signs_ptr && !d.gate_ptr && d.scale==1.f/64.f) {
                if(!launch_wg64<T,Mode>(d,stream)) high128_row<T,Mode><<<int(d.rows),128,0,stream>>>(d);
                return cudaGetLastError();
            }
            if (d.gate_ptr) quant_slabs<T,Mode,true,8,true><<<int(d.rows),128,0,stream>>>(d);
            else quant_slabs<T,Mode,false,8,true><<<int(d.rows),128,0,stream>>>(d);
            return cudaGetLastError();
        }
    }
    if (d.gate_ptr) quant_slabs<T,Mode,true><<<int(d.rows),128,0,stream>>>(d);
    else quant_slabs<T,Mode,false><<<int(d.rows),128,0,stream>>>(d);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
