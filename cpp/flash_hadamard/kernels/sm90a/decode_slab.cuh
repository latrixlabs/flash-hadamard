#pragma once
#include "mma_slab.cuh"

namespace fhad::sm90a {

// Small out-of-place batch: assign output slabs, rather than input slabs,
// to CTAs. All rank-axis inputs fit in L2. A CTA independently forms its
// signed High-axis sum before doing the Low axes. This needs no cross-block
// rendezvous; input must not alias output for this mapping.
template<class T,int N,int Ranks,int Threads>
__global__ __launch_bounds__(Threads) void output_slab(const uint4* x,unsigned* y,float scale) {
    constexpr int low=N/Ranks, parts=low/256;
    __shared__ float4 tmp[low/4];
    const int out_rank=blockIdx.x%Ranks, lane=threadIdx.x%32;
    const int64_t base=int64_t(blockIdx.x/Ranks)*(N/8);
    const uint4 h0=h_fragment<T,true,false>(lane), h1=h_fragment<T,false,false>(lane);
    for (int packet=threadIdx.x;packet<low/8;packet+=Threads) {
        float acc[8]={};
        #pragma unroll
        for (int r=0;r<Ranks;++r) {
            uint4 p=x[base+r*(low/8)+packet];
            float f[8];
            unpack_pair<T>(p.x,f[0],f[1]); unpack_pair<T>(p.y,f[2],f[3]);
            unpack_pair<T>(p.z,f[4],f[5]); unpack_pair<T>(p.w,f[6],f[7]);
            const bool neg=__popc(r & out_rank)&1;
            #pragma unroll
            for (int j=0;j<8;++j) acc[j] += neg ? -f[j] : f[j];
        }
        uint4 p=pack_scaled<T>(acc,1.f/Ranks);
        float f[8];
        warp_tile256<T>(p,h0,h1,f);
        tmp[2*packet]=make_float4(f[0],f[1],f[2],f[3]);
        tmp[2*packet+1]=make_float4(f[4],f[5],f[6],f[7]);
    }
    __syncthreads();
    const int64_t out=int64_t(blockIdx.x)*(low/2);
    for (int c=threadIdx.x;c<128;c+=Threads) {
        float2 f[parts];
        #pragma unroll
        for (int i=0;i<parts;++i) f[i]=reinterpret_cast<float2*>(tmp)[i*128+c];
        #pragma unroll
        for (int bit=1;bit<parts;bit*=2) {
            #pragma unroll
            for (int i=0;i<parts;++i) if (!(i&bit)) {
                float2 a=f[i], b=f[i+bit];
                f[i]=make_float2(a.x+b.x,a.y+b.y);
                f[i+bit]=make_float2(a.x-b.x,a.y-b.y);
            }
        }
        #pragma unroll
        for (int i=0;i<parts;++i) y[out+i*128+c]=pack_rn<T>(f[i].x*scale,f[i].y*scale);
    }
}

template<class T,int N>
cudaError_t decode_slabs(const HadamardPow2Desc& d,cudaStream_t stream) {
    constexpr int ranks=8, threads=N/64<256 ? N/64 : 256;
    output_slab<T,N,ranks,threads><<<int(d.rows)*ranks,threads,0,stream>>>(
        static_cast<const uint4*>(d.x_ptr),static_cast<unsigned*>(d.out_ptr),d.scale*(16.f*ranks));
    return cudaGetLastError();
}

} // namespace fhad::sm90a
