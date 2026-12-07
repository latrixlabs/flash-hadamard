#pragma once
#include "pow2_packets.cuh"
#include <cooperative_groups.h>

namespace fhad::sm120a::decode_grid {
using namespace packets;
using T=__nv_bfloat16;

// [16 outer,128 middle,16 inner]. One warp transforms the 16x16 outer
// and inner digits, issuing exactly one 32B sector per outer index.
// After the handoff a CTA sees adjacent full [128,16] output slabs and
// never overwrites a word that another CTA needs in the second phase.
template<int Slabs>
__global__ __launch_bounds__(256*Slabs) void exchange(const uint4* x,uint4* y,float scale) {
    __shared__ uint4 buf[Slabs][256];
    constexpr int Blocks=16/Slabs;
    int tile=blockIdx.x%Blocks, row=blockIdx.x/Blocks;
    x+=row*4096; y+=row*4096;
    int t=threadIdx.x,l=t%32,w=t/32;
    int off=(l/2)*256+tile*(16*Slabs)+w*2+l%2;
    uint4 h=matrix<T,true>(l);
    y[off]=low_packet<T>(x[off],h);
    cooperative_groups::this_grid().sync();

    uint4* slab=y+(tile*Slabs+t/256)*256;
    int v=t%256,r=v/2,rot=(r/4)&3;
    uint4* loc=&buf[t/256][v ^ ((r/16)&7)];
    unsigned* s=reinterpret_cast<unsigned*>(buf[t/256]);
    uint4 u=slab[v];
    if(rot&1) u=make_uint4(u.y,u.x,u.w,u.z);
    if(rot&2) u=make_uint4(u.z,u.w,u.x,u.y);
    *loc=u;
    __syncthreads();
    uint4 m=h;
    // Block diagonal H8 x I2. Undo the minus on the odd diagonal of H2.
    unsigned mask=(l&4)? 0xffff0000u : 0xffffu;
    m.x=(m.x^0x80000000u)&mask; m.y=(m.y^0x80000000u)&mask;
    m.z=(m.z^0x80000000u)&mask; m.w=(m.w^0x80000000u)&mask;
    int p=(l*32+w%8)^l;
    float4 a=dot<T>(m,s[p],s[p^8]), b=dot<T>(m,s[p^16],s[p^24]);
    uint4 last=matrix<T,false>(l);
    float4 c=dot<T>(last,pack_pair<T>(a.x,a.y),pack_pair<T>(b.x,b.y));
    float4 d=dot<T>(last,pack_pair<T>(a.z,a.w),pack_pair<T>(b.z,b.w));
    s[p]=pack_pair<T>(c.x*scale,c.y*scale); s[p^8]=pack_pair<T>(d.x*scale,d.y*scale);
    s[p^16]=pack_pair<T>(c.z*scale,c.w*scale); s[p^24]=pack_pair<T>(d.z*scale,d.w*scale);
    __syncthreads();
    u=*loc;
    if(rot&1) u=make_uint4(u.y,u.x,u.w,u.z);
    if(rot&2) u=make_uint4(u.z,u.w,u.x,u.y);
    slab[v]=u;
}
inline cudaError_t launch(const HadamardPow2Desc& d,cudaStream_t stream) {
    constexpr int S=2;
    const uint4* x=static_cast<const uint4*>(d.x_ptr);
    uint4* y=static_cast<uint4*>(d.out_ptr);
    float scale=d.scale*4096.f;
    void* args[]={&x,&y,&scale};
    auto err=cudaLaunchCooperativeKernel((const void*)exchange<S>,int(d.rows)*(16/S),256*S,args,0,stream);
    if(err!=cudaErrorCooperativeLaunchTooLarge && err!=cudaErrorNotSupported) return err;
    (void)cudaGetLastError();
    return packets::launch<T,8192,32,4>(d,stream);
}
} // namespace fhad::sm120a::decode_grid
