#pragma once
#include "mma_slab.cuh"
#include <cooperative_groups.h>

namespace fhad::sm90a {

// One pair of H16 dots for each column. Combine the neighbouring high
// index (H2) before the native cast. Slices h0/h1 use H16/32 to prevent
// native overflow of even a fully correlated input.
template<class T>
__device__ __forceinline__ void pair_word(uint4 h, unsigned a,unsigned b,unsigned c,unsigned d,
    unsigned e,unsigned f,unsigned g,unsigned j,uint4& sum,uint4& diff) {
    QuadF t0=left_mma<T>(h,__byte_perm(a,b,0x5410),__byte_perm(c,d,0x5410));
    QuadF t1=left_mma<T>(h,__byte_perm(a,b,0x7632),__byte_perm(c,d,0x7632));
    QuadF u0=left_mma<T>(h,__byte_perm(e,f,0x5410),__byte_perm(g,j,0x5410));
    QuadF u1=left_mma<T>(h,__byte_perm(e,f,0x7632),__byte_perm(g,j,0x7632));
    sum=make_uint4(pack_rn<T>(t0.x+u0.x,t1.x+u1.x),pack_rn<T>(t0.y+u0.y,t1.y+u1.y),
                   pack_rn<T>(t0.z+u0.z,t1.z+u1.z),pack_rn<T>(t0.w+u0.w,t1.w+u1.w));
    diff=make_uint4(pack_rn<T>(t0.x-u0.x,t1.x-u1.x),pack_rn<T>(t0.y-u0.y,t1.y-u1.y),
                    pack_rn<T>(t0.z-u0.z,t1.z-u1.z),pack_rn<T>(t0.w-u0.w,t1.w-u1.w));
}

__device__ __forceinline__ void publish_stripe(uint4* s,int pitch,int col,int g,uint4 w,uint4 x,uint4 y,uint4 z) {
    s[g*pitch+col]=make_uint4(w.x,x.x,y.x,z.x); s[g*pitch+(col^1)]=make_uint4(w.y,x.y,y.y,z.y);
    s[(g+8)*pitch+col]=make_uint4(w.z,x.z,y.z,z.z); s[(g+8)*pitch+(col^1)]=make_uint4(w.w,x.w,y.w,z.w);
}

template<class T,int Warps>
__global__ void __cluster_dims__(2,1,1) __launch_bounds__(Warps*32) slab_pair(const uint4* x,uint4* y,float scale) {
    extern __shared__ uint4 stage[];
    constexpr int low=2048, pitch=low/8;
    auto cluster=cooperative_groups::this_cluster();
    int rank=cluster.block_rank(),lane=threadIdx.x%32,g=lane/4,t=lane%4;
    int64_t base=int64_t(blockIdx.x/2)*(65536/8);
    uint4 h=h_fragment<T,true,false,true>(lane);
    cluster.sync();
    auto left=cluster.map_shared_rank(stage,0),right=cluster.map_shared_rank(stage,1);
    // Input: rank owns half the low columns across all high bits.
    // Output: rank owns a full low column slab for one high output bit.
    for (int strip0=threadIdx.x/32;strip0<low/128;strip0+=Warps) {
        int strip=strip0+rank*(low/128);
        const uint4* s=x+base+2*t*(2*pitch)+strip*8+g;
        uint4 a=s[0],b=s[2*pitch],c=s[16*pitch],d=s[18*pitch];
        uint4 e=s[pitch],f=s[3*pitch],j=s[17*pitch],k=s[19*pitch];
        uint4 u0,u1,u2,u3,v0,v1,v2,v3;
        pair_word<T>(h,a.x,b.x,c.x,d.x,e.x,f.x,j.x,k.x,u0,v0);
        pair_word<T>(h,a.y,b.y,c.y,d.y,e.y,f.y,j.y,k.y,u1,v1);
        pair_word<T>(h,a.z,b.z,c.z,d.z,e.z,f.z,j.z,k.z,u2,v2);
        pair_word<T>(h,a.w,b.w,c.w,d.w,e.w,f.w,j.w,k.w,u3,v3);
        int col=((8*strip+2*t)^(g&1));
        publish_stripe(left,pitch,col,g,u0,u1,u2,u3);
        publish_stripe(right,pitch,col,g,v0,v1,v2,v3);
    }
    cluster.sync(); // all DSMEM writes published, subsequent reads are local only
    for (int slab=threadIdx.x/32;slab<16;slab+=Warps) {
        warp_finish<T,low>(stage+slab*pitch+(lane^(slab&1)),y+base+(2*slab+rank)*pitch+lane,scale);
    }
}

template<class T,int Warps>
cudaError_t paired_slabs(const HadamardPow2Desc& d,cudaStream_t stream) {
    constexpr int bytes=64*1024;
    auto e=cudaFuncSetAttribute(slab_pair<T,Warps>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if (e!=cudaSuccess) return e;
    slab_pair<T,Warps><<<int(d.rows)*2,Warps*32,bytes,stream>>>(static_cast<const uint4*>(d.x_ptr),
                    static_cast<uint4*>(d.out_ptr),d.scale*512.f);
    return cudaGetLastError();
}

} // namespace fhad::sm90a
