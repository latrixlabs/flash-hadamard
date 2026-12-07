// Included inside deepgemm. The eight columns of the B fragment represent
// eight input rows. This lets the A fragment contain the native norm
// weights times the Walsh signs: there is no rounding of x*w to TF32.
namespace octet {

using octet_mma::rotate;
using octet_mma::mma;
using octet_mma::word;

template<bool Odd,bool Pow2,bool Relative=false>
__device__ __forceinline__ unsigned encode(const RmsNormHadamardQuantDesc& d,int64_t row,int group,
                                            const float4 (&a)[8],float fac) {
    int g=(threadIdx.x%32)/4;
    float pk=0.f;
    #pragma unroll
    for(int p=0;p<8;p++) pk=fmaxf(pk,fmaxf(fabsf(Odd?a[p].y:a[p].x),fabsf(Odd?a[p].w:a[p].z)));
    #pragma unroll
    for(int i=4;i<=16;i*=2) pk=fmaxf(pk,__shfl_xor_sync(~0u,pk,i));
    unsigned code; float mul;
    if constexpr(Relative) {
        static_assert(!Pow2);
        // For a normal MN-major group the common RMS factor cancels.
        // Smaller nonzero peaks always need floor repair at a safe RMS.
        float rcp; asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(rcp) : "f"(fmaxf(pk,1e-25f)));
        mul=448.f*rcp;
        mul=fmaf(fmaf(-fmaxf(pk,1e-25f),mul,448.f),rcp,mul);
        code=__float_as_uint(pk);
    } else if constexpr(Pow2) {
        unsigned bits=__float_as_uint(pk*fac);
        int e=int(bits>>23)-8+((bits&0x7fffffu)>0x600000u);
        code=bits?min(254,max(1,e)):0;
        mul=fac*(code==254 ? 0x1p-127f : __uint_as_float((254u-code)<<23));
        if(!code) mul=0.f;
    } else {
        float den=fmaxf(pk*(fac*(1.f/448.f)),1e-12f); code=__float_as_uint(den);
        float rcp; asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(rcp) : "f"(den));
        mul=fac*rcp;
    }
    auto dst=reinterpret_cast<uint2*>(static_cast<uint8_t*>(d.out_ptr)+row*d.out_row_stride)+group*16+(g&3)+8*(g/4);
    #pragma unroll
    for(int j=0;j<2;j++) {
        unsigned b[4];
        #pragma unroll
        for(int k=0;k<4;k++) {
            float4 v=a[j*4+k]; b[k]=fp8_pair(mul*(Odd?v.y:v.x),mul*(Odd?v.w:v.z));
        }
        if(row<d.rows) dst[4*j]=make_uint2(b[0]|(b[1]<<16),b[2]|(b[3]<<16));
    }
    return code;
}

// Wide fallback for nonzero native operands outside the safe HMMA
// exponent window. Read the stored (unrotated) rounded residual, never
// re-add a possibly in-place residual after a cluster rendezvous.
template<class T,int F,int K>
__device__ __forceinline__ void wide_group(const RmsNormHadamardQuantDesc& d,int64_t first,int group) {
    int l=threadIdx.x%32;
    for(int r=0;r<8 && first+r<d.rows;r++) {
        int64_t row=first+r;
        auto h=(F&Add)?static_cast<const T*>(d.residual_out_ptr)+row*d.residual_out_row_stride:
                        static_cast<const T*>(d.x_ptr)+row*d.x_row_stride;
        double sum=0.;
        #pragma unroll 1
        for(int p=l;p<K/8;p+=32) sum=squares<T>(reinterpret_cast<const uint4*>(h)[p],sum);
        sum=warp_sum(sum);
        double fac=rsqrt(fma(__shfl_sync(~0u,sum,0),1./double(K),double(d.eps)))*(1./sqrt(128.));
        unsigned sc=quant_group<T,F,true>(d,row,group,reinterpret_cast<const uint2*>(h)[group*32+l],fac);
        if(!l) {
            if constexpr(F&UE8) reinterpret_cast<uint8_t*>(static_cast<unsigned*>(d.scales_ptr)+int64_t(group/4)*d.scale_stride+row)[group%4]=sc;
            else static_cast<unsigned*>(d.scales_ptr)[int64_t(group)*d.scale_stride+row]=sc;
        }
    }
}

// Per halfword: bit 15 set means nonzero magnitude and exponent outside
// [96,159]. Within the window even the smallest nonzero weighted sum
// has a representable reciprocal. No carry between the 15-bit magnitudes.
__device__ __forceinline__ unsigned outside(unsigned x) {
    unsigned a=x&0x7fff7fffu;
    return (a+0x7fff7fffu) & (~(a+0x50005000u) | (a+0x30003000u)) & 0x80008000u;
}
__device__ __forceinline__ unsigned outside(uint4 a) {
    return outside(a.x)|outside(a.y)|outside(a.z)|outside(a.w);
}

template<class T,int F,bool Norm>
__device__ __forceinline__ void finish(const RmsNormHadamardQuantDesc& d,int64_t first,int group,
                                        const uint4 (&x)[4],float fa,float fb) {
    int lane=threadIdx.x%32,t=lane%4;
    uint4 w[4];
    if constexpr (Norm) {
        #pragma unroll
        for(int i=0;i<4;i++) w[i]=static_cast<const uint4*>(d.norm_weight_ptr)[group*16+4*i+t];
    }
    float4 a[8]; rotate<T,Norm>(x,w,a);
    int64_t row=first+2*t;
    unsigned c0=encode<false,(F&UE8)!=0>(d,row,group,a,fa);
    unsigned c1=encode<true,(F&UE8)!=0>(d,row+1,group,a,fb);
    if(lane<4) {
        if constexpr(F&UE8) {
            // This path requires K divisible by 512: one disjoint byte
            // writer per group, no read/modify/write or partial tail word.
            auto ptr=reinterpret_cast<uint8_t*>(static_cast<unsigned*>(d.scales_ptr)+int64_t(group/4)*d.scale_stride+row)+(group%4);
            if(row<d.rows) ptr[0]=c0;
            if(row+1<d.rows) ptr[4]=c1;
        } else {
            auto ptr=static_cast<unsigned*>(d.scales_ptr)+int64_t(group)*d.scale_stride+row;
            if(row+1<d.rows) *reinterpret_cast<uint2*>(ptr)=make_uint2(c0,c1);
            else if(row<d.rows) ptr[0]=c0;
        }
    }
}

template<class T>
__global__ __launch_bounds__(128) void plain(const __grid_constant__ RmsNormHadamardQuantDesc d) {
    int lane=threadIdx.x%32,group=int(blockIdx.x)*4+threadIdx.x/32;
    if(group>=d.dim/128) return;
    int64_t first=int64_t(blockIdx.y)*8,row=first+lane/4;
    uint4 h[4]{};
    if(row<d.rows) {
        auto x=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride)+group*16+lane%4;
        #pragma unroll
        for(int i=0;i<4;i++) h[i]=x[i*4];
    }
    finish<T,H128,false>(d,first,group,h,11.31370849898476f,11.31370849898476f);
}

// Each producer warp owns one row of an octet. The diagonal of a native
// Gram contraction supplies sixteen squares per B column. The consumers
// use the same packets as 8-row tiles, offset by half a bank set on odd
// rows to avoid LDS.128 conflicts. Long K stripes exchange only RMS sums.
template<class T,int F,int G,int R,int W>
__global__ void __cluster_dims__(R,1,1) __launch_bounds__(32*W) staged(const __grid_constant__ RmsNormHadamardQuantDesc d) {
    constexpr int RW=W/8;
    static_assert(W%8==0 && R*RW<=32 && G%2==0);
    int rank=blockIdx.x%R,warp=threadIdx.x/32,lane=threadIdx.x%32,r=warp%8;
    int g=lane/4,t=lane%4;
    int64_t first=int64_t(blockIdx.x/R)*8,row=first+r;
    auto cluster=cooperative_groups::this_cluster();
    extern __shared__ uint4 stage[];
    __shared__ float part[8][RW],norm[8];
    unsigned bad=0;
    // Scan each shared gamma vector just once per stripe, not once per
    // octet consumer. Until the norm is known the weights stay native.
    if constexpr(std::is_same_v<T,__nv_bfloat16>) {
        for(int i=threadIdx.x;i<G*16;i+=W*32) {
            uint4 z=static_cast<const uint4*>(d.norm_weight_ptr)[rank*16*G+i];
            #pragma unroll
            for(int j=0;j<4;j++) {
                unsigned v=word(z,j);
                bad|=(((v&0x7fff7fffu)+0x30803080u)&0x80008000u); // |w| >= 2^32
            }
            if constexpr(F&UE8) bad|=outside(z);
        }
    }
    float4 c{};
    #pragma unroll 4
    for(int i=32*(warp/8)+lane;i<16*G;i+=32*RW) {
        uint4 h{};
        if(row<d.rows) {
            int p=rank*16*G+i;
            h=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride)[p];
            if constexpr(F&Add) {
                auto b=reinterpret_cast<const uint4*>(static_cast<const T*>(d.residual_ptr)+row*d.residual_row_stride)[p];
                h=make_uint4(add2<T>(h.x,b.x),add2<T>(h.y,b.y),add2<T>(h.z,b.z),add2<T>(h.w,b.w));
                reinterpret_cast<uint4*>(static_cast<T*>(d.residual_out_ptr)+row*d.residual_out_row_stride)[p]=h;
            }
        }
        if constexpr((F&UE8) && std::is_same_v<T,__nv_bfloat16>) bad|=outside(h);
        stage[(i/16)*128+r*16+((i%16)^((r&1)*4))]=h;
        c=mma<T>(h.x,0,h.y,0,h.x,h.y,c);
        c=mma<T>(h.z,0,h.w,0,h.z,h.w,c);
    }
    float sum=(g/2==t)?((g&1)?c.y:c.x):0.f;
    #pragma unroll
    for(int bit=16;bit;bit/=2) sum+=__shfl_down_sync(~0u,sum,bit);
    if(!lane) part[r][warp/8]=sum;
    if constexpr(R>1) cluster.sync(); else __syncthreads();
    if(warp<8) {
        sum=0.f;
        if(lane<R*RW) {
            auto ptr=&part[r][lane%RW];
            if constexpr(R>1) ptr=cluster.map_shared_rank(ptr,lane/RW);
            sum=*ptr;
        }
        #pragma unroll
        for(int bit=16;bit;bit/=2) sum+=__shfl_down_sync(~0u,sum,bit);
        if(!lane) norm[r]=0.08838834764831844f*rsqrtf(fmaf(sum,1.f/(128*G*R),d.eps));
    }
    if constexpr(R>1) cluster.barrier_arrive();
    if constexpr(std::is_same_v<T,__nv_bfloat16>) bad=__syncthreads_or(bad!=0);
    else __syncthreads();
    float fa=norm[2*t],fb=norm[2*t+1];
    if constexpr(std::is_same_v<T,__nv_bfloat16>) {
        // |x| <= sqrt(K/128)/fac. This guard bounds products/sums well
        // within F32. For MN scales, FTZ on a tiny native operand then
        // contributes less than the quantizer floor even at maximum fac.
        if(bad || __any_sync(~0u,!(fa>=0x1p-24f && fa<=0x1p20f && fb>=0x1p-24f && fb<=0x1p20f))) {
            if constexpr(R>1) cluster.barrier_wait();
            for(int j=warp;j<G;j+=W) wide_group<T,F,128*R*G>(d,first,j+rank*G);
            return;
        }
    }
    for(int j=warp;j<G;j+=W) {
        uint4 h[4];
        #pragma unroll
        for(int i=0;i<4;i++) h[i]=stage[j*128+g*16+((4*i+t)^((g&1)*4))];
        finish<T,F,true>(d,first,j+rank*G,h,fa,fb);
    }
    if constexpr(R>1) cluster.barrier_wait();
}

template<class T,int F,int G,int R,int W>
inline bool launch(const RmsNormHadamardQuantDesc& d,cudaStream_t stream) {
    constexpr int bytes=G*128*sizeof(uint4);
    if constexpr(bytes>47000) if(cudaFuncSetAttribute(staged<T,F,G,R,W>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess) return false;
    staged<T,F,G,R,W><<<int((d.rows+7)/8*R),W*32,bytes,stream>>>(d);
    return true;
}

#include "octet_latescale.cuh"

} // namespace octet
