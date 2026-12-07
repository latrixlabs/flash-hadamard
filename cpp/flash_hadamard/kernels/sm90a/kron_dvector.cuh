#pragma once
#include "kron_double.cuh"
#include <cute/arch/mma_sm90.hpp>

namespace fhad::sm90a {

// Each input subgroup transforms one chunk in FP32. The shared vector
// groups the two values of j_bit1 and one high packet bit, instead of a
// contiguous float4. j_bit0 goes to the low N bit of the subsequent DMMA;
// that way the adjacent D entries of a lane become adjacent output floats.
template<int N,int Sub,bool SameSlot>
__device__ __forceinline__ void kron_dexchange(const float4* x,float4* s,int c) {
    constexpr int P=N/(4*Sub);
    static_assert(P%2==0 && Sub>=8);
    int l=threadIdx.x%Sub;
    float4 v[P];
    #pragma unroll
    for (int i=0;i<P;i++) {
        float4 a=x[i*Sub+l];
        f4_pair(a.x,a.y); f4_pair(a.z,a.w);
        f4_pair(a.x,a.z); f4_pair(a.y,a.w);
        v[i]=a;
    }
    vector_axis(v);
    #pragma unroll
    for (int bit=1;bit<Sub;bit*=2) {
        unsigned neg=(l&bit)?0x80000000u:0u;
        #pragma unroll
        for (int i=0;i<P;i++) {
            v[i].x=lane_axis(v[i].x,bit,~0u,neg); v[i].y=lane_axis(v[i].y,bit,~0u,neg);
            v[i].z=lane_axis(v[i].z,bit,~0u,neg); v[i].w=lane_axis(v[i].w,bit,~0u,neg);
        }
    }
    if constexpr (SameSlot) __syncwarp(); // all subgroup loads have completed before permutation
    int j=l^(c%8);
    #pragma unroll
    for (int i=0;i<P;i+=2) {
        auto a=v[i], b=v[i+1];
        s[i*Sub+j]=make_float4(a.x,a.z,b.x,b.z);
        // XOR the K residue into both addresses; shift odd columns four
        // vector banks away. No padding: the same slot can receive the
        // raw input row from a single contiguous bulk transfer.
        s[(i+1)*Sub+(j^4)]=make_float4(a.y,a.w,b.y,b.w);
    }
}

__device__ __forceinline__ void kron_dmma16(double (&d)[4],const double (&a)[8],double b0,double b1,double b2,double b3) {
    cute::SM90::MMA_16x8x16_F64F64F64F64_TN::fma(d[0],d[1],d[2],d[3],a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],
                                                  b0,b1,b2,b3,d[0],d[1],d[2],d[3]);
}

template<int Bytes>
__device__ __forceinline__ void kron_bulk_fp32(float4* s,const float4* x,unsigned bar) {
    unsigned dst=uint32_t(__cvta_generic_to_shared(s));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar),"n"(Bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                 :: "r"(dst),"l"(x),"n"(Bytes),"r"(bar) : "memory");
}

template<int Q,int N,int W,int Sub,int Cohorts=1,bool Bulk=true>
__global__ __launch_bounds__(W*32) void kron_dvectors(const float4* x,float4* y,const float* h,
                                                       bool tr,float scale,int64_t count) {
    constexpr int ms=(Q+15)/16,ks=(Q+15)/16,strips=N/32;
    constexpr int pitch=N/4,tile=Q*pitch;
    constexpr int cohort_warps=W/Cohorts, mtiles=ms/Cohorts;
    static_assert(W%Cohorts==0 && ms%Cohorts==0);
    static_assert(strips%cohort_warps==0 && Q%4==0 && (Q*Sub)%32==0);
    extern __shared__ float4 dvsm[];
    __shared__ unsigned long long bars[2];
    unsigned bar=uint32_t(__cvta_generic_to_shared(bars));
    if constexpr (Bulk) {
        if (threadIdx.x==0) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar+8) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            kron_bulk_fp32<tile*16>(dvsm,x+int64_t(blockIdx.x)*tile,bar);
        }
        __syncthreads();
    }
    int lane=threadIdx.x%32,warp=threadIdx.x/32,t=lane%4,g=lane/4;
    // The product of two FP32 numbers is exact in FP64. Amortize both
    // promotions and the output scale over all j and all grid-stride rows.
    // A cohort owns the same M panel across grid-stride rows. This bounds
    // both retained coefficients and live accumulators at larger Q.
    int first_m=warp/cohort_warps*mtiles*16;
    double a[mtiles][ks][8];
    #pragma unroll
    for (int mb=0;mb<mtiles;mb++)
    #pragma unroll
    for (int k=0;k<ks;k++) {
        #pragma unroll
        for (int i=0;i<4;i++) {
            a[mb][k][2*i]=kron_coef<Q>(h,first_m+16*mb+g,k*16+i*4+t,tr)*double(scale);
            a[mb][k][2*i+1]=kron_coef<Q>(h,first_m+16*mb+g+8,k*16+i*4+t,tr)*double(scale);
        }
    }
    unsigned cycle=0;
    for (int64_t row=blockIdx.x;row<count;row+=gridDim.x,cycle++) {
        int64_t base=row*tile;
        float4* s=dvsm;
        const float4* src=x+base;
        if constexpr (Bulk) {
            int side=cycle&1;
            s+=side*tile;
            if (threadIdx.x==0 && row+gridDim.x<count) {
                kron_bulk_fp32<tile*16>(dvsm+(side^1)*tile,x+(row+gridDim.x)*tile,bar+(side^1)*8);
            }
            unsigned done;
            do {
                asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p;}"
                             : "=r"(done) : "r"(bar+side*8),"r"((cycle/2)&1) : "memory");
            } while (!done);
            __syncwarp();
            src=s;
        }
        // A 40x1024 tile is 160 KiB. For single-buffer operation load
        // directly into FWHT registers and publish only the DMMA layout.
        for (int c=threadIdx.x/Sub;c<Q;c+=W*32/Sub)
            kron_dexchange<N,Sub,Bulk>(src+c*pitch,s+c*pitch,c);
        __syncthreads();
        #pragma unroll 1
        for (int strip=warp%cohort_warps;strip<strips;strip+=cohort_warps) {
            int u=strip/(Sub/4), l=strip%(Sub/4)*4;
            int j=(u*2+g%2)*Sub+((l+g/2)^((g%2)*4));
            double d[mtiles][4][4]={};
            #pragma unroll
            for (int k=0;k<ks;k++) {
                float4 b[4];
                #pragma unroll
                for (int i=0;i<4;i++) {
                    int c=k*16+i*4;
                    b[i]=c<Q ? s[(c+t)*pitch+(j^((c+t)%8))] : make_float4(0.f,0.f,0.f,0.f);
                }
                #pragma unroll
                for (int mb=0;mb<mtiles;mb++) {
                    kron_dmma16(d[mb][0],a[mb][k],b[0].x,b[1].x,b[2].x,b[3].x);
                    kron_dmma16(d[mb][1],a[mb][k],b[0].y,b[1].y,b[2].y,b[3].y);
                    kron_dmma16(d[mb][2],a[mb][k],b[0].z,b[1].z,b[2].z,b[3].z);
                    kron_dmma16(d[mb][3],a[mb][k],b[0].w,b[1].w,b[2].w,b[3].w);
                }
            }
            #pragma unroll
            for (int mb=0;mb<mtiles;mb++) {
                int m=first_m+mb*16+g;
                #pragma unroll
                for (int i=0;i<2;i++) {
                    int col=(u*2+i)*Sub+l+t;
                    auto* lo=d[mb][2*i]; auto* hi=d[mb][2*i+1];
                    if (m<Q) y[base+m*pitch+col]=make_float4(lo[0],lo[1],hi[0],hi[1]);
                    if (m+8<Q) y[base+(m+8)*pitch+col]=make_float4(lo[2],lo[3],hi[2],hi[3]);
                }
            }
        }
        // Release the slot for a later asynchronous refill.
        if constexpr (Bulk) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
    }
}

template<int Q,int N,int W,int Sub,int Cohorts=1,bool Bulk=true>
cudaError_t kron_vector_double(const HadamardKronDesc& d,cudaStream_t stream) {
    constexpr int bytes=(Bulk?2:1)*sizeof(float4)*Q*(N/4);
    auto kernel=kron_dvectors<Q,N,W,Sub,Cohorts,Bulk>;
    if constexpr (bytes>48*1024) {
        auto e=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if (e!=cudaSuccess) return e;
    }
    int dev,sms,occ;
    auto err=cudaGetDevice(&dev); if (err!=cudaSuccess) return err;
    err=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev); if (err!=cudaSuccess) return err;
    err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,kernel,W*32,bytes); if (err!=cudaSuccess) return err;
    int grid=std::min(grid_size(d.rows),sms*occ);
    auto x=static_cast<const float4*>(d.x_ptr); auto y=static_cast<float4*>(d.out_ptr);
    auto h=d.hq_f32_ptr; bool tr=d.transpose; float scale=d.scale; int64_t rows=d.rows;
    void* args[]={&x,&y,&h,&tr,&scale,&rows};
    return cudaLaunchKernel(kernel,dim3(grid),dim3(W*32),args,bytes,stream);
}

} // namespace fhad::sm90a
