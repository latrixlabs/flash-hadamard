#pragma once
#include "mma_warp.cuh"

namespace fhad::sm90a {

// The exchange tile is in four planes of packed pairs. Think of an
// eight-element packet as j = [packet,plane,e]. The eight columns of an
// MMA are [packet_lo2,e], NOT the eight successive elements of a packet.
// Thus four MMAs (one per plane) give each output lane a complete uint4;
// neither a fragment shuffle nor an epilogue shared tile is necessary.

template<class T,int N>
__device__ __forceinline__ uint4 kron_inner_h1(int lane) {
    if constexpr (N != 64) return h_fragment<T,false,N==128>(lane);
    // At N=64 a warp packet contains four independent chunks. The second
    // H16 keeps axes 1 and 2 (the two chunk ID bits) block diagonal.
    unsigned row=lane>>2, col=(lane&3)*2;
    uint4 h=h_fragment<T,false,false>(lane);
    if ((row^col)&6) return make_uint4(0,0,0,0);
    unsigned mask=(__popc(row&col&6)&1)*0x80008000u;
    return make_uint4(h.x^mask,h.y^mask,h.z^mask,h.w^mask);
}

template<class T,int Q,int N,int W>
__device__ __forceinline__ void kron_inner(const uint4* x, unsigned* stage) {
    constexpr int pitch=N/8, sp=pitch+4, plane=Q*sp;
    constexpr int P=N>=256 ? N/256 : 1;
    constexpr int warp_tiles=Q*pitch/(32*P);
    static_assert(Q*pitch%(32*P)==0);
    int lane=threadIdx.x&31;
    uint4 h0=h_fragment<T,true,false>(lane), h1=kron_inner_h1<T,N>(lane);
    for (int tile=threadIdx.x/32; tile<warp_tiles; tile+=W) {
        int off=tile*(32*P)+lane;
        float v[P][8];
        #pragma unroll
        for (int p=0;p<P;p++) warp_tile256<T>(x[off+32*p],h0,h1,v[p]);
        register_wht(v);
        #pragma unroll
        for (int p=0;p<P;p++) {
            int packet=off+32*p;
            int i=(packet/pitch)*sp+packet%pitch;
            // Store a chunk average so the intermediate fits back in fp16
            // for any finite fp16 input. The dense epilogue undoes 1/N.
            uint4 a=pack_scaled<T>(v[p],16.f/N);
            stage[i]=a.x; stage[i+plane]=a.y;
            stage[i+plane*2]=a.z; stage[i+plane*3]=a.w;
        }
    }
}

// A row-major m16k16 fragment of H or H^T, zero padded on both axes.
template<int Q>
__device__ __forceinline__ unsigned kron_hword(const unsigned short* h,int m,int k,bool tr) {
    if (m>=Q || k>=Q) return 0;
    if (!tr) return *reinterpret_cast<const unsigned*>(h+m*Q+k);
    return unsigned(h[k*Q+m]) | (unsigned(h[(k+1)*Q+m])<<16);
}

template<int Q>
__device__ __forceinline__ uint4 kron_hfrag(const unsigned short* h,int m,int k,bool tr) {
    return make_uint4(kron_hword<Q>(h,m,k,tr),kron_hword<Q>(h,m+8,k,tr),
                      kron_hword<Q>(h,m,k+8,tr),kron_hword<Q>(h,m+8,k+8,tr));
}

__device__ __forceinline__ uint4 kron_bfrag(const unsigned* ptr) {
    uint4 b;
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w) : "r"(addr));
    return b;
}

template<class T>
__device__ __forceinline__ void kron_mma(QuadF& d,uint4 a,unsigned b0,unsigned b1) {
    if constexpr (std::is_same_v<T,__half>)
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w) : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
    else
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w) : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}

template<class T,bool Upper>
__device__ __forceinline__ uint4 kron_pack_d(QuadF (&d)[4],float s) {
    unsigned p[4];
    #pragma unroll
    for (int i=0;i<4;i++)
        p[i]=Upper ? pack_rn<T>(s*d[i].z,s*d[i].w) : pack_rn<T>(s*d[i].x,s*d[i].y);
    return make_uint4(p[0],p[1],p[2],p[3]);
}

template<class T,int Q,int N,int W,int J>
__global__ __launch_bounds__(W*32) void kron_tc(const uint4* x,uint4* y,
                        const unsigned short* h,bool tr,float scale) {
    static_assert(Q%4==0 && N%(J*32)==0);
    constexpr int pitch=N/8, sp=pitch+4, plane=Q*sp;
    constexpr int strips=N/(32*J), tasks=((Q+15)/16)*strips;
    extern __shared__ __align__(16) unsigned kron_s[];
    int64_t base=int64_t(blockIdx.x)*(Q*pitch);
    kron_inner<T,Q,N,W>(x+base,kron_s);
    __syncthreads();
    int lane=threadIdx.x&31, warp=threadIdx.x/32, t=lane&3, g=lane>>2;
    for (int task=warp;task<tasks;task+=W) {
        int m=(task/strips)*16+g;
        int col=(task%strips)*(4*J);
        QuadF d[J][4]={};
        #pragma unroll ((Q<=32) ? (Q+15)/16 : 1)
        for (int k=0;k<Q;k+=16) {
            uint4 a=kron_hfrag<Q>(h,m,k+t*2,tr);
            // Unused K rows in the last B tile may alias any valid row,
            // since the matching A columns are zero-padded.
            const unsigned* ptr=kron_s+min(k+(lane&15),Q-1)*sp+(lane>>4)*plane+col;
            #pragma unroll
            for (int j=0;j<J;j++) {
                uint4 lo=kron_bfrag(ptr+j*4);
                uint4 hi=kron_bfrag(ptr+2*plane+j*4);
                kron_mma<T>(d[j][0],a,lo.x,lo.y); kron_mma<T>(d[j][1],a,lo.z,lo.w);
                kron_mma<T>(d[j][2],a,hi.x,hi.y); kron_mma<T>(d[j][3],a,hi.z,hi.w);
            }
        }
        #pragma unroll
        for (int j=0;j<J;j++) {
            int dest=m*pitch+col+4*j+t;
            if (m<Q) y[base+dest]=kron_pack_d<T,false>(d[j],scale);
            if (m+8<Q) y[base+dest+8*pitch]=kron_pack_d<T,true>(d[j],scale);
        }
    }
}

template<class T,int Q,int N,int W,int J>
cudaError_t kron_native_tile(const HadamardKronDesc& d,cudaStream_t stream) {
    constexpr int bytes=sizeof(unsigned)*4*Q*(N/8+4);
    if constexpr (bytes>48*1024) {
        auto err=cudaFuncSetAttribute(kron_tc<T,Q,N,W,J>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if (err!=cudaSuccess) return err;
    }
    // Submit the parameters directly; the launch call itself returns the
    // status (no push/pop launch configuration or last-error query).
    auto x=static_cast<const uint4*>(d.x_ptr);
    auto y=static_cast<uint4*>(d.out_ptr);
    auto h=static_cast<const unsigned short*>(d.hq_native_ptr);
    bool tr=d.transpose;
    float scale=d.scale*N;
    void* args[]={&x,&y,&h,&tr,&scale};
    return cudaLaunchKernel(kron_tc<T,Q,N,W,J>,dim3(unsigned(d.rows)),dim3(32*W),args,bytes,stream);
}

} // namespace fhad::sm90a
