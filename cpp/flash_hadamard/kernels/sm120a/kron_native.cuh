#pragma once
#include "mma_primitives.cuh"

namespace fhad::sm120a::kron {

// One warp loads 256 contiguous elements. Each left H16 multiplication
// performs four axes and exchanges lane[4:2] with the three low B-index
// bits. The second multiplication restores packet order. For shorter
// chunks the bits of the chunk number pass through the second matrix.
template<class T,int N,bool First>
__device__ __forceinline__ uint4 sylvester(int lane) {
    constexpr int keep=First ? 0 : (N==64 ? 6 : (N==128 ? 4 : 0));
    constexpr float mag=First ? (1.f/16) : (16.f/N);
    unsigned m=lane/4, k=(lane%4)*2;
    unsigned neg=(__popc(m&k&~keep)&1)*0x80008000u;
    unsigned p=pack_pair<T>(mag,mag)^neg^((m&1u)<<31);
    unsigned s=p^0x80008000u;
    if constexpr(keep!=0) if ((m^k)&keep) p=s=0;
    return make_uint4(p,p,p,s);
}

template<class T>
__device__ __forceinline__ float4 mult(uint4 a,unsigned b0,unsigned b1,float4 c={}) {
    return mma_m16n8k16<T>(a.x,a.y,a.z,a.w,b0,b1,c);
}

__device__ __forceinline__ void radix2(float& a,float& b) {
    float sum=a+b, dif=a-b; a=sum; b=dif;
}

// Four planes of 32-bit words; within each plane a word is a pair of
// neighbouring j values. Skew a 16B sector by the chunk number. Both
// warp stores and 8-row transposed ldmatrix loads then span all banks.
template<int N,bool Local>
__device__ __forceinline__ int address(int c,int packet) {
    int word=(c*(N/8)+packet)^((c&7)*4);
    if constexpr (Local) {
        // The four pair planes live within the 256-element input tile
        // owned by this warp (or N elements for a longer inner chunk).
        constexpr int extent=N>256 ? N/8 : 32;
        word=(word&~(extent-1))*4+(word&(extent-1));
    }
    return word;
}

template<class T,int Q,int N,int Warps,bool Local=false>
__device__ __forceinline__ void inner_packets(const uint4* x,unsigned* shared) {
    constexpr int P=N>256 ? N/256 : 1, plane=Q*(N/8);
    constexpr int tiles=plane/(32*P), gap=Local ? 32*P : plane;
    static_assert(plane%(32*P)==0 && N>=64);
    int lane=threadIdx.x%32;
    uint4 h0=sylvester<T,N,true>(lane), h1=sylvester<T,N,false>(lane);
    // In the ping-pong schedule each warp has the same number of
    // tiles; make all four independent shared loads visible together.
    static_assert(!Local || tiles%Warps==0);
    #pragma unroll (Local ? tiles/Warps : 1)
    for (int start=0;start<tiles;start+=Warps) {
        int tile=start+threadIdx.x/32;
        if (tile>=tiles) break;
        int off=tile*(32*P)+lane;
        float4 a[P],b[P];
        #pragma unroll
        for (int i=0;i<P;i++) {
            uint4 p=x[off+i*32];
            float4 u=mult<T>(h0,p.x,p.y), v=mult<T>(h0,p.z,p.w);
            a[i]=mult<T>(h1,pack_pair<T>(u.x,u.y),pack_pair<T>(v.x,v.y));
            b[i]=mult<T>(h1,pack_pair<T>(u.z,u.w),pack_pair<T>(v.z,v.w));
        }
        // Remaining high axes of a 512/1024 chunk, in FP32 registers.
        #pragma unroll
        for (int s=1;s<P;s*=2) {
            #pragma unroll
            for (int i=0;i<P;i++) if (!(i&s)) {
                radix2(a[i].x,a[i+s].x); radix2(a[i].y,a[i+s].y);
                radix2(a[i].z,a[i+s].z); radix2(a[i].w,a[i+s].w);
                radix2(b[i].x,b[i+s].x); radix2(b[i].y,b[i+s].y);
                radix2(b[i].z,b[i+s].z); radix2(b[i].w,b[i+s].w);
            }
        }
        if constexpr(Local) __syncwarp(); // all reads before in-place repacking of warp tile
        #pragma unroll
        for (int i=0;i<P;i++) {
            int j=off+i*32;
            int dst=address<N,Local>(j/(N/8),j%(N/8));
            // h0*h1 includes 1/N: normalise before storing back to
            // the native format, even for unnormalised user transforms.
            shared[dst]=pack_pair<T>(a[i].x,a[i].y);
            shared[dst+gap]=pack_pair<T>(b[i].x,b[i].y);
            shared[dst+gap*2]=pack_pair<T>(a[i].z,a[i].w);
            shared[dst+gap*3]=pack_pair<T>(b[i].z,b[i].w);
        }
    }
}

template<int Q>
__device__ __forceinline__ unsigned hpair(const uint16_t* h,int m,int k,bool tr) {
    static_assert(Q%2==0);
    if (m>=Q || k>=Q) return 0;
    if (!tr) return *reinterpret_cast<const unsigned*>(h+m*Q+k);
    return unsigned(h[k*Q+m]) | (unsigned(h[(k+1)*Q+m])<<16);
}

__device__ __forceinline__ uint4 load_transposed(const unsigned* p) {
    uint4 b; unsigned addr=uint32_t(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w) : "r"(addr) : "memory");
    return b;
}

template<class T,bool Hi>
__device__ __forceinline__ uint4 pack_result(const float4 (&c)[4],float scale) {
    unsigned v[4];
    #pragma unroll
    for (int i=0;i<4;i++) {
        v[i]=Hi ? pack_pair<T>(c[i].z*scale,c[i].w*scale) : pack_pair<T>(c[i].x*scale,c[i].y*scale);
    }
    return make_uint4(v[0],v[1],v[2],v[3]);
}

// A single-CTA bulk copy of a row. The sole issuer both arms the barrier
// and arrives on it. No cross-CTA mapping or cluster resources are used.
template<int Bytes>
__device__ __forceinline__ void fetch_row(uint4* dst,const uint4* src,unsigned bar) {
    unsigned addr=uint32_t(__cvta_generic_to_shared(dst));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(bar),"n"(Bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                 :: "r"(addr),"l"(src),"n"(Bytes),"r"(bar) : "memory");
}

__device__ __forceinline__ void await_row(unsigned bar,unsigned parity) {
    unsigned ok;
    do {
        asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p;}"
                     : "=r"(ok) : "r"(bar),"r"(parity) : "memory");
    } while (!ok);
}

// A cohort of S warps owns one 16-row panel of H (or of H^T).
// The J adjacent 32-column strips per warp share the same register A
// fragments. Four MMAs per strip naturally reassemble an eight-element
// uint4 per lane on output; no shared-memory epilogue.
template<class T,int Q,int N,int S,int J,bool Persist,bool Bulk>
__global__ __launch_bounds__(32*((Q+15)/16)*S) void native_rows(
        const uint4* x,uint4* y,const uint16_t* h,bool tr,float scale,
        int64_t rows,int64_t xs,int64_t ys) {
    constexpr int K=(Q+15)/16, W=K*S, pitch=N/8, plane=Q*pitch;
    static_assert(Q%4==0 && N%(32*S*J)==0 && W<=32);
    extern __shared__ __align__(16) unsigned packet_s[];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int m=(warp/S)*16+lane/4, t=lane%4;
    __shared__ uint64_t ready[2];
    unsigned bar=uint32_t(__cvta_generic_to_shared(ready));
    if constexpr (Bulk) {
        if (threadIdx.x==0) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar+8) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            fetch_row<Q*N*2>(reinterpret_cast<uint4*>(packet_s),x+int64_t(blockIdx.x)*xs,bar);
        }
        __syncthreads();
    }
    uint4 weights[K];
    #pragma unroll
    for (int i=0;i<K;i++) {
        int k=i*16+2*t;
        weights[i]=make_uint4(hpair<Q>(h,m,k,tr),hpair<Q>(h,m+8,k,tr),
                              hpair<Q>(h,m,k+8,tr),hpair<Q>(h,m+8,k+8,tr));
    }
    unsigned turn=0;
    constexpr int gap=Bulk ? (N>256 ? N/8 : 32) : plane;
    for (int64_t row=blockIdx.x;row<rows;row+=gridDim.x,++turn) {
        unsigned* tile=packet_s;
        if constexpr (Bulk) {
            // Both slots double as warp-local exchange storage. TMA can
            // refill one while *both* stages run on the other one.
            unsigned side=turn&1;
            if(threadIdx.x==0 && row+gridDim.x<rows) {
                unsigned other=side^1;
                fetch_row<Q*N*2>(reinterpret_cast<uint4*>(packet_s+other*(4*plane)),
                                 x+(row+gridDim.x)*xs,bar+8*other);
            }
            tile+=side*(4*plane);
            await_row(bar+8*side,(turn/2)&1);
            __syncwarp();
            inner_packets<T,Q,N,W,true>(reinterpret_cast<uint4*>(tile),tile);
        } else inner_packets<T,Q,N,W>(x+row*xs,tile);
        __syncthreads(); // complete row has been read, including for in-place
        #pragma unroll (Bulk ? N/(32*J*S) : 1)
        for (int start=0;start<N/(32*J);start+=S) {
            int strip=start+warp%S;
            float4 d[J][4]={};
            #pragma unroll
            for (int i=0;i<K;i++) {
                int k=min(i*16+(lane%16),Q-1); // masked A columns are zero
                #pragma unroll
                for (int j=0;j<J;j++) {
                    auto ptr=tile+address<N,Bulk>(k,(strip*J+j)*4)+(lane/16)*gap;
                    uint4 u=load_transposed(ptr),v=load_transposed(ptr+2*gap);
                    d[j][0]=mult<T>(weights[i],u.x,u.y,d[j][0]);
                    d[j][1]=mult<T>(weights[i],u.z,u.w,d[j][1]);
                    d[j][2]=mult<T>(weights[i],v.x,v.y,d[j][2]);
                    d[j][3]=mult<T>(weights[i],v.z,v.w,d[j][3]);
                }
            }
            #pragma unroll
            for (int j=0;j<J;j++) {
                auto dest=y+row*ys+(strip*J+j)*4+t;
                if (m<Q) dest[m*pitch]=pack_result<T,false>(d[j],scale);
                if (m+8<Q) dest[(m+8)*pitch]=pack_result<T,true>(d[j],scale);
            }
        }
        if constexpr (Bulk) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if constexpr (!Persist) break;
        else __syncthreads(); // finish readers before recycling the tile
    }
}

template<class T,int Q,int N,int S,int J=1,bool Persist=false,bool Bulk=Persist>
cudaError_t native(const HadamardKronDesc& d,cudaStream_t stream) {
    constexpr int bytes=(Bulk ? 2 : 1)*Q*N*sizeof(T), threads=32*((Q+15)/16)*S;
    static_assert(bytes<=96*1024);
    auto kernel=native_rows<T,Q,N,S,J,Persist,Bulk>;
    if constexpr (bytes>48*1024) {
        auto e=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        if(e!=cudaSuccess) return e;
    }
    int grid=int(d.rows);
    if constexpr (Persist) {
        int dev,sms,occ;
        auto err=cudaGetDevice(&dev); if(err!=cudaSuccess) return err;
        err=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev); if(err!=cudaSuccess) return err;
        err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,kernel,threads,bytes); if(err!=cudaSuccess) return err;
        if(grid>occ*sms) grid=occ*sms;
    }
    kernel<<<grid,threads,bytes,stream>>>(static_cast<const uint4*>(d.x_ptr),static_cast<uint4*>(d.out_ptr),
        static_cast<const uint16_t*>(d.hq_native_ptr),d.transpose,d.scale*N,d.rows,d.x_row_stride/8,d.out_row_stride/8);
    return cudaGetLastError();
}

} // namespace fhad::sm120a::kron
