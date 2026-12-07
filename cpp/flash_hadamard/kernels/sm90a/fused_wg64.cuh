// TMA brings a row to SW128 as a 64x64 B tile. H64 is the register
// A operand, including normalization. Retire N bit 5 in each lane,
// then use a warp-local float4 transpose to give each lane all of H32.
template<class T,size_t... I>
__device__ __forceinline__ void wg64_step(unsigned h,unsigned n,uint64_t desc,float (&acc)[32],bool add,std::index_sequence<I...>) {
    using namespace cute::SM90::GMMA;
    auto s=add?ScaleOut::One:ScaleOut::Zero;
    if constexpr(std::is_same_v<T,__half>)
        MMA_64x64x16_F32F16F16_RS<Major::K,Major::MN>::fma(h,h,h,n,desc,acc[I]...,s);
    else MMA_64x64x16_F32BF16BF16_RS<Major::K,Major::MN>::fma(h,h,h,n,desc,acc[I]...,s);
}

__device__ __forceinline__ int wg32_slot(int i,int h) {return 32*i+(h^((i&1)|((i&2)*2)));}

__device__ __forceinline__ void wg64_load(const CUtensorMap* map,uint4* ptr,unsigned bar,int row) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],8192;" :: "r"(bar) : "memory");
    unsigned addr=unsigned(__cvta_generic_to_shared(ptr));
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,0,%2}],[%3];"
        :: "r"(addr),"l"(map),"r"(row),"r"(bar) : "memory");
}

template<class T,QuantMode Mode,int Rows>
__global__ __launch_bounds__(128) void wg64_rows(const __grid_constant__ FusedHadamardDesc d,const __grid_constant__ CUtensorMap map) {
    __shared__ __align__(1024) uint4 raw[2][512];
    __shared__ float4 scratch[4][256];
    __shared__ unsigned long long mb[2];
    int th=threadIdx.x,w=th/32,l=th%32,g=l/4,t=l%4;
    int64_t first=int64_t(blockIdx.x)*Rows;
    unsigned bar=unsigned(__cvta_generic_to_shared(mb));
    if(!th) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],1; fence.proxy.async.shared::cta;" :: "r"(bar),"r"(bar+8) : "memory");
        wg64_load(&map,raw[0],bar,int(first));
    }
    __syncthreads();
    constexpr unsigned pos = std::is_same_v<T, __half> ? 0x24002400u : 0x3c803c80u; // 1/64
    unsigned h[4],n[4];
    #pragma unroll
    for(int i=0;i<4;i++) {
        h[i]=pos^((g&1)<<31)^((__popc((g&2*t)|(16*(w&i)))&1)*0x80008000u);
        n[i]=h[i]^0x80008000u;
        asm volatile("" : "+r"(h[i]),"+r"(n[i]));
    }
    #pragma unroll 1
    for(int it=0;it<Rows && first+it<d.rows;it++) {
        int64_t row=first+it; int side=it%2;
        if(!th && it+1<Rows && row+1<d.rows) wg64_load(&map,raw[side^1],bar+8*(side^1),int(row+1));
        unsigned ready;
        do {asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p;}"
            : "=r"(ready) : "r"(bar+8*side),"r"(it/2%2) : "memory");} while(!ready);
        __syncwarp();
        float z[32]={};
    #pragma unroll
        for(int k=0;k<32;k++) cute::warpgroup_fence_operand(z[k]);
        cute::warpgroup_arrive();
    #pragma unroll
        for(int p=0;p<4;p++) {
            uint64_t desc=(unsigned(__cvta_generic_to_shared(raw[side]+128*p))>>4)|
                          (uint64_t(512)<<16)|(uint64_t(64)<<32)|(uint64_t(1)<<62);
            wg64_step<T>(h[p],n[p],desc,z,p!=0,std::make_index_sequence<32>{});
        }
        cute::warpgroup_commit_batch(); cute::warpgroup_wait<0>();
    #pragma unroll
        for(int k=0;k<32;k++) cute::warpgroup_fence_operand(z[k]);
    #pragma unroll
        for(int p=0;p<2;p++) {
            #pragma unroll
            for(int q=0;q<2;q++) {
                int k=8*p+2*q,i=4*p+t,m=2*(8*q+g);
                scratch[w][wg32_slot(i,m)]=make_float4(z[k]+z[16+k],z[k+1]+z[16+k+1],
                                             z[k+4]+z[16+k+4],z[k+5]+z[16+k+5]);
                scratch[w][wg32_slot(i,m+1)]=make_float4(z[k]-z[16+k],z[k+1]-z[16+k+1],
                                             z[k+4]-z[16+k+4],z[k+5]-z[16+k+5]);
            }
        }
        __syncwarp();
        float v[4][8];
    #pragma unroll
        for(int i=0;i<8;i++) {
            float4 a=scratch[w][wg32_slot(i,l)];
            v[2*(i/4)][2*(i%4)]=a.x+a.y;v[2*(i/4)][2*(i%4)+1]=a.x-a.y;
            v[2*(i/4)+1][2*(i%4)]=a.z+a.w;v[2*(i/4)+1][2*(i%4)+1]=a.z-a.w;
        }
    #pragma unroll
        for(int s=2;s<8;s*=2) {
            #pragma unroll
            for(int i=0;i<32;i++) if(!(i&s)) {
                float a=v[i/8][i%8],b=v[i/8][(i%8)+s]; v[i/8][i%8]=a+b;v[i/8][(i%8)+s]=a-b;
            }
        }
        register_wht(v);
        write_high32<Mode>(d,row,th,v);
        __syncthreads(); // finished with this tile before TMA reuses it
    }
}

template<class T,QuantMode Mode>
bool launch_wg64(const FusedHadamardDesc& d,cudaStream_t stream) {
    if(d.rows<128) return false;  // keep small launches free of tensor-map setup
    alignas(64) CUtensorMap map;
    cuuint64_t dim[3]={64,64,cuuint64_t(d.rows)},stride[2]={128,cuuint64_t(d.x_row_stride)*2};
    cuuint32_t box[3]={64,64,1},step[3]={1,1,1};
    if(cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT16,3,const_cast<void*>(d.x_ptr),dim,stride,box,step,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS) return false;
    wg64_rows<T,Mode,8><<<int((d.rows+7)/8),128,0,stream>>>(d,map);return true;
}
