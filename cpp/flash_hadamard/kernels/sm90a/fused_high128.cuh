// One warp transforms the 128 high-index values for eight low-index
// columns. ldmatrix.trans supplies consecutive K halfwords in each B
// register, even though global memory is contiguous on the low axis.
__device__ __forceinline__ int hi128_raw(int h,int w) {return 256*w+(h^(2*w));}
__device__ __forceinline__ int hi128_slot(int hp,int lp) {return (lp/4)*256+(hp/8)*32+(lp%4)*8+((hp%8)^((lp%4)*2));}

template<class T>
__device__ __forceinline__ void hi128_produce(float4* dst,const uint4* raw) {
    int w=threadIdx.x/32,l=threadIdx.x%32,g=l/4,t=l%4;
    uint4 x[4],coeff[4];
    constexpr unsigned c = std::is_same_v<T, __half> ? 0x24002400u : 0x3c803c80u; // 1/64
    #pragma unroll
    for(int i=0;i<4;i++) {
        int h=16*((i&1)*4+l/8)+(i/2)*8+l%8;
        auto sm=unsigned(__cvta_generic_to_shared(raw+hi128_raw(h,w)));
        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];" : "=r"(x[i].x),"=r"(x[i].y),"=r"(x[i].z),"=r"(x[i].w) : "r"(sm));
        coeff[i]=make_uint4(c,c,c,c);
    }
    __syncwarp(); // this warp now repurposes its input storage
    float4 v[8]; octet_mma::rotate<T,true>(x,coeff,v);
    #pragma unroll
    for(int i=0;i<8;i++) dst[hi128_slot(8*i+g,4*w+t)]=v[i];
}

__device__ __forceinline__ void hi128_consume(const float4* stage,float (&v)[4][8]) {
    int h=threadIdx.x;
    #pragma unroll
    for(int i=0;i<16;i++) {
        float2 p=reinterpret_cast<const float2*>(stage+hi128_slot(h/2,i))[h%2];
        v[i/4][2*(i%4)]=p.x+p.y; v[i/4][2*(i%4)+1]=p.x-p.y;
    }
    #pragma unroll
    for(int s=2;s<8;s*=2) {
        #pragma unroll
        for(int j=0;j<32;j++) if(!(s&j)) {
            float a=v[j/8][j%8],b=v[j/8][(j%8)+s];v[j/8][j%8]=a+b;v[j/8][(j%8)+s]=a-b;
        }
    }
    register_wht(v);
}

template<QuantMode Mode>
__device__ __forceinline__ void write_high32(const FusedHadamardDesc& d,int64_t row,int t,const float (&v)[4][8]) {
    auto* out=static_cast<uint8_t*>(d.out_ptr)+row*d.out_row_stride;
    if constexpr(Mode!=QuantMode::FP8_E4M3) {
        auto* scales=static_cast<uint8_t*>(d.scales_ptr)+row*(4096/GroupCodec<Mode>::kGroup);
        write_folded_fp4<Mode,1>(reinterpret_cast<uint4*>(out),scales,t,v);
    } else {
        float pk=0.f;
        #pragma unroll
        for(int j=0;j<32;j++) pk=fmaxf(pk,fabsf(v[j/8][j%8]));
        pk=fmaxf(pk,__shfl_xor_sync(~0u,pk,1)); pk=fmaxf(pk,__shfl_xor_sync(~0u,pk,2));
        float sc=fmaxf(float(double(pk)*(1./448.)),1e-12f);
        if(!(t&3)) static_cast<float*>(d.scales_ptr)[row*32+t/4]=sc;
        float inv; asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(sc));
        #pragma unroll
        for(int i=0;i<4;i++) {
            unsigned vals[4];
            #pragma unroll
            for(int k=0;k<4;k++) {
                float a=v[i][2*k],b=v[i][2*k+1],c=a*inv,e=b*inv;
                vals[k]=fp8_pair(fmaf(fmaf(-c,sc,a),inv,c),fmaf(fmaf(-e,sc,b),inv,e));
            }
            reinterpret_cast<uint2*>(out)[4*t+i]=make_uint2(vals[0]|(vals[1]<<16),vals[2]|(vals[3]<<16));
        }
    }
}

template<class T,QuantMode Mode>
__global__ __launch_bounds__(128) void high128_row(const __grid_constant__ FusedHadamardDesc d) {
    __shared__ union { uint4 raw[1024]; float4 stage[1024]; } tile;
    int64_t row=blockIdx.x; int t=threadIdx.x;
    auto* x=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride);
    #pragma unroll
    for(int i=0;i<4;i++) {
        int h=i*32+t%32,w=t/32;
        tile.raw[hi128_raw(h,w)]=x[4*h+w];
    }
    __syncwarp();
    hi128_produce<T>(tile.stage,tile.raw);
    __syncthreads();
    float v[4][8]; hi128_consume(tile.stage,v);
    write_high32<Mode>(d,row,t,v);
}
