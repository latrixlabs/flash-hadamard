// The producer has j=0..7 and both parities of packet column in the
// same lane. Retire the j2 and col0 axes BEFORE assigning them to lanes.
// Consumer lane bits from low to high: j2, col0, col4. Consumers in the
// same quartet own one scale. Only col4 still needs a shuffle butterfly.
__device__ __forceinline__ int quartet_slot(int slab,int m,int lane8) {
    return slab*64+8*m+(lane8^((m&3)<<1)^(slab&7));
}

template<bool HighSlab>
__device__ __forceinline__ void quartet_stage(float4* stage,int slab,int strip,int t,
                                                const QuadF (&lo)[4],const QuadF (&hi)[4]) {
    float val[4][4];
    #pragma unroll
    for(int j=0;j<4;j++) {
        float a=HighSlab?lo[j].z:lo[j].x, b=HighSlab?lo[j].w:lo[j].y;
        float c=HighSlab?hi[j].z:hi[j].x, e=HighSlab?hi[j].w:hi[j].y;
        float p=a+c,q=b+e,u=a-c,v=b-e;
        val[0][j]=p+q; val[2][j]=p-q; val[1][j]=u+v; val[3][j]=u-v;
    }
    #pragma unroll
    for(int b=0;b<4;b++) stage[quartet_slot(slab,(strip*4+t)&7,(strip/2)*4+b)] =
        make_float4(val[b][0],val[b][1],val[b][2],val[b][3]);
}

template<class T>
__device__ __forceinline__ void quartet_high(float4* stage,const uint4* x) {
    int strip=threadIdx.x/32,g=(threadIdx.x&31)/4,t=threadIdx.x%4;
    int src=t*64+strip*8+g;
    uint4 a=x[src],b=x[src+32],c=x[src+256],d=x[src+288];
    uint4 h=h_fragment<T,false,false>(threadIdx.x&31);
    QuadF lo[]={high_exact_input<T,0x5410>(h,a.x,b.x,c.x,d.x),high_exact_input<T,0x7632>(h,a.x,b.x,c.x,d.x),
                high_exact_input<T,0x5410>(h,a.y,b.y,c.y,d.y),high_exact_input<T,0x7632>(h,a.y,b.y,c.y,d.y)};
    QuadF hi[]={high_exact_input<T,0x5410>(h,a.z,b.z,c.z,d.z),high_exact_input<T,0x7632>(h,a.z,b.z,c.z,d.z),
                high_exact_input<T,0x5410>(h,a.w,b.w,c.w,d.w),high_exact_input<T,0x7632>(h,a.w,b.w,c.w,d.w)};
    quartet_stage<false>(stage,g,strip,t,lo,hi); quartet_stage<true>(stage,g+8,strip,t,lo,hi);
}

template<class T>
__global__ __launch_bounds__(128) void quartet_g128_slabs(const __grid_constant__ FusedHadamardDesc d) {
    __shared__ float4 stage[16*64];
    int64_t row=blockIdx.x;
    quartet_high<T>(stage,reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride));
    __syncthreads();
    int slab=threadIdx.x/8,l=threadIdx.x%8;
    float v[32];
    #pragma unroll
    for(int m=0;m<8;m++) {
        float4 a=stage[quartet_slot(slab,m,l)];
        v[4*m]=a.x; v[4*m+1]=a.y; v[4*m+2]=a.z; v[4*m+3]=a.w;
    }
    #pragma unroll
    for(int s=1;s<32;s*=2) {
        #pragma unroll
        for(int j=0;j<32;++j) if(!(j&s)) {
            float a=v[j],b=v[j+s]; v[j]=a+b; v[j+s]=a-b;
        }
    }
    float pk=0.f,sign=(l&4)?-1.f:1.f;
    #pragma unroll
    for(int j=0;j<32;j++) {
        v[j]=fmaf(sign,v[j],__shfl_xor_sync(~0u,v[j],4)); pk=fmaxf(pk,fabsf(v[j]));
    }
    pk=fmaxf(pk,__shfl_xor_sync(~0u,pk,1)); pk=fmaxf(pk,__shfl_xor_sync(~0u,pk,2));
    float sc=fmaxf(float(double(pk)*(1./(448.*64.))),1e-12f);
    if(!(l&3)) static_cast<float*>(d.scales_ptr)[row*32+threadIdx.x/4]=sc;
    float den=sc*64.f,inv=__frcp_rn(den);
    auto out=reinterpret_cast<unsigned*>(static_cast<uint8_t*>(d.out_ptr)+row*d.out_row_stride)+slab*64+(l/4)*32+(l&3);
    #pragma unroll
    for(int m=0;m<8;m++) {
        float q[4];
        #pragma unroll
        for(int k=0;k<4;k++) {float a=v[4*m+k],u=a*inv; q[k]=fmaf(fmaf(-u,den,a),inv,u);}
        out[4*m]=unsigned(fp8_pair(q[0],q[1]))|(unsigned(fp8_pair(q[2],q[3]))<<16);
    }
}
