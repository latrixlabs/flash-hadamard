// Included in namespace deepgemm::octet. In MN-major exact-scale mode
// the row factor cancels from every non-floored quantization ratio.
// A CTA can stream the entire K stripe without keeping the inputs live
// until inv_rms is known. Keep only eight peaks per group and 8*W
// partial energies. Invalid native ranges and floored groups are repaired
// after all rounded residuals (possibly in-place) have been published.
template<class T,int F,int G,int W>
__global__ __launch_bounds__(32*W,32/W) void late(const __grid_constant__ RmsNormHadamardQuantDesc d) {
    static_assert(!(F&UE8) && W>=8 && W<=32);
    int warp=threadIdx.x/32,l=threadIdx.x%32,g=l/4,t=l%4;
    int64_t first=int64_t(blockIdx.x)*8,row=first+g;
    __shared__ __align__(16) float peaks[G][8];
    __shared__ float part[8][W],norm[8];
    auto* src=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride);
    const uint4* saved=src;
    if constexpr(F&Add) saved=reinterpret_cast<const uint4*>(static_cast<const T*>(d.residual_out_ptr)+row*d.residual_out_row_stride);
    float4 gram{}; unsigned bad=0;
    #pragma unroll 1
    for(int j=warp;j<G;j+=W) {
        uint4 h[4]{},w[4];
        if constexpr(F&Add) {
            // Both large input streams and the unrotated residual store
            // now touch contiguous H128 groups in each of two rows.
            __shared__ uint4 strip[W][128];
            #pragma unroll
            for(int i=0;i<4;i++) {
                int r=2*i+l/16,p=l%16; int64_t y=first+r;
                uint4 v{};
                if(y<d.rows) {
                    auto a=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+y*d.x_row_stride)[16*j+p];
                    auto b=reinterpret_cast<const uint4*>(static_cast<const T*>(d.residual_ptr)+y*d.residual_row_stride)[16*j+p];
                    v=make_uint4(add2<T>(a.x,b.x),add2<T>(a.y,b.y),add2<T>(a.z,b.z),add2<T>(a.w,b.w));
                    reinterpret_cast<uint4*>(static_cast<T*>(d.residual_out_ptr)+y*d.residual_out_row_stride)[16*j+p]=v;
                }
                strip[warp][16*r+(p^((r&1)*4))]=v;
            }
            __syncwarp();
            #pragma unroll
            for(int i=0;i<4;i++) h[i]=strip[warp][16*g+((4*i+t)^((g&1)*4))];
            __syncwarp();
        }
        #pragma unroll
        for(int i=0;i<4;i++) {
            int p=j*16+4*i+t;
            if constexpr(!(F&Add)) { if(row<d.rows) h[i]=src[p]; }
            w[i]=static_cast<const uint4*>(d.norm_weight_ptr)[p];
            if constexpr(!(F&Add) && std::is_same_v<T,__nv_bfloat16>) {
                #pragma unroll
                for(int k=0;k<4;k++) bad|=(((word(w[i],k)&0x7fff7fffu)+0x30803080u)&0x80008000u);
            }
            gram=mma<T>(h[i].x,0,h[i].y,0,h[i].x,h[i].y,gram);
            gram=mma<T>(h[i].z,0,h[i].w,0,h[i].z,h[i].w,gram);
        }
        float4 a[8]; rotate<T,true>(h,w,a);
        float p0=__uint_as_float(encode<false,false,true>(d,first+2*t,j,a,1.f));
        float p1=__uint_as_float(encode<true,false,true>(d,first+2*t+1,j,a,1.f));
        if(!g) reinterpret_cast<float2*>(peaks[j])[t]=make_float2(p0,p1);
    }
    if constexpr((F&Add) && std::is_same_v<T,__nv_bfloat16>) {
        // Check each gamma once, not in every duplicate fragment row.
        for(int i=threadIdx.x;i<16*G;i+=32*W) {
            uint4 w=static_cast<const uint4*>(d.norm_weight_ptr)[i];
            #pragma unroll
            for(int k=0;k<4;k++) bad|=(((word(w,k)&0x7fff7fffu)+0x30803080u)&0x80008000u);
        }
    }
    if(g/2==t) part[g][warp]=(g&1)?gram.y:gram.x;
    bad=__syncthreads_or(bad!=0);
    if(warp<8) {
        float s=l<W?part[warp][l]:0.f;
        #pragma unroll
        for(int b=16;b;b>>=1) s+=__shfl_down_sync(~0u,s,b);
        if(!l) norm[warp]=0.08838834764831844f*rsqrtf(fmaf(s,1.f/(128*G),d.eps));
    }
    __syncthreads();
    if constexpr(std::is_same_v<T,__nv_bfloat16>) {
        float f=norm[l%8];
        if(bad || __any_sync(~0u,!(f>=0x1p-24f && f<=0x1p20f))) {
            for(int j=warp;j<G;j+=W) wide_group<T,F,128*G>(d,first,j);
            return;
        }
    }
    bool floor=false;
    for(int i=threadIdx.x;i<8*G;i+=32*W) {
        int r=i%8,j=i/8; float pk=peaks[j][r],den=pk*(norm[r]*(1.f/448.f));
        if(first+r<d.rows) static_cast<float*>(d.scales_ptr)[int64_t(j)*d.scale_stride+first+r]=fmaxf(den,1e-12f);
        floor|=pk>0.f && den<1e-12f;
    }
    if(__syncthreads_or(floor)) {
        for(int j=warp;j<G;j+=W) {
            float pk=peaks[j][l%8];
            if(__any_sync(~0u,pk>0.f && pk*(norm[l%8]*(1.f/448.f))<1e-12f)) {
                uint4 h[4]{};
                #pragma unroll
                for(int i=0;i<4;i++) if(row<d.rows) h[i]=saved[j*16+4*i+t];
                finish<T,F,true>(d,first,j,h,norm[2*t],norm[2*t+1]);
            }
        }
    }
}

template<class T,int F,int G,int W>
inline bool launch_late(const RmsNormHadamardQuantDesc& d,cudaStream_t stream) {
    late<T,F,G,W><<<int((d.rows+7)/8),32*W,0,stream>>>(d);
    return true;
}
