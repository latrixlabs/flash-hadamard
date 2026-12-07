// Each CTA owns a K stripe of adjacent rows. Keep row-private warp
// teams, sharing only their norm partials between stripes. Coalesce
// the final scale stores across M after all group quantizers finish.
template<class T,int F,int K,int Rows,int RW,int Ranks>
__global__ void __cluster_dims__(Ranks,1,1) __launch_bounds__(32*Rows*RW) long_row_tile(const __grid_constant__ RmsNormHadamardQuantDesc d) {
    static_assert(!(F&UE8) && (F&H128));
    constexpr int Team=32*RW,G=K/(128*Ranks),Pack=16*G;
    static_assert(G%RW==0);
    int t=threadIdx.x,r=t/Team,w=t%Team/32,l=t%32;
    auto cluster=cooperative_groups::this_cluster();
    int rank=blockIdx.x%Ranks,offset=rank*Pack;
    int64_t first=int64_t(blockIdx.x/Ranks)*Rows,row=first+r;
    extern __shared__ uint4 storage[];
    __shared__ double part[Rows][RW];
    __shared__ unsigned codes[G][Rows];
    double sa=0.,sb=0.;
    if(row<d.rows) {
        auto x=reinterpret_cast<const uint4*>(static_cast<const T*>(d.x_ptr)+row*d.x_row_stride);
        #pragma unroll
        for(int p=t%Team;p<Pack;p+=Team) {
            uint4 h=x[offset+p];
            if constexpr(F&Add) {
                uint4 b=reinterpret_cast<const uint4*>(static_cast<const T*>(d.residual_ptr)+row*d.residual_row_stride)[offset+p];
                h=make_uint4(add2<T>(h.x,b.x),add2<T>(h.y,b.y),add2<T>(h.z,b.z),add2<T>(h.w,b.w));
                reinterpret_cast<uint4*>(static_cast<T*>(d.residual_out_ptr)+row*d.residual_out_row_stride)[offset+p]=h;
            }
            storage[r*Pack+p]=h;
            auto a=values<T>(make_uint2(h.x,h.y)),b=values<T>(make_uint2(h.z,h.w));
            sa=fma(a.x,a.x,sa); sb=fma(b.x,b.x,sb); sa=fma(a.y,a.y,sa); sb=fma(b.y,b.y,sb);
            sa=fma(a.z,a.z,sa); sb=fma(b.z,b.z,sb); sa=fma(a.w,a.w,sa); sb=fma(b.w,b.w,sb);
        }
    }
    double sum=warp_sum(sa+sb);
    if(!l) part[r][w]=sum;
    if constexpr(Ranks>1) cluster.sync(); else __syncthreads();
    if constexpr(Ranks>1) {
        static_assert(Ranks*RW<=32);
        sum=l<Ranks*RW ? *cluster.map_shared_rank(&part[r][l%RW],l/RW) : 0.;
        cluster.barrier_arrive();
    } else sum=l<RW ? part[r][l] : 0.;
    if(row<d.rows) {
        sum=warp_sum(sum);
        double fac=rsqrt(fma(__shfl_sync(~0u,sum,0),1./double(K),double(d.eps)))*(1./sqrt(128.));
        #pragma unroll 2
        for(int g=w;g<G;g+=RW) {
            auto h=reinterpret_cast<uint2*>(storage+r*Pack)[g*32+l];
            auto v=weighted_dots<T,F&~H128,true>(d,(g+rank*G)*32+l,values<T>(h));
            auto b=compact_transform(v);
            // Scale rounding is monotone; reduce one positive FP32 key.
            double pk=fmax(fmax(fabs(b.x),fabs(b.y)),fmax(fabs(b.z),fabs(b.w)));
            unsigned sc=__reduce_max_sync(~0u,__float_as_uint(fmaxf(float((pk*fac)*(1./448.)),1e-12f)));
            double den=double(__uint_as_float(sc)),inv;
            asm("rcp.approx.ftz.f64 %0,%1;" : "=d"(inv) : "d"(den));
            double mul=fac*fma(fma(-den,inv,1.),inv,inv);
            auto out=reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(d.out_ptr)+row*d.out_row_stride)+(g+rank*G)*64+(l%4)*8+l/4;
            out[0]=fp8_pair(float(b.x*mul),float(b.z*mul)); out[32]=fp8_pair(float(b.y*mul),float(b.w*mul));
            if(!l) codes[g][r]=sc;
        }
    }
    __syncthreads();
    for(int g=t;g<G;g+=Rows*Team) {
        auto out=static_cast<unsigned*>(d.scales_ptr)+int64_t(g+rank*G)*d.scale_stride+first;
        if(first+Rows<=d.rows) {
            if constexpr(Rows==4) *reinterpret_cast<uint4*>(out)=*reinterpret_cast<uint4*>(codes[g]);
            else if constexpr(Rows==2) *reinterpret_cast<uint2*>(out)=*reinterpret_cast<uint2*>(codes[g]);
            else out[0]=codes[g][0];
        } else for(int m=0;first+m<d.rows;m++) out[m]=codes[g][m];
    }
    if constexpr(Ranks>1) cluster.barrier_wait();
}

template<class T,int F,int K,int Rows,int RW,int Ranks>
bool long_tile(const RmsNormHadamardQuantDesc& d,cudaStream_t stream) {
    constexpr int Bytes=K*Rows*sizeof(T)/Ranks;
    if constexpr (Bytes>47000) if(cudaFuncSetAttribute(long_row_tile<T,F,K,Rows,RW,Ranks>,cudaFuncAttributeMaxDynamicSharedMemorySize,Bytes)!=cudaSuccess) return false;
    long_row_tile<T,F,K,Rows,RW,Ranks><<<int((d.rows+Rows-1)/Rows*Ranks),Rows*RW*32,Bytes,stream>>>(d);
    return true;
}
