// The first MMA contracts the four low axes on the *left*. Its C is a
// full 16x8 matrix: feed all of it as A of a right-hand H8. This avoids
// padding 8 to 16 with zero, and the final exchange of axis roles can be
// paid for entirely in the store addresses (two sets of 32 halfwords).
__device__ __forceinline__ double4 compact_transform(double4 v) {
    int lane=threadIdx.x%32, g=lane/4, t=lane%4;
    double s=(__popc((g>>1)&t)&1)?-1.:1., u=(g&1)?-s:s;
    double4 a,b;
    asm("mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 "
        "{%0,%1,%2,%3},{%4,%4,%4,%6,%5,%5,%5,%7},{%8,%9,%10,%11},{%12,%12,%12,%12};"
        : "=d"(a.x),"=d"(a.y),"=d"(a.z),"=d"(a.w)
        : "d"(s),"d"(u),"d"(-s),"d"(-u),"d"(v.x),"d"(v.y),"d"(v.z),"d"(v.w),"d"(0.));
    int n=(g/2)+4*(g&1);
    double h0=(__popc(n&(2*t))&1)?-1.:1.;
    asm("mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        : "=d"(b.x),"=d"(b.y),"=d"(b.z),"=d"(b.w)
        : "d"(a.x),"d"(a.z),"d"(a.y),"d"(a.w),"d"(h0),"d"((n&1)?-h0:h0),"d"(0.));
    return b;
}

template<class T,int F>
__device__ __forceinline__ unsigned compact_group(const RmsNormHadamardQuantDesc& d,int64_t row,int group,uint2 h,double fac) {
    int lane=threadIdx.x%32, g=lane/4, t=lane%4;
    auto v=weighted_dots<T,F&~H128,true>(d,group*32+lane,values<T>(h));
    double4 b=compact_transform(v);
    double peak=peak128(b)*fac, mul;
    unsigned code;
    if constexpr (F&UE8) {
        code=exponent448(peak);
        mul=code?fac*__hiloint2double((1150-int(code))<<20,0):0.;
    } else {
        float sc=fmaxf(float(peak*(1./448.)),1e-12f);
        code=__float_as_uint(sc);
        double den=double(sc),inv;
        asm("rcp.approx.ftz.f64 %0,%1;" : "=d"(inv) : "d"(den));
        mul=fac*fma(fma(-den,inv,1.),inv,inv);
    }
    auto* out=reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(d.out_ptr)+row*d.out_row_stride)+group*64+t*8+g;
    out[0]=fp8_pair(float(b.x*mul),float(b.z*mul));
    out[32]=fp8_pair(float(b.y*mul),float(b.w*mul));
    return code;
}
