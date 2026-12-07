// G16-local variant of the H128 octet. Here all eight H128s are
// consecutive in memory, not necessarily the same block in eight rows.
namespace nv_octet {

// Round DOWN on a grid which has spacing .5 below normalized value 2
// and spacing 1 above it. Slot j=0..6 then needs just one exact test
// (midpoint j). No precision is lost by using a binary32 reciprocal in
// the grid step: at a grid boundary, e.g. q=2, *both* adjacent slots
// produce the same final rank over a full neighborhood of that point.
struct Book { float cut[128][8]; float inv[128]; };
__device__ __forceinline__ void init(Book& book,Global gs) {
    unsigned i=threadIdx.x;
    double eff=effective<128>(min(i,126u),gs);
    Bounds z=bounds(eff);
    float k;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(k) : "f"(float(eff)));
    book.inv[i]=k;
    book.cut[i][0]=__int_as_float(__float_as_int(z.a)+1); book.cut[i][1]=z.b;
    book.cut[i][2]=__int_as_float(__float_as_int(z.c)+1); book.cut[i][3]=z.d;
    book.cut[i][4]=__int_as_float(__float_as_int(z.e)+1); book.cut[i][5]=z.f;
    book.cut[i][6]=__int_as_float(__float_as_int(z.g)+1);
}
__device__ __forceinline__ unsigned digit(float x,unsigned base,float k) {
    float a=fabsf(x),cut; unsigned adr,ge,sg;
    unsigned u=__float_as_uint(fminf(__fmaf_rz(a,k,8388606.f),8388610.f));
    // 32-bit shared address arithmetic absorbs the biased grid origin
    // into a group constant; there is no mask/rotate in the lookup.
    asm("mad.lo.u32 %0,%1,4,%2;" : "=r"(adr) : "r"(u),"r"(base));
    asm("ld.shared.f32 %0,[%1];" : "=f"(cut) : "r"(adr));
    asm("set.ge.u32.f32 %0,%1,%2;" : "=r"(ge) : "f"(a),"f"(cut));
    asm("set.lt.u32.f32 %0,%1,0f00000000;" : "=r"(sg) : "f"(x));
    return ((u-ge)&7u)|(sg&8u);
}

template<bool Odd>
__device__ __forceinline__ void encode(const float4 (&v)[8],const Book& tab,double f,
                                        uint2* dst,uint8_t* scales,int64_t group) {
    float peak=0.f;
    #pragma unroll
    for (int j=0;j<8;j++) {
        float a=Odd?v[j].y:v[j].x,b=Odd?v[j].w:v[j].z;
        peak=fmaxf(peak,fmaxf(fabsf(a),fabsf(b)));
    }
    unsigned code=__nv_fp8_e4m3(fmaxf(float(double(peak)*f),1e-6f)).__x;
    unsigned c=unsigned(__cvta_generic_to_shared(tab.cut[code]))-4u*__float_as_uint(8388606.f); float k=tab.inv[code];
    unsigned w[2]={};
    #pragma unroll
    for (int i=0;i<8;i++) {
        float a=Odd?v[i].y:v[i].x,b=Odd?v[i].w:v[i].z;
        unsigned pa=digit(a,c,k);
        unsigned pb=digit(b,c,k);
        w[i/4]|=(pa|(pb<<4))<<(8*(i%4));
    }
    dst[group]=make_uint2(w[0]^0x44444444u,w[1]^0x44444444u); scales[group]=code;
}

template<class T>
__global__ __launch_bounds__(128) void packets(const uint4* src,uint2* dst,uint8_t* scales,int64_t count,Global gs) {
    __shared__ Book tab;
    init(tab,gs); __syncthreads();
    #pragma unroll 1
    for (int it=0;it<4;it++) {
        int64_t tile=int64_t(blockIdx.x)*16+it*4+threadIdx.x/32;
        if(tile>=count) return;
        int g=(threadIdx.x%32)/4,t=threadIdx.x%4;
        // The register panels span bits [1,2,3]; adjacent elements (bit
        // 0), bits [4,5] (t), and bit 6 (k+8) are the four contracted axes.
        auto ptr=src+tile*128+g*16+2*t;
        uint4 x[4]={ptr[0],ptr[1],ptr[8],ptr[9]}, unused[4]; float4 a[8];
        octet_mma::rotate<T,false>(x,unused,a);
        int64_t group=tile*64+16*t+g;
        encode<false>(a,tab,11.31370849898476039*gs.inv6,dst,scales,group);
        encode<true>(a,tab,11.31370849898476039*gs.inv6,dst,scales,group+8);
    }
}

} // namespace nv_octet
