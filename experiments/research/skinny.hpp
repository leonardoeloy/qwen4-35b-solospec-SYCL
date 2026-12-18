    // One DPAS lane per output row. Only four repeats for up to four
    // routed tokens. Keep both K halves in their original accumulation order.
    template<int N> ESIMD_INLINE void skinny(sycl::nd_item<1> it) const {
        using namespace sycl::ext::intel::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        constexpr int R=16;
        const int blocks=M/R, gid=it.get_global_id(0);
        const int t=gid/blocks, m0=(gid%blocks)*R;
        const auto tile=tiles[t];
        if (tile.n1<=tile.n0) return;
        const int bpr=K/F::qk;
        const grouped_gemm_esimd::slice<R,true,true> sl={
            (const uint8_t*)src0_dd+(size_t)tile.expert*expert_stride,
            M,bpr,M*bpr,m0,false,(int)sizeof(block_q_t)};
        const auto *bp=(const uint32_t*)packed;
        const unsigned bw=Npad*4;
        simd<float,N*R> acc=0.0f;
        typename F::sb_t sb;
        for (int kb=0;kb<K/32;++kb) {
            const int j=kb%8;
            if (j==0) F::load_sb(sb,sl,kb/8);
            typename F::raw raw;
            F::load(raw,sb,sl,kb,j);
            // Packed inputs are [K/2, Npad]. Transpose pairs into token-major order.
            simd<uint32_t,N*16> inp=load_2d<uint32_t,N,16,1,true,false>(
                bp,bw-1,K/2-1,bw-1,t*GGML_SYCL_GROUPED_GEMM_BN,kb*16);
#pragma unroll
            for (int h=0;h<2;++h) {
                simd<sycl::half,16*R> weights;
                simd<float,R> scale=h==0?raw.d0:raw.d1;
#pragma unroll
                for (int w=0;w<4;++w) {
                    simd<uint32_t,R> q=raw.q.template select<R,1>((h*4+w)*R);
#pragma unroll
                    for (int u=0;u<4;++u) {
                        simd<float,R> code=simd<float,R>((q>>(8*u))&63u);
                        weights.template select<R,2>((2*w+u/2)*2*R+u%2)=
                            simd<sycl::half,R>((code-32.0f)*scale);
                    }
                }
                simd<uint32_t,N*8> av;
#pragma unroll
                for (int c=0;c<N;++c)
                    av.template select<8,1>(c*8)=inp.template select<8,1>(c*16+h*8);
                simd<sycl::half,N*16> act=av.template bit_cast_view<sycl::half>();
                acc=xmx::dpas<8,N,float,float>(acc,weights,act);
            }
        }
#pragma unroll
        for (int c=0;c<N;++c) {
            const int n=tile.n0+c;
            if(n>=tile.n1) continue;
            float *out;
            if(dst_rows.map) {
                const auto *mp=(const int32_t*)(dst_rows.map+n);
                out=(float*)(dst_rows.base+(size_t)(mp[0]%(int)dst_rows.ne1)*dst_rows.nb1+
                             (size_t)mp[1]*dst_rows.nb2)+m0;
            } else out=dst+(size_t)n*M+m0;
            simd<float,R> col=acc.template select<R,1>(c*R);
            block_store<float,R>(out,col,element_aligned_tag{});
        }
    }
