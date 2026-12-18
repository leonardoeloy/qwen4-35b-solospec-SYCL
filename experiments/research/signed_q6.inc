        // Each unsigned six-bit code plus 96 fits in one byte. Toggle
        // bit 7 to produce a signed byte in [-32,31] before widening.
        constexpr int R = GROUPED_GEMM_RC;
        simd<uint32_t,R*8> packed=r.q.template select<R*8,1>(g*R*8);
        packed=(packed+0x60606060u)^0x80808080u;
        auto bytes=packed.template bit_cast_view<int8_t,R,32>();
        simd<float,R*16> first=bytes.template select<R,1,16,1>(0,0);
        simd<float,R*16> second=bytes.template select<R,1,16,1>(0,16);
        a_halves out;
        out.template select<R*16,1>(0)=scale_half(first,r.d0.template select<R,1>(g*R));
        out.template select<R*16,1>(R*16)=scale_half(second,r.d1.template select<R,1>(g*R));
        return out;
