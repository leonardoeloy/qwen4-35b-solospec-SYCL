    // K=2048, eight split workers. Each worker reduces its own column(s)
    // in exactly the original split order. Only full aligned row tiles.
    static_assert(!FUSED && KS==8 && (NC==4 || NC==8 || NC==16));
    slm_block_store<float, NC * NT>(lid * NC * NT * sizeof(float), Cf);
    barrier();
    if (lid>=NC) return;
#pragma unroll
    for (int b=0;b<(NC+7)/8;++b){
        const int m=lid+8*b;
        if(m<ncv){
            simd<float,NT> column=0.0f;
#pragma unroll
            for(int j=0;j<8;++j)
                column+=slm_block_load<float,NT>((j*NC+m)*NT*sizeof(float));
            block_store<float,NT>(dst+size_t(m)*ldd+row0,column);
        }
    }
