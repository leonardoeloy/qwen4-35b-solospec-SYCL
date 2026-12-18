    // One shared VNNI matrix for all experts. The top-8 router picks
    // each expert at most once per token, so a column is a token index.
    int *slots;
    void pack_tokens(int nt){
        auto t=tiles; auto r=map; auto a=input; auto p=packed; auto dest=slots;
        constexpr int columns=16;
        GGML_ASSERT(nt<=12*8);
        q.parallel_for(sycl::range<1>(columns*(D/2+nt)),[=](sycl::id<1> id){
            const int idx=id[0],lane=idx%columns,row=idx/columns;
            if(row<D/2){
                for(int j=0;j<2;j++)
                    p[2*idx+j]=lane<nt/8?a[lane*D+2*row+j]:sycl::half(0.f);
            }else{
                auto tile=t[row-D/2];
                int slot=-1;
                for(int k=tile.n0;k<tile.n1;k++){
                    auto m=r[k];
                    if(m.i2==lane)slot=m.i1%8;
                }
                dest[idx-columns*D/2]=slot;
            }
        });
    }
