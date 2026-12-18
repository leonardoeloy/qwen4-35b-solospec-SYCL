    // The scale plane spans 128 bytes per 2048-element row. Replace
    // eight gather messages with a single transposed 2D load per tile.
    if(w->type==GGML_TYPE_Q8_0 && w->ne[0]==2048 && (n==4||n==8||(n>8&&n<=16)) &&
       q && extra && extra->optimized_feature.reorder && padded%32==0 && (hi-lo)%16==0 &&
       uintptr_t(a)%64==0 && uintptr_t(q)%64==0 && ggml_sycl_xmx_enabled(ctx.device)){
        const int stride=padded/32*sizeof(block_q8_1);
        if(stride%16==0){
            static thread_local bool seen[17]={};
            if(!seen[n]){
                fprintf(stderr,"q4_scale_xmx K=2048 N=%ld M=%ld\n",n,hi-lo);
                seen[n]=true;
            }
            using namespace q4_direct_esimd;
            using traits=xmx_traits_q8_0<false>;
            if(n==4)xmx_mul_mat_launch_ks<traits,4,8,false>(a,nullptr,q,out,2048,hi-lo,n,stride,y->ne[0],0,stream);
            else if(n==8)xmx_mul_mat_launch_ks<traits,8,8,false>(a,nullptr,q,out,2048,hi-lo,n,stride,y->ne[0],0,stream);
            else xmx_mul_mat_launch_ks<traits,16,8,false>(a,nullptr,q,out,2048,hi-lo,n,stride,y->ne[0],0,stream);
            return;
        }
    }
