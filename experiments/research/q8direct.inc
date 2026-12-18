    // Q8_0 with K=256 has one superblock per row. The quant plane is
    // 256 bytes wide and supports transposed block reads. The short
    // scale plane is read via gathers. A single K lane owns the sum.
    if(w->type==GGML_TYPE_Q8_0 && w->ne[0]==256 && (n==4||n==8||(n>8&&n<=16)) &&
       q && extra && extra->optimized_feature.reorder && padded%32==0 && (hi-lo)%16==0 &&
       uintptr_t(a)%64==0 && uintptr_t(q)%64==0 && ggml_sycl_xmx_enabled(ctx.device)){
        const int stride=padded/32*sizeof(block_q8_1);
        if(stride%16==0){
            static thread_local bool seen[17]={};
            if(!seen[n]){
                fprintf(stderr,"q4_direct_xmx K=256 N=%ld M=%ld\n",n,hi-lo);
                seen[n]=true;
            }
            using namespace q4_direct_esimd;
            using traits=xmx_traits_q8_0<false>;
            if(n==4)xmx_mul_mat_launch_ks<traits,4,1,false>(a,nullptr,q,out,256,hi-lo,n,stride,y->ne[0],0,stream);
            else if(n==8)xmx_mul_mat_launch_ks<traits,8,1,false>(a,nullptr,q,out,256,hi-lo,n,stride,y->ne[0],0,stream);
            else xmx_mul_mat_launch_ks<traits,16,1,false>(a,nullptr,q,out,256,hi-lo,n,stride,y->ne[0],0,stream);
            return;
        }
    }
