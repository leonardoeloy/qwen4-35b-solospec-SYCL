// Fuse Qwen4's weighted top-eight expert reduction for short target batches.
static bool q4_weighted(ggml_backend_sycl_context &ctx,ggml_cgraph *g,int i){
    if(ctx.device!=1 || i+15>=g->n_nodes)return false;
    auto nodes=g->nodes+i;
    auto m=nodes[0],y=nodes[15],x=m->src[0],w=m->src[1];
    if(!x||!w||x->op!=GGML_OP_MUL_MAT_ID||m->ne[0]!=2048||m->ne[1]!=8||
       m->ne[2]<2||
#ifdef Q4_LONG_FUSION
       m->ne[2]>512||(m->ne[2]>12&&!q4_long_enabled(1))||
#else
       m->ne[2]>12||
#endif
       m->ne[3]!=1||!ggml_are_same_shape(m,x)||
       w->ne[0]!=1||w->ne[1]!=8||w->ne[2]!=m->ne[2]||w->ne[3]!=1||
       !ggml_node_has_n_uses(g,i,8))return false;
    const int n=m->ne[2];
    for(auto t:{x,w,y,m})if(!t->data||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t))return false;
    for(int j=0;j<8;j++){
        auto v=nodes[j+1];
        if(v->op!=GGML_OP_VIEW||v->src[0]!=m||v->type!=GGML_TYPE_F32||
           v->ne[0]!=2048||v->ne[1]!=n||v->ne[2]!=1||v->ne[3]!=1||
           v->nb[0]!=4||v->nb[1]!=8*2048*4||v->view_offs!=size_t(j)*2048*4||
           ggml_node_get_use_count(g,i+j+1)!=1||(v->flags&GGML_TENSOR_FLAG_OUTPUT))return false;
    }
    for(int j=0;j<7;j++){
        auto a=nodes[j+9];
        if(a->op!=GGML_OP_ADD||a->src[0]!=(j?nodes[j+8]:nodes[1])||a->src[1]!=nodes[j+2]||
           !ggml_are_same_shape(a,nodes[1])||a->type!=GGML_TYPE_F32||
           !(a->flags&GGML_TENSOR_FLAG_COMPUTE)||(j<6&&!ggml_node_has_n_uses(g,i+j+9,1)))return false;
    }
    bool alias=false;
    for(auto t:{x,w}){
        auto a=uintptr_t(t->data),b=uintptr_t(y->data);
        if(a<b+ggml_nbytes(y)&&b<a+ggml_nbytes(t))alias=true;
    }
    auto q=ctx.stream();
#ifdef Q4_LONG_FUSION
    static std::set<std::string> buckets[3];
    auto &checked=buckets[n<=12?0:n<=256?1:2];
#else
    static std::set<std::string> checked;
#endif
    const bool check=checked.size()<40 && checked.emplace(y->name).second;
    auto xv=(const float*)x->data,wv=(const float*)w->data;
    int count=n*2048;
    // The graph allocator can reuse an input after the intervening
    // operations. Keep scratch separate from all graph tensor lifetimes.
    static float *scratch=nullptr;
    if((check||alias)&&!scratch)scratch=sycl::malloc_device<float>(512*2048,*q);
    auto out=(check||alias)?scratch:(float*)y->data;
    GGML_ASSERT(out);
    q->parallel_for(sycl::range<1>(count),[=](sycl::id<1> idx){
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
        int j=idx[0],base=(j/2048)*8,offset=base*2048+j%2048;
        float sum=xv[offset]*wv[base];
#pragma unroll
        for(int k=1;k<8;k++)sum+=xv[offset+k*2048]*wv[base+k];
        out[j]=sum;
    });
    if(check){
        GGML_ASSERT(ggml_sycl_compute_forward(ctx,m));
        for(int k=9;k<=15;k++)GGML_ASSERT(ggml_sycl_compute_forward(ctx,nodes[k]));
        std::vector<float> got(count),ref(count);
        q->memcpy(got.data(),out,count*4);
        q->memcpy(ref.data(),y->data,count*4).wait_and_throw();

        GGML_ASSERT(!std::memcmp(got.data(),ref.data(),count*4));
        std::fprintf(stderr,"q4_%sweighted verified %s n=%d alias=%d\n",n>12?"long_":"",y->name,n,int(alias));
    }else if(alias)q->memcpy(y->data,out,count*4);
    return true;
}
