// Qwen4 four-stream identity-combination residual. Short target batches only.
static bool q4_post(ggml_backend_sycl_context &ctx,ggml_cgraph *g,int i){
    if(ctx.device!=1 || i+2>=g->n_nodes)return false;
    auto u=g->nodes[i],s=g->nodes[i+1],y=g->nodes[i+2];
    if(s->op!=GGML_OP_SCALE || y->op!=GGML_OP_DSV4_HC_POST || s->src[0]!=u ||
       y->src[2]!=s || y->src[3] || ggml_get_unary_op(u)!=GGML_UNARY_OP_SIGMOID ||
       !(y->flags&GGML_TENSOR_FLAG_COMPUTE)||!ggml_node_has_n_uses(g,i+1,1)||
       !ggml_can_fuse(g,i,{GGML_OP_UNARY,GGML_OP_SCALE}))return false;
    auto x=y->src[0],r=y->src[1],z=u->src[0];
    const auto n=x->ne[1];
    if(n<2||
#ifdef Q4_LONG_FUSION
       n>512||(n>12&&!q4_long_enabled(2))||
#else
       n>12||
#endif
       x->ne[0]!=2048||ggml_nelements(x)!=n*2048||
       y->ne[0]!=2048||y->ne[1]!=4||y->ne[2]!=n||y->ne[3]!=1||
       !ggml_are_same_shape(y,r)||z->ne[0]!=4||z->ne[1]!=n||ggml_nelements(z)!=4*n||
       z->nb[0]!=4||z->nb[1]%4||!ggml_is_contiguous(x)||!ggml_is_contiguous(r)||
       !ggml_is_contiguous(y))return false;
    float params[2];std::memcpy(params,s->op_params,sizeof(params));
    if(params[0]!=2.f||params[1]!=0.f)return false;
    for(auto t:{u,s,x,r,z,y})if(t->type!=GGML_TYPE_F32||!t->data)return false;
    auto overlap=[&](ggml_tensor *v){
        auto a=uintptr_t(v->data),b=uintptr_t(y->data);
        return a<b+ggml_nbytes(y)&&b<a+ggml_nbytes(v);
    };
    if(overlap(z)||overlap(x)||(overlap(r)&&r->data!=y->data))return false;
    auto q=ctx.stream();
    auto xv=(const float*)x->data,rv=(const float*)r->data,zv=(const float*)z->data;
    const int pitch=z->nb[1]/4, count=n*8192;
#ifdef Q4_LONG_FUSION
    static std::set<std::string> buckets[3];
    auto &seen=buckets[n<=12?0:n<=256?1:2];
#else
    static std::set<std::string> seen;
#endif
    const bool check=seen.size()<80 && seen.emplace(y->name).second;
    auto out=check?sycl::malloc_device<float>(count,*q):(float*)y->data;
    GGML_ASSERT(out);
    q->parallel_for(sycl::range<1>(count),[=](sycl::id<1> idx){
        int j=idx[0],tok=j/8192,stream=j/2048%4;
        float gate=1.f/(1.f+sycl::exp(-zv[tok*pitch+stream]));
        float v=xv[tok*2048+j%2048]*(gate*2.f);
        out[j]=v+rv[j];
    });
    if(check){
        for(auto t:{u,s,y})GGML_ASSERT(ggml_sycl_compute_forward(ctx,t));
        std::vector<float> got(count),ref(count);
        q->memcpy(got.data(),out,count*4);
        q->memcpy(ref.data(),y->data,count*4).wait_and_throw();
        sycl::free(out,*q);
        GGML_ASSERT(!std::memcmp(got.data(),ref.data(),count*4));
        std::fprintf(stderr,"q4_%shcpost verified %s n=%ld\n",n>12?"long_":"",y->name,long(n));
    }
    return true;
}
