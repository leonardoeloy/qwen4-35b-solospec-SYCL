// Single-model, in-order queue. Recognize the shared expert and optional HC residual.
static int q4_shared_gate(ggml_backend_sycl_context &ctx,ggml_cgraph *g,int i){
    static const int mode=std::getenv("Q4_SHARED_GATE")?std::atoi(std::getenv("Q4_SHARED_GATE")):0;
    static bool rejected=false;
    if(rejected||!mode||ctx.device!=1||i+6>=g->n_nodes)return 0;
    auto a=g->nodes+i;
    auto u=a[0],m=a[1],sum=a[2],z=a[3],sig=a[4],scale=a[5],post=a[6];
    if(u->ne[0]!=1||ggml_get_unary_op(u)!=GGML_UNARY_OP_SIGMOID||
       m->op!=GGML_OP_MUL||m->src[1]!=u||sum->op!=GGML_OP_ADD||sum->src[1]!=m||
       !ggml_node_has_n_uses(g,i,1)||!ggml_node_has_n_uses(g,i+1,1))return 0;
    auto x=m->src[0],w=u->src[0],mix=sum->src[0];
    int layer=-1,n=int(u->ne[1]);
    if(n<2||n>512||ggml_nelements(u)!=n||sscanf(sum->name,"ffn_out-%d",&layer)!=1||
       layer<0||layer>=40||sum->ne[0]!=2048||sum->ne[1]!=n||ggml_nelements(sum)!=2048*n||
       !ggml_are_same_shape(x,sum)||!ggml_are_same_shape(mix,sum)||
       !ggml_are_same_shape(m,sum)||!ggml_are_same_shape(w,u))return 0;
    for(auto t:{u,m,sum,x,w,mix})
        if(!t->data||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t))return 0;
    for(auto t:{u,m,sum})if(!(t->flags&GGML_TENSOR_FLAG_COMPUTE))return 0;
    const bool joint=mode==2 || (mode==3&&n<=12);
    auto y=joint?post:sum;
    auto r=joint?post->src[1]:nullptr;
    if(joint){
        if(z->op!=GGML_OP_VIEW||sig->op!=GGML_OP_UNARY||ggml_get_unary_op(sig)!=GGML_UNARY_OP_SIGMOID||
           scale->op!=GGML_OP_SCALE||post->op!=GGML_OP_DSV4_HC_POST||
           sig->src[0]!=z||scale->src[0]!=sig||post->src[0]!=sum||post->src[2]!=scale||post->src[3]||
           !ggml_node_has_n_uses(g,i+2,1)||!ggml_node_has_n_uses(g,i+5,1)||
           !ggml_can_fuse(g,i+4,{GGML_OP_UNARY,GGML_OP_SCALE})||
           !(post->flags&GGML_TENSOR_FLAG_COMPUTE)||!r||!ggml_are_same_shape(r,post)||
           !ggml_is_contiguous(r)||!ggml_is_contiguous(post)||post->ne[0]!=2048||
           post->ne[1]!=4||post->ne[2]!=n||post->ne[3]!=1||z->ne[0]!=4||z->ne[1]!=n||
           ggml_nelements(z)!=4*n||z->nb[0]!=4||z->nb[1]%4)return 0;
        for(auto t:{z,sig,scale,post,r})if(!t->data||t->type!=GGML_TYPE_F32)return 0;
        float p[2];std::memcpy(p,scale->op_params,sizeof(p));
        if(p[0]!=2.f||p[1]!=0.f)return 0;
    }
    auto overlaps=[&](ggml_tensor *t){
        auto b=uintptr_t(y->data),c=uintptr_t(t->data);
        return b<c+ggml_nbytes(t)&&c<b+ggml_nbytes(y);
    };
    bool alias=overlaps(w);
    for(auto t:{x,mix})if(overlaps(t)&&(joint||t->data!=y->data))alias=true;
    if(joint&&(overlaps(z)||(overlaps(r)&&r->data!=y->data)))alias=true;
    static bool checked[3][40]={};
    bool &seen=checked[n<=12?0:n<=256?1:2][layer];
    const bool check=!seen;
    auto q=ctx.stream();
    static float *scratch=nullptr;
    if((check||alias)&&!scratch)scratch=sycl::malloc_device<float>(512*8192,*q);
    float *out=(check||alias)?scratch:(float*)y->data;
    GGML_ASSERT(out);
    auto xv=(const float*)x->data,wv=(const float*)w->data,mv=(const float*)mix->data;
    auto rv=joint?(const float*)r->data:nullptr,zv=joint?(const float*)z->data:nullptr;
    int pitch=joint?int(z->nb[1]/4):0;
    q->parallel_for(sycl::range<1>(n*2048),[=](sycl::id<1> idx){
        float v;
#ifdef Q4_SHARED_ROUND
        {
#endif
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
        int j=idx[0],t=j/2048;
        float factor=1.f/(1.f+sycl::exp(-wv[t]));
        v=mv[j]+xv[j]*factor;
#ifdef Q4_SHARED_ROUND
        }
        int j=idx[0],t=j/2048;
#endif
        if(!joint){out[j]=v;return;}
#pragma unroll
        for(int h=0;h<4;h++){
            int k=t*8192+h*2048+j%2048;
            float gate=1.f/(1.f+sycl::exp(-zv[t*pitch+h]));
            float scaled=v*(gate*2.f);
            out[k]=scaled+rv[k];
        }
    });
    if(check){
        for(auto t:{u,m,sum})GGML_ASSERT(ggml_sycl_compute_forward(ctx,t));
        if(joint)GGML_ASSERT(q4_post(ctx,g,i+4));
        const size_t bytes=ggml_nbytes(y);
        std::vector<unsigned char> got(bytes),ref(bytes);
        q->memcpy(got.data(),out,bytes);
        q->memcpy(ref.data(),y->data,bytes).wait_and_throw();
        if(got!=ref){
            size_t at=0;
            while(got[at]==ref[at])++at;
            std::fprintf(stderr,"q4_shared mismatch layer=%d n=%d byte=%zu\n",layer,n,at);
            seen=true;
            rejected=true;
            return joint?6:2;
        }
        seen=true;
        std::fprintf(stderr,"q4_shared verified layer=%d n=%d joint=%d alias=%d\n",layer,n,int(joint),int(alias));
    }else if(alias)q->memcpy(y->data,out,ggml_nbytes(y));
    return joint?6:2;
}
