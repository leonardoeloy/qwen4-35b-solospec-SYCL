// Replay uses channels-first history. Consume it at CONT before its graph
// allocation expires. Cache updates remain in their original graph order.
static bool q4_replay_conv(ggml_backend_sycl_context &ctx,ggml_cgraph *g,int i){
    constexpr int D=8192;
    if(ctx.device!=1 || i+2>=g->n_nodes)return false;
    auto cont=g->nodes[i],conv=g->nodes[i+1],y=g->nodes[i+2];
    auto tr=cont->src[0];
    if(!tr||tr->op!=GGML_OP_TRANSPOSE||!tr->src[0]||tr->src[0]->op!=GGML_OP_CONCAT||
       conv->op!=GGML_OP_SSM_CONV||conv->src[0]!=cont||!ggml_node_has_n_uses(g,i,1)||
       !ggml_sycl_can_fuse(g,i+1,{GGML_OP_SSM_CONV,GGML_OP_UNARY},{GGML_UNARY_OP_SILU}))return false;
    auto x=tr->src[0],w=conv->src[1];
    int layer=-1;
    if(sscanf(conv->name,"conv_output_raw-%d",&layer)!=1||layer<0||layer>=40)return false;
    int n=y->ne[1];
    if(n<2||n>12||!w||x->ne[0]!=D||x->ne[1]!=n+3||tr->data!=x->data||
       tr->nb[0]!=D*4||tr->nb[1]!=4||w->ne[0]!=4||w->ne[1]!=D||
       cont->ne[0]!=n+3||cont->ne[1]!=D||y->ne[0]!=D||!ggml_are_same_shape(y,conv))return false;
    for(auto t:{x,w,cont,conv,y})
        if(!t->data||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||!ggml_is_matrix(t))return false;
    auto overlap=[&](const ggml_tensor *a){
        auto p=uintptr_t(a->data),d=uintptr_t(y->data);
        return p<d+ggml_nbytes(y)&&d<p+ggml_nbytes(a);
    };
    static bool checked[40]={};
    bool verify=!checked[layer];
    bool unsafe=overlap(x)||overlap(w);
#ifdef Q4_ROLL_CONV
    // Only exact alias is safe. Each thread retires x[t] before writing y[t].
    unsafe=(overlap(x)&&x->data!=y->data)||overlap(w);
#endif
    bool temp=verify||unsafe;
    auto q=ctx.stream();
    static float *scratch=nullptr;
    if(temp&&!scratch)scratch=sycl::malloc_device<float>(D*12,*q);
    auto dst=temp?scratch:(float*)y->data;
    GGML_ASSERT(dst);
    auto cols=(const float*)x->data,weights=(const float*)w->data;
#ifdef Q4_ROLL_CONV
    q->parallel_for(sycl::range<1>(D),[=](sycl::id<1> ix){
        int c=ix[0];
        float a=cols[c], b=cols[c+D], h=cols[c+2*D];
        float w0=weights[c*4],w1=weights[c*4+1],w2=weights[c*4+2],w3=weights[c*4+3];
        for(int t=0;t<n;t++){
            float next=cols[c+(t+3)*D];
            float sum=0.f;
            sum+=a*w0; sum+=b*w1; sum+=h*w2; sum+=next*w3;
            dst[c+t*D]=op_silu(sum);
            a=b; b=h; h=next;
        }
    });
#else
    q->parallel_for(sycl::range<1>(D*n),[=](sycl::id<1> ix){
        int j=ix[0],c=j%D;
        float sum=0.f;
#pragma unroll
        for(int k=0;k<4;k++)sum+=cols[j+k*D]*weights[c*4+k];
        dst[j]=op_silu(sum);
    });
#endif
    if(verify){
        GGML_ASSERT(ggml_sycl_compute_forward(ctx,cont));
        ggml_sycl_ssm_conv_fused(ctx,conv,nullptr,y);
        std::vector<float> ref(n*D),got(n*D);
        q->memcpy(ref.data(),y->data,n*D*4);
        q->memcpy(got.data(),dst,n*D*4).wait_and_throw();
        GGML_ASSERT(!std::memcmp(ref.data(),got.data(),n*D*4));
        checked[layer]=true;
        std::fprintf(stderr,"q4_replay_conv verified layer=%d temp=%d n=%d\n",layer,int(unsafe),n);
    }else if(temp)q->memcpy(y->data,dst,n*D*4);
    return true;
}
