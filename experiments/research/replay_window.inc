// Merge the channels-first history append and its immediate cache copy.
// Keep the graph's own window live for the later rolling convolution.
static int q4_window(ggml_backend_sycl_context &ctx,ggml_cgraph *g,int i){
    constexpr int D=8192;
    auto x=g->nodes[i],a=x->src[0],b=x->src[1];
    if(ctx.device!=1||!a||!b||x->ne[0]!=D||a->ne[0]!=D||b->ne[0]!=D||
       a->ne[1]!=3||b->ne[1]<2||b->ne[1]>12||x->ne[1]!=3+b->ne[1]||
       ggml_get_op_params_i32(x,0)!=1||a->nb[1]!=4*D||b->nb[1]!=4*12288)return 0;
    int j=i+1;
    while(j<g->n_nodes && ggml_sycl_is_view_or_noop(g->nodes[j]))j++;
    if(j>=g->n_nodes)return 0;
    auto copy=g->nodes[j],v=copy->src[0],cache=copy->src[1];
    int layer=-1;
    if(copy->op!=GGML_OP_CPY||!(copy->flags&GGML_TENSOR_FLAG_COMPUTE)||!v||!cache||
       v->op!=GGML_OP_VIEW||v->view_src!=x||v->data!=x->data||copy->data!=cache->data||
       sscanf(copy->name,"cache_r_l%d",&layer)!=1||layer<0||layer>=40)return 0;
    for(auto t:{x,a,b,copy,v,cache})
        if(!t->data||t->type!=GGML_TYPE_F32||!ggml_is_matrix(t)||t->nb[0]!=4)return 0;
    for(auto t:{x,copy,v,cache})if(!ggml_is_contiguous(t)||!ggml_are_same_shape(t,x))return 0;
    for(auto d:{x,cache})for(auto s:{a,b,x}){
        if(s==d && d==x)continue;
        auto p=uintptr_t(d->data),q=uintptr_t(s->data);
        if(p<q+ggml_nbytes(s)&&q<p+ggml_nbytes(d))return 0;
    }
    auto q=ctx.stream();
    auto prior=(const float*)a->data,cur=(const float*)b->data;
    auto window=(float*)x->data,save=(float*)cache->data;
    q->parallel_for(sycl::range<1>(D*x->ne[1]),[=](sycl::id<1> ix){
        int k=ix[0],t=k/D;
        float f=t<3?prior[k]:cur[(t-3)*12288+k%D];
        window[k]=f;
        save[k]=f;
    });
    static bool checked[40]={};
    if(!checked[layer]){
        auto bytes=ggml_nbytes(x);
        std::vector<char> got(bytes*2),ref(bytes*2);
        auto read=[&](char *dst){
            q->memcpy(dst,window,bytes);
            q->memcpy(dst+bytes,save,bytes).wait_and_throw();
        };
        read(got.data());
        GGML_ASSERT(ggml_sycl_compute_forward(ctx,x));
        GGML_ASSERT(ggml_sycl_compute_forward(ctx,copy));
        read(ref.data());
        GGML_ASSERT(got==ref);
        checked[layer]=true;
        std::fprintf(stderr,"q4_window verified layer=%d n=%ld\n",layer,long(b->ne[1]));
    }
    return j-i;
}
