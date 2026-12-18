// The pending recurrent inputs must be copied before GDN writes into them.
// Keep all three snapshots independent, but issue their gathers together.
static int q4_replay_gather(ggml_backend_sycl_context &ctx,ggml_cgraph *g,int i){
    if(ctx.device!=1 || g->n_nodes-i<3)return 0;
    auto first=g->nodes[i];
    if(first->ne[0]!=24576 || first->ne[1]!=1)return 0;
    const int sizes[]={24576,49152,768};
    const char *labels[]={"cache_spk_l%d","cache_spv_l%d","cache_spgb_l%d"};
    ggml_tensor *rows[3]={};
    int found=0,layer=-1,last=i;
    for(int j=i;j<g->n_nodes && j<=i+24 && found<3;j++){
        auto v=g->nodes[j];
        if(ggml_sycl_is_view_or_noop(v)||ggml_is_empty(v)||!(v->flags&GGML_TENSOR_FLAG_COMPUTE))continue;
        if(v->op!=GGML_OP_GET_ROWS)return 0;
        auto x=v->src[0],r=v->src[1];
        if(!x||!r||!x->data||!v->data||!r->data||r->type!=GGML_TYPE_I32||ggml_nelements(r)!=1||
           v->type!=GGML_TYPE_F32||x->type!=GGML_TYPE_F32||!ggml_is_contiguous(v)||
           !ggml_is_contiguous(x)||!ggml_is_matrix(x)||x->ne[0]!=sizes[found]||
           ggml_nelements(v)!=sizes[found]||(found && r!=first->src[1]))return 0;
        int l=-1;
        if(sscanf(x->name,labels[found],&l)!=1||l<0||l>=40||(found&&layer!=l))return 0;
        layer=l;
        rows[found++]=v;
        last=j;
    }
    if(found!=3)return 0;
    auto overlap=[](ggml_tensor *a,ggml_tensor *b){
        auto pa=uintptr_t(a->data),pb=uintptr_t(b->data);
        return pa<pb+ggml_nbytes(b)&&pb<pa+ggml_nbytes(a);
    };
    for(auto v:rows)for(auto t:rows)
        if((v!=t && overlap(v,t))||overlap(v,t->src[0])||overlap(v,t->src[1]))return 0;
    const auto idx=(const int32_t*)first->src[1]->data;
    struct plane{const float *src;float *out;int width;};
    plane parts[3];
    for(int k=0;k<3;k++)parts[k]={(float*)rows[k]->src[0]->data,(float*)rows[k]->data,sizes[k]};
    auto q=ctx.stream();
    q->parallel_for(sycl::range<1>(24576+49152+768),[=](sycl::id<1> ix){
        int j=ix[0], k=j<24576?0:(j<73728?1:2);
        int col=j-(k==0?0:(k==1?24576:73728));
        const plane p=parts[k];
        p.out[col]=p.src[size_t(*idx)*p.width+col];
    });
    static bool checked[40]={};
    if(!checked[layer]){
        for(auto v:rows){
            size_t bytes=ggml_nbytes(v);
            std::vector<unsigned char> got(bytes),ref(bytes);
            q->memcpy(got.data(),v->data,bytes).wait_and_throw();
            GGML_ASSERT(ggml_sycl_compute_forward(ctx,v));
            q->memcpy(ref.data(),v->data,bytes).wait_and_throw();
            GGML_ASSERT(got==ref);
        }
        checked[layer]=true;
        std::fprintf(stderr,"q4_replay_gather verified layer=%d\n",layer);
    }
    return last-i;
}
