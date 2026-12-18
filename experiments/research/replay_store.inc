// Private, in-order queue. Adjacent state and pending-input writes after GDN.
static int q4_store(ggml_backend_sycl_context &ctx, ggml_cgraph *g, int i){
    static const bool state=std::getenv("Q4_INCLUDE_STATE") && std::atoi(std::getenv("Q4_INCLUDE_STATE"));
    const int start=state?0:1;
    const int widths[]={524288,2048,4096,32,32};
    const char *names[]={"cache_s_l%d","cache_spk_l%d","cache_spv_l%d","cache_spgb_l%d","cache_spgb_l%d"};
    if(ctx.device!=1||g->nodes[i]->ne[0]!=(state?524288:128))return 0;
    struct span4{const sycl::float4 *x; sycl::float4 *y; int stride;};
    span4 parts[5]={};
    ggml_tensor *nodes[5]={};
    int last=i,layer=-1,n=0;
    for(int k=start;k<5;k++){
        if(k!=start){
            ++last;
            while(last<g->n_nodes && ggml_sycl_is_view_or_noop(g->nodes[last]))++last;
        }
        if(last>=g->n_nodes||last-i>18)return 0;
        auto y=g->nodes[last],x=y->src[0];
        int l=-1;
        if(y->op!=GGML_OP_CPY||!x||!y->src[1]||y->src[1]->data!=y->data||
           !(y->flags&GGML_TENSOR_FLAG_COMPUTE)||!y->data||!x->data||
           sscanf(y->name,names[k],&l)!=1||l<0||l>=40||(k!=start&&layer!=l)||
           x->type!=GGML_TYPE_F32||y->type!=GGML_TYPE_F32||!ggml_are_same_shape(x,y)||
           !ggml_is_contiguous(y)||x->ne[3]!=1||x->ne[0]*x->ne[1]!=widths[k]||
           x->nb[0]!=4||x->nb[1]!=size_t(x->ne[0])*4||x->nb[2]%16||
           x->nb[2]>size_t(524288)*4||uintptr_t(x->data)%16||uintptr_t(y->data)%16)return 0;
        if(k==1)n=int(x->ne[2]);
        if(x->ne[2]!=(k?n:1)||(k&&(n<2||n>12)))return 0;
        layer=l; nodes[k]=y;
        parts[k]={(const sycl::float4*)x->data,(sycl::float4*)y->data,int(x->nb[2]/16)};
    }
    auto overlap=[](ggml_tensor *a,ggml_tensor *b){
        auto u=uintptr_t(a->data),v=uintptr_t(b->data);
        return u<v+ggml_nbytes(b)&&v<u+ggml_nbytes(a);
    };
    for(int j=start;j<5;j++)for(int k=start;k<5;k++)
        if((j!=k&&overlap(nodes[j],nodes[k]))||overlap(nodes[j],nodes[k]->src[0]))return 0;
    auto q=ctx.stream();
    const int prefix=state?131072:0;
    q->parallel_for(sycl::range<1>(prefix+n*1552),[=](sycl::id<1> idx){
        int j=idx[0];
        if(j<prefix){parts[0].y[j]=parts[0].x[j];return;}
        j-=prefix;
        int t=j/1552,c=j%1552;
        if(c<512)parts[1].y[t*512+c]=parts[1].x[t*parts[1].stride+c];
        else if(c<1536)parts[2].y[t*1024+c-512]=parts[2].x[t*parts[2].stride+c-512];
        else if(c<1544)parts[3].y[t*8+c-1536]=parts[3].x[t*parts[3].stride+c-1536];
        else parts[4].y[t*8+c-1544]=parts[4].x[t*parts[4].stride+c-1544];
    });
    static bool checked[40][2]={};
    if(!checked[layer][n==12]){
        for(int k=start;k<5;k++){
            auto v=nodes[k];
            size_t size=ggml_nbytes(v);
            std::vector<unsigned char> got(size),ref(size);
            q->memcpy(got.data(),v->data,size).wait_and_throw();
            GGML_ASSERT(ggml_sycl_compute_forward(ctx,v));
            q->memcpy(ref.data(),v->data,size).wait_and_throw();
            GGML_ASSERT(got==ref);
        }
        checked[layer][n==12]=true;
        std::fprintf(stderr,"q4_store verified layer=%d n=%d writes=%d\n",layer,n,5-start);
    }
    return last-i;
}
