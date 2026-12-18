// One subgroup per recurrent head. Preserve the stock float4 reduction.
static int q4_gate(ggml_backend_sycl_context &ctx,ggml_cgraph *g,int i){
    auto norm=g->nodes[i];
    if(ctx.device!=1||norm->ne[0]!=128||norm->ne[1]!=32||norm->ne[2]<2||
       norm->ne[2]>12||norm->ne[3]!=1||i+3>=g->n_nodes)return 0;
    auto x=norm->src[0],mul=g->nodes[i+1];
    if(!x||mul->op!=GGML_OP_MUL||mul->src[0]!=norm||
       !ggml_sycl_can_fuse(g,i,{GGML_OP_RMS_NORM,GGML_OP_MUL},{}))return 0;
    int j=i+2;
    while(j<g->n_nodes && ggml_sycl_is_view_or_noop(g->nodes[j]))j++;
    if(j+1>=g->n_nodes)return 0;
    auto w=mul->src[1],sig=g->nodes[j],y=g->nodes[j+1],z=sig->src[0];
    if(!z||sig->op!=GGML_OP_UNARY||ggml_get_unary_op(sig)!=GGML_UNARY_OP_SIGMOID||
       y->op!=GGML_OP_MUL||y->src[0]!=mul||y->src[1]!=sig||
       !ggml_node_has_n_uses(g,i+1,1)||!ggml_node_has_n_uses(g,j,1)||
       (mul->flags&GGML_TENSOR_FLAG_OUTPUT)||(sig->flags&GGML_TENSOR_FLAG_OUTPUT))return 0;
    for(auto t:{mul,sig,y})if(!(t->flags&GGML_TENSOR_FLAG_COMPUTE))return 0;
    int layer=-1;
    if(sscanf(norm->name,"norm-%d",&layer)!=1||layer<0||layer>=40)return 0;
    for(auto t:{norm,mul,sig,y,x,z,w})
        if(!t||!t->data||uintptr_t(t->data)%16||t->type!=GGML_TYPE_F32||
           (t!=z&&!ggml_is_contiguous(t))||(t!=w&&!ggml_are_same_shape(t,norm)))return 0;
    if(ggml_nelements(w)!=128||z->nb[0]!=4||z->nb[1]!=512||z->nb[2]!=12288*4)return 0;
    for(auto t:{x,z,w}){
        auto a=uintptr_t(y->data),b=uintptr_t(t->data);
        if(a<b+ggml_nbytes(t)&&b<a+ggml_nbytes(y)&&!(t==x&&a==b))return 0;
    }
    float eps; std::memcpy(&eps,norm->op_params,sizeof(float));
    auto q=ctx.stream();
    static bool checked[40]={};
    bool check=!checked[layer];
    int n=x->ne[2],count=n*4096;
    auto out=check?sycl::malloc_device<float>(count,*q):(float*)y->data;
    GGML_ASSERT(out);
    auto values=(const sycl::float4*)x->data,weights=(const sycl::float4*)w->data;
    auto gate=(const sycl::float4*)z->data;
    sycl::range<3> block(1,1,WARP_SIZE);
    q->parallel_for(sycl::nd_range<3>(sycl::range<3>(n,32,1)*block,block),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
        int t=it.get_group(0),h=it.get_group(1),lane=it.get_local_id(2);
        int row=t*1024+h*32;
        float sum=0.f;
        for(int k=lane;k<32;k+=WARP_SIZE){
            sycl::float4 v=values[row+k];
            sum+=sycl::dot(v,v);
        }
        float scale=sycl::rsqrt(warp_reduce_sum(sum,it)/128.f+eps);
        for(int k=lane;k<32;k+=WARP_SIZE){
            sycl::float4 a=gate[t*3072+h*32+k];
            sycl::float4 b=scale*values[row+k]*weights[k];
#pragma unroll
            for(int c=0;c<4;c++)b[c]*=1.f/(1.f+sycl::exp(-a[c]));
            ((sycl::float4*)out)[row+k]=b;
        }
    });
    if(check){
        ggml_sycl_op_rms_norm_fused(ctx,norm,mul);
        GGML_ASSERT(ggml_sycl_compute_forward(ctx,sig));
        GGML_ASSERT(ggml_sycl_compute_forward(ctx,y));
        std::vector<float> ref(count),got(count);
        q->memcpy(ref.data(),y->data,count*4);
        q->memcpy(got.data(),out,count*4).wait_and_throw();
        sycl::free(out,*q);
        GGML_ASSERT(!std::memcmp(ref.data(),got.data(),count*4));
        checked[layer]=true;
        std::fprintf(stderr,"q4_gate verified layer=%d n=%d\n",layer,n);
    }
    return j+1-i;
}
