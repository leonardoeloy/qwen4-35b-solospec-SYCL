// Qwen4 pooled attention only. A selected block and the tail may overlap.
// Accumulate bits atomically, then give every output element one writer.
static bool q4_mask_supported(const ggml_tensor *y){
    auto m=y->src[0], t=y->src[1], s=y->src[2], b=y->src[3], e=y->src[4];
    if(!m||!t||!s||!b||!e || m->type!=GGML_TYPE_F16 || y->type!=m->type ||
       t->type!=GGML_TYPE_I32 || s->type!=GGML_TYPE_F32 ||
       b->type!=GGML_TYPE_I32 || e->type!=GGML_TYPE_I32)return false;
    for(int i=0;i<5;i++)if(!ggml_is_contiguous(y->src[i])||!ggml_is_matrix(y->src[i]))return false;
    return ggml_is_contiguous(y) && ggml_is_matrix(y) && m->ne[1]==1 &&
        y->ne[0]==m->ne[0] && y->ne[0]>0 && y->ne[0]<=131072 &&
        t->ne[1]==y->ne[1] && s->ne[1]==y->ne[1] && e->ne[1]==y->ne[1] &&
        b->ne[1]==s->ne[0] && b->ne[0]>0 && b->ne[0]<=256 &&
        t->ne[0]<=s->ne[0] && s->ne[0]<=131072 && e->ne[0]<=256;
}
static void q4_mask(ggml_backend_sycl_context &ctx,ggml_tensor *y){
    GGML_ASSERT(q4_mask_supported(y));
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    auto &q=*ctx.stream();
    auto m=(uint16_t*)y->src[0]->data;
    auto t=(int*)y->src[1]->data;
    auto s=(float*)y->src[2]->data;
    auto b=(int*)y->src[3]->data;
    auto e=(int*)y->src[4]->data;
    auto out=(uint16_t*)y->data;
    const int cols=y->ne[0],rows=y->ne[1],k=y->src[1]->ne[0],pools=y->src[2]->ne[0];
    const int width=y->src[3]->ne[0],tail=y->src[4]->ne[0],words=(cols+31)/32;
    q.submit([&](sycl::handler &h){
        sycl::local_accessor<unsigned,1> bits(words,h);
        h.parallel_for(sycl::nd_range<1>(rows*128,128),[=](sycl::nd_item<1> it){
            int lane=it.get_local_linear_id(),r=it.get_group_linear_id();
            for(int j=lane;j<words;j+=128)bits[j]=0;
            it.barrier(sycl::access::fence_space::local_space);
            for(int j=lane;j<k*width+tail;j+=128){
                int c;
                if(j>=k*width)c=e[r*tail+j-k*width];
                else{
                    int p=t[r*k+j/width];
                    if(unsigned(p)>=unsigned(pools)||!(s[r*pools+p]>-INFINITY))continue;
                    c=b[p*width+j%width];
                }
                if(unsigned(c)<unsigned(cols))
                    sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::work_group,
                        sycl::access::address_space::local_space>(bits[c/32]).fetch_or(1u<<(c%32));
            }
            it.barrier(sycl::access::fence_space::local_space);
            for(int j=lane;j<cols;j+=128)
                out[size_t(r)*cols+j]=(bits[j/32]&(1u<<(j%32)))?m[j]:0xfc00u;
        });
    });
    static thread_local std::set<std::pair<int,int>> checked;
    if(checked.emplace(ctx.device,cols>65536?2:(rows==1?0:1)).second){
        // Bound validation storage by checking the first and last rows.
        std::vector<uint16_t> mask(cols),got(cols),ref(cols);
        std::vector<int> top(k),blocks(pools*width),extra(tail);
        std::vector<float> score(pools);
        q.memcpy(mask.data(),m,2*cols);
        q.memcpy(blocks.data(),b,4*blocks.size());
        for(int r:{0,rows-1}){
            q.memcpy(top.data(),t+r*k,4*k);
            q.memcpy(score.data(),s+r*pools,4*pools);
            q.memcpy(extra.data(),e+r*tail,4*tail);
            q.memcpy(got.data(),out+size_t(r)*cols,2*cols).wait_and_throw();
            std::fill(ref.begin(),ref.end(),0xfc00u);
            auto keep=[&](int c){if(c>=0 && c<cols)ref[c]=mask[c];};
            for(int p:top)if(p>=0 && p<pools && score[p]>-INFINITY)
                for(int i=0;i<width;i++)keep(blocks[p*width+i]);
            for(int c:extra)keep(c);
            GGML_ASSERT(got==ref);
        }
        fprintf(stderr,"q4_pool verified device=%d cols=%d rows=%d\n",ctx.device,cols,rows);
    }
}
