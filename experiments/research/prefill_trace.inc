// Instrumented private build only. Hash the final logical row of each
// computed f32/f16/i32 output after fusion. No parameter values logged.
struct q4_prefill_guard {
    ggml_backend_sycl_context *ctx;
    ggml_cgraph *g;
    int &i;
    FILE *f;
    ~q4_prefill_guard(){
        if(!f)return;
        auto t=g->nodes[i];
        if(!t||!t->data||!ggml_nelements(t)||ggml_sycl_is_view_or_noop(t)||
           !(t->flags&GGML_TENSOR_FLAG_COMPUTE)||t->nb[0]!=ggml_type_size(t->type)||
           ggml_blck_size(t->type)!=1)return;
        size_t offset=0;
        for(int j=1;j<4;j++)offset+=(t->ne[j]-1)*t->nb[j];
        size_t bytes=std::min(size_t(32768),size_t(t->ne[0])*t->nb[0]);
        GGML_ASSERT(offset+bytes<=ggml_nbytes(t));
        unsigned char buf[32768];
        if(i==5 && t->ne[1]==4 && ggml_is_contiguous(t)) {offset-=3*t->nb[1];bytes*=4;GGML_ASSERT(bytes<=sizeof(buf));}
        ctx->stream()->memcpy(buf,(char*)t->data+offset,bytes).wait_and_throw();
        unsigned long long h=14695981039346656037ull;
        for(size_t j=0;j<bytes;j++)h=(h^buf[j])*1099511628211ull;
        std::fprintf(f,"%d %s %ld %ld %llx %.56s\n",i,ggml_op_name(t->op),long(t->ne[0]),long(t->ne[1]),h,t->name);
        std::fflush(f);
    }
};
