// Private, synthetic target only. Consume an arm file on one verifier.
struct row_trace_probe {
    int layer=-1,width=0;
    FILE *file=nullptr;
    void step(ggml_backend_sycl_context &ctx, ggml_tensor *node,int index){
        if(ctx.device!=1)return;
        if(node->op==GGML_OP_DSV4_HC_PRE){
            int l=-1;
            if(sscanf(node->name,"hc_mixed-%d",&l)!=1)return;
            if(l!=layer){
                layer=l;
                if(l==0||l>=5){
                    if(file){std::fclose(file);file=nullptr;}
                    width=int(node->ne[1]);
                    if(l==0 && (width==4||width==8) && !std::remove(std::getenv("Q4_ROW_ARM"))){
                        file=std::fopen(std::getenv("Q4_ROW_PATH"),"wb");
                        GGML_ASSERT(file);
                    }
                }
            }
        }
        if(!file)return;
        for(int k=0;k<GGML_MAX_SRC;k++){
            auto t=node->src[k];
            if(!t||!t->data||!(t->type==GGML_TYPE_F32||t->type==GGML_TYPE_I32||t->type==GGML_TYPE_F16))continue;
            if(t->op==GGML_OP_NONE && !(t->flags&GGML_TENSOR_FLAG_INPUT))continue;
            const auto bytes=ggml_nbytes(t);
            if(!bytes||bytes>2097152)continue;
            std::vector<unsigned char> host(bytes);
            ctx.stream()->memcpy(host.data(),t->data,bytes).wait_and_throw();
            std::fprintf(file,"%d %d %d %d %s %s %s %s",width,layer,index,k,ggml_op_name(node->op),
                node->name[0]?node->name:"_",t->name[0]?t->name:"_",ggml_type_name(t->type));
            for(auto x:t->ne)std::fprintf(file," %lld",(long long)x);
            for(auto x:t->nb)std::fprintf(file," %zu",x);
            std::fprintf(file," %zu\n",bytes);
            GGML_ASSERT(std::fwrite(host.data(),1,bytes,file)==bytes);
        }
    }
};
