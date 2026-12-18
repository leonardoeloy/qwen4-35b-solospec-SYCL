// Private, single-model server only. Scratch and mirrors live until worker exit.
#include "fused-gemm-esimd.hpp"
namespace q4private {
constexpr int D=2048,H=512,Max=96;
constexpr size_t stride=D*H/256*sizeof(block_q6_K);
struct Engine {
    sycl::queue q;
    int *ids;
    sycl::half *input,*packed;
    float *gate,*up,*output;
    mmid_row_mapping *map;
    ggml_sycl_grouped_gemm_tile *tiles;
    uint32_t *offsets;
    template<class T> T *alloc(size_t n){
        auto p=sycl::malloc_device<T>(n,q);
        if(!p)throw std::bad_alloc();
        return p;
    }
    Engine(sycl::queue stream):q(stream){
        ids=alloc<int>(Max);input=alloc<sycl::half>(12*D);
        packed=alloc<sycl::half>(Max*32*D);
        gate=alloc<float>(Max*H);up=alloc<float>(Max*H);output=alloc<float>(Max*D);
        map=alloc<mmid_row_mapping>(Max);tiles=alloc<ggml_sycl_grouped_gemm_tile>(Max);
        offsets=alloc<uint32_t>(257);
    }
    template<bool down> void pack(int nt){
        constexpr int K=down?H:D;
        auto t=tiles;auto r=map;auto a=input;auto p=packed;
        auto g=gate;auto u=up;
        q.parallel_for(sycl::range<2>(nt,K/2),[=](sycl::id<2> pos){
            auto tile=t[pos[0]];int k=pos[1]*2;
            for(int j=tile.n0;j<tile.n1;j++){
                auto m=r[j];
                int src=(down?m.i1+8*m.i2:m.i2)*K+k;
                int dst=k*nt*32+(pos[0]*32+j-tile.n0)*2;
                for(int l=0;l<2;l++){
                    if constexpr(down){
                        float x=g[src+l];
                        p[dst+l]=sycl::half((x/(1.f+sycl::exp(-x)))*u[src+l]);
                    }else p[dst+l]=a[src+l];
                }
            }
        });
    }
    void run(int nt,char **w,float *dst,int begin,int end){
        auto route=ids;
        if(begin||end!=256)q.parallel_for(sycl::range<1>(nt),[=](sycl::id<1> i){
            int e=route[i];route[i]=e>=begin&&e<end?e-begin:-1;
        });
        GGML_ASSERT(ggml_sycl_build_mmid_schedule(ids,32,end-begin,8,nt/8,nt,map,tiles,offsets,&q));
        auto gemm=[&](char *mat,int M,int K,float *y){
            ggml_sycl_grouped_gemm_rows layout{(char*)y,map,8,size_t(M*4),size_t(8*M*4)};
            bool ok=ggml_sycl_grouped_gemm_esimd<block_q6_K,sycl::half,16>(
                mat,stride,tiles,packed,y,M,nt*32,K,layout,true,nt,&q);
            GGML_ASSERT(ok);
        };
        pack<false>(nt);gemm(w[0],H,D,gate);gemm(w[1],H,D,up);
        pack<true>(nt);gemm(w[2],D,H,dst);
    }
};
struct Mirror {char *weights[3]={};void *key=nullptr;};
}
static bool q4_ffn(ggml_backend_sycl_context &ctx,ggml_cgraph *graph,int i){
    using namespace q4private;
    auto v=graph->nodes+i;
    int n=v[0]->ne[2];
    if(n<2||n>12||ctx.device!=1||v[0]->ne[0]!=H||v[0]->ne[1]!=8||
       !ggml_can_fuse_subgraph(graph,i,{GGML_OP_MUL_MAT_ID,GGML_OP_MUL_MAT_ID,GGML_OP_GLU,GGML_OP_MUL_MAT_ID},{i+3}))return false;
    auto x=v[0]->src[1],id=v[0]->src[2],y=v[3];
    if(v[1]->src[1]!=x||v[1]->src[2]!=id||y->src[2]!=id||y->src[1]!=v[2]||
       v[2]->src[0]!=v[0]||v[2]->src[1]!=v[1]||ggml_get_glu_op(v[2])!=GGML_GLU_OP_SWIGLU||
       id->type!=GGML_TYPE_I32||id->nb[0]!=4||id->ne[0]!=8||id->ne[1]!=n||
       x->type!=GGML_TYPE_F32||x->ne[0]!=D||x->ne[1]!=1||!ggml_is_contiguous(x)||
       y->type!=GGML_TYPE_F32||y->ne[0]!=D||!ggml_is_contiguous(y))return false;
    int layer=-1;
    if(sscanf(v[0]->src[0]->name,"blk.%d.",&layer)!=1||layer<0||layer>=40)return false;
    char *w[3];int part=0;
    for(int j:{0,1,3}){
        auto a=v[j]->src[0];
        if(a->type!=GGML_TYPE_Q6_K||a->ne[2]!=256||a->nb[2]!=stride||
           a->ne[0]!=(j==3?H:D)||!ggml_sycl_mul_mat_id_device_sched_eligible(v[j]))return false;
        opt_for_reorder_id(&ctx,a);
        if(!a->extra||!((ggml_tensor_extra_gpu*)a->extra)->optimized_feature.reorder)return false;
        w[part++]=(char*)a->data;
    }
    static Engine *main=new Engine(*ctx.stream());
    auto &q=main->q;
    if(q!=*ctx.stream())return false;
    static int count=std::getenv("Q4_PEER")?atoi(std::getenv("Q4_PEER")):0;
    static Engine *peer=nullptr;
    static Mirror copies[40];
    auto &copy=copies[layer];
    if(count&&!peer){
        for(auto d:q.get_context().get_devices())if(d!=q.get_device()&&d.is_gpu()){
            peer=new Engine(sycl::queue(q.get_context(),d,sycl::property::queue::in_order{}));break;
        }
        GGML_ASSERT(peer);
    }
    int split=256-count;
    if(count&&!copy.key){
        q.wait_and_throw();
        for(int j=0;j<3;j++){
            copy.weights[j]=peer->alloc<char>(stride*count);
            peer->q.memcpy(copy.weights[j],w[j]+split*stride,count*stride);
        }
        peer->q.wait_and_throw();
        copy.key=w[0];
    }
    if(count&&copy.key!=w[0])return false;
    static bool reported[40]={};
    if(!reported[layer]){
        fprintf(stderr,"q4_ffn layer=%d peer=%d\n",layer,count);
        reported[layer]=true;
    }
    int nt=n*8;
    auto a=(float*)x->data;auto b=main->input;auto raw=(char*)id->data;
    auto nb=id->nb[1];auto ids=main->ids;auto dst=(float*)y->data;
    auto ready=q.parallel_for(sycl::range<1>(n*D),[=](sycl::id<1> index){
        int j=index[0];b[j]=sycl::half(a[j]);
        if(j<nt)ids[j]=((int*)(raw+(j/8)*nb))[j%8];
    });
    if(count){
        peer->q.memcpy(peer->input,b,n*D*2,ready);
        auto copied=peer->q.memcpy(peer->ids,ids,nt*4);
        peer->run(nt,copy.weights,peer->output,split,256);
        auto buf=main->output;
        auto back=peer->q.memcpy(buf,peer->output,nt*D*4);
        q.ext_oneapi_submit_barrier({copied});
        main->run(nt,w,dst,0,split);
        q.parallel_for(sycl::range<1>(nt*D),back,[=](sycl::id<1> index){
            int j=index[0];if(ids[j/D]<0)dst[j]=buf[j];
        });
    }else main->run(nt,w,dst,0,256);
    return true;
}
