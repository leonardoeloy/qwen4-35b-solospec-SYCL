#include <set>
// Private, single-model server only. Scratch and mirrors live until worker exit.
#include "fused-gemm-esimd.hpp"
void q4_pair(const char *gate,const char *up,size_t stride,const ggml_sycl_grouped_gemm_tile *tiles,
             const sycl::half *packed,float *g,float *u,const int *slots,int nt,sycl::queue *q);
// nt is the upper bound on active routes. Consecutive experts can share
// the same input cache line. Extra columns in a DPAS load are discarded.
void q4_dense_down(const char *w,size_t stride,const ggml_sycl_grouped_gemm_tile *tiles,
                   const sycl::half *packed,float *dst,mmid_row_mapping *map,int nt,sycl::queue *q);
namespace q4private {
constexpr int D=2048,H=512,Max=96;
constexpr size_t stride=D*H/256*sizeof(block_q6_K);
struct Engine {
    std::set<const char*> checked;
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
    // Each device sees at most 96 routes. One workgroup supplies the
    // whole schedule while the others transpose the shared input.
    int *slots;
    void pack_routes(int nt,int *route,int count,const sycl::half *source){
        auto t=tiles; auto r=map; auto a=source; auto p=packed; auto dest=slots;
        constexpr int columns=16, wg=128;
        GGML_ASSERT(nt<=12*8);
        q.submit([&](sycl::handler &h){
            sycl::local_accessor<int,1> ids(wg,h);
            h.parallel_for(sycl::nd_range<1>(columns*(D/2)+wg,wg),[=](sycl::nd_item<1> it){
                const int idx=int(it.get_global_linear_id())-wg;
                if(idx>=0){
                    const int lane=idx%columns,row=idx/columns;
                    for(int j=0;j<2;j++)
                        p[2*idx+j]=lane<nt/8?a[lane*D+2*row+j]:sycl::half(0.f);
                    return;
                }
                const int i=it.get_local_linear_id();
                const int e=i<nt?route[i]:-1;
                const bool valid=e>=0&&e<count;
                ids[i]=valid?e:-1;
                if(i<nt){
                    for(int j=0;j<columns;j++)dest[i*columns+j]=-1;
                }
                it.barrier(sycl::access::fence_space::global_and_local);
                if(i>=nt)return;
                if(!valid){t[i]={0,0,0};return;}
                int start=0,size=0,prior=0,first=i;
                for(int j=0;j<nt;j++){
                    const int v=ids[j];
                    start+=unsigned(v)<unsigned(e);
                    size+=v==e;
                    if(j<i&&v==e){prior++;first=sycl::min(first,j);}
                }
                // Keep the tile at its first route index. Inactive tiles
                // skip before accessing any weights. Each lane is unique.
                if(i==first)t[i]={e,start,start+size};
                else t[i]={0,0,0};
                r[start+prior]={i%8,i/8};
                dest[first*columns+i/8]=i%8;
            });
        });
    }
    Engine(sycl::queue stream):q(stream){ slots=alloc<int>(Max*16);
        ids=alloc<int>(Max);input=alloc<sycl::half>(12*D+2*Max);
        packed=alloc<sycl::half>(Max*32*D);
        gate=alloc<float>(Max*H);up=alloc<float>(Max*H);output=alloc<float>(Max*D);
        map=alloc<mmid_row_mapping>(Max);tiles=alloc<ggml_sycl_grouped_gemm_tile>(Max);
        offsets=alloc<uint32_t>(257);
    }
    template<bool down,bool dense=false> void pack(int nt){
        constexpr int K=down?H:D;
        auto t=tiles;auto r=map;auto a=input;auto p=packed;
        auto g=gate;auto u=up;
        q.parallel_for(sycl::range<2>(nt,K/2),[=](sycl::id<2> pos){
            auto tile=t[pos[0]];int k=pos[1]*2;
            for(int j=tile.n0;j<tile.n1;j++){
                auto m=r[j];
                int src=(down?m.i1+8*m.i2:m.i2)*K+k;
                int dst=dense?k*(nt+16)+2*j:k*nt*32+(pos[0]*32+j-tile.n0)*2;
                for(int l=0;l<2;l++){
                    if constexpr(down){
                        float x=g[src+l];
                        p[dst+l]=sycl::half((x/(1.f+sycl::exp(-x)))*u[src+l]);
                    }else p[dst+l]=a[src+l];
                }
            }
        });
    }
    void run(int nt,char **w,float *dst,int *route,int count,const sycl::half *source=nullptr){

        auto gemm=[&](char *mat,int M,int K,float *y){
            ggml_sycl_grouped_gemm_rows layout{(char*)y,map,8,size_t(M*4),size_t(8*M*4)};
            bool ok=ggml_sycl_grouped_gemm_esimd<block_q6_K,sycl::half,16>(
                mat,stride,tiles,packed,y,M,nt*32,K,layout,true,nt,&q);
            GGML_ASSERT(ok);
        };
        pack_routes(nt,route,count,source?source:input);
        const bool check=checked.insert(w[0]).second;
        if(check){
            q.memset(gate,0,nt*H*sizeof(float));
            q.memset(up,0,nt*H*sizeof(float));
        }
        q4_pair(w[0],w[1],stride,tiles,packed,gate,up,slots,nt,&q);
        if(check){
            const int bytes=nt*H*sizeof(float);
            std::vector<float> ref(2*nt*H),got(2*nt*H);
            q.memcpy(got.data(),gate,bytes);
            q.memcpy(got.data()+nt*H,up,bytes);
            q.memset(gate,0,bytes);q.memset(up,0,bytes);
            GGML_ASSERT(ggml_sycl_build_mmid_schedule(route,32,count,8,nt/8,nt,map,tiles,offsets,&q));
            pack<false>(nt);gemm(w[0],H,D,gate);gemm(w[1],H,D,up);
            q.memcpy(ref.data(),gate,bytes);
            q.memcpy(ref.data()+nt*H,up,bytes).wait_and_throw();
            GGML_ASSERT(!std::memcmp(got.data(),ref.data(),2*bytes));
            std::fprintf(stderr,"q4_pair verified bank=%zu nt=%d\n",checked.size(),nt);
        }

        const size_t bytes=size_t(nt)*D*sizeof(float);
        if(check)q.memset(dst,0,bytes);
        if(check)pack_routes(nt,route,count,input);
        pack<true,true>(nt);
        q4_dense_down(w[2],stride,tiles,packed,dst,map,nt,&q);
        if(check){
            std::vector<float> ref(nt*D),got(nt*D);
            q.memcpy(got.data(),dst,bytes);
            q.memset(dst,0,bytes);
            GGML_ASSERT(ggml_sycl_build_mmid_schedule(route,32,count,8,nt/8,nt,map,tiles,offsets,&q));
            pack<true>(nt);gemm(w[2],D,H,dst);
            q.memcpy(ref.data(),dst,bytes).wait_and_throw();
            GGML_ASSERT(!std::memcmp(got.data(),ref.data(),bytes));
            std::fprintf(stderr,"q4_dense verified bank=%zu nt=%d\n",checked.size(),nt);
            std::fprintf(stderr,"q4_routes verified bank=%zu nt=%d\n",checked.size(),nt);
        }

    }
};
struct Mirror {char *weights[3]={};void *key=nullptr;};
}
static bool q4_ffn(ggml_backend_sycl_context &ctx,ggml_cgraph *graph,int i){
    using namespace q4private;
    auto v=graph->nodes+i;
    int n=v[0]->ne[2];
    if(n<2||n>512||ctx.device!=1||v[0]->ne[0]!=H||v[0]->ne[1]!=8||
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
    if(n>12){
        // Reuse the expert schedule across gate, up and down, and reuse
        // the converted gate input for up. Per-queue slots live through
        // the in-order down dispatch. This path is private and single-stream.
        if(n>512||x->ne[2]!=n||x->ne[3]!=1||y->ne[1]!=8||y->ne[2]!=n||y->ne[3]!=1)return false;
        auto q=ctx.stream();
        const int routes=n*8, nt=256+std::max(0,routes-256)/32, pitch=((routes+15)/16)*16+32;
        auto &pool=ctx.pool();
        ggml_sycl_pool_alloc<mmid_row_mapping> map_mem(pool,routes);
        ggml_sycl_pool_alloc<ggml_sycl_grouped_gemm_tile> tile_mem(pool,nt);
        ggml_sycl_pool_alloc<uint32_t> offsets(pool,257);
        ggml_sycl_pool_alloc<sycl::half> packed_mem(pool,D*pitch);
        ggml_sycl_pool_alloc<float> gu(pool,2*H*routes);
        auto active=offsets.get();auto map=map_mem.get(); auto tiles=tile_mem.get(); auto packed=packed_mem.get();
        float *gate=gu.get(),*up=gate+H*routes;
        if(!ggml_sycl_build_mmid_schedule((int*)id->data,id->nb[1],256,8,n,nt,map,tiles,offsets.get(),q))return false;
        auto input=(const float*)x->data;
        static const int layout_mode=std::atoi(std::getenv("Q4_LAYOUT_MODE"));
        GGML_ASSERT(layout_mode>=1 && layout_mode<=3);
        const bool sorted=(layout_mode&1)!=0;
        auto pack=[&](bool down){
            int kdim=down?H:D;
            q->parallel_for(sycl::range<2>(kdim/2,pitch),[=](sycl::id<2> ix){
                int col=ix[1],k=ix[0]*2;
                if(col>=active[256])return;
                int row=col;
                auto m=map[row];
                int src=(down?(sorted?row:8*m.i2+m.i1):m.i2)*kdim+k;
                int target=k*pitch+2*col;
#pragma unroll
                for(int j=0;j<2;j++){
                    if(down){
                        float z=gate[src+j];
                        packed[target+j]=sycl::half((z/(1.f+sycl::exp(-z)))*up[src+j]);
                    }else packed[target+j]=sycl::half(input[src+j]);
                }
            });
        };
        auto project=[&](int part,float *dst,int M,int K){
            ggml_sycl_grouped_gemm_rows layout{(char*)dst,(sorted && part!=2)?nullptr:map,-8,size_t(M*4),size_t(8*M*4)};
            bool ok=ggml_sycl_grouped_gemm_esimd<block_q6_K,sycl::half,16>(
                w[part],stride,tiles,packed,dst,M,pitch,K,layout,true,nt,q);
            GGML_ASSERT(ok);
        };
        pack(false);
        project(0,gate,H,D);
        project(1,up,H,D);
        pack(true);
        static bool verified[2][40]={};
        int bucket=n>256;
        bool check=!verified[bucket][layer];
        const size_t elements=size_t(routes)*D;
        ggml_sycl_pool_alloc<float> tmp(pool,check?elements:1);
        auto dst=check?tmp.get():(float*)y->data;
        if(layout_mode&2){
            auto ids=(const char*)id->data;
            const size_t step=id->nb[1];
            q->parallel_for(sycl::range<2>(routes,64),[=](sycl::id<2> ix){
                int r=ix[0],lane=ix[1];
                unsigned e=((const int*)(ids+size_t(r/8)*step))[r%8];
                if(e>=256){
                    for(int k=lane;k<D;k+=64)dst[size_t(r)*D+k]=0.f;
                }
            });
        }else q->memset(dst,0,elements*sizeof(float));
        project(2,dst,D,H);
        if(check){
            for(int j=0;j<4;j++)GGML_ASSERT(ggml_sycl_compute_forward(ctx,v[j]));
            std::vector<float> got(elements),ref(elements);
            q->memcpy(got.data(),dst,elements*4);
            q->memcpy(ref.data(),y->data,elements*4).wait_and_throw();
            if(std::memcmp(got.data(),ref.data(),elements*4)){
                std::fprintf(stderr,"q4_prompt_mismatch layer=%d n=%d\n",layer,n);
                GGML_ABORT("prompt FFN mismatch");
            }
            verified[bucket][layer]=true;
            std::fprintf(stderr,"q4_layout%d layer=%d n=%d\n",layout_mode,layer,n);
        }
        return true;
    }
    static Engine *main=new Engine(*ctx.stream());
    auto &q=main->q;
    if(q!=*ctx.stream())return false;
    // Each server loads a single immutable model. Copy selected experts
    // once and keep a complete local bank for unsupported graph shapes.
    static const int count=std::atoi(std::getenv("Q4_PEER"));
    static const int percent=std::atoi(std::getenv("Q4_SHARE"));
    GGML_ASSERT(count>0 && count<=80 && percent>=1 && percent<=100);
    struct Bank {
        Mirror mirror;
        unsigned char *rank=nullptr;
    };
    static Bank banks[40];
    auto &bank=banks[layer];
    auto &copy=bank.mirror;
    static Engine *peer=nullptr;
    if(!peer){
        for(auto d:q.get_context().get_devices())if(d!=q.get_device()&&d.is_gpu()){
            GGML_ASSERT(d.ext_oneapi_can_access_peer(q.get_device()));
            d.ext_oneapi_enable_peer_access(q.get_device());
            peer=new Engine(sycl::queue(q.get_context(),d,sycl::property::queue::in_order{}));break;
        }
        GGML_ASSERT(peer);
    }
    if(!copy.key){
        unsigned char list[256],rank[256]={};
        bool used[256]={};
        auto f=std::fopen(std::getenv("Q4_ORDER"),"rb");
        GGML_ASSERT(f && !std::fseek(f,layer*256,SEEK_SET));
        GGML_ASSERT(std::fread(list,1,256,f)==256);
        std::fclose(f);
        for(int i=0;i<256;i++){
            GGML_ASSERT(!used[list[i]]);
            used[list[i]]=true;
            rank[list[i]]=i;
        }
        bank.rank=main->alloc<unsigned char>(256);
        q.memcpy(bank.rank,rank,256).wait_and_throw();
        for(int j=0;j<3;j++){
            copy.weights[j]=peer->alloc<char>(stride*count);
            for(int k=0;k<count;k++)
                peer->q.memcpy(copy.weights[j]+stride*k,w[j]+stride*list[k],stride);
        }
        peer->q.wait_and_throw();
        copy.key=w[0];
        std::fprintf(stderr,"q4_ffn layer=%d peer=%d ranked=%d\n",layer,count,percent);
    }
    if(copy.key!=w[0])return false;
    const int nt=n*8;
    auto a=(float*)x->data;auto b=main->input;auto raw=(char*)id->data;
    auto nb=id->nb[1];auto ids=main->ids;auto dst=(float*)y->data;
    auto rank=bank.rank;
    auto remote=(int*)(b+n*D);
    auto received=(int*)(peer->input+n*D);
    const int limit=count,quota=percent;
    // Map both schedules together. Count each expert only once even when
    // several tokens use it. Keep all its rows on the same device.
    auto ready=q.submit([&](sycl::handler &cgh){
        sycl::local_accessor<unsigned,1> bits(8,cgh);
        cgh.parallel_for(sycl::nd_range<1>(128+n*D,128),[=](sycl::nd_item<1> it){
            // Group zero builds the route maps. All other groups take
            // a uniform return before any local barrier.
            const int offset=int(it.get_global_linear_id())-128;
            if(offset>=0){ b[offset]=sycl::half(a[offset]); return; }
            int j=it.get_local_linear_id();
            if(j<8)bits[j]=0;
            int e=j<nt?((int*)(raw+(j/8)*nb))[j%8]:-1;
            int r=(unsigned)e<256?rank[e]:256;
            it.barrier(sycl::access::fence_space::local_space);
            if(r<256){
                sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::work_group,
                    sycl::access::address_space::local_space>(bits[r>>5]).fetch_or(1u<<(r&31));
            }
            it.barrier(sycl::access::fence_space::local_space);
            if(j>=nt)return;
            int total=0,before=0;
#pragma unroll
            for(int s=0;s<8;s++){
                unsigned word=bits[s];
                int cnt=sycl::popcount(word);
                total+=cnt;
                if(s<(r>>5))before+=cnt;
                else if(s==(r>>5))before+=sycl::popcount(word&((1u<<(r&31))-1));
            }
            bool off=r<limit && before<(total*quota+50)/100;
            ids[j]=off?-1:e;
            remote[j]=off?r:-1;
        });
    });


    // First-use down checks temporarily clear the entire result. Do both
    // checks on independent scratch before writing disjoint rows to dst.
    static bool checked[40]={};
    if(!checked[layer]){
        peer->q.memcpy(peer->input,b,n*D*2+nt*4,ready);
        peer->run(nt,copy.weights,peer->output,received,count);
        main->run(nt,w,main->output,ids,256);
    }
    // The first pass used independent local buffers for each
    // reference. The distributed verification below exercises pull.
    peer->q.ext_oneapi_submit_barrier({ready});
    peer->run(nt,copy.weights,dst,remote,count,b);
    auto back=peer->q.ext_oneapi_get_last_event().value();
    main->run(nt,w,dst,ids,256);
    q.parallel_for(sycl::range<1>(nt*D),back,[=](sycl::id<1> index){
        int j=index[0];
        if(ids[j/D]<0 && remote[j/D]<0)dst[j]=0.f;
    });

    if(!checked[layer]){
        // Validate the distributed scatter against all-primary execution
        // on the same layer, input and routes before scoring a request.
        std::vector<float> test(nt*D),ref(nt*D);
        q.memcpy(test.data(),dst,nt*D*4);
        q.parallel_for(sycl::range<1>(nt),[=](sycl::id<1> index){
            int j=index[0];
            ids[j]=((int*)(raw+(j/8)*nb))[j%8];
        });
        auto reference=main->output;
        main->run(nt,w,reference,ids,256);
        q.parallel_for(sycl::range<1>(nt*D),[=](sycl::id<1> index){
            int j=index[0];if(ids[j/D]<0)reference[j]=0.f;
        });
        q.memcpy(ref.data(),reference,nt*D*4).wait_and_throw();
        GGML_ASSERT(!std::memcmp(test.data(),ref.data(),nt*D*4));
        std::fprintf(stderr,"q4_fused_input layer=%d pull=%d\n",layer,1);
        checked[layer]=true;
        std::fprintf(stderr,"q4_remote_checked layer=%d width=%d\n",layer,n);
    }
    return true;
}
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

#define Q4_ROLL_CONV 1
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

static bool q4_long_enabled(int bit){
    static const auto mode=std::getenv("Q4_LONG_FUSION");
    return mode && (std::atoi(mode)&bit);
}
#define Q4_LONG_FUSION
// Fuse Qwen4's weighted top-eight expert reduction for short target batches.
static bool q4_weighted(ggml_backend_sycl_context &ctx,ggml_cgraph *g,int i){
    if(ctx.device!=1 || i+15>=g->n_nodes)return false;
    auto nodes=g->nodes+i;
    auto m=nodes[0],y=nodes[15],x=m->src[0],w=m->src[1];
    if(!x||!w||x->op!=GGML_OP_MUL_MAT_ID||m->ne[0]!=2048||m->ne[1]!=8||
       m->ne[2]<2||
#ifdef Q4_LONG_FUSION
       m->ne[2]>512||(m->ne[2]>12&&!q4_long_enabled(1))||
#else
       m->ne[2]>12||
#endif
       m->ne[3]!=1||!ggml_are_same_shape(m,x)||
       w->ne[0]!=1||w->ne[1]!=8||w->ne[2]!=m->ne[2]||w->ne[3]!=1||
       !ggml_node_has_n_uses(g,i,8))return false;
    const int n=m->ne[2];
    for(auto t:{x,w,y,m})if(!t->data||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t))return false;
    for(int j=0;j<8;j++){
        auto v=nodes[j+1];
        if(v->op!=GGML_OP_VIEW||v->src[0]!=m||v->type!=GGML_TYPE_F32||
           v->ne[0]!=2048||v->ne[1]!=n||v->ne[2]!=1||v->ne[3]!=1||
           v->nb[0]!=4||v->nb[1]!=8*2048*4||v->view_offs!=size_t(j)*2048*4||
           ggml_node_get_use_count(g,i+j+1)!=1||(v->flags&GGML_TENSOR_FLAG_OUTPUT))return false;
    }
    for(int j=0;j<7;j++){
        auto a=nodes[j+9];
        if(a->op!=GGML_OP_ADD||a->src[0]!=(j?nodes[j+8]:nodes[1])||a->src[1]!=nodes[j+2]||
           !ggml_are_same_shape(a,nodes[1])||a->type!=GGML_TYPE_F32||
           !(a->flags&GGML_TENSOR_FLAG_COMPUTE)||(j<6&&!ggml_node_has_n_uses(g,i+j+9,1)))return false;
    }
    bool alias=false;
    for(auto t:{x,w}){
        auto a=uintptr_t(t->data),b=uintptr_t(y->data);
        if(a<b+ggml_nbytes(y)&&b<a+ggml_nbytes(t))alias=true;
    }
    auto q=ctx.stream();
#ifdef Q4_LONG_FUSION
    static std::set<std::string> buckets[3];
    auto &checked=buckets[n<=12?0:n<=256?1:2];
#else
    static std::set<std::string> checked;
#endif
    const bool check=checked.size()<40 && checked.emplace(y->name).second;
    auto xv=(const float*)x->data,wv=(const float*)w->data;
    int count=n*2048;
    // The graph allocator can reuse an input after the intervening
    // operations. Keep scratch separate from all graph tensor lifetimes.
    static float *scratch=nullptr;
    if((check||alias)&&!scratch)scratch=sycl::malloc_device<float>(512*2048,*q);
    auto out=(check||alias)?scratch:(float*)y->data;
    GGML_ASSERT(out);
    q->parallel_for(sycl::range<1>(count),[=](sycl::id<1> idx){
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
        int j=idx[0],base=(j/2048)*8,offset=base*2048+j%2048;
        float sum=xv[offset]*wv[base];
#pragma unroll
        for(int k=1;k<8;k++)sum+=xv[offset+k*2048]*wv[base+k];
        out[j]=sum;
    });
    if(check){
        GGML_ASSERT(ggml_sycl_compute_forward(ctx,m));
        for(int k=9;k<=15;k++)GGML_ASSERT(ggml_sycl_compute_forward(ctx,nodes[k]));
        std::vector<float> got(count),ref(count);
        q->memcpy(got.data(),out,count*4);
        q->memcpy(ref.data(),y->data,count*4).wait_and_throw();

        GGML_ASSERT(!std::memcmp(got.data(),ref.data(),count*4));
        std::fprintf(stderr,"q4_%sweighted verified %s n=%d alias=%d\n",n>12?"long_":"",y->name,n,int(alias));
    }else if(alias)q->memcpy(y->data,out,count*4);
    return true;
}
// Qwen4 four-stream identity-combination residual. Short target batches only.
static bool q4_post(ggml_backend_sycl_context &ctx,ggml_cgraph *g,int i){
    if(ctx.device!=1 || i+2>=g->n_nodes)return false;
    auto u=g->nodes[i],s=g->nodes[i+1],y=g->nodes[i+2];
    if(s->op!=GGML_OP_SCALE || y->op!=GGML_OP_DSV4_HC_POST || s->src[0]!=u ||
       y->src[2]!=s || y->src[3] || ggml_get_unary_op(u)!=GGML_UNARY_OP_SIGMOID ||
       !(y->flags&GGML_TENSOR_FLAG_COMPUTE)||!ggml_node_has_n_uses(g,i+1,1)||
       !ggml_can_fuse(g,i,{GGML_OP_UNARY,GGML_OP_SCALE}))return false;
    auto x=y->src[0],r=y->src[1],z=u->src[0];
    const auto n=x->ne[1];
    if(n<2||
#ifdef Q4_LONG_FUSION
       n>512||(n>12&&!q4_long_enabled(2))||
#else
       n>12||
#endif
       x->ne[0]!=2048||ggml_nelements(x)!=n*2048||
       y->ne[0]!=2048||y->ne[1]!=4||y->ne[2]!=n||y->ne[3]!=1||
       !ggml_are_same_shape(y,r)||z->ne[0]!=4||z->ne[1]!=n||ggml_nelements(z)!=4*n||
       z->nb[0]!=4||z->nb[1]%4||!ggml_is_contiguous(x)||!ggml_is_contiguous(r)||
       !ggml_is_contiguous(y))return false;
    float params[2];std::memcpy(params,s->op_params,sizeof(params));
    if(params[0]!=2.f||params[1]!=0.f)return false;
    for(auto t:{u,s,x,r,z,y})if(t->type!=GGML_TYPE_F32||!t->data)return false;
    auto overlap=[&](ggml_tensor *v){
        auto a=uintptr_t(v->data),b=uintptr_t(y->data);
        return a<b+ggml_nbytes(y)&&b<a+ggml_nbytes(v);
    };
    if(overlap(z)||overlap(x)||(overlap(r)&&r->data!=y->data))return false;
    auto q=ctx.stream();
    auto xv=(const float*)x->data,rv=(const float*)r->data,zv=(const float*)z->data;
    const int pitch=z->nb[1]/4, count=n*8192;
#ifdef Q4_LONG_FUSION
    static std::set<std::string> buckets[3];
    auto &seen=buckets[n<=12?0:n<=256?1:2];
#else
    static std::set<std::string> seen;
#endif
    const bool check=seen.size()<80 && seen.emplace(y->name).second;
    auto out=check?sycl::malloc_device<float>(count,*q):(float*)y->data;
    GGML_ASSERT(out);
    q->parallel_for(sycl::range<1>(count),[=](sycl::id<1> idx){
        int j=idx[0],tok=j/8192,stream=j/2048%4;
        float gate=1.f/(1.f+sycl::exp(-zv[tok*pitch+stream]));
        float v=xv[tok*2048+j%2048]*(gate*2.f);
        out[j]=v+rv[j];
    });
    if(check){
        for(auto t:{u,s,y})GGML_ASSERT(ggml_sycl_compute_forward(ctx,t));
        std::vector<float> got(count),ref(count);
        q->memcpy(got.data(),out,count*4);
        q->memcpy(ref.data(),y->data,count*4).wait_and_throw();
        sycl::free(out,*q);
        GGML_ASSERT(!std::memcmp(got.data(),ref.data(),count*4));
        std::fprintf(stderr,"q4_%shcpost verified %s n=%ld\n",n>12?"long_":"",y->name,long(n));
    }
    return true;
}

#define Q4_SHARED_ROUND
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
