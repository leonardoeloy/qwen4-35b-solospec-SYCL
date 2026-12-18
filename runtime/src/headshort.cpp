#include "mmvq.hpp"
#include "common.hpp"
#include "element_wise.hpp"
#include "quants.hpp"
#include "vecdotq.hpp"
#define ggml_sycl_esimd q4_head_esimd
#include "esimd.hpp"
#undef ggml_sycl_esimd
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

#include <map>
#include <cstring>
namespace q4_head_esimd {
struct PrimaryRows : xmx_traits_q8_0<false> {
    static ESIMD_INLINE ctx make(const void *vx,int nrows,int bpr,int row0){
        // The primary retains both halves, including the complete quant
        // plane that precedes scales. The peer owns a compact half.
        return xmx_traits_q8_0<false>::make(vx,248320,bpr,row0);
    }
};
}
void ggml_sycl_op_mul_mat_vec_q(ggml_backend_sycl_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
 ggml_tensor *y,const char *a,const float *b,const char *q,float *out,int64_t lo,int64_t hi,
 int64_t n,int64_t padded,const dpct::queue_ptr &stream){
    static auto orig=reinterpret_cast<decltype(&ggml_sycl_op_mul_mat_vec_q)>(
        dlsym(RTLD_NEXT,"_Z26ggml_sycl_op_mul_mat_vec_qR25ggml_backend_sycl_contextPK11ggml_tensorS3_PS1_PKcPKfS6_PfllllRKPN4sycl3_V15queueE"));
    GGML_ASSERT(orig);
    auto extra=static_cast<const ggml_tensor_extra_gpu*>(w->extra);
    // Private single-model, single-stream only. Keep the first half of the
    // packed rows on the primary and mirror the other half on the peer.
    if(ctx.device==0 && w->type==GGML_TYPE_Q8_0 && w->ne[0]==2048 &&
       ((n>=2&&n<=4)||n==8||(n>8&&n<=16)) && lo==0 && hi==w->ne[1] && hi==y->ne[0] &&
       hi==248320 && w->ne[2]==1 && w->ne[3]==1 &&
       q && extra && extra->optimized_feature.reorder && padded==2048 &&
       uintptr_t(a)%64==0 && uintptr_t(q)%64==0 && ggml_sycl_xmx_enabled(ctx.device)){
        static sycl::queue *peer=nullptr;
        static char *packed=nullptr;
        static float *reference=nullptr;
        static std::map<const char*,char*> weights;
        constexpr int pitch=2048/32*sizeof(block_q8_1);
        static_assert(pitch%64==0);
        static const int remote=std::atoi(std::getenv("Q4_HEAD_ROWS"));
        GGML_ASSERT(remote>0 && remote<=124160 && remote%32==0);
        const int local=hi-remote;
        if(!peer){
            for(auto d:stream->get_context().get_devices())if(d.is_gpu()&&d!=stream->get_device()){
                GGML_ASSERT(d.ext_oneapi_can_access_peer(stream->get_device()));
                d.ext_oneapi_enable_peer_access(stream->get_device());
                peer=new sycl::queue(stream->get_context(),d,sycl::property::queue::in_order{});break;
            }
            GGML_ASSERT(peer);
            packed=sycl::aligned_alloc_device<char>(64,pitch*16,*peer);

            reference=sycl::aligned_alloc_device<float>(64,248320*16,*stream);
            GGML_ASSERT(packed&&reference);
        }
        auto &bank=weights[a];
        bool first=!bank;
        if(first){
            GGML_ASSERT(weights.size()==1);
            const size_t quants=size_t(remote)*2048, scales=quants/16;
            bank=sycl::aligned_alloc_device<char>(64,quants+scales,*peer);
            GGML_ASSERT(bank);
            stream->wait_and_throw();
            peer->memcpy(bank,a+local*2048,quants);
            peer->memcpy(bank+quants,a+hi*2048+local*128,scales).wait_and_throw();
        }
        using namespace q4_head_esimd;
        auto ready=stream->ext_oneapi_get_last_event().value();
        peer->memcpy(packed,q,pitch*n,ready);
        auto launch=[&](auto tag,const char *weight,const char *input,float *dst,int half,int ld,sycl::queue *queue){
            using T=decltype(tag);
            if(n==2)xmx_mul_mat_launch<T,2,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
            else if(n==3)xmx_mul_mat_launch<T,3,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
            else if(n==4)xmx_mul_mat_launch_ks<T,4,32,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
            else if(n==8)xmx_mul_mat_launch_ks<T,8,32,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
            else xmx_mul_mat_launch_ks<T,16,16,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
        };
        launch(xmx_traits_q8_0<false>{},bank,packed,out+local,remote,hi,peer);
        auto back=peer->ext_oneapi_get_last_event().value();
        launch(PrimaryRows{},a,q,out,local,hi,stream);
        stream->ext_oneapi_submit_barrier({back});
        static bool tested[17]={};
        if(!tested[n]){
            tested[n]=true;
            // Verify every layer against the unmodified dispatch on first use.
            orig(ctx,w,x,y,a,b,q,reference,lo,hi,n,padded,stream);
            std::vector<float> ref(n*hi),test(n*hi);
            stream->memcpy(ref.data(),reference,n*hi*4);
            stream->memcpy(test.data(),out,n*hi*4).wait_and_throw();
            GGML_ASSERT(!std::memcmp(ref.data(),test.data(),n*hi*4));
            std::fprintf(stderr,"q4_headsplit verified %s rows=%ld width=%ld\n",w->name,hi,n);
        }
        return;
    }
    orig(ctx,w,x,y,a,b,q,out,lo,hi,n,padded,stream);
}
