#include "llama.h"
#include "llama-batch.h"
#include <pti/pti_view.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <map>
#include <string>
#include <chrono>
#include <vector>
#include <unistd.h>
struct Span {std::string device; unsigned long long begin,end; std::string name;};
static std::vector<Span> spans;
static const char *timeline=getenv("Q4_TIMELINE");
static std::mutex lock_;
static std::map<std::string,std::pair<unsigned long long,unsigned long long>> records;
static void allocbuf(unsigned char **b,size_t *n){ *n=1024*1024; *b=(unsigned char*)malloc(*n); }
static void done(unsigned char *b,size_t,size_t n) {
    std::lock_guard<std::mutex> guard(lock_);
    pti_view_record_base *r=nullptr;
    while(n && ptiViewGetNextRecord(b,n,&r)==PTI_SUCCESS && r) {
        auto add=[](auto *e) {
            if (e->_end_timestamp<e->_start_timestamp) return;
            std::string name=e->_name?e->_name:"unknown";
            auto &s=records[std::string(e->_pci_address)+"\t"+name];
            if(timeline)spans.push_back({e->_pci_address,e->_start_timestamp,e->_end_timestamp,name.substr(0,160)});
            ++s.first; s.second+=e->_end_timestamp-e->_start_timestamp;
        };
        if(r->_view_kind==PTI_VIEW_DEVICE_GPU_KERNEL) add((pti_view_record_kernel*)r);
        if(r->_view_kind==PTI_VIEW_DEVICE_GPU_MEM_COPY) add((pti_view_record_memory_copy*)r);
    }
    free(b);
}
static void setup() {
    int a=ptiViewSetCallbacks(allocbuf,done);
    int b=ptiViewEnable(PTI_VIEW_DEVICE_GPU_KERNEL);
    int c=ptiViewEnable(PTI_VIEW_DEVICE_GPU_MEM_COPY);
    fprintf(stderr,"PTI setup %d %d %d\n",a,b,c);
}
static bool ready=getenv("Q4_TRACE") && (setup(),true);
extern "C" int32_t llama_process(llama_context *ctx,llama_process_type type,llama_batch_ext *b){
    static auto fn=(decltype(&llama_process))dlsym(RTLD_NEXT,"llama_process");
    static int calls=0;
    static std::map<llama_context*,int> ids;
    if(timeline && !calls) {
        if(access(timeline,F_OK)!=0)return fn(ctx,type,b);
        ptiFlushAllViews();
        std::lock_guard<std::mutex> guard(lock_);
        records.clear();
        spans.clear();
    }
    int id=++calls;
    if(id>120)return fn(ctx,type,b);
    if(!ids.count(ctx)) ids[ctx]=ids.size();
    auto start=std::chrono::steady_clock::now();
    int rc=fn(ctx,type,b);
    llama_synchronize(ctx);
    auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
    ptiFlushAllViews();
    std::lock_guard<std::mutex> guard(lock_);
    auto f=fopen(getenv("Q4_TRACE"),"a");
    if(f) {
        for(const auto &p:records) fprintf(f,"%d\t%d\t%d\t%lld\t%llu\t%llu\t%s\n",id,ids[ctx],(int)b->tokens.size(),(long long)elapsed,p.second.first,p.second.second,p.first.c_str());
        fclose(f);
    }
    if(timeline){
        auto out=fopen(timeline,"a");
        if(out){
            for(const auto &s:spans)
                fprintf(out,"%d\t%d\t%d\t%s\t%llu\t%llu\t%s\n",id,ids[ctx],(int)b->tokens.size(),s.device.c_str(),s.begin,s.end,s.name.c_str());
            fclose(out);
        }
        spans.clear();
    }
    records.clear();
    return rc;
}
