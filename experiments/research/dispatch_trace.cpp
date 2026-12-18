// Diagnostic only. Count actual device submissions per llama_process call.
// No model inputs, buffers or kernel arguments are recorded.
#include "llama.h"
#include "llama-batch.h"
#include <level_zero/layers/zel_tracing_api.h>
#include <level_zero/layers/zel_tracing_register_cb.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <unordered_map>
static std::atomic<unsigned long long> counts[7];
static std::mutex guard;
static std::unordered_map<ze_command_list_handle_t,int> known;
static int classify(ze_command_list_handle_t list){
    std::lock_guard<std::mutex> lock(guard);
    auto it=known.find(list);
    if(it!=known.end())return it->second;
    ze_bool_t immediate=0;
    uint32_t ordinal=0;
    if(zeCommandListIsImmediate(list,&immediate)!=ZE_RESULT_SUCCESS ||
       zeCommandListGetOrdinal(list,&ordinal)!=ZE_RESULT_SUCCESS)std::abort();
    return known[list]=(immediate?1:0)+(ordinal?2:0);
}
static void init(){
    zel_tracer_desc_t desc{ZEL_STRUCTURE_TYPE_TRACER_DESC,nullptr,counts};
    zel_tracer_handle_t tracer;
    zel_core_callbacks_t cb{};
    cb.CommandList.pfnAppendMemoryCopyCb=[](ze_command_list_append_memory_copy_params_t *p,ze_result_t,void*,void**){
        ++counts[2+classify(*p->phCommandList)];
    };
    cb.CommandList.pfnAppendLaunchKernelCb=[](ze_command_list_append_launch_kernel_params_t *p,ze_result_t,void*,void**){
        ++counts[classify(*p->phCommandList)&1];
    };
    cb.CommandList.pfnDestroyCb=[](ze_command_list_destroy_params_t *p,ze_result_t,void*,void**){
        std::lock_guard<std::mutex> lock(guard); known.erase(*p->phCommandList);
    };
    cb.CommandQueue.pfnExecuteCommandListsCb=[](ze_command_queue_execute_command_lists_params_t *p,ze_result_t,void*,void**){
        counts[6]+=*p->pnumCommandLists;
    };
    if(zelTracerCreate(&desc,&tracer)||zelTracerSetPrologues(tracer,&cb)||
       zelTracerCommandListAppendLaunchKernelWithArgumentsRegisterCallback(tracer,ZEL_REGISTER_PROLOGUE,
           [](ze_command_list_append_launch_kernel_with_arguments_params_t *p,ze_result_t,void*,void**){
               ++counts[classify(*p->phCommandList)&1];
           })||
       zelTracerCommandListAppendLaunchKernelWithParametersRegisterCallback(tracer,ZEL_REGISTER_PROLOGUE,
           [](ze_command_list_append_launch_kernel_with_parameters_params_t *p,ze_result_t,void*,void**){
               ++counts[classify(*p->phCommandList)&1];
           })||zelTracerSetEnabled(tracer,true))std::abort();
}
extern "C" int32_t llama_process(llama_context *ctx,llama_process_type type,llama_batch_ext *b){
    static auto fn=(decltype(&llama_process))dlsym(RTLD_NEXT,"llama_process");
    static auto *file=std::fopen(std::getenv("Q4_DISPATCH"),"a");
    static const llama_context *first=ctx;
    static const bool initialized=(init(),true);
    const int n=b->tokens.size();
    int rc=fn(ctx,type,b);
    std::fprintf(file,"%d %d",ctx!=first,n);
    for(auto &c:counts)std::fprintf(file," %llu",c.exchange(0));
    std::fprintf(file,"\n");std::fflush(file);
    return rc;
}
