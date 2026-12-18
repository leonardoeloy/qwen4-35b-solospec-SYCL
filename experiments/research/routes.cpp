#include "fused-gemm-esimd.hpp"
#include <dlfcn.h>
#include <cstdio>
#include <vector>
#include <mutex>
bool ggml_sycl_build_mmid_schedule(const int32_t *ids,size_t stride,int64_t experts,int64_t k,
 int64_t n,int64_t limit,mmid_row_mapping* map,ggml_sycl_grouped_gemm_tile*tiles,
 uint32_t*off,dpct::queue_ptr stream){
    static auto real=(decltype(&ggml_sycl_build_mmid_schedule))dlsym(RTLD_NEXT,"_Z29ggml_sycl_build_mmid_schedulePKimllllP16mmid_row_mappingP27ggml_sycl_grouped_gemm_tilePjPN4sycl3_V15queueE");
    if(!real)std::abort();
    auto file=getenv("Q4_ROUTES");
    if(file && experts==256 && k==8 && n>1 && n<=1024 && stride>=32 && stride<=8192){
        static std::mutex mutex;
        std::lock_guard<std::mutex> guard(mutex);
        static int samples=0;
        if(samples++<18000){
            std::vector<int32_t> rows(((n-1)*stride+32)/4);
            stream->memcpy(rows.data(),ids,rows.size()*4).wait_and_throw();
            if(auto f=fopen(file,"a")){
                fprintf(f,"%ld",n);
                for(int i=0;i<n;i++)for(int j=0;j<8;j++)
                    fprintf(f," %d",rows[i*(stride/4)+j]);
                fprintf(f,"\n");
                fclose(f);
            }
        }
    }
    return real(ids,stride,experts,k,n,limit,map,tiles,off,stream);
}
