// Sequential per-device streaming read test, separate from inference.
#include <sycl/sycl.hpp>
#include <iostream>
#include <algorithm>
#include <array>
#include <cstdint>
static inline uint32_t mix(uint32_t z){
    z^=z>>16; z*=0x7feb352d; z^=z>>15; z*=0x846ca68b; return z^(z>>16);
}
int main(){
    auto devices=sycl::device(sycl::gpu_selector_v).get_platform().get_devices(sycl::info::device_type::gpu);
    if(devices.size()!=2)return 2;
    for(int card=0;card<2;card++){
        sycl::queue q(devices[card],{sycl::property::queue::in_order{},sycl::property::queue::enable_profiling{}});
        constexpr unsigned lanes=262144,steps=128,total=lanes*steps;
        using Vec=sycl::uint4;
        auto *src=sycl::malloc_device<Vec>(total,q);
        auto *out=sycl::malloc_device<Vec>(lanes,q);
        if(!src||!out)return 3;
        q.parallel_for(sycl::range<1>(total),[=](sycl::id<1> id){
            unsigned i=id[0]*4;
            src[id[0]]=Vec(mix(i),mix(i+1),mix(i+2),mix(i+3));
        }).wait_and_throw();
        for(int run=-3;run<15;run++){
            auto event=q.parallel_for(sycl::range<1>(lanes),[=](sycl::id<1> id){
                Vec acc(0);
#pragma unroll 8
                for(unsigned j=0;j<steps;++j)acc^=src[id[0]+j*lanes];
                out[id[0]]=acc;
            });
            event.wait_and_throw();
            auto ns=event.get_profiling_info<sycl::info::event_profiling::command_end>()-
                    event.get_profiling_info<sycl::info::event_profiling::command_start>();
            if(!ns)return 4;
            if(run>=0)std::cout<<card<<" "<<run<<" "<<total*sizeof(Vec)<<" "<<ns<<"\n";
        }
        for(unsigned i:{0u,1u,571u,lanes-1}){
            Vec result;
            q.memcpy(&result,out+i,sizeof(Vec)).wait_and_throw();
            for(unsigned k=0;k<4;k++){
                uint32_t acc=0;
                for(unsigned j=0;j<steps;j++)acc^=mix((i+lanes*j)*4+k);
                if(acc!=result[k])return 5;
            }
        }
        sycl::free(src,q);sycl::free(out,q);
    }
}
