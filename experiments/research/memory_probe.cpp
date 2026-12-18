#include <sycl/sycl.hpp>
#include <iostream>
int main(){
    auto platform=sycl::device(sycl::gpu_selector_v).get_platform();
    for(auto dev:platform.get_devices(sycl::info::device_type::gpu)){
        std::cout<<dev.get_info<sycl::info::device::global_mem_size>()<<" "<<dev.get_info<sycl::ext::intel::info::device::free_memory>()<<std::endl;
    }
}
