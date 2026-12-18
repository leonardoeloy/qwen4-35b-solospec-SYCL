#include <sycl/sycl.hpp>
#include <iostream>
int main(){
    auto platform=sycl::device(sycl::gpu_selector_v).get_platform();
    for(auto dev:platform.get_devices(sycl::info::device_type::gpu)){
        namespace d=sycl::ext::intel::info::device;
        std::cout<<dev.get_info<sycl::info::device::name>();
        if(dev.has(sycl::aspect::ext_intel_max_mem_bandwidth))
            std::cout<<" bandwidth="<<dev.get_info<d::max_mem_bandwidth>();
        if(dev.has(sycl::aspect::ext_intel_memory_clock_rate))
            std::cout<<" clock="<<dev.get_info<d::memory_clock_rate>();
        if(dev.has(sycl::aspect::ext_intel_memory_bus_width))
            std::cout<<" bus="<<dev.get_info<d::memory_bus_width>();
        std::cout<<std::endl;
    }
}
