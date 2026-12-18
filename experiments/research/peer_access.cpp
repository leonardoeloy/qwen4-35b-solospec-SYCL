#include <sycl/sycl.hpp>
#include <cstdio>
int main(){
    auto dev=sycl::device(sycl::gpu_selector_v).get_platform().get_devices(sycl::info::device_type::gpu);
    if(dev.size()!=2)return 1;
    for(int i=0;i<2;i++)
        printf("%d -> %d: %d\n",i,1-i,int(dev[i].ext_oneapi_can_access_peer(dev[1-i])));
}
