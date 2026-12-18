#include <level_zero/zes_api.h>
#include <cstdio>
int main(){
    if(zesInit(0)!=ZE_RESULT_SUCCESS)return 1;
    uint32_t n=8;
    zes_driver_handle_t drivers[8];
    if(zesDriverGet(&n,drivers))return 2;
    unsigned ok=0;
    for(unsigned i=0;i<n;i++){
        uint32_t count=8;
        zes_device_handle_t devs[8];
        if(zesDeviceGet(drivers[i],&count,devs))return 3;
        for(unsigned j=0;j<count;j++){
            uint32_t m=16;
            zes_mem_handle_t mem[16];
            if(zesDeviceEnumMemoryModules(devs[j],&m,mem))return 4;
            for(unsigned k=0;k<m;k++){
                zes_mem_bandwidth_t v{};
                auto rc=zesMemoryGetBandwidth(mem[k],&v);
                printf("%u %u %u %x %lu %lu %lu %lu\n",i,j,k,unsigned(rc),v.timestamp,v.readCounter,v.writeCounter,v.maxBandwidth);
                if(!rc&&v.maxBandwidth)ok++;
            }
        }
    }
    return ok==2?0:5;
}
