#include "dual_work.hpp"
int main(){
    const auto platform=sycl::device(sycl::gpu_selector_v).get_platform();
    auto devices=platform.get_devices(sycl::info::device_type::gpu);
    if(devices.size()!=2)throw std::runtime_error("need two GPUs");
    for(auto d:devices)std::cerr<<d.get_info<sycl::info::device::name>()<<" "<<d.get_info<sycl::info::device::global_mem_size>()<<"\n";
    sycl::context ctx(devices);
    sycl::queue local(ctx,devices[1],sycl::property::queue::in_order{});
    sycl::queue peer(ctx,devices[0],sycl::property::queue::in_order{});
    std::mt19937 rng(719);
    std::vector<char> weights(3*stride*E);
    for(auto &x:weights)x=char(rng());
    for(int i=0;i<E*3;i++)for(int b=0;b<D*H/256;b++){
        uint16_t scale=0x0400+(rng()%1024);
        memcpy(&weights[(i+1)*stride-2*(D*H/256)+2*b],&scale,2);
    }
    std::vector<sycl::half> x(TMAX*D);
    for(auto &v:x)v=sycl::half((int(rng()%2048)-1024)/1024.f);
    Work a(local,weights),b(peer,weights);
    local.memcpy(a.input,x.data(),x.size()*2).wait_and_throw();
    for(int n:{4,8,12,32,128}){
        std::vector<float> ref(8*n*D),out(ref.size());
        std::vector<double> times[2];
        for(int dual : {0,1,1,0}){
            a.schedule(n,0,dual?4:8); b.schedule(n,4,4);
            auto step=[&](){
                if(dual){
                    peer.memcpy(b.input,a.input,n*D*2);
                    b.run();
                    peer.memcpy(a.output+4*n*D,b.output,4*n*D*4);
                }
                a.run();
                if(dual)peer.wait_and_throw();
                local.wait_and_throw();
            };
            local.memset(a.output,0,out.size()*4).wait_and_throw();
            for(int j=0;j<100;j++)step();
            for(int rep=0;rep<9;rep++){
                auto start=std::chrono::steady_clock::now();
                for(int j=0;j<30;j++)step();
                times[dual].push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/30);
            }
            local.memcpy(out.data(),a.output,out.size()*4).wait_and_throw();
            if(!dual && times[0].size()==9)ref=out;
            size_t mismatch=0;
            for(size_t i=0;i<out.size();i++)
                mismatch+=!std::isfinite(out[i])||memcmp(&out[i],&ref[i],4)!=0;
            if(mismatch || std::count(out.begin(),out.end(),0.f)>int(out.size()/100)){
                std::cerr<<"invalid output "<<n<<" "<<dual<<" "<<mismatch<<std::endl;
                return 3;
            }
        }
        for(auto &v:times)std::sort(v.begin(),v.end());
        std::cout<<n<<" "<<ref.size();
        for(auto &v:times)std::cout<<" "<<(v[8]+v[9])/2<<" "<<v[1]<<" "<<v[16];
        std::cout<<std::endl;
    }
}
