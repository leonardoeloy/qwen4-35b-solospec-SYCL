#include "dual_work.hpp"
#include <fstream>
#include <sstream>
#include <map>
#include <set>
#include <array>
using Route=std::vector<int>;
void setup(Work &w,const Route &ids,int side){
    w.tokens=ids.size()/8;
    std::map<int,std::vector<mmid_row_mapping>> by;
    for(int i=0;i<int(ids.size());i++)by[ids[i]].push_back({i/8,i%8});
    if(by.size()>E)throw std::runtime_error("too many experts");
    int idx=0;
    std::vector<ggml_sycl_grouped_gemm_tile> tiles;
    std::vector<mmid_row_mapping> routes;
    for(const auto &[e,rr]:by){
        int slot=idx++;
        if(side>=0 && (e>=w.boundary)!=side)continue;
        int first=routes.size();
        routes.insert(routes.end(),rr.begin(),rr.end());
        tiles.push_back({slot,first,(int)routes.size()});
    }
    w.experts=tiles.size();
    if(!w.experts)return;
    w.q.memcpy(w.map,routes.data(),routes.size()*sizeof(routes[0]));
    w.q.memcpy(w.tiles,tiles.data(),tiles.size()*sizeof(tiles[0])).wait_and_throw();
}
int main(int argc,char**argv){
    if(argc!=2)return 2;
    std::ifstream file(argv[1]);
    const int boundary=std::getenv("Q4_BOUNDARY")?std::atoi(std::getenv("Q4_BOUNDARY")):128;
    if(boundary!=128 && boundary!=176)return 9;
    std::map<int,std::vector<Route>> samples;
    std::string line;
    int index=0;
    while(std::getline(file,line)){
        if(index++%3)continue;
        std::istringstream is(line);
        int n;is>>n;
        if(n!=4 && n!=7 && n!=12)continue;
        Route ids(n*8);
        for(auto &id:ids)if(!(is>>id)||id<0||id>=256)return 3;
        samples[n].push_back(ids);
    }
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
    std::vector<char> bank;
    if(const char *path=std::getenv("Q4_BANK")){
        std::ifstream f(path,std::ios::binary);
        bank.resize(3*256*stride);
        if(!f.read(bank.data(),bank.size()))return 10;
    }
    local.memcpy(a.input,x.data(),x.size()*2).wait_and_throw();
    auto *scratch=sycl::malloc_device<float>(12*8*D,local);
    auto *dest=sycl::malloc_device<float>(12*D,local);
    auto *indices=sycl::malloc_device<int>(12*8,local);
    if(!scratch||!dest||!indices)return 4;
    a.boundary=b.boundary=boundary;
    for(auto &entry:samples){
        const int n=entry.first;
        auto &rows=entry.second;
        std::mt19937 pick(360+n);
        std::shuffle(rows.begin(),rows.end(),pick);
        if(rows.size()<40)return 5;
        for(int sample=0;sample<40;sample++){
            const auto &ids=rows[sample];
            local.memcpy(indices,ids.data(),ids.size()*4).wait_and_throw();
#ifdef ONLINE_ROUTE
            std::set<int> active(ids.begin(),ids.end());
            if(active.size()>E)return 8;
            int slots[256]={},rank=0;
            for(auto e:active)slots[e]=rank++;
            a.tokens=b.tokens=n;a.experts=b.experts=n*8;
            if(!bank.empty()){
                for(int proj=0;proj<3;proj++){
                    for(int id:active)
                        memcpy(weights.data()+slots[id]*stride,bank.data()+(proj*256+id)*stride,stride);
                    local.memcpy(a.w+proj*E*stride,weights.data(),rank*stride).wait_and_throw();
                    peer.memcpy(b.w+proj*E*stride,weights.data(),rank*stride).wait_and_throw();
                }
            }
            local.memcpy(a.lut,slots,sizeof(slots)).wait_and_throw();
            peer.memcpy(b.lut,slots,sizeof(slots)).wait_and_throw();
            local.memcpy(a.router,ids.data(),ids.size()*4).wait_and_throw();
#endif
            std::vector<float> ref(n*D),out(n*D);
            std::array<std::vector<double>,2> times;
            int first=sample%2;
            for(int dual:{first,1-first,1-first,first}){
#ifndef ONLINE_ROUTE
                setup(a,ids,dual?0:-1);setup(b,ids,1);
#endif
                auto run=[&](){
                    if(dual && b.experts){
                        peer.memcpy(b.input,a.input,n*D*2);
#ifdef ONLINE_ROUTE
                        peer.memcpy(b.router,a.router,n*8*4);
                        b.route(1);
#endif
                        b.run();
                        peer.memcpy(scratch,b.output,n*8*D*4);
                    }
#ifdef ONLINE_ROUTE
                    a.route(dual?0:-1);
#endif
                    if(a.experts)a.run();
                    if(dual && b.experts)peer.wait_and_throw();
                    float *base=a.output;
                    local.parallel_for(sycl::range<1>(n*D),[=](sycl::id<1> tid){
                        int pos=tid[0],token=pos/D;
                        float sum=0.f;
                        for(int k=0;k<8;k++){
                            float *buf=dual && indices[token*8+k]>=boundary?scratch:base;
#ifdef ONLINE_ROUTE
                            sum+=buf[(token*8+k)*D+pos%D]*(float(k+1)/36.f);
#else
                            sum+=buf[k*n*D+pos]*(float(k+1)/36.f);
#endif
                        }
                        dest[pos]=sum;
                    });
                    local.wait_and_throw();
                };
                for(int i=0;i<(sample?2:120);i++)run();
                for(int group=0;group<3;group++){
                    auto start=std::chrono::steady_clock::now();
                    for(int j=0;j<10;j++)run();
                    times[dual].push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/10);
                }
                local.memcpy(out.data(),dest,n*D*4).wait_and_throw();
                if(times[0].size()+times[1].size()==3)ref=out;
                if(memcmp(out.data(),ref.data(),n*D*4))return 6;
                for(float v:out)if(!std::isfinite(v))return 7;
            }
            std::array<double,2> med;
            for(int i=0;i<2;i++){
                auto &v=times[i];std::sort(v.begin(),v.end());med[i]=(v[2]+v[3])/2;
            }
            std::set<int> unique(ids.begin(),ids.end());
            int left=std::count_if(unique.begin(),unique.end(),[=](int x){return x<128;});
            std::cout<<n<<" "<<sample<<" "<<left<<" "<<unique.size()-left<<" "<<med[0]<<" "<<med[1]<<std::endl;
        }
    }
    sycl::free(indices,local);sycl::free(dest,local);sycl::free(scratch,local);
}
