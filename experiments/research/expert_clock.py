"""Private telemetry for a serial synthetic replay worker only."""
def patch(s):
    def change(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    change('    const int limit=count,quota=percent;', '''    struct Record {int width,layer,quota; sycl::event begin,local,join;};
    static std::vector<Record> records;
    static int share=0;
    if(layer==0){
        if(!records.empty()){
            auto log=std::fopen(std::getenv("Q4_WAITS"),"a");
            GGML_ASSERT(log);
            for(auto &r:records){
                using End=sycl::info::event_profiling::command_end;
                auto a=r.begin.get_profiling_info<End>();
                auto b=r.local.get_profiling_info<End>();
                auto c=r.join.get_profiling_info<End>();
                GGML_ASSERT(a<=b && b<=c);
                std::fprintf(log,"%d %d %d %llu %llu\\n",r.quota,r.width,r.layer,
                    (unsigned long long)(b-a),(unsigned long long)(c-b));
            }
            std::fclose(log);
            records.clear();
        }
        auto control=std::fopen(std::getenv("Q4_CONTROL"),"r");
        share=0;
        if(control){
            GGML_ASSERT(std::fscanf(control,"%d",&share)==1 && std::abs(share)>=30 && std::abs(share)<=70);
            std::fclose(control);
        }
    }
    const int limit=count,quota=share?std::abs(share):percent;''')
    change('    peer->q.ext_oneapi_submit_barrier({ready});','''    const bool trace=share>0 && checked[layer];
    auto stamp=[&](){return sycl::ext::oneapi::experimental::submit_profiling_tag(q);};
    auto t0=trace?stamp():sycl::event{};
    peer->q.ext_oneapi_submit_barrier({ready});''')
    change('    main->run(nt,w,dst,ids,256);','''    main->run(nt,w,dst,ids,256);
    if(trace){
        auto t1=stamp();
        q.ext_oneapi_submit_barrier({back});
        records.push_back({n,layer,quota,t0,t1,stamp()});
    }''')
    return '#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>\n'+s
