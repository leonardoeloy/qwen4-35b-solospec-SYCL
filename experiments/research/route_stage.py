"""Build primary route tiles and packed activations in the placement launch."""
def patch(s):
    def replace(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    replace('const sycl::half *source=nullptr){','const sycl::half *source=nullptr,bool prepared=false){')
    replace('        pack_routes(nt,route,count,source?source:input);',
            '        if(!prepared)pack_routes(nt,route,count,source?source:input);')
    replace('    auto ready=q.submit([&](sycl::handler &cgh){','''    auto packed_main=main->packed;
    auto tiles_main=main->tiles;
    auto rows_main=main->map;
    auto slots_main=main->slots;
    auto prepare=[&](){return q.submit([&](sycl::handler &cgh){
        sycl::local_accessor<int,1> local_route(128,cgh);''')
    replace('128+n*D,128','128+16*(D/2),128')
    replace('if(offset>=0){ b[offset]=sycl::half(a[offset]); return; }','''if(offset>=0){
                const int lane=offset%16,k=2*(offset/16);
#pragma unroll
                for(int h=0;h<2;h++){
                    auto value=lane<n?sycl::half(a[lane*D+k+h]):sycl::half(0.f);
                    packed_main[2*offset+h]=value;
                    if(lane<n)b[lane*D+k+h]=value;
                }
                return;
            }''')
    replace('            if(j>=nt)return;\n            int total=0,before=0;', '            int total=0,before=0;')
    replace('''            ids[j]=off?-1:e;
            remote[j]=off?r:-1;
        });
    });''','''            int expert=(!off&&r<256)?e:-1;
            local_route[j]=expert;
            if(j<nt){
                ids[j]=off?-1:e;
                remote[j]=off?r:-1;
                for(int c=0;c<16;c++)slots_main[16*j+c]=-1;
            }
            it.barrier(sycl::access::fence_space::global_and_local);
            if(j>=nt)return;
            if(expert<0){tiles_main[j]={0,0,0};return;}
            int start=0,size=0,prior=0,first=j;
            for(int k=0;k<nt;k++){
                const int other=local_route[k];
                start+=unsigned(other)<unsigned(expert);
                size+=other==expert;
                if(k<j&&other==expert){prior++;first=sycl::min(first,k);}
            }
            if(j==first)tiles_main[j]={expert,start,start+size};
            else tiles_main[j]={0,0,0};
            rows_main[start+prior]={j%8,j/8};
            slots_main[first*16+j/8]=j%8;
        });
    });};
    auto ready=prepare();''')
    replace('        main->run(nt,w,main->output,ids,256);','''        main->run(nt,w,main->output,ids,256);
        // The ordinary projection self-test reused the packed input.
        peer->q.wait_and_throw();
        ready=prepare();''')
    replace('    main->run(nt,w,dst,ids,256);','    main->run(nt,w,dst,ids,256,nullptr,true);')
    replace('        checked[layer]=true;', '''        std::fprintf(stderr,"q4_route_stage verified layer=%d n=%d\\n",layer,n);
        checked[layer]=true;''')
    return s
