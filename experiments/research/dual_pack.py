"""Generate a single submission for both sets of short-batch GEMM inputs."""
def patch(code):
    def sub(a,b):
        nonlocal code
        assert code.count(a)==1,a
        code=code.replace(a,b)
    sub('const sycl::half *source=nullptr','const sycl::half *source=nullptr,bool prepared=false')
    sub('        pack_routes(nt,route,count,source?source:input);',
        '        if(!prepared)pack_routes(nt,route,count,source?source:input);')
    sub('            d.ext_oneapi_enable_peer_access(q.get_device());','''            d.ext_oneapi_enable_peer_access(q.get_device());
            GGML_ASSERT(q.get_device().ext_oneapi_can_access_peer(d));
            q.get_device().ext_oneapi_enable_peer_access(d);''')
    begin=code.index('    auto ready=q.submit')
    end=code.index('    // First-use down checks',begin)
    validation=code[begin:end]
    # Existing first-use checks keep independent buffers. They issue blocking
    # reference comparisons, so neither queue can overwrite live scratch.
    code=code[:begin]+code[end:]
    sub('        peer->q.memcpy(peer->input,b,',validation+'        peer->q.memcpy(peer->input,b,')
    prefix=validation[:validation.index('            if(j>=nt)return;')]
    prefix=prefix.replace('128+n*D','256+16*(D/2)').replace('        cgh.parallel_for','''        sycl::local_accessor<int,1> expert(128,cgh), slot(16*Max,cgh);
        cgh.parallel_for''')
    prefix=prefix[:prefix.index('            // Group zero')]+'''            const int pos=int(it.get_global_linear_id())-256;
            if(pos>=0){
                int col=pos%16, k=2*(pos/16);
#pragma unroll
                for(int u=0;u<2;u++){
                    sycl::half v=col<n?sycl::half(a[col*D+k+u]):sycl::half(0.f);
                    lp[2*pos+u]=v;
                    rp[2*pos+u]=v;
                }
                return;
            }
            const bool other=it.get_group(0)==1;
'''+prefix[prefix.index('            int j=it.get_local_linear_id();'):]
    decision=validation[validation.index('            int total='):validation.index('            ids[j]=')]
    fused='''    auto lp=main->packed,rp=peer->packed;
    auto lt=main->tiles,rt=peer->tiles;
    auto lm=main->map,rm=peer->map;
    auto ls=main->slots,rs=peer->slots;
'''+prefix+decision+'''            int selected=r>=256?-1:(other?(off?r:-1):(off?-1:e));
            if(j<nt){
                (other?remote:ids)[j]=selected;
            }
            expert[j]=selected;
            for(int u=j;u<nt*16;u+=128)slot[u]=-1;
            it.barrier(sycl::access::fence_space::local_space);
            if(j<nt){
                auto t=other?rt:lt;
                if(selected<0)t[j]={0,0,0};
                else {
                    int start=0,size=0,prior=0,first=j;
                    for(int k=0;k<nt;k++){
                        int v=expert[k];
                        start+=unsigned(v)<unsigned(selected);
                        size+=v==selected;
                        if(k<j&&v==selected){ prior++;first=sycl::min(first,k); }
                    }
                    if(first==j)t[j]={selected,start,start+size};
                    else t[j]={0,0,0};
                    (other?rm:lm)[start+prior]={j%8,j/8};
                    slot[first*16+j/8]=j%8;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            for(int u=j;u<nt*16;u+=128)(other?rs:ls)[u]=slot[u];
        });
    });
'''
    sub('    // The first pass used independent local buffers for each\n    // reference. The distributed verification below exercises pull.\n',fused)
    sub('peer->run(nt,copy.weights,dst,remote,count,b);','peer->run(nt,copy.weights,dst,remote,count,nullptr,true);')
    sub('main->run(nt,w,dst,ids,256);','main->run(nt,w,dst,ids,256,nullptr,true);')
    sub('q4_fused_input layer=%d pull=%d','q4_dual_pack layer=%d push=%d')
    return code

def local_pack(code):
    """Fuse only the local pack, let the peer pull the unpadded half input."""
    s=patch(code)
    start=s.index('    auto lp=main->packed')
    end=s.index('    auto back=peer->q.ext_oneapi_get_last_event',start)
    block=s[start:end]
    block=block.replace('256+16*(D/2)','128+16*(D/2)').replace('it.get_global_linear_id())-256','it.get_global_linear_id())-128')
    block=block.replace('rp[2*pos+u]=v;', 'if(col<n)b[col*D+k+u]=v;')
    block=block.replace('const bool other=it.get_group(0)==1;', 'constexpr bool other=false;')
    block=block.replace('(other?remote:ids)[j]=selected;', 'ids[j]=selected; remote[j]=off?r:-1;')
    block=block.replace('peer->run(nt,copy.weights,dst,remote,count,nullptr,true);','peer->run(nt,copy.weights,dst,remote,count,b);')
    s=s[:start]+block+s[end:]
    s=s.replace('q4_dual_pack layer=%d push=%d','q4_local_pack layer=%d pull=%d')
    return s
