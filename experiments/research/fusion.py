"""Generate dual-B70 FFN variants with a shared routing/input launch."""
def generate(s,pull):
    def edit(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    edit('    q.submit([&](sycl::handler &cgh){','    auto ready=q.submit([&](sycl::handler &cgh){')
    edit('sycl::nd_range<1>(128,128),[=](sycl::nd_item<1> it){','''sycl::nd_range<1>(128+n*D,128),[=](sycl::nd_item<1> it){
            // Group zero builds the route maps. All other groups take
            // a uniform return before any local barrier.
            const int offset=int(it.get_global_linear_id())-128;
            if(offset>=0){ b[offset]=sycl::half(a[offset]); return; }''')
    edit('    auto ready=q.parallel_for(sycl::range<1>(n*D),[=](sycl::id<1> j){b[j]=sycl::half(a[j]);});','')
    edit('        checked[layer]=true;',r'''        std::fprintf(stderr,"q4_fused_input layer=%d pull=%d\n",layer,PULL_FLAG);
        checked[layer]=true;'''.replace('PULL_FLAG',str(int(pull))))
    if pull:
        edit('void pack_routes(int nt,int *route,int count){','void pack_routes(int nt,int *route,int count,const sycl::half *source){')
        edit('auto a=input; auto p=packed; auto dest=slots;', 'auto a=source; auto p=packed; auto dest=slots;')
        edit('float *dst,int *route,int count){','float *dst,int *route,int count,const sycl::half *source=nullptr){')
        edit('        pack_routes(nt,route,count);','        pack_routes(nt,route,count,source?source:input);')
        edit('if(check)pack_routes(nt,route,count);','if(check)pack_routes(nt,route,count,input);')
        edit('    peer->q.memcpy(peer->input,b,n*D*2+nt*4,ready);','')
        edit('    if(!checked[layer]){\n        peer->run', '''    if(!checked[layer]){
        peer->q.memcpy(peer->input,b,n*D*2+nt*4,ready);
        peer->run''')
        edit('    peer->run(nt,copy.weights,dst,received,count);','''    // The first pass used independent local buffers for each
    // reference. The distributed verification below exercises pull.
    peer->q.ext_oneapi_submit_barrier({ready});
    peer->run(nt,copy.weights,dst,remote,count,b);''')
    return s
