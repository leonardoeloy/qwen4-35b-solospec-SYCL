    // First-use down checks temporarily clear the entire result. Do both
    // checks on independent scratch before writing disjoint rows to dst.
    static bool checked[40]={};
    if(!checked[layer]){
        peer->run(nt,copy.weights,peer->output,received,count);
        main->run(nt,w,main->output,ids,256);
    }
    peer->run(nt,copy.weights,dst,received,count);
    auto back=peer->q.ext_oneapi_get_last_event().value();
    main->run(nt,w,dst,ids,256);
    q.parallel_for(sycl::range<1>(nt*D),back,[=](sycl::id<1> index){
        int j=index[0];
        if(ids[j/D]<0 && remote[j/D]<0)dst[j]=0.f;
    });
