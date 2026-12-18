    // Mirror keys select disjoint complete output rows. Both engines
    // write directly to the primary GGML tensor. Synchronize the peer
    // before the caller reads that tensor or recycles activation buffers.
    peer->run(nt,copy.weights,dst,received,count);
    auto back=peer->q.ext_oneapi_get_last_event().value();
    main->run(nt,w,dst,ids,256);
    q.parallel_for(sycl::range<1>(nt*D),back,[=](sycl::id<1> index){
        int j=index[0];
        if(ids[j/D]<0 && remote[j/D]<0)dst[j]=0.f;
    });
    static bool checked[40]={};
    if(!checked[layer]){
        // Validate the distributed scatter against all-primary execution
        // on the same layer, input and routes before scoring a request.
        std::vector<float> test(nt*D),ref(nt*D);
        q.memcpy(test.data(),dst,nt*D*4);
        q.parallel_for(sycl::range<1>(nt),[=](sycl::id<1> index){
            int j=index[0];
            ids[j]=((int*)(raw+(j/8)*nb))[j%8];
        });
        auto reference=main->output;
        main->run(nt,w,reference,ids,256);
        q.parallel_for(sycl::range<1>(nt*D),[=](sycl::id<1> index){
            int j=index[0];if(ids[j/D]<0)reference[j]=0.f;
        });
        q.memcpy(ref.data(),reference,nt*D*4).wait_and_throw();
        GGML_ASSERT(!std::memcmp(test.data(),ref.data(),nt*D*4));
        checked[layer]=true;
        std::fprintf(stderr,"q4_remote_checked layer=%d width=%d\n",layer,n);
    }
    return true;
}
