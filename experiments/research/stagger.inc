    // Once each bank has passed individual tests, submit matching
    // phases back to back. Both queues are in order and use distinct
    // scratch. The final peer event still guards the shared result.
    peer->q.ext_oneapi_submit_barrier({ready});
    peer->pack_routes(nt,remote,count,b);
    main->pack_routes(nt,ids,256,b);
    auto first_projection=[&](Engine *engine,char **weights){
        q4_pair(weights[0],weights[1],stride,engine->tiles,engine->packed,
                engine->gate,engine->up,engine->slots,nt,&engine->q);
    };
    first_projection(peer,copy.weights);
    first_projection(main,w);
    peer->pack<true,true>(nt);
    main->pack<true,true>(nt);
    q4_dense_down(copy.weights[2],stride,peer->tiles,peer->packed,dst,peer->map,nt,&peer->q);
    auto back=peer->q.ext_oneapi_get_last_event().value();
    q4_dense_down(w[2],stride,main->tiles,main->packed,dst,main->map,nt,&q);
    if(!checked[layer])std::fprintf(stderr,"q4_stagger layer=%d\n",layer);
