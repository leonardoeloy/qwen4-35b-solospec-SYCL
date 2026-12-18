def apply(patch):
    patch('                    const double probability = cur_p->data[0].p;',r'''                    const double probability = cur_p->data[0].p;
                    // Per-position draft distribution. Synthetic diagnostic only.
                    static FILE *ranks = std::fopen(std::getenv("Q4_RANK_PATH"),"wx");
                    if (!ranks) std::abort();
                    std::fprintf(ranks,"%d %d %d",int(dp.pos0),int(dp.id_last),int(result.size()));
                    for (int k=0;k<std::min(8,(int)cur_p->size);++k)
                        std::fprintf(ranks," %d:%.8g",int(cur_p->data[k].id),double(cur_p->data[k].p));
                    std::fputc(10,ranks);
                    std::fflush(ranks);''')
