from pathlib import Path

def apply(patch):
    patch('                    if (stop || length >= params.n_max) {',r'''                    static const int mode=std::atoi(std::getenv("Q4_SUFFIX"));
                    if (dp.prompt && params.n_max==11 && (dp.n_max<0 || dp.n_max>=11)
                            && ((mode==1 && length==3 && !stop) || (mode==2 && length==1 && probability>=0.98))) {
                        const int matched=suffix_extend(*dp.prompt,dp.id_last,result,mode==1?8:12,11);
                        if(matched){
                            std::fprintf(stderr,"q4_suffix mode=%d match=%d saved=%d\n",mode,matched,11-length);
                            stop=true;
                        }
                    }
                    if (stop || length >= params.n_max) {''')
    patch('length, survival[seq_id]);','int(result.size()), survival[seq_id]);')
