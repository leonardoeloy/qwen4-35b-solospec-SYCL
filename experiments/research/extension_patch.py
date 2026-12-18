"""Only explore a longer block if the original ladder planned to stop."""
import json
from fit_extension import run

def apply(patch,out):
    model=run(out.parents[1]/'trials/1d88531e4fc5')
    if out.name=='selective':
        from select_extension import select
        model['selective']=select(out.parents[1]/'trials/1d88531e4fc5',model)
        model['training_cut']=str(model['selective']['cut'])
    (out/'extension-fit.json').write_text(json.dumps(model,indent=2))
    weights=json.dumps(model['weights']).replace('[','{').replace(']','}')
    patch('        std::vector<double> survival(n_seq, 1.0);','''        std::vector<double> survival(n_seq, 1.0);
        std::vector<std::array<double,17>> continuation_features(n_seq);''')
    patch('                    if (length==7) {',r'''                    if(length<=3){
                        auto &f=continuation_features[seq_id];
                        int offset=1+5*(length-1);
                        const double q=cur_p->size>1 ? cur_p->data[1].p : 0.;
                        const int token=cur_p->data[0].id;
                        f[0]=1.;f[offset]=probability;f[offset+1]=probability-q;
                        f[offset+2]=std::min(9.,std::log(std::max(probability,1e-8)/std::max(q,1e-8)));
                        f[offset+3]=token<256;f[offset+4]=token<4096;
                        if(length==3 && stop){
                            f[16]=survival[seq_id];
                            static constexpr double weights[4][17]=WEIGHTS;
                            double benefit=0;
                            for(auto &row:weights){
                                double z=0;
                                for(int k=0;k<17;k++)z+=row[k]*f[k];
                                benefit+=1./(1.+std::exp(-z));
                            }
                            if(benefit>CUT){
                                stop=false;
                                std::fprintf(stderr,"q4_extension predicted=%.4f\n",benefit);
                            }
                        }
                    }
                    if (length==7) {'''.replace('WEIGHTS',weights).replace('CUT',model['training_cut']))
