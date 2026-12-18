from pathlib import Path
import shlex,subprocess
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
cwd=tree/'build-indexer/common'
obj=Path('CMakeFiles/llama-common.dir')
s=(tree/'llama-indexer/common/sampling.cpp').read_text()
needle='            cur.resize(n_vocab);'
assert s.count(needle)==1
s='#include "compact.hpp"\n'+s.replace(needle,'''            int32_t ns=0;
            llama_vocab_get_suppress_tokens(vocab,&ns);
            bool eligible=!grmr && (!rbudget || common_reasoning_budget_get_state(rbudget)!=REASONING_BUDGET_FORCING)
                && !params.backend_sampling && params.mirostat==0 && params.logit_bias.empty() && ns==0
                && params.penalty_repeat==1 && params.penalty_freq==0 && params.penalty_present==0
                && params.dry_multiplier==0 && params.top_n_sigma<0 && params.n_probs==0;
            bool found=false;
            for(auto t:params.samplers) {
                if(t==COMMON_SAMPLER_TYPE_TOP_K){found=true;break;}
                if(t!=COMMON_SAMPLER_TYPE_PENALTIES && t!=COMMON_SAMPLER_TYPE_DRY && t!=COMMON_SAMPLER_TYPE_TOP_N_SIGMA) eligible=false;
            }
            if(eligible && found && compact_logits(cur,logits,n_vocab,params.top_k)) {
                static thread_local bool reported=false;
                if(!reported){fprintf(stderr,"compact logits active %d -> %zu\\n",n_vocab,cur.size());reported=true;}
                cur_p={cur.data(),cur.size(),-1,false};
                return;
            }
'''+needle)
out=p/'build'
(out/'sampling.cpp').write_text(s)
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'): flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-I',p,'-mavx512f','-c',out/'sampling.cpp','-o',out/'sampling.o'],cwd=cwd,check=True)
cmd[cmd.index(str(obj/'sampling.cpp.o'))]=out/'sampling.o'
cmd[cmd.index('-o')+1]=out/'libllama-common.so.1'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
