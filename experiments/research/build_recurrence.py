"""Change columns per subgroup for single-sequence speculative replay only."""
from pathlib import Path
import shlex, subprocess
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
out=p/'build/recurrence'
out.mkdir(exist_ok=True)
s=(src/'gated_delta_net.cpp').read_text()
a=s.index('static void launch_gated_delta_net(')
b=s.index('    auto launch =',a)
c=s.index('    // gdn_cols_wide',b)
assert 'const gdn_replay_args & rep,' in s[a:b]
s='#include <set>\n#include <vector>\n'+s[:a]+s[a:b].replace('const gdn_replay_args & rep,','gdn_replay_args rep,')+s[b:c]+r"""
    if constexpr(replay && !KDA && !keep_rs_t){
        static const int cols=std::getenv("Q4_GDN_COLS")?std::atoi(std::getenv("Q4_GDN_COLS")):4;
        if(S_v==128&&H==32&&n_seqs==1&&neqk1==16&&rep.keep&&n_tokens>=2&&n_tokens<=12&&
           rep.st[0]&&rep.st[1]&&rep.st[2]&&rep.st[3]&&rep.st2[0]==2048&&rep.st2[1]==4096&&
           rep.st2[2]==32&&rep.st2[3]==32&&(cols==2||cols==8)){
            using size=std::integral_constant<int,128>;
            static std::set<float*> seen;
            const bool check=seen.insert(state_d).second;
            float *actual[]={dst_d,state_d,rep.st[0],rep.st[1],rep.st[2],rep.st[3]};
            int sizes[]={int(n_tokens)*4096,524288,int(n_tokens)*2048,int(n_tokens)*4096,int(n_tokens)*32,int(n_tokens)*32};
            float *ref[6]={};
            if(check){
                for(int k=0;k<6;k++){
                    ref[k]=sycl::malloc_device<float>(sizes[k],*stream);
                    GGML_ASSERT(ref[k]);
                }
                dst_d=ref[0];state_d=ref[1];
                for(int k=0;k<4;k++)rep.st[k]=ref[k+2];
                launch(size{},std::integral_constant<int,4>{});
                dst_d=actual[0];state_d=actual[1];
                for(int k=0;k<4;k++)rep.st[k]=actual[k+2];
            }
            if(cols==2)launch(size{},std::integral_constant<int,2>{});
            else launch(size{},std::integral_constant<int,8>{});
            if(check){
                for(int k=0;k<6;k++){
                    std::vector<unsigned char> want(sizes[k]*4),got(sizes[k]*4);
                    stream->memcpy(want.data(),ref[k],want.size());
                    stream->memcpy(got.data(),actual[k],got.size()).wait_and_throw();
                    GGML_ASSERT(want==got);
                    sycl::free(ref[k],*stream);
                }
                std::fprintf(stderr,"q4_recurrence verified bank=%zu n=%d cols=%d\n",seen.size(),int(n_tokens),cols);
            }
            return;
        }
    }
"""+s[c:]
(out/'gdn.cpp').write_text(s)
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-I',src,'-c',out/'gdn.cpp','-o',out/'gdn.o'],cwd=cwd,check=True)
for name,path in [('gated_delta_net.cpp',out/'gdn.o'),('ggml-sycl.cpp',p/'build/layout/ffn.o'),
                  ('fused-gemm-esimd.cpp',p/'build/promptdense/kernel.o')]:
    cmd[cmd.index(str(obj/(name+'.o')))]=path
cmd.insert(cmd.index(p/'build/layout/ffn.o'),p/'build/post-blocksteps/pair.o')
cmd[cmd.index('-o')+1]=out/'libggml-sycl.so.1.tmp'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
(out/'libggml-sycl.so.1.tmp').replace(out/'libggml-sycl.so.1')
