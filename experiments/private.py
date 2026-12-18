from pathlib import Path
import subprocess,shlex
root=Path('build').resolve()
engine=Path('../qwen4-35b-a3b').resolve()
cwd=engine/'build-indexer/src'
obj=Path('CMakeFiles/llama.dir')
src='llama-memory-hybrid-idx.cpp'
text=(engine/'llama-indexer/src'/src).read_text()
needle='            GGML_ASSERT(rank[i] >= 0);\n        }'
assert text.count(needle)==1
(root/src).write_text(text.replace(needle,needle+'''
        // Private runner reserves sequence 1 exclusively for a single draft block.
        if (n_tokens && ubatch->seq_id[0][0] == 1) {
            for (uint32_t i=0; i<n_tokens; ++i) {
                GGML_ASSERT(ubatch->n_seq_id[i]==1 && ubatch->seq_id[i][0]==1);
                rank[i]=rank.back();
            }
        }'''))
flags=[]
for l in (cwd/obj/'flags.make').read_text().splitlines():
    if l.startswith('CXX_'): flags+=shlex.split(l.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-c',root/src,'-o',root/'idx.o'],cwd=cwd,check=True)
cmd[cmd.index(str(obj/(src+'.o')))]=root/'idx.o'
cmd[cmd.index('-o')+1]=root/'libllama.so.1'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
