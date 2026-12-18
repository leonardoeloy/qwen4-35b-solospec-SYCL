"""Isolate Qwen-only extensions to an explicitly named child of the stock router."""
from pathlib import Path
import shlex,subprocess
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
src=tree/'llama-indexer/tools/server'
cwd=tree/'build-indexer/tools/server'
out=p/'build/worker-router'
out.mkdir(exist_ok=True)
obj=Path('CMakeFiles/llama-server-impl.dir')
code=(src/'server-models.cpp').read_text()
needle='        std::vector<std::string> child_env  = base_env; // copy'
assert code.count(needle)==1
code=code.replace(needle,needle+'''
        // Do not propagate this router shim into any child.
        set_child_env(child_env,"LD_PRELOAD","");
        const char * selected=std::getenv("Q4_WORKER_NAME");
        const char * worker=std::getenv("Q4_WORKER_BIN");
        if (selected && inst.meta.name==selected && opts.role!=SERVER_ROLE_DOWNLOAD) {
            if(!worker || worker[0]!='/' || child_args.empty()) throw std::runtime_error("missing Q4 worker");
            child_args[0]=worker;
        }
''')
(out/'server-models.cpp').write_text(code)
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-I',src,'-c',out/'server-models.cpp','-o',out/'router.o'],cwd=cwd,check=True)
cmd[cmd.index(str(obj/'server-models.cpp.o'))]=out/'router.o'
cmd[cmd.index('-o')+1]=out/'libllama-server-impl.so.tmp'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
(out/'libllama-server-impl.so.tmp').replace(out/'libllama-server-impl.so')
