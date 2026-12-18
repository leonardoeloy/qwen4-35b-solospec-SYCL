"""Private model graph for selective fusion of the QSA mask during decode."""
from pathlib import Path
import shlex,subprocess
P=Path(__file__).resolve().parent
root=P.parents[1]/'qwen4-35b-a3b'
cwd=root/'build-indexer/src'
obj=Path('CMakeFiles/llama.dir')
src=root/'llama-indexer/src/models/qwen4exp.cpp'
out=P/'build/maskdecode'
out.mkdir(exist_ok=True)
code=src.read_text()
marker='    if (cparams.fused_top_k_mask) {'
assert code.count(marker)==1
code=code.replace(marker,r'''    const int selected = std::atoi(std::getenv("Q4_MASK_DEVICE") ? std::getenv("Q4_MASK_DEVICE") : "0");
    const int stage = il<40 ? 1 : 2;
    if (cparams.fused_top_k_mask && n_tokens<=12 && (selected&stage)) {''')
(out/src.name).write_text(code)
unit,=[p for p in (cwd/obj/'Unity').glob('*.cxx') if str(src) in p.read_text()]
(out/unit.name).write_text(unit.read_text().replace(str(src),str(out/src.name)))
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-I',src.parent,'-c',out/unit.name,'-o',out/'graph.o'],cwd=cwd,check=True)
cmd[cmd.index(str(unit.relative_to(cwd))+'.o')]=out/'graph.o'
cmd[cmd.index('-o')+1]=out/'libllama.so.tmp'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
(out/'libllama.so.tmp').replace(out/'libllama.so.1')
