from pathlib import Path
import shlex,subprocess,sys
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
sub=Path('ggml/src/ggml-sycl')
cwd=tree/'build-indexer'/sub
src=tree/'llama-indexer'/sub
obj=Path('CMakeFiles/ggml-sycl.dir')
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags+=shlex.split(line.split(' = ')[1])
compiler=shlex.split((cwd/obj/'link.txt').read_text())[0]
bins=tree/'build-indexer/bin'
out=p/'build/headsplit'
s=(p/'build/q8remote.cpp').read_text().replace('q4_split_esimd','q4_head_esimd')
s=s.replace('vx,2*nrows,bpr,row0','vx,248320,bpr,row0')
s=s.replace('ctx.device==1','ctx.device==0').replace('(hi==12288 || hi==8192)','hi==248320')
s=s.replace('const int half=hi/2;',"""static const int remote=std::atoi(std::getenv("Q4_HEAD_ROWS"));
        GGML_ASSERT(remote>0 && remote<=124160 && remote%32==0);
        const int local=hi-remote;""")
s=s.replace('12288*16','248320*16').replace('weights.size()<=40','weights.size()==1')
s=s.replace('size_t(half)*2048','size_t(remote)*2048').replace('bank,a+quants','bank,a+local*2048').replace('a+2*quants+scales','a+hi*2048+local*128')
s=s.replace('float *dst,int ld,','float *dst,int half,int ld,')
s=s.replace('out+half,hi,peer','out+local,remote,hi,peer').replace('out,hi,stream','out,local,hi,stream')
s=s.replace('q4_q8split verified','q4_headsplit verified')
s=s.replace('        if(first){\n            // Verify','        static bool tested[17]={};\n        if(!tested[n]){\n            tested[n]=true;\n            // Verify')
if '--short' in sys.argv:
    out=p/'build/headshort'
    assert 'if(!tested[n])' in s and s.count('if(n==4)xmx_')==1
    s=s.replace('(n==4||n==8||','((n>=2&&n<=4)||n==8||')
    s=s.replace('if(n==4)xmx_', '''if(n==2)xmx_mul_mat_launch<T,2,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
            else if(n==3)xmx_mul_mat_launch<T,3,false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);
            else if(n==4)xmx_''')
if '--middle' in sys.argv:
    from middle_widths import extend
    assert out.name=='headshort'
    out=p/'build/headmiddle'
    s=extend(s)
out.with_suffix('.cpp').write_text(s)
subprocess.run([compiler,*flags,'-I',src,'-shared',out.with_suffix('.cpp'),'-L',bins,'-lggml-sycl','-lggml-base','-Wl,-rpath,'+str(bins),'-o',out.with_suffix('.tmp')],cwd=cwd,check=True)
out.with_suffix('.tmp').replace(out.with_suffix('.so'))
