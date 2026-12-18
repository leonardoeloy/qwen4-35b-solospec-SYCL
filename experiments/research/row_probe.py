"""First uncached verifier capture, restricted to synthetic requests."""
from q4bench import P,infer,prompts,json
from hashlib import sha256
import carry_probe,subprocess

def config(route=False):
    return dict(carry_probe.config(),route_snapshot=route,row_probe=sha256((P/'row_probe.py').read_bytes()+(P/'compare_rows.py').read_bytes()).hexdigest(),
                ladder=sha256((P/'build/rowcarry/libllama-common.so.1').read_bytes()).hexdigest(),
                ffn_sha=sha256((P/'build'/('routetrace' if route else 'rowtrace')/'libggml-sycl.so.1').read_bytes()).hexdigest())

def capture(port,d):
    tasks=prompts(False)
    mode=d/'mode'
    arm=d/'row.arm'
    path=d/'row.bin'
    mode.write_text('2')
    infer(port,tasks['prose'],48)
    rows=[]
    for i,width in enumerate((4,8,8,4)):
        mode.write_text('2' if width==4 else '3')
        target=d/'stop.tsv'
        start=target.stat().st_size
        before=(d/'server.log').stat().st_size
        (d/'row.ready').touch()
        r=infer(port,tasks['code'],48)
        trace=(d/'server.log').read_bytes()[before:].decode()
        if r['timings'].get('cache_n',0) or arm.exists() or 'q4_carry mode=' not in trace:
            raise ValueError('not a fresh, traced request')
        s=target.read_bytes()[start:].decode().splitlines()
        if [int(x.split()[1]) for x in s[:48]]!=r['ids']:raise ValueError('unaligned scores')
        if rows and r['ids'][:4]!=rows[0]['ids'][:4]:raise ValueError('token mismatch')
        path.rename(d/f'row-{i}.bin')
        rows.append(dict(width=width,ids=r['ids'],scores=[x.split()[1:5] for x in s[:2]]))
    (d/'tokens.json').write_text(json.dumps(rows))
    return json.loads(subprocess.check_output([P.parent/'.venv/bin/python',P/'compare_rows.py',d],text=True))
