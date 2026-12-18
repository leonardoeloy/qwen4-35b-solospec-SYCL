import json,hashlib
from q4bench import P,infer,prompts
ROW=248320*4
def digest():
    return hashlib.sha256((P/'build/readback.so').read_bytes()+(P/'readback.py').read_bytes()).hexdigest()

def summarize(lines):
    rows={}
    used=set()
    blocks=sent=miss=0
    for line in lines:
        kind,p,n,t=line.split()
        p=int(p,16)
        if kind=='G':
            assert int(n)%ROW==0
            blocks+=1
            for offset in range(0,int(n),ROW):
                rows[p+offset]=blocks
                sent+=1
        if kind=='R':
            if p in rows:used.add((rows[p],p))
            else:miss+=1
    assert sent and used and not miss,(blocks,sent,len(used),miss)
    return dict(blocks=blocks,rows=sent,used=len(used),unused_MiB=round((sent-len(used))*ROW/2**20,2))

def capture(port,d):
    path=d/'readback.tsv'
    ref={r['case']:r['ids'] for r in map(json.loads,(P/'trials/fa3b07121688/screen.jsonl').read_text().splitlines())}
    report={}
    for name,task in prompts(False).items():
        start=path.stat().st_size if path.exists() else 0
        result=infer(port,task,128)
        with path.open() as f:
            f.seek(start)
            stats=summarize(f)
        ids=result['ids']
        report[name]=dict(**stats,tokens=len(ids),exact=ids==ref[name][:128])
    return report
