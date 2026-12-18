from readback import P,prompts,infer,json,summarize
def capture(port,d):
    path=d/'readback.tsv'
    ref={r['case']:r['ids'] for r in map(json.loads,(P/'trials/fa3b07121688/screen.jsonl').read_text().splitlines())}
    report={}
    for name,task in prompts(False).items():
        start=path.stat().st_size if path.exists() else 0
        r=infer(port,task,128)
        lines=path.read_bytes()[start:].decode().splitlines() if path.exists() else []
        stats=summarize(lines) if lines else dict(rows=0)
        report[name]=dict(**stats,tokens=len(r['ids']),exact=r['ids']==ref[name][:128],
                          observed_tps=round(r['timings']['predicted_per_second'],2))
    return report
