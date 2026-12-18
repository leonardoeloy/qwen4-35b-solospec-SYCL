from pathlib import Path
from collections import Counter
import re,json,sys
def report(d):
    runs=[]
    lengths=[]
    for line in (d/'server.log').read_text().splitlines():
        m=re.search(r'q4_draft (\d+) ([0-9.]+)',line)
        if m:lengths.append(int(m[1]))
        if 'draft acceptance =' in line:
            runs.append(lengths)
            lengths=[]
    rows=[]
    cfg=json.loads((d/'config.json').read_text())
    if cfg.get('prompt_pack'):rows.extend([None,None])  # two unscored projection checks
    if (cfg.get('coalesce') or cfg.get('unbroken')) and (d/'agent.jsonl').exists():
        # Tool tests precede the primary screen and use their own warmup.
        rows.append(None)
        for item in map(json.loads,(d/'agent.jsonl').read_text().splitlines()):
            rows.extend([None] * (1 + int('second' in item)))
    for phase in ('reference','screen','repeat','hold'):
        f=d/(phase+'.jsonl')
        if f.exists():
            rows.append(None)
            rows.extend(map(json.loads,f.read_text().splitlines()))
    if len(rows)!=len(runs):return []
    out=[]
    for row,sizes in zip(rows,runs):
        if row is None or not sizes:continue
        t=row['timings']
        out.append(dict(case=row['case'],r=row['r'],lengths=dict(Counter(sizes)),avg=round(sum(sizes)/len(sizes),2),
                        acceptance=round(t['draft_n_accepted']/max(t['draft_n'],1),3),
                        tokens_per_step=round(t['predicted_n']/len(sizes),2),
                        tps=round(t['predicted_per_second'],2)))
    return out
if __name__=='__main__':
    for row in report(Path(sys.argv[1])):print(row)
