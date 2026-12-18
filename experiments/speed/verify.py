import json,sys
from pathlib import Path
exec(Path('speed/measure.py').read_text().split('for r in ')[0])
def read(label):
    return {(r['case'],r['r']):r for r in map(json.loads,Path('speed/'+label+'.jsonl').read_text().splitlines()) if r['r']>=0}
ref=read('mtp') | read('steady')
assert len(ref)==15
for name in sys.argv[1:]:
    runs=read(name)
    assert runs.keys()==ref.keys()
    for k,v in runs.items():
        assert v['ids'] and v['ids']==ref[k]['ids'] and v['text']==ref[k]['text'],k
        if k[0]=='copy': assert v['text'].strip()==text.strip()
        if k[0]=='rename': assert v['text'].strip()==code.replace('read_owner','read_assignee').strip()
    print(name,'15/15 outputs identical; complete rename and checklist checked')
