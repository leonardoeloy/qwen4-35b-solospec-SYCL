import json,statistics
from q4bench import P,prompts
from search import choose,key,confirmed_floor,reliable
base=list(map(json.loads,(P/'base.jsonl').read_text().splitlines()))
print('Median production, 4x budget in ms, and decode speed required if non-decode cost stays fixed')
for k in prompts(False):
    rows=[x for x in base if x['case']==k]
    t=statistics.median(x['wall']*1000 for x in rows)
    overhead=statistics.median(x['wall']*1000-x['timings']['predicted_ms'] for x in rows)
    tokens=statistics.median(x['timings']['predicted_n'] for x in rows)
    print(f'{k:6} {t:6.1f} -> {t/4:6.1f}   overhead {overhead:5.1f}   {1000*tokens/(t/4-overhead) if t/4>overhead else float("inf"):6.1f} t/s')
ranked=[]
seen={}
failed=set()
audits={}
confirmations={}
capacity_checks={}
for f in P.glob('trials/*/result.json'):
    result=json.loads(f.read_text())
    seen[f.parent.name]=result
    restart=result['config'].get('restart_of') or result['config'].get('confirmation')
    if restart:
        from search import floor as warm_floor
        confirmations[restart]=warm_floor(result)
    if 'capacity' in result and result['config'].get('full_context'):
        parent=key({k:v for k,v in result['config'].items() if k!='full_context'})
        capacity_checks[parent]=result['capacity']
    if 'quality' in result and result['config'].get('stability'):
        parent=key({k:v for k,v in result['config'].items() if k not in ('stability','audit_reps')})
        arms=result['quality']['candidate'].values()
        if sum(a['n'] for a in arms)<audits.get(parent,(0,0))[1]:continue
        if result.get('error') or ('audit_reps' in result['config'] and not reliable(result['quality']['candidate'])):
            failed.add(parent)
        audits[parent]=(sum(a['passed'] for a in arms),sum(a['n'] for a in arms))
for d in sorted(P.glob('trials/*')):
    r=json.loads((d/'result.json').read_text()) if (d/'result.json').exists() else {}
    if r.get('config',{}).get('cache_trial') and 'candidate' in r:
        print(d.name,'tool cache comparison (excluded)','shared' if (d/'shared').exists() else 'pending')
        continue
    if r.get('config',{}).get('agent_only') and 'agent' in r:
        print(d.name, 'agent workflows', 'shared' if (d/'shared').exists() else 'pending', 'minimum', round(r['agent']['floor'],3),'quality',r['agent']['ok'])
        continue
    if 'routes' in r or 'expert_replay' in r.get('config',{}):
        print(d.name,'expert diagnostic','shared' if (d/'shared').exists() else 'pending','excluded')
        continue
    if 'tiles' in r:
        print(d.name,'isolated Q6 test','shared' if (d/'shared').exists() else 'pending','exact',r['exact'],'excluded')
        continue
    if r.get('config',{}).get('restart_of'):
        parent=r['config']['restart_of']
        print(d.name,'restart confirmation',parent,confirmations.get(parent))
        continue
    if r.get('config',{}).get('confirmation'):
        print(d.name,'restart confirmation',r['config']['confirmation'],confirmations.get(r['config']['confirmation']))
        continue
    if 'stream' in r:
        print(d.name,'read bandwidth diagnostic excluded',r['stream'])
        continue
    if 'dispatch' in r:
        print(d.name,'command-list diagnostic excluded',r.get('error',list(r['dispatch'])),
              'shared' if (d/'shared').exists() else 'pending')
        continue
    if 'clock' in r:
        print(d.name,'host intervals excluded', 'shared' if (d/'shared').exists() else 'pending')
        continue
    if 'quality' in r:
        print(d.name,'repeatability', 'shared' if (d/'shared').exists() else 'pending',
              {name:sum(x['passed'] for x in arms.values()) for name,arms in r['quality'].items()},'out of',sum(x['n'] for x in r['quality']['candidate'].values()))
        continue
    s=r.get('hold',r.get('repeat',r.get('score')))
    if s:
        primary='warm' if 'repeat' in r else 'screen'
        agent=r.get('agent')
        if d.name=='e24917174bbd':
            ext=json.loads((P/'trials/c1a3c641c9e3/result.json').read_text())
            if {k:v for k,v in ext['config'].items() if k!='agent_only'}==r['config']:
                agent=ext['agent']
        summary=f"{primary} {s['floor']:.3f} parity {s['parity']} passed {r['passed']}"
        if (agent and agent.get('ok') and 'repeat' in r and 'error' not in r
                and r.get('context')==131072 and r['score']['parity'] and r['repeat']['parity']
                and s['parity'] and not r['config'].get('control')):
            metrics=[(v[m],k,m) for k,v in r['repeat']['cases'].items() for m in ('wall','decode')]
            metrics.extend((v[m],k,m) for k,v in agent['cases'].items() for m in ('wall','first','decode'))
            if 'hold' in r:
                metrics.extend((v[m],'hold/'+k,m) for k,v in s['cases'].items() for m in ('wall','decode'))
            floor,task,metric=min(metrics)
            if d.name in confirmations and confirmations[d.name]<floor:
                floor,task,metric=confirmations[d.name],'restart','minimum'
            if floor>0:ranked.append((floor,d.name,task,metric,r['repeat']['geomean']))
        if agent:
            summary+=f" tool quality {agent['ok']} combined minimum {min(s['floor'],agent['floor']):.3f}"
        else:
            summary+=' tools unmeasured'
    print(d.name,'shared' if (d/'shared').exists() else 'pending',
          summary if s else r.get('error','replay diagnostic (excluded)' if 'probe' in r else 'GPU trace (excluded)' if 'profile' in r or 'trace' in r else 'unfinished'))
print('Repeated screens, verified capacity, restart and full workflow audit first. Holdout required for 4x.')
rejected=[row for row in ranked if row[1] in audits and (row[1] in failed or audits[row[1]][0]!=audits[row[1]][1])]
for speed,trial,*_ in sorted(rejected,reverse=True):
    print(f'{trial} rejected after audit {audits[trial][0]}/{audits[trial][1]}, screen minimum {speed:.3f}x')
ranked=[row for row in ranked if row not in rejected]
def validated(row):
    t=row[1]
    return confirmed_floor(seen,seen[t]["config"])>0
for floor,trial,task,metric,mean in sorted(ranked,key=lambda r:(validated(r),r[0]),reverse=True)[:5]:
    audit=('audit %d/%d'%audits[trial]) if trial in audits else 'audit incomplete'
    if trial in capacity_checks:
        c=capacity_checks[trial]
        print(f"{trial} evaluated {c['timings']['prompt_n']} tokens, capacity {c['capacity_ok']}, key {c['retrieved']}, path {c['runtime_verified']}")
    print(f'{trial} {audit} minimum {floor:.3f}x on {task} {metric}, geometric decode {mean:.3f}x, remaining {4/floor:.2f}x')
print('Next',choose())
